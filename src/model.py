"""Multi-Head Distributional Recurrent TD Neural Network.

Models single-neuron heterogeneity of midbrain dopamine (VTA -> VS) temporal
shift during associative & reversal learning (Amo et al., Nature Neuroscience 2022;
Dabney et al., Nature 2020).
"""

import numpy as np
import torch
import torch.nn as nn


class CorticoStriatalTemporalEncoder(nn.Module):
    """Recurrent odor-memory + continuous overlapping time-cell neural encoder."""

    def __init__(
        self,
        num_odors: int = 3,
        temporal_basis_dim: int = 30,
        rnn_hidden_dim: int = 64,
        dt: float = 0.1,
        tau_rnn: float = 0.25,
        spectral_radius: float = 0.90,
        max_post_cue_time: float = 4.0,
        seed: int = 42,
    ):
        super().__init__()
        self.num_odors = num_odors
        self.temporal_basis_dim = temporal_basis_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.dt = dt
        self.tau_rnn = tau_rnn

        gen = torch.Generator().manual_seed(seed)
        input_dim = num_odors + 1
        W_in = torch.randn(rnn_hidden_dim, input_dim, generator=gen) * 0.5
        W_rec = torch.randn(rnn_hidden_dim, rnn_hidden_dim, generator=gen)
        eigvals = torch.linalg.eigvals(W_rec).abs().max().item()
        W_rec = W_rec * (spectral_radius / max(eigvals, 1e-6))

        self.register_buffer("W_in", W_in)
        self.register_buffer("W_rec", W_rec)

        centers = torch.linspace(0.0, max_post_cue_time - dt, temporal_basis_dim)
        widths = 0.08 + 0.025 * centers
        self.register_buffer("tc_centers", centers)
        self.register_buffer("tc_widths", widths)

        self.rnn_proj_dim = 16
        W_proj = torch.randn(self.rnn_proj_dim, rnn_hidden_dim, generator=gen) / np.sqrt(rnn_hidden_dim)
        self.register_buffer("W_proj", W_proj)
        self.feature_dim = num_odors * temporal_basis_dim + self.rnn_proj_dim

    @torch.no_grad()
    def forward(self, obs_seq: torch.Tensor) -> torch.Tensor:
        T = obs_seq.shape[0]
        device = obs_seq.device
        h = torch.zeros(self.rnn_hidden_dim, device=device)
        odor_mem = torch.zeros(self.num_odors, device=device)
        elapsed_time = 0.0
        cue_active = False

        alpha_leak = self.dt / self.tau_rnn
        phi_list = []

        for t in range(T):
            u_t = obs_seq[t]
            odor_in = u_t[: self.num_odors]

            pre_act = self.W_in @ u_t + self.W_rec @ h
            h = (1.0 - alpha_leak) * h + alpha_leak * torch.tanh(pre_act)

            if odor_in.max().item() > 0.5:
                cue_active = True
                odor_mem = 0.7 * odor_mem + 0.3 * torch.clamp(odor_in, min=0.0)
                if odor_mem.norm() > 1e-6:
                    odor_mem = odor_mem / odor_mem.norm()

            if cue_active:
                tc_act = torch.exp(-0.5 * ((elapsed_time - self.tc_centers) / self.tc_widths) ** 2)
                bound = torch.outer(odor_mem, tc_act).reshape(-1)
                rnn_feat = 0.08 * torch.tanh(self.W_proj @ h)
                phi_t = torch.cat([bound, rnn_feat], dim=0)
                norm = phi_t.norm()
                if norm > 1e-6:
                    phi_t = phi_t / norm
                elapsed_time += self.dt
            else:
                # Pre-cue baseline: zero task-state representation (V(pre-cue) = 0)
                phi_t = torch.zeros(self.feature_dim, device=device)

            phi_list.append(phi_t)

        return torch.stack(phi_list, dim=0)


class MultiHeadDistributionalTDNet(nn.Module):
    """Multi-head distributional TD network simulating VTA/VS dopamine heterogeneity."""

    def __init__(
        self,
        num_odors: int = 3,
        temporal_basis_dim: int = 30,
        rnn_hidden_dim: int = 64,
        num_heads: int = 36,
        dt: float = 0.1,
        tau_rnn: float = 0.25,
        spectral_radius: float = 0.90,
        max_post_cue_time: float = 4.0,
        gamma_range: tuple = (0.95, 0.99),
        lambda_range: tuple = (0.0, 0.72),
        alpha_base_range: tuple = (0.02, 0.06),
        asymmetry_range: tuple = (0.20, 0.80),
        vs_canonical_fraction: float = 0.4,
        neural_noise_std: float = 0.012,
        homogeneous: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.neural_noise_std = neural_noise_std
        self.homogeneous = homogeneous
        self.rng = np.random.default_rng(seed)

        self.encoder = CorticoStriatalTemporalEncoder(
            num_odors=num_odors,
            temporal_basis_dim=temporal_basis_dim,
            rnn_hidden_dim=rnn_hidden_dim,
            dt=dt,
            tau_rnn=tau_rnn,
            spectral_radius=spectral_radius,
            max_post_cue_time=max_post_cue_time,
            seed=seed,
        )
        self.feature_dim = self.encoder.feature_dim

        self.value_weights = nn.Parameter(
            torch.zeros(num_heads, self.feature_dim, dtype=torch.float32),
            requires_grad=False,
        )

        n_vs = int(round(num_heads * vs_canonical_fraction))
        self.vs_mask = np.zeros(num_heads, dtype=bool)
        self.vs_mask[:n_vs] = True

        if homogeneous:
            gammas = np.full(num_heads, np.mean(gamma_range), dtype=np.float32)
            lambdas = np.full(num_heads, np.mean(lambda_range), dtype=np.float32)
            alphas = np.full(num_heads, np.mean(alpha_base_range), dtype=np.float32)
            taus = np.full(num_heads, 0.5, dtype=np.float32)
        else:
            gammas = np.zeros(num_heads, dtype=np.float32)
            lambdas = np.zeros(num_heads, dtype=np.float32)
            alphas = np.zeros(num_heads, dtype=np.float32)
            taus = np.zeros(num_heads, dtype=np.float32)

            # VS-projecting canonical subpopulation: narrower, canonical RPE regime
            gammas[:n_vs] = self.rng.uniform(0.97, 0.99, size=n_vs)
            lambdas[:n_vs] = self.rng.uniform(0.15, 0.45, size=n_vs)
            alphas[:n_vs] = self.rng.uniform(
                alpha_base_range[0] * 1.1, alpha_base_range[1] * 0.9, size=n_vs
            )
            taus[:n_vs] = np.linspace(0.42, 0.58, n_vs)
            self.rng.shuffle(taus[:n_vs])

            # Remaining VTA population: broad single-neuron heterogeneity (stratified symmetric taus)
            n_rem = num_heads - n_vs
            gammas[n_vs:] = self.rng.uniform(gamma_range[0], gamma_range[1], size=n_rem)
            lambdas[n_vs:] = self.rng.uniform(lambda_range[0], lambda_range[1], size=n_rem)
            alphas[n_vs:] = self.rng.uniform(alpha_base_range[0], alpha_base_range[1], size=n_rem)
            taus[n_vs:] = np.linspace(asymmetry_range[0], asymmetry_range[1], n_rem)
            self.rng.shuffle(taus[n_vs:])

        alpha_pos = 2.0 * taus * alphas
        alpha_neg = 2.0 * (1.0 - taus) * alphas

        self.register_buffer("gammas", torch.tensor(gammas, dtype=torch.float32))
        self.register_buffer("lambdas", torch.tensor(lambdas, dtype=torch.float32))
        self.register_buffer("alphas", torch.tensor(alphas, dtype=torch.float32))
        self.register_buffer("taus", torch.tensor(taus, dtype=torch.float32))
        self.register_buffer("alpha_pos", torch.tensor(alpha_pos, dtype=torch.float32))
        self.register_buffer("alpha_neg", torch.tensor(alpha_neg, dtype=torch.float32))

    def reset_weights(self):
        self.value_weights.zero_()

    @torch.no_grad()
    def run_trial(self, obs: np.ndarray, rewards: np.ndarray, learn: bool = True):
        device = self.value_weights.device
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=device)

        phi_seq = self.encoder(obs_t)
        T = phi_seq.shape[0]

        td_errors = torch.zeros(self.num_heads, T, device=device)
        values = torch.zeros(self.num_heads, T, device=device)
        eligibility = torch.zeros(self.num_heads, self.feature_dim, device=device)

        for t in range(T):
            phi_t = phi_seq[t]
            v_t = self.value_weights @ phi_t
            values[:, t] = v_t

            if t < T - 1:
                v_next = self.value_weights @ phi_seq[t + 1]
            else:
                v_next = torch.zeros_like(v_t)

            # TD error at time t uses transition from t-1 -> t so cue onset at t=pre_cue_steps
            # produces delta = gamma * V(cue) - V(pre_cue) = gamma * V(cue) > 0
            if t > 0:
                v_prev = values[:, t - 1]
                delta_t = rew_t[t] + self.gammas * v_t - v_prev
                phi_prev = phi_seq[t - 1]
            else:
                delta_t = rew_t[t] + self.gammas * v_t
                phi_prev = phi_t

            if self.neural_noise_std > 0:
                td_errors[:, t] = delta_t + torch.randn_like(delta_t) * self.neural_noise_std
            else:
                td_errors[:, t] = delta_t

            if learn and t > 0:
                decay = (self.gammas * self.lambdas).unsqueeze(1)
                eligibility = decay * eligibility + phi_prev.unsqueeze(0)
                eff_alpha = torch.where(delta_t >= 0, self.alpha_pos, self.alpha_neg)
                self.value_weights.add_((eff_alpha * delta_t).unsqueeze(1) * eligibility)

        return td_errors.cpu().numpy(), values.cpu().numpy()

    def get_head_params(self) -> dict:
        return {
            "gamma": self.gammas.cpu().numpy(),
            "lambda": self.lambdas.cpu().numpy(),
            "alpha": self.alphas.cpu().numpy(),
            "tau": self.taus.cpu().numpy(),
            "vs_mask": self.vs_mask.copy(),
        }
