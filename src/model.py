"""Core v3 Models (Pure NumPy):
1. EmergentTimeCellRNN: Randomly initialized biological ReLU leaky-integrator RNN
   trained ONLY via delayed-outcome timing prediction + homeostatic norm + lateral
   inhibitory competition + L1 metabolic sparsity (ZERO elapsed_time timer!).
2. Baseline Encoders: Handcrafted Gaussian time cells, fixed random RNN, odor-only.
3. AdaptiveTDNet: Multi-head online TD(lambda) with exact pre-update weight consistency,
   terminal-zero boundary, and Yu & Dayan (2005) Unexpected-Uncertainty (LC-NE)
   volatility modulation for emergent reversal acceleration (ZERO hardcoded 2.2x boost!).
"""

from typing import NamedTuple
import numpy as np


class Heads(NamedTuple):
    gamma: np.ndarray
    trace: np.ndarray
    alpha: np.ndarray
    tau: np.ndarray


def sample_heads(m: dict, seed: int) -> Heads:
    """Sample heterogeneous multi-head parameters (same mixture distribution as v1/v2)."""
    rng = np.random.default_rng(seed)
    k = m["num_heads"]
    n = round(k * m["vs_canonical_fraction"])
    a, b = m["alpha_base_range"]
    ranges = [
        ((0.97, 0.99), (0.15, 0.45), (a * 1.1, b * 0.9), (0.42, 0.58)),
        (m["gamma_range"], m["lambda_range"], (a, b), m["asymmetry_range"]),
    ]
    groups = []
    for size, (g, l, lr, t) in zip((n, k - n), ranges):
        groups.append(
            Heads(
                rng.uniform(*g, size),
                rng.uniform(*l, size),
                rng.uniform(*lr, size),
                rng.permutation(np.linspace(*t, size)),
            )
        )
    return Heads(*(np.concatenate(pair) for pair in zip(*groups)))


def make_pure_tau_heads(m: dict) -> Heads:
    """Pure-tau distributional population: fixed (gamma, lambda, alpha), uniform tau."""
    k = m["num_heads"]
    return Heads(
        np.full(k, float(np.mean(m["gamma_range"]))),
        np.full(k, float(np.mean(m["lambda_range"]))),
        np.full(k, float(np.mean(m["alpha_base_range"]))),
        np.linspace(*m["asymmetry_range"], k),
    )


def make_homogeneous_heads(m: dict) -> Heads:
    """Homogeneous scalar population: all heads identical with symmetric tau = 0.5."""
    k = m["num_heads"]
    return Heads(
        np.full(k, float(np.mean(m["gamma_range"]))),
        np.full(k, float(np.mean(m["lambda_range"]))),
        np.full(k, float(np.mean(m["alpha_base_range"]))),
        np.full(k, 0.5),
    )


class EmergentTimeCellRNN:
    """Biological ReLU leaky-integrator RNN that self-organizes sequential time cells.

    Receives ONLY raw sensory stream obs(t) — NO elapsed_time variable and NO
    handcrafted Gaussian temporal basis. Trained with analytical NumPy BPTT on:
      - End-of-delay odor-specific outcome timing pulse (zero intermediate time labels)
      - Homeostatic population activity norm (~1.0)
      - Lateral inhibitory temporal competition (decorrelates distant delay states |dt|>=2)
      - Cross-odor separation + L1 metabolic firing-rate sparsity
    """

    def __init__(self, W_in: np.ndarray, W_rec: np.ndarray, dt: float, tau: float):
        self.W_in = W_in
        self.W_rec = W_rec
        self.dt = dt
        self.tau = tau
        self.leak = dt / tau
        self.hidden_dim = W_rec.shape[0]

    @classmethod
    def train(cls, env, m: dict, seed: int) -> "EmergentTimeCellRNN":
        rng = np.random.default_rng(seed + 50000)
        H = int(m["emergent_rnn_dim"])
        tau = float(m["emergent_rnn_tau"])
        steps = int(m["emergent_rnn_steps"])
        lr = float(m["emergent_rnn_lr"])
        dt = env.dt
        leak = dt / tau
        num_odors = env.num_odors
        in_dim = num_odors + 1
        pre_steps = env.pre_cue_steps
        cue_steps = env.cue_steps
        delay_steps = env.outcome_step - env.pre_cue_steps  # 30 steps (3.0 s)
        T = env.outcome_step  # pre_cue + cue + delay

        # Purely random initialization (zero hardcoded shift or clock structure)
        W_in = rng.normal(0.0, 0.5, (H, in_dim))
        W_rec = rng.normal(0.0, 1.0 / np.sqrt(H), (H, H))
        W_out = rng.normal(0.0, 0.15, (num_odors, H))

        params = [W_in, W_rec, W_out]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]

        # Sensory sequences for each odor: cue ON for [pre_steps, pre_steps + cue_steps)
        U = np.zeros((num_odors, T, in_dim))
        Y_tgt = np.zeros((num_odors, T, num_odors))
        for k in range(num_odors):
            U[k, pre_steps : pre_steps + cue_steps, k] = 1.0
            # End-of-delay target pulse ONLY (zero intermediate time supervision)
            Y_tgt[k, pre_steps + delay_steps - 1, k] = 1.0

        weights_t = np.ones((num_odors, T, num_odors))
        weights_t[Y_tgt > 0.5] = 40.0

        idx = np.arange(delay_steps)
        far_mask = (np.abs(idx[:, None] - idx[None, :]) >= 2).astype(float)

        w_far = 6.0 / (num_odors * delay_steps * delay_steps)
        w_homeo = 3.0 / (num_odors * delay_steps)
        w_l1 = 0.04 / (num_odors * delay_steps * H)
        w_cross = 25.0 / (num_odors * (num_odors - 1) * delay_steps * delay_steps)
        scale_y = 2.0 / (num_odors * T * num_odors)

        for step in range(1, steps + 1):
            noise = rng.normal(0.0, 0.015, (num_odors, T, H))
            noise[:, :pre_steps, :] = 0.0
            hs = np.zeros((num_odors, T + 1, H))
            pre_act = np.zeros((num_odors, T, H))
            ys = np.zeros((num_odors, T, num_odors))

            for t in range(T):
                z = U[:, t] @ W_in.T + hs[:, t] @ W_rec.T + noise[:, t]
                pre_act[:, t] = z
                hs[:, t + 1] = (1.0 - leak) * hs[:, t] + leak * np.maximum(0.0, z)
                ys[:, t] = hs[:, t + 1] @ W_out.T

            diff = ys - Y_tgt
            h_del = hs[:, pre_steps + 1 :, :]  # (B, delay_steps, H)

            # Temporal lateral inhibition + homeostasis + L1 metabolic sparsity
            G = np.einsum("bih,bjh->bij", h_del, h_del)
            norm_err = np.sum(h_del ** 2, axis=-1) - 1.0
            dG_far = 4.0 * w_far * (far_mask[None, :, :] * G)
            dh_del = np.einsum("bij,bjh->bih", dG_far, h_del)
            dh_del += 4.0 * w_homeo * norm_err[:, :, None] * h_del
            dh_del += w_l1 * (h_del > 0)

            # Cross-odor separation so distinct odors don't overwrite each other
            S_all = np.einsum("bih,bik->bhk", h_del, h_del)
            S_sum = S_all.sum(axis=0, keepdims=True) - S_all
            dh_del += 4.0 * w_cross * np.einsum("bih,bhk->bik", h_del, S_sum)

            dW_in = np.zeros_like(W_in)
            dW_rec = np.zeros_like(W_rec)
            dW_out = np.zeros_like(W_out)
            dh_next = np.zeros((num_odors, H))

            for t in range(T - 1, -1, -1):
                dy = scale_y * weights_t[:, t] * diff[:, t]
                dW_out += dy.T @ hs[:, t + 1]
                dh = dy @ W_out + dh_next
                if t >= pre_steps:
                    dh += dh_del[:, t - pre_steps]
                dact = dh * leak * (pre_act[:, t] > 0)
                dW_in += dact.T @ U[:, t]
                dW_rec += dact.T @ hs[:, t]
                dh_next = dh * (1.0 - leak) + dact @ W_rec

            grads = [dW_in, dW_rec, dW_out]
            gnorm = np.sqrt(sum(np.sum(g * g) for g in grads))
            if gnorm > 5.0:
                grads = [g * (5.0 / gnorm) for g in grads]

            for idx_p, (p, g) in enumerate(zip(params, grads)):
                m_adam[idx_p] = 0.9 * m_adam[idx_p] + 0.1 * g
                v_adam[idx_p] = 0.999 * v_adam[idx_p] + 0.001 * (g * g)
                m_hat = m_adam[idx_p] / (1.0 - 0.9 ** step)
                v_hat = v_adam[idx_p] / (1.0 - 0.999 ** step)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        return cls(W_in=W_in, W_rec=W_rec, dt=dt, tau=tau)

    def encode_batch(self, obs: np.ndarray, start: int, stop: int) -> np.ndarray:
        """Run purely sensory-driven recurrent dynamics; returns normalized states [start, stop)."""
        n = len(obs)
        h = np.zeros((n, self.hidden_dim), dtype=np.float64)
        history = []
        for i in range(stop):
            z = obs[:, i] @ self.W_in.T + h @ self.W_rec.T
            h = (1.0 - self.leak) * h + self.leak * np.maximum(0.0, z)
            if i >= start:
                history.append(h.copy())
        x = np.stack(history, axis=1)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def encode(
    obs: np.ndarray,
    env,
    m: dict,
    seed: int,
    mode: str,
    trained_rnn: EmergentTimeCellRNN = None,
    stop_step: int = None,
) -> np.ndarray:
    """Encode batch of trials from cue onset up to stop_step (default: env.outcome_step).

    Supported modes:
      - 'emergent_rnn': Trained biological ReLU RNN (Q1 solution, zero elapsed_time)
      - 'time_cells':   Handcrafted Gaussian time cells x odor memory (v1/v2 baseline)
      - 'random_rnn':   Fixed random contractive leaky RNN (v2 negative control)
      - 'odor':         Odor memory only, no temporal basis (negative control)
    """
    if mode not in {"emergent_rnn", "time_cells", "random_rnn", "odor"}:
        raise ValueError(f"Unknown encoder mode: {mode}")

    start = env.pre_cue_steps
    stop = env.outcome_step if stop_step is None else stop_step

    if mode == "emergent_rnn":
        if trained_rnn is None:
            trained_rnn = EmergentTimeCellRNN.train(env, m, seed)
        return trained_rnn.encode_batch(obs, start=start, stop=stop)

    n, d = len(obs), env.num_odors
    if mode in {"time_cells", "odor"}:
        mem = np.zeros((n, d))
        history = []
        for u in obs[:, start:stop, :d].transpose(1, 0, 2):
            on = u.max(axis=1) > 0.5
            mem[on] = 0.7 * mem[on] + 0.3 * u[on].clip(min=0)
            mem /= np.maximum(np.linalg.norm(mem, axis=1, keepdims=True), 1e-12)
            history.append(mem.copy())
        memory = np.stack(history, axis=1)
        if mode == "odor":
            x = memory
        else:
            centers = np.linspace(0.0, (env.total_steps - start - 1) * env.dt, m["temporal_basis_dim"])
            elapsed = np.arange(stop - start)[:, None] * env.dt
            cells = np.exp(-0.5 * ((elapsed - centers) / (0.08 + 0.025 * centers)) ** 2)
            x = (memory[:, :, :, None] * cells[:, None, :]).reshape(n, stop - start, -1)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    # mode == 'random_rnn': fixed random contractive leaky RNN (v2 control)
    rng = np.random.default_rng(seed)
    hdim = m["rnn_hidden_dim"]
    win = rng.normal(0.0, 0.5, (hdim, d + 1))
    rec = rng.normal(size=(hdim, hdim))
    rec *= m["spectral_radius"] / np.max(np.abs(np.linalg.eigvals(rec)))
    proj = rng.normal(size=(16, hdim)) / np.sqrt(hdim)
    h = np.zeros((n, hdim))
    leak = env.dt / m["tau_rnn"]
    history = []
    for i in range(stop):
        h = (1.0 - leak) * h + leak * np.tanh(obs[:, i] @ win.T + h @ rec.T)
        if i >= start:
            history.append(0.08 * np.tanh(h @ proj.T))
    x = np.stack(history, axis=1)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class AdaptiveTDNet:
    """Multi-head online TD(lambda) with optional LC-NE Unexpected-Uncertainty modulation.

    Preserves v2's exact pre-update TD error evaluation and terminal-zero boundary.
    When adaptive=True, implements Yu & Dayan (2005) expected vs. unexpected uncertainty:
      - Expected uncertainty (ACh) tracks running |delta_outcome|.
      - Unexpected uncertainty / Volatility (LC-NE) surges ONLY when an established
        value prediction (|V_pre| large) is strongly contradicted (V_pre * delta < 0)
        beyond expected uncertainty.
      - Global NE arousal multiplicatively scales plasticity: alpha_eff = alpha * (1 + kappa * u_t).
      - No task-specific boost flag is ever needed: naive learning and stationary bimodal
        risk stay near u_t ~ 0, while reversal spontaneously triggers fast adaptation.
    """

    def __init__(
        self,
        heads: Heads,
        dim: int,
        batch: int = 1,
        adaptive: bool = False,
        adaptive_cfg: dict = None,
    ):
        self.heads = heads
        self.weights = np.zeros((batch, len(heads.gamma), dim), dtype=np.float64)
        self.decay = (heads.gamma * heads.trace)[:, None]
        self.pos = 2.0 * heads.alpha * heads.tau
        self.neg = 2.0 * heads.alpha * (1.0 - heads.tau)

        self.adaptive = adaptive
        acfg = adaptive_cfg or {}
        self.kappa = float(acfg.get("kappa", 1.8))
        self.eta_rise = float(acfg.get("eta_rise", 0.5))
        self.eta_decay = float(acfg.get("eta_decay", 0.012))
        self.eta_expected = float(acfg.get("eta_expected", 0.08))
        self.prior_scale = float(acfg.get("prior_scale", 0.45))
        self.surprise_gain = float(acfg.get("surprise_gain", 3.0))

        self.volatility = np.zeros(batch, dtype=np.float64)
        self.expected_err = np.full(batch, float(acfg.get("init_expected_err", 0.35)), dtype=np.float64)

    def copy_state_from(self, other: "AdaptiveTDNet"):
        """Clone learned weights and uncertainty states (for exact paired post-switch controls)."""
        self.weights[:] = other.weights
        self.volatility[:] = other.volatility
        self.expected_err[:] = other.expected_err

    def trial(self, states: np.ndarray, reward, gain: float = 1.0, record: bool = True):
        """Run one trial from cue onset through terminal outcome step.

        Args:
            states: Array of shape (L, dim) representing cue + delay states [0, L).
            reward: Scalar or (batch,) array delivered at transition from state L-1 to terminal.
            gain: External gain multiplier (always 1.0 in v3 emergent experiments).
            record: Whether to record full TD error trace of length L + 1.

        Returns:
            cue: Pre-update cue-onset value estimate, shape (batch, num_heads).
            signal: Recorded TD errors of shape (batch, num_heads, L + 1) or None.
        """
        w = self.weights
        batch_size = w.shape[0]
        r_arr = np.broadcast_to(np.asarray(reward, dtype=np.float64), (batch_size,))

        if self.adaptive:
            eff_gain = gain * (1.0 + self.kappa * self.volatility[:, None])
        else:
            eff_gain = gain

        # Pre-update cue value and pre-outcome value (used for unexpected uncertainty detection)
        cue = w @ states[0]
        v_pre_outcome = (w @ states[-1]).mean(axis=1)  # (batch,)

        L = len(states)
        signal = np.empty((*cue.shape, L + 1), dtype=np.float64) if record else None
        if record:
            signal[..., 0] = self.heads.gamma * cue

        eligibility = np.zeros(w.shape[1:], dtype=np.float64)
        for i in range(L):
            state = states[i]
            # Evaluate both V(s_{t+1}) and V(s_t) with the EXACT same pre-update weights w
            if i + 1 < L:
                next_val = self.heads.gamma * (w @ states[i + 1])
            else:
                next_val = r_arr[:, None]
            delta = next_val - (w @ state)
            if record:
                signal[..., i + 1] = delta

            eligibility *= self.decay
            eligibility += state
            step = eff_gain * np.where(delta >= 0.0, self.pos, self.neg) * delta
            w += step[..., None] * eligibility

        if self.adaptive:
            delta_out = r_arr - v_pre_outcome
            abs_err = np.abs(delta_out)
            # Prior-violation detector (Yu & Dayan 2005): fires only when an established
            # expectation is contradicted WELL BEYOND the expected-uncertainty envelope
            prior_conf = np.clip(np.abs(v_pre_outcome) / self.prior_scale, 0.0, 1.0)
            contradiction = np.maximum(0.0, -np.sign(v_pre_outcome) * delta_out) * prior_conf
            excess = np.maximum(0.0, contradiction - 1.35 * self.expected_err - 0.10)
            trigger = np.tanh(self.surprise_gain * excess)
            rate = np.where(trigger > self.volatility, self.eta_rise, self.eta_decay)
            self.volatility = (1.0 - rate) * self.volatility + rate * trigger
            self.expected_err = (1.0 - self.eta_expected) * self.expected_err + self.eta_expected * abs_err

        return cue, signal
