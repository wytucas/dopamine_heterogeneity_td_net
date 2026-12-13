"""Ablation Experiment: Homogeneous vs. Heterogeneous Multi-Head Network under Uncertainty."""

import argparse
import json
import os
import numpy as np
import torch

from src.env import ClassicalConditioningEnv
from src.model import MultiHeadDistributionalTDNet
from src.visualize import plot_uncertainty_ablation


def evaluate_model_uncertainty(cfg: dict, homogeneous: bool, n_trials: int = 250, n_seeds: int = 5):
    tcfg = cfg["task"]
    mcfg = cfg["model"]
    bimodal = (0.2, 1.8)
    true_ev = 0.5 * (bimodal[0] + bimodal[1])
    avg_gamma = float(np.mean(mcfg["gamma_range"]))
    delay_steps = int(round((tcfg["cue_duration"] + tcfg["delay_duration"]) / tcfg["dt"]))
    true_v0 = true_ev * (avg_gamma ** delay_steps)

    mse_curves = []
    last_values = None
    last_taus = None
    post_cue_dur = tcfg["cue_duration"] + tcfg["delay_duration"] + tcfg["post_reward_duration"]

    for s in range(n_seeds):
        seed = cfg["seed"] + 100 * s
        np.random.seed(seed)
        torch.manual_seed(seed)

        env = ClassicalConditioningEnv(
            dt=tcfg["dt"],
            pre_cue_duration=tcfg["pre_cue_duration"],
            cue_duration=tcfg["cue_duration"],
            delay_duration=tcfg["delay_duration"],
            post_reward_duration=tcfg["post_reward_duration"],
            num_odors=tcfg["num_odors"],
            sensory_noise_std=tcfg["sensory_noise_std"],
            seed=seed,
        )
        model = MultiHeadDistributionalTDNet(
            num_odors=mcfg["num_odors"],
            temporal_basis_dim=mcfg["temporal_basis_dim"],
            rnn_hidden_dim=mcfg["rnn_hidden_dim"],
            num_heads=mcfg["num_heads"],
            dt=tcfg["dt"],
            tau_rnn=mcfg["tau_rnn"],
            spectral_radius=mcfg["spectral_radius"],
            max_post_cue_time=post_cue_dur,
            gamma_range=tuple(mcfg["gamma_range"]),
            lambda_range=tuple(mcfg["lambda_range"]),
            alpha_base_range=(mcfg["alpha_base_range"][0] * 1.5, mcfg["alpha_base_range"][1] * 1.5),
            asymmetry_range=tuple(mcfg["asymmetry_range"]),
            vs_canonical_fraction=mcfg["vs_canonical_fraction"],
            neural_noise_std=mcfg["neural_noise_std"],
            homogeneous=homogeneous,
            seed=seed,
        )

        mse_curve = np.zeros(n_trials)
        cue_idx = env.pre_cue_steps
        for tr in range(n_trials):
            obs, rew, _ = env.generate_trial(
                odor_id=0,
                bimodal_outcomes=bimodal,
                delay_jitter_steps=2,
            )
            _, vals = model.run_trial(obs, rew, learn=True)
            mean_v0 = vals[:, cue_idx].mean()
            mse_curve[tr] = (mean_v0 - true_v0) ** 2

        mse_curves.append(mse_curve)
        if s == 0:
            last_values = vals[:, cue_idx].copy()
            last_taus = model.get_head_params()["tau"]

    mean_mse_curve = np.mean(mse_curves, axis=0)
    return {
        "mean_mse_curve": mean_mse_curve,
        "final_50_mse": float(mean_mse_curve[-50:].mean()),
        "final_cue_values": last_values,
        "taus": last_taus,
        "true_expected_value": float(true_v0),
        "value_std_across_heads": float(np.std(last_values)),
    }


def main():
    parser = argparse.ArgumentParser(description="Ablation under uncertain bimodal + jittered rewards.")
    parser.add_argument("--config", type=str, default="configs/default_config.json")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    print("Running Uncertainty Ablation (Homogeneous vs. Heterogeneous Distributional Multi-Head)...")
    homo = evaluate_model_uncertainty(cfg, homogeneous=True)
    hetero = evaluate_model_uncertainty(cfg, homogeneous=False)

    print(f"[Homogeneous]   Final-50 MSE = {homo['final_50_mse']:.5f} | Across-Head Value Std = {homo['value_std_across_heads']:.4f}")
    print(f"[Heterogeneous] Final-50 MSE = {hetero['final_50_mse']:.5f} | Across-Head Value Std = {hetero['value_std_across_heads']:.4f}")

    save_path = os.path.join(args.out_dir, "fig4_ablation_uncertainty_distributional.png")
    plot_uncertainty_ablation(homo, hetero, save_path)
    print(f"Saved ablation figure to {save_path}")


if __name__ == "__main__":
    main()
