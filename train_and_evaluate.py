"""Main Training & Evaluation Script for Multi-Head Distributional TD Network."""

import argparse
import json
import os
import numpy as np
import torch

from src.env import ClassicalConditioningEnv
from src.gcamp_filter import make_gcamp_kernel, convolve_td_signals
from src.model import MultiHeadDistributionalTDNet
from src.analysis import analyze_population_and_single_neurons
from src.visualize import plot_raw_vs_convolved, plot_single_neuron_heterogeneity


def set_global_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_initial_learning(cfg: dict, out_dir: str):
    print("\n=== Experiment 1: Initial Associative Learning (Naive State) ===")
    tcfg = cfg["task"]
    mcfg = cfg["model"]
    gcfg = cfg["gcamp"]

    env = ClassicalConditioningEnv(
        dt=tcfg["dt"],
        pre_cue_duration=tcfg["pre_cue_duration"],
        cue_duration=tcfg["cue_duration"],
        delay_duration=tcfg["delay_duration"],
        post_reward_duration=tcfg["post_reward_duration"],
        num_odors=tcfg["num_odors"],
        sensory_noise_std=tcfg["sensory_noise_std"],
        seed=cfg["seed"],
    )
    post_cue_dur = tcfg["cue_duration"] + tcfg["delay_duration"] + tcfg["post_reward_duration"]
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
        alpha_base_range=tuple(mcfg["alpha_base_range"]),
        asymmetry_range=tuple(mcfg["asymmetry_range"]),
        vs_canonical_fraction=mcfg["vs_canonical_fraction"],
        neural_noise_std=mcfg["neural_noise_std"],
        seed=cfg["seed"],
    )

    n_trials = tcfg["initial_learning_trials"]
    raw_td_hist = np.zeros((n_trials, mcfg["num_heads"], env.total_steps), dtype=np.float32)

    for tr in range(n_trials):
        obs, rew, _ = env.generate_trial(odor_id=0, outcome_value=tcfg["reward_value"])
        td_err, _ = model.run_trial(obs, rew, learn=True)
        raw_td_hist[tr] = td_err

    kernel = make_gcamp_kernel(
        dt=tcfg["dt"],
        tau_rise=gcfg["tau_rise"],
        tau_decay=gcfg["tau_decay"],
        duration=gcfg["kernel_duration"],
    )
    conv_td_hist = convolve_td_signals(raw_td_hist, kernel)
    params = model.get_head_params()

    res = analyze_population_and_single_neurons(
        conv_td_hist,
        vs_mask=params["vs_mask"],
        dt=tcfg["dt"],
        pre_cue_steps=env.pre_cue_steps,
        outcome_time=tcfg["cue_duration"] + tcfg["delay_duration"],
        learn_phase_trials=min(120, n_trials),
        mode="positive",
        monotonic_n_sets=cfg["analysis"]["monotonic_n_sets"],
        monotonic_n_repeats=cfg["analysis"]["monotonic_n_repeats"],
    )

    print(f"[VS  Pop] beta = {res['vs_reg']['beta_ms_per_trial']:.2f} ms/trial | r = {res['vs_reg']['pearson_r']:.3f} | p = {res['vs_reg']['p_value']:.2e}")
    print(f"[VTA Pop] beta = {res['vta_reg']['beta_ms_per_trial']:.2f} ms/trial | r = {res['vta_reg']['pearson_r']:.3f} | p = {res['vta_reg']['p_value']:.2e}")
    print(f"[VS  Early-1/3] Late-Early = {res['vs_early_late']['early_learn_mean_diff']:.4f} (p={res['vs_early_late']['early_learn_p_value']:.2e})")
    print(f"[VS  Early-1/3] CoM (s before water) = {res['vs_com']['early_learn_mean_com']:.3f} vs 1.500 (p={res['vs_com']['early_learn_p_value']:.2e})")
    print(f"[VS  Monotonic] data={res['vs_mono']['data_prob_mean']:.3f} vs ctrl={res['vs_mono']['ctrl_prob_mean']:.3f} (sig={res['vs_mono']['is_significantly_monotonic']})")
    print(f"[Single Neurons] Positive beta: {res['frac_positive_beta']*100:.1f}% | Sig (p<0.05): {res['frac_sig_positive']*100:.1f}% | Sig Monotonic: {res['frac_sig_monotonic']*100:.1f}%")

    raw_vs_pop = raw_td_hist[:, params["vs_mask"], :].mean(axis=1)
    plot_raw_vs_convolved(
        raw_vs_pop,
        res["vs_pop_signal"],
        env.time_axis,
        save_path=os.path.join(out_dir, "fig1_initial_learning_raw_vs_gcamp.png"),
        title_prefix="Initial Learning (VS Population)",
    )
    plot_single_neuron_heterogeneity(
        conv_td_hist,
        res,
        params,
        env.time_axis,
        save_path=os.path.join(out_dir, "fig2_initial_learning_single_neuron_heterogeneity.png"),
        title_prefix="Initial Learning — Single-Neuron Heterogeneity (K=36)",
    )
    return res


def run_reversal_learning(cfg: dict, out_dir: str):
    print("\n=== Experiment 2: Reversal Learning (Nothing -> Reward & Reward -> Airpuff) ===")
    tcfg = cfg["task"]
    mcfg = cfg["model"]
    gcfg = cfg["gcamp"]

    env = ClassicalConditioningEnv(
        dt=tcfg["dt"],
        pre_cue_duration=tcfg["pre_cue_duration"],
        cue_duration=tcfg["cue_duration"],
        delay_duration=tcfg["delay_duration"],
        post_reward_duration=tcfg["post_reward_duration"],
        num_odors=tcfg["num_odors"],
        sensory_noise_std=tcfg["sensory_noise_std"],
        seed=cfg["seed"] + 10,
    )
    post_cue_dur = tcfg["cue_duration"] + tcfg["delay_duration"] + tcfg["post_reward_duration"]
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
        alpha_base_range=(mcfg["alpha_base_range"][0] * 2.2, mcfg["alpha_base_range"][1] * 2.2),
        asymmetry_range=tuple(mcfg["asymmetry_range"]),
        vs_canonical_fraction=mcfg["vs_canonical_fraction"],
        neural_noise_std=mcfg["neural_noise_std"],
        seed=cfg["seed"] + 10,
    )

    for _ in range(tcfg["reversal_pretrain_trials"]):
        obs0, rew0, _ = env.generate_trial(odor_id=0, outcome_value=tcfg["reward_value"])
        model.run_trial(obs0, rew0, learn=True)
        obs1, rew1, _ = env.generate_trial(odor_id=1, outcome_value=0.0)
        model.run_trial(obs1, rew1, learn=True)

    n_rev = tcfg["reversal_trials"]
    rev_pos_raw = np.zeros((n_rev, mcfg["num_heads"], env.total_steps), dtype=np.float32)
    rev_neg_raw = np.zeros((n_rev, mcfg["num_heads"], env.total_steps), dtype=np.float32)

    for tr in range(n_rev):
        obs1, rew1, _ = env.generate_trial(odor_id=1, outcome_value=tcfg["reward_value"])
        td1, _ = model.run_trial(obs1, rew1, learn=True)
        rev_pos_raw[tr] = td1

        obs0, rew0, _ = env.generate_trial(odor_id=0, outcome_value=tcfg["airpuff_value"])
        td0, _ = model.run_trial(obs0, rew0, learn=True)
        rev_neg_raw[tr] = td0

    kernel = make_gcamp_kernel(
        dt=tcfg["dt"],
        tau_rise=gcfg["tau_rise"],
        tau_decay=gcfg["tau_decay"],
        duration=gcfg["kernel_duration"],
    )
    rev_pos_conv = convolve_td_signals(rev_pos_raw, kernel)
    rev_neg_conv = convolve_td_signals(rev_neg_raw, kernel)
    params = model.get_head_params()

    res_pos = analyze_population_and_single_neurons(
        rev_pos_conv,
        vs_mask=params["vs_mask"],
        dt=tcfg["dt"],
        pre_cue_steps=env.pre_cue_steps,
        outcome_time=tcfg["cue_duration"] + tcfg["delay_duration"],
        learn_phase_trials=min(55, n_rev),
        mode="positive",
        monotonic_n_sets=cfg["analysis"]["monotonic_n_sets"],
        monotonic_n_repeats=cfg["analysis"]["monotonic_n_repeats"],
    )
    res_neg = analyze_population_and_single_neurons(
        rev_neg_conv,
        vs_mask=params["vs_mask"],
        dt=tcfg["dt"],
        pre_cue_steps=env.pre_cue_steps,
        outcome_time=tcfg["cue_duration"] + tcfg["delay_duration"],
        learn_phase_trials=min(55, n_rev),
        mode="negative",
        monotonic_n_sets=cfg["analysis"]["monotonic_n_sets"],
        monotonic_n_repeats=cfg["analysis"]["monotonic_n_repeats"],
    )

    print("--- Nothing -> Reward Reversal (Positive Peak Shift) ---")
    print(f"[VS  Pop] beta = {res_pos['vs_reg']['beta_ms_per_trial']:.2f} ms/trial | r = {res_pos['vs_reg']['pearson_r']:.3f} | p = {res_pos['vs_reg']['p_value']:.2e}")
    print(f"[VTA Pop] beta = {res_pos['vta_reg']['beta_ms_per_trial']:.2f} ms/trial | r = {res_pos['vta_reg']['pearson_r']:.3f} | p = {res_pos['vta_reg']['p_value']:.2e}")
    print(f"[Single Neurons] Positive beta: {res_pos['frac_positive_beta']*100:.1f}% | Sig (p<0.05): {res_pos['frac_sig_positive']*100:.1f}% | Sig Monotonic: {res_pos['frac_sig_monotonic']*100:.1f}%")

    print("--- Reward -> Airpuff Reversal (Negative Trough Shift) ---")
    print(f"[VS  Pop] beta = {res_neg['vs_reg']['beta_ms_per_trial']:.2f} ms/trial | r = {res_neg['vs_reg']['pearson_r']:.3f} | p = {res_neg['vs_reg']['p_value']:.2e}")
    print(f"[Single Neurons] Positive trough-shift beta: {res_neg['frac_positive_beta']*100:.1f}% | Sig (p<0.05): {res_neg['frac_sig_positive']*100:.1f}%")

    plot_single_neuron_heterogeneity(
        rev_pos_conv,
        res_pos,
        params,
        env.time_axis,
        save_path=os.path.join(out_dir, "fig3_reversal_nothing_to_reward_heterogeneity.png"),
        title_prefix="Reversal Learning (Nothing -> Reward) — Single-Neuron Heterogeneity",
    )
    return res_pos, res_neg


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate Multi-Head Distributional TD Network.")
    parser.add_argument("--config", type=str, default="configs/default_config.json")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    set_global_seed(cfg["seed"])

    res_init = run_initial_learning(cfg, args.out_dir)
    res_rev_pos, res_rev_neg = run_reversal_learning(cfg, args.out_dir)

    summary = {
        "initial_learning": {
            "vs_beta_ms_per_trial": res_init["vs_reg"]["beta_ms_per_trial"],
            "vs_pearson_r": res_init["vs_reg"]["pearson_r"],
            "vta_pearson_r": res_init["vta_reg"]["pearson_r"],
            "vs_monotonic_data_prob": res_init["vs_mono"]["data_prob_mean"],
            "vs_monotonic_ctrl_prob": res_init["vs_mono"]["ctrl_prob_mean"],
            "single_neuron_frac_positive_beta": res_init["frac_positive_beta"],
            "single_neuron_frac_sig_positive": res_init["frac_sig_positive"],
            "single_neuron_frac_sig_monotonic": res_init["frac_sig_monotonic"],
        },
        "reversal_nothing_to_reward": {
            "vs_beta_ms_per_trial": res_rev_pos["vs_reg"]["beta_ms_per_trial"],
            "vs_pearson_r": res_rev_pos["vs_reg"]["pearson_r"],
            "vta_pearson_r": res_rev_pos["vta_reg"]["pearson_r"],
            "single_neuron_frac_positive_beta": res_rev_pos["frac_positive_beta"],
            "single_neuron_frac_sig_positive": res_rev_pos["frac_sig_positive"],
        },
        "reversal_reward_to_airpuff": {
            "vs_trough_beta_ms_per_trial": res_rev_neg["vs_reg"]["beta_ms_per_trial"],
            "vs_trough_pearson_r": res_rev_neg["vs_reg"]["pearson_r"],
            "single_neuron_frac_positive_beta": res_rev_neg["frac_positive_beta"],
        },
    }
    summary_path = os.path.join(args.out_dir, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics summary to {summary_path} and figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
