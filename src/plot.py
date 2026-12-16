"""Neuroscience-Focused Visualization for Dopamine TD v3.

Generates 4 publication-grade figures directly demonstrating how well the v3 model
simulates real biological midbrain dopamine mechanisms:
  - fig1_initial_learning_dopamine.png
  - fig2_single_neuron_heterogeneity.png
  - fig3_reversal_positive_and_negative.png
  - fig4_distributional_reward_coding.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_all_neuroscience_figures(exemplar: dict, aggregate: dict, cfg: dict, out_dir: str):
    dt = float(cfg["task"]["dt"])
    outcome_time = float(cfg["task"]["cue_duration"] + cfg["task"]["delay_duration"])

    _plot_fig1_initial_learning(exemplar, cfg, dt, outcome_time, out_dir)
    _plot_fig2_single_neuron_heterogeneity(exemplar, aggregate, dt, outcome_time, out_dir)
    _plot_fig3_bidirectional_reversal(exemplar, aggregate, dt, outcome_time, out_dir)
    _plot_fig4_distributional_coding(exemplar, aggregate, cfg, out_dir)


def _plot_fig1_initial_learning(ex: dict, cfg: dict, dt: float, outcome_time: float, out_dir: str):
    """Fig 1: Emergent Time Cells -> Raw TD Error -> GCaMP Amplification -> Gradual Shift Proof."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)

    # Panel A: Emergent RNN Time Cells (zero handcrafted clock)
    ax = axes[0, 0]
    traj0 = ex["x_diag"][0]
    active = traj0.max(axis=0) > 0.08
    sub = traj0[:, active]
    order = np.argsort(sub.argmax(axis=0))
    sorted_act = sub[:, order].T
    sorted_norm = sorted_act / np.maximum(sorted_act.max(axis=1, keepdims=True), 1e-12)
    im0 = ax.imshow(sorted_norm, aspect="auto", extent=[0, outcome_time, sorted_norm.shape[0], 0], cmap="magma")
    ax.axvline(cfg["task"]["cue_duration"], color="cyan", ls="--", lw=1.3, label="Odor offset (1 s)")
    ax.set_title(
        f"A. Upstream Emergent Time Cells ({sorted_norm.shape[0]} RNN Units)\nZero Handcrafted Clock / Zero Intermediate Labels",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.set_xlabel("Time from Odor Onset (s)")
    ax.set_ylabel("RNN Neurons (sorted by peak time)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Raw Dopamine TD Error (VS Population)
    ax = axes[0, 1]
    raw_vs = ex["raw_init_vs"]
    vmax_r = float(np.percentile(raw_vs, 99.2))
    vmin_r = float(np.percentile(raw_vs, 2.0))
    im1 = ax.imshow(
        raw_vs, aspect="auto", extent=[0, outcome_time, raw_vs.shape[0], 0],
        cmap="viridis", vmin=vmin_r, vmax=max(vmax_r, 1e-4)
    )
    ax.set_title("B. Raw Dopamine TD Error (VS Population)\nWeak Traveling Wave Before Optical Integration", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Time from Odor Onset (s)")
    ax.set_ylabel("Trial")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="Raw TD Error")

    # Panel C: GCaMP-Convolved Dopamine Signal (Amo et al. Fig. 1 & 6)
    ax = axes[1, 0]
    conv_vs = ex["res_init"]["vs_pop"]
    vs_peaks = ex["res_init"]["vs_peaks"]
    vmax_c = float(np.percentile(conv_vs, 99.5))
    vmin_c = float(np.percentile(conv_vs, 1.0))
    im2 = ax.imshow(
        conv_vs, aspect="auto", extent=[0, outcome_time, conv_vs.shape[0], 0],
        cmap="viridis", vmin=vmin_c, vmax=max(vmax_c, 1e-4)
    )
    ax.plot(outcome_time - vs_peaks, np.arange(len(vs_peaks)), color="red", lw=1.4, alpha=0.85, label="Peak timing")
    reg = ex["res_init"]["vs_reg"]
    ax.set_title(
        f"C. GCaMP-Filtered Dopamine Signal (VS Population)\nGradual Temporal Shift: beta={reg['beta_ms_per_trial']:.1f} ms/trial, r={reg['pearson_r']:.3f}",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.set_xlabel("Time from Odor Onset (s)")
    ax.set_ylabel("Trial")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="GCaMP Activity")

    # Panel D: Early (0-1s) vs. Late (2-3s) Relay + Center of Mass (excludes pure amplitude shift)
    ax = axes[1, 1]
    el = ex["res_init"]["vs_early_late"]
    com = ex["res_init"]["vs_com"]["com_before_outcome"]
    trials = np.arange(len(el["early"]))
    ax.plot(trials, el["late"], color="#c51b7d", lw=2.1, label="Late Delay (2-3 s, near water)")
    ax.plot(trials, el["early"], color="#1b7837", lw=2.1, label="Early Delay (0-1 s, near odor)")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean GCaMP Activity", color="#222222")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(trials, com, color="#2b5c8f", lw=1.6, ls="--", alpha=0.85, label="Center of Mass (s before water)")
    ax2.set_ylabel("Center of Mass (s before water)", color="#2b5c8f")
    ax2.set_ylim(0.0, outcome_time)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.2)
    mono = ex["res_init"]["vs_mono"]
    ax.set_title(
        f"D. Temporal Shift vs. Amplitude Shift Check\nMonotonic Shift Prob: {mono['data_prob']:.2f} vs. Ctrl {mono['ctrl_prob']:.2f}",
        fontweight="bold",
        fontsize=10.5,
    )

    fig.suptitle("Figure 1: Initial Associative Learning — Emergent Time Cells & Gradual Dopamine Shift (v3)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig1_initial_learning_dopamine.png"), dpi=150)
    plt.close(fig)


def _plot_fig2_single_neuron_heterogeneity(ex: dict, agg: dict, dt: float, outcome_time: float, out_dir: str):
    """Fig 2: Single-Neuron Heterogeneity (Slow / Mid / Fast VTA Neurons, VS vs. VTA, Mechanism)."""
    conv_all = ex["conv_init_all"]  # (T_trials, K, n_delay)
    res = ex["res_init"]
    params = ex["head_params"]
    betas = res["single_betas"]
    K = len(betas)

    order = np.argsort(betas)
    rep_indices = [int(order[max(1, K // 8)]), int(order[K // 2]), int(order[min(K - 2, (7 * K) // 8)])]
    rep_names = ["Slow-Shifting VTA Neuron", "Intermediate-Shifting VTA Neuron", "Fast-Shifting VTA Neuron"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.0), dpi=150)

    # Top row: 3 representative single dopamine neurons
    for col, (idx, name) in enumerate(zip(rep_indices, rep_names)):
        ax = axes[0, col]
        sig = conv_all[:, idx, :]
        vmax = float(np.percentile(sig, 99.5))
        vmin = float(np.percentile(sig, 2.0))
        ax.imshow(sig, aspect="auto", extent=[0, outcome_time, sig.shape[0], 0], cmap="viridis", vmin=vmin, vmax=max(vmax, 1e-4))
        pk = res["single_peaks"][idx]
        ax.plot(outcome_time - pk, np.arange(len(pk)), color="red", lw=1.2, alpha=0.85)
        ax.set_title(
            f"{name} (#{idx})\nbeta={betas[idx]:.1f} ms/tr | lam={params['lambda'][idx]:.2f}, tau={params['tau'][idx]:.2f}",
            fontweight="bold",
            fontsize=10,
        )
        ax.set_xlabel("Time from Odor Onset (s)")
        if col == 0:
            ax.set_ylabel("Trial")

    # Bottom-left: Histogram of single-neuron shift slopes
    ax = axes[1, 0]
    strong_mask = (betas > 0) & (res["single_rs"] > 0.35)
    bins = np.linspace(min(0.0, betas.min() - 2.0), max(35.0, betas.max() + 3.0), 15)
    ax.hist([betas[~strong_mask], betas[strong_mask]], bins=bins, stacked=True,
            color=["#cccccc", "#4c78a8"], edgecolor="black", label=["Weak/n.s.", "Strong shift (r>0.35)"])
    ax.axvline(0.0, color="crimson", ls="--", lw=1.3)
    ax.set_title(
        f"Single-Neuron Slope Distribution (K={K})\nPositive: {int(np.sum(betas > 0))}/{K}, Monotonic: {int(np.sum(res['single_mono']))}/{K}",
        fontweight="bold",
        fontsize=10,
    )
    ax.set_xlabel("Temporal Shift Slope beta (ms/trial)")
    ax.set_ylabel("Neuron Count")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.25)

    # Bottom-middle: VS Subpopulation vs. Full VTA Population (multi-seed consistency)
    ax = axes[1, 1]
    vs_r_m = agg["initial_learning"]["vs_r_mean"]
    vs_r_s = agg["initial_learning"]["vs_r_std"]
    vta_r_m = agg["initial_learning"]["vta_r_mean"]
    vta_r_s = agg["initial_learning"]["vta_r_std"]
    rev_vs_r = agg["reversal_positive"]["vs_r_mean"]
    rev_vta_r = agg["reversal_positive"]["vta_r_mean"]

    x = np.arange(2)
    w = 0.32
    b1 = ax.bar(x - w / 2, [vs_r_m, rev_vs_r], width=w, yerr=[vs_r_s, agg["reversal_positive"]["vs_r_std"]],
                color="#2b5c8f", capsize=4, label="VS Canonical Subpop (40%)")
    b2 = ax.bar(x + w / 2, [vta_r_m, rev_vta_r], width=w, yerr=[vta_r_s, agg["reversal_positive"]["vta_r_std"]],
                color="#9ecae1", edgecolor="#2b5c8f", capsize=4, label="Full VTA Population (100%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Initial Learning", "Reversal (N->R)"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Temporal Shift Correlation (Pearson r)")
    ax.set_title(f"Regional Projection Difference (VS vs. VTA)\nMean +- SD across {agg['num_seeds']} Seeds", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(True, axis="y", alpha=0.25)

    # Bottom-right: Biophysical parameters (lambda, tau) driving heterogeneity
    ax = axes[1, 2]
    sc = ax.scatter(params["lambda"], betas, c=params["tau"], cmap="coolwarm", edgecolor="black", s=62, vmin=0.2, vmax=0.8)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Eligibility Trace Decay (lambda)")
    ax.set_ylabel("Temporal Shift Slope beta (ms/trial)")
    ax.set_title("Biophysical Origin of Single-Neuron Diversity\n(Eligibility lambda & Optimism tau)", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Optimism tau = a+ / (a+ + a-)")

    fig.suptitle("Figure 2: VTA Single-Neuron Heterogeneity & Regional VS/VTA Dynamics (v3)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig2_single_neuron_heterogeneity.png"), dpi=150)
    plt.close(fig)


def _plot_fig3_bidirectional_reversal(ex: dict, agg: dict, dt: float, outcome_time: float, out_dir: str):
    """Fig 3: Bidirectional Reversal — Emergent Fast Positive Shift + Negative Airpuff Trough Shift."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=150)

    # Top-left: Positive Reversal (Nothing -> Reward) Heatmap
    ax = axes[0, 0]
    pos_vs = ex["res_rev_pos"]["vs_pop"]
    pos_pk = ex["res_rev_pos"]["vs_peaks"]
    vmax = float(np.percentile(pos_vs, 99.5))
    vmin = float(np.percentile(pos_vs, 1.0))
    ax.imshow(pos_vs, aspect="auto", extent=[0, outcome_time, pos_vs.shape[0], 0], cmap="viridis", vmin=vmin, vmax=max(vmax, 1e-4))
    ax.plot(outcome_time - pos_pk, np.arange(len(pos_pk)), color="red", lw=1.4, label="Peak timing")
    reg_p = ex["res_rev_pos"]["vs_reg"]
    ax.set_title(
        f"A. Positive Reversal (Nothing -> Water)\nSpontaneous Fast Shift: beta={reg_p['beta_ms_per_trial']:.1f} ms/tr",
        fontweight="bold",
        fontsize=10,
    )
    ax.set_xlabel("Time from Odor Onset (s)")
    ax.set_ylabel("Reversal Trial")
    ax.legend(loc="lower right", fontsize=8.5)

    # Top-middle: Initial Learning vs. Emergent Reversal Peak Shift Trajectories
    ax = axes[0, 1]
    init_pk = ex["res_init"]["vs_peaks"]
    n_show = min(len(init_pk), len(pos_pk))
    ax.plot(np.arange(n_show), init_pk[:n_show], color="#4c78a8", lw=2.0, label=f"Initial Learning (beta={ex['res_init']['vs_reg']['beta_ms_per_trial']:.1f})")
    ax.plot(np.arange(n_show), pos_pk[:n_show], color="#e15759", lw=2.2, label=f"Reversal N->R (beta={reg_p['beta_ms_per_trial']:.1f})")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Peak Time (s before water)")
    ax.set_ylim(-0.1, outcome_time + 0.15)
    ax.set_title("B. Faster Reversal Without Manual 2.2x Boost\n(Same 1.0x Base Learning Rate)", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Top-right: LC-NE Unexpected Uncertainty Signal (Initial vs. Reversal)
    ax = axes[0, 2]
    ax.plot(np.arange(len(ex["init_vols"][:n_show])), ex["init_vols"][:n_show], color="#4c78a8", ls="--", lw=2.0, label="Initial Learning (u ~ 0)")
    ax.plot(np.arange(len(ex["rev_vols"])), ex["rev_vols"], color="#e15759", lw=2.2, label="Reversal Learning (LC-NE surge)")
    ax.set_xlabel("Trial")
    ax.set_ylabel("LC-NE Volatility u(t)")
    ax.set_ylim(-0.04, 1.05)
    ax.set_title("C. Neuromodulatory Mechanism (LC-NE)\nSpikes on Violated Prior, Decays After Adaptation", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Bottom-left: Negative Reversal (Reward -> Airpuff) Heatmap
    ax = axes[1, 0]
    neg_vs = ex["res_rev_neg"]["vs_pop"]
    neg_pk = ex["res_rev_neg"]["vs_peaks"]
    vlim = max(abs(float(np.percentile(neg_vs, 1.0))), abs(float(np.percentile(neg_vs, 99.0))), 1e-4)
    ax.imshow(neg_vs, aspect="auto", extent=[0, outcome_time, neg_vs.shape[0], 0], cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax.plot(outcome_time - neg_pk, np.arange(len(neg_pk)), color="black", lw=1.4, label="Inhibitory trough")
    reg_n = ex["res_rev_neg"]["vs_reg"]
    ax.set_title(
        f"D. Negative Reversal (Water -> Airpuff)\nDip Trough Shift: beta={reg_n['beta_ms_per_trial']:.1f} ms/tr, r={reg_n['pearson_r']:.2f}",
        fontweight="bold",
        fontsize=10,
    )
    ax.set_xlabel("Time from Odor Onset (s)")
    ax.set_ylabel("Reversal Trial")
    ax.legend(loc="lower right", fontsize=8.5)

    # Bottom-middle: Negative Trough Timing Trajectory
    ax = axes[1, 1]
    t_neg = np.arange(len(neg_pk))
    ax.plot(t_neg, neg_pk, color="#2b5c8f", lw=1.9, label="Trough time (s before puff)")
    fit_n = min(75, len(neg_pk))
    ax.plot(t_neg[:fit_n], reg_n["intercept"] + (reg_n["beta_ms_per_trial"] / 1000.0) * t_neg[:fit_n],
            color="crimson", ls="--", lw=1.8, label=f"Linear fit (0-{fit_n})")
    ax.set_xlabel("Reversal Trial")
    ax.set_ylabel("Trough Time (s before airpuff)")
    ax.set_ylim(-0.1, outcome_time + 0.15)
    ax.set_title("E. Progressive Shift of Negative Dopamine Dip\n(Mirrors Amo et al. Fig. 4)", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Bottom-right: Multi-Seed Shift Speed Summary (Initial vs. Positive Rev vs. Negative Rev)
    ax = axes[1, 2]
    labels = ["Initial\n(Naive)", "Reversal\n(N -> Water)", "Reversal\n(Water -> Puff)"]
    means = [
        agg["initial_learning"]["vs_beta_mean"],
        agg["reversal_positive"]["vs_beta_mean"],
        agg["reversal_negative"]["vs_trough_beta_mean"],
    ]
    stds = [
        agg["initial_learning"]["vs_beta_std"],
        agg["reversal_positive"]["vs_beta_std"],
        agg["reversal_negative"]["vs_trough_beta_std"],
    ]
    colors = ["#4c78a8", "#e15759", "#6c7a89"]
    bars = ax.bar(range(3), means, yerr=stds, color=colors, capsize=5, width=0.55)
    for bar, m_val, s_val in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 1.0, f"{m_val:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Shift Speed beta (ms/trial)")
    ax.set_title(f"F. Shift Speed Summary ({agg['num_seeds']} Seeds)\nEmergent Acceleration in Reversal", fontweight="bold", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Figure 3: Bidirectional Reversal Learning — Spontaneous Acceleration & Negative Dip Shift (v3)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig3_reversal_positive_and_negative.png"), dpi=150)
    plt.close(fig)


def _plot_fig4_distributional_coding(ex: dict, agg: dict, cfg: dict, out_dir: str):
    """Fig 4: Distributional Value Coding under Bimodal Uncertainty & +-200ms Delay Jitter."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=150)
    taus = ex["dist_taus"]
    safe_v = ex["tau_safe_heads"]
    risky_v = ex["tau_risky_heads"]
    homo_v = ex["homo_risky_heads"]
    true_ev = float(cfg["distributional"]["safe_reward"])

    # Panel A: Optimism curve under Bimodal + Jittered Reward (Dabney et al. 2020)
    ax = axes[0]
    ax.scatter(taus, risky_v, color="#1b8a5a", edgecolor="black", s=58, zorder=4, label="Distributional Heads (Risky 0.2/1.8)")
    ax.axhline(homo_v.mean(), color="#e15759", ls="--", lw=2.0, label=f"Homogeneous Scalar ({homo_v.mean():.2f})")
    ax.axhline(true_ev, color="black", ls=":", lw=1.6, label=f"True Expected Reward ({true_ev:.2f})")
    rho = agg["distributional"]["tau_optimism_spearman_rho_mean"]
    ax.set_xlabel("Neuron Optimism Factor tau = a+ / (a+ + a-)")
    ax.set_ylabel("Decoded Cue Value (Reward Units)")
    ax.set_title(f"A. Distributional Value Coding (+-200ms Jitter)\nMonotonic Expectile Curve (Spearman rho={rho:.2f})", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Safe (Var=0) vs. Risky (Var=0.64) at Identical Expected Value (1.0)
    ax = axes[1]
    ax.plot(taus, safe_v, "o-", color="#4c78a8", markersize=5, lw=1.6, label=f"Safe Odor (1.0 fixed, Std={np.std(safe_v):.2f})")
    ax.plot(taus, risky_v, "^-", color="#e15759", markersize=5.5, lw=1.6, label=f"Risky Odor (0.2/1.8, Std={np.std(risky_v):.2f})")
    ax.axhline(true_ev, color="gray", ls=":", lw=1.2)
    ax.set_xlabel("Neuron Optimism Factor tau")
    ax.set_ylabel("Decoded Cue Value (Reward Units)")
    ax.set_title("B. Encoding Risk at Identical Mean Value\nPessimistic vs. Optimistic Tails Diverge Under Risk", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Multi-seed Summary (Mean Accuracy & Risk Signal Spread)
    ax = axes[2]
    d = agg["distributional"]
    labels = ["Homogeneous\n(Risky)", "Distributional\n(Safe)", "Distributional\n(Risky)"]
    stds = [d["homo_risky_std_mean"], d["tau_safe_std_mean"], d["tau_risky_std_mean"]]
    errs = [d["homo_risky_std_std"], d["tau_safe_std_std"], d["tau_risky_std_std"]]
    colors = ["#9aa5b1", "#4c78a8", "#1b8a5a"]
    bars = ax.bar(range(3), stds, yerr=errs, color=colors, capsize=5, width=0.55)
    for bar, m_val, s_val in zip(bars, stds, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 0.015, f"{m_val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Across-Neuron Value Spread (Std)")
    ax.set_title(
        f"C. Risk Representation ({agg['num_seeds']} Seeds)\nRisky/Safe Spread Ratio = {d['risk_to_safe_std_ratio_mean']:.2f}x | MSE={d['tau_risky_mse_mean']:.4f}",
        fontweight="bold",
        fontsize=10,
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Figure 4: Distributional Dopamine Coding Under Probabilistic & Temporally Jittered Rewards (v3)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(out_dir, "fig4_distributional_reward_coding.png"), dpi=150)
    plt.close(fig)
