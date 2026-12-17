"""绘制四组实验结果。"""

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
    """Fig 1: Emergent Time Cells -> Raw TD Error -> Calcium Filtering -> Temporal Shift."""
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
        f"A. RNN time-state activity ({sorted_norm.shape[0]} units)",
        fontweight="normal",
        fontsize=10.5,
    )
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("RNN Neurons (sorted by peak time)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Raw Dopamine TD Error (VS Population)
    ax = axes[0, 1]
    raw_vs = ex["raw_init_vs"]
    vmax_r = float(np.percentile(raw_vs, 99.2))
    vmin_r = float(np.percentile(raw_vs, 2.0))
    im1 = ax.imshow(
        raw_vs, aspect="auto", extent=[-dt/2, (raw_vs.shape[1]-0.5)*dt, raw_vs.shape[0]-0.5, -0.5],
        cmap="viridis", vmin=vmin_r, vmax=max(vmax_r, 1e-4)
    )
    ax.set_title("B. Raw TD error (VS subset)", fontweight="normal", fontsize=10.5)
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("Trial")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="Raw TD Error")

    # Panel C: GCaMP-Convolved Dopamine Signal (Amo et al. Fig. 1 & 6)
    ax = axes[1, 0]
    conv_vs = ex["res_init"]["vs_pop"]
    vs_peaks = ex["res_init"]["vs_peaks"]
    vmax_c = float(np.percentile(conv_vs, 99.5))
    vmin_c = float(np.percentile(conv_vs, 1.0))
    im2 = ax.imshow(
        conv_vs, aspect="auto", extent=[-dt/2, (conv_vs.shape[1]-0.5)*dt, conv_vs.shape[0]-0.5, -0.5],
        cmap="viridis", vmin=vmin_c, vmax=max(vmax_c, 1e-4)
    )
    ax.plot(outcome_time - vs_peaks, np.arange(len(vs_peaks)), color="red", lw=1.4, alpha=0.85, label="Peak timing")
    reg = ex["res_init"]["vs_reg"]
    ax.set_title(
        f"C. Calcium-filtered TD error (VS subset)\nSlope = {reg['beta_ms_per_trial']:.1f} ms/trial, r={reg['pearson_r']:.3f}",
        fontweight="normal",
        fontsize=10.5,
    )
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("Trial")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="GCaMP Activity")

    # Panel D: Early (0-1s) vs. Late (2-3s) Relay + Center of Mass (excludes pure amplitude shift)
    ax = axes[1, 1]
    el = ex["res_init"]["vs_early_late"]
    com = ex["res_init"]["vs_com"]["com_before_outcome"]
    trials = np.arange(len(el["early"]))
    ax.plot(trials, el["late"], color="#c51b7d", lw=2.1, label="Late Delay (2-3 s, near water)")
    ax.plot(trials, el["early"], color="#1b7837", lw=2.1, label="Cue (0-1 s)")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean GCaMP Activity", color="#222222")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(trials, com, color="#2b5c8f", lw=1.6, ls="--", alpha=0.85, label="Center of Mass (s before water)")
    ax2.set_ylabel("Center of Mass (s before water)", color="#2b5c8f")
    ax2.set_ylim(-1.1, outcome_time)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.2)
    mono = ex["res_init"]["vs_mono"]
    ax.set_title(
        f"D. Temporal activity and monotonicity\nMonotonic fraction: {mono['data_prob']:.2f} vs. shuffled {mono['ctrl_prob']:.2f}",
        fontweight="normal",
        fontsize=10.5,
    )

    fig.suptitle("Figure 1. Initial learning and temporal shift", fontsize=13, fontweight="normal")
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
    rep_names = ["A. Slow-shifting channel", "B. Intermediate channel", "C. Fast-shifting channel"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.0), dpi=150)

    # Top row: 3 representative single dopamine neurons
    for col, (idx, name) in enumerate(zip(rep_indices, rep_names)):
        ax = axes[0, col]
        sig = conv_all[:, idx, :]
        vmax = float(np.percentile(sig, 99.5))
        vmin = float(np.percentile(sig, 2.0))
        ax.imshow(sig, aspect="auto", extent=[-dt/2, (sig.shape[1]-0.5)*dt, sig.shape[0]-0.5, -0.5], cmap="viridis", vmin=vmin, vmax=max(vmax, 1e-4))
        pk = res["single_peaks"][idx]
        ax.plot(outcome_time - pk, np.arange(len(pk)), color="red", lw=1.2, alpha=0.85)
        ax.set_title(
            f"{name} (#{idx})\nβ={betas[idx]:.1f} ms/trial | λ={params['lambda'][idx]:.2f}, τ={params['tau'][idx]:.2f}",
            fontweight="normal",
            fontsize=10,
        )
        ax.set_xlabel("Time from odor onset (s)")
        if col == 0:
            ax.set_ylabel("Trial")

    # Bottom-left: Histogram of single-neuron shift slopes
    ax = axes[1, 0]
    strong_mask = (betas > 0) & (res["single_rs"] > 0.35)
    bins = np.linspace(min(0.0, betas.min() - 2.0), max(35.0, betas.max() + 3.0), 15)
    ax.hist([betas[~strong_mask], betas[strong_mask]], bins=bins, stacked=True,
            color=["#cccccc", "#4c78a8"], edgecolor="black", label=["Other channels", "Positive slope, r > 0.35"])
    ax.axvline(0.0, color="crimson", ls="--", lw=1.3)
    ax.set_title(
        f"D. Shift slope distribution (K={K})\nPositive: {int(np.sum(betas > 0))}/{K}, Monotonic: {int(np.sum(res['single_mono']))}/{K}",
        fontweight="normal",
        fontsize=10,
    )
    ax.set_xlabel("Shift slope β (ms/trial)")
    ax.set_ylabel("Channel count")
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
                color="#2b5c8f", capsize=4, label="VS subset (14 channels)")
    b2 = ax.bar(x + w / 2, [vta_r_m, rev_vta_r], width=w, yerr=[vta_r_s, agg["reversal_positive"]["vta_r_std"]],
                color="#9ecae1", edgecolor="#2b5c8f", capsize=4, label="VTA (36 channels)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Initial Learning", "Reversal (N->R)"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Temporal Shift Correlation (Pearson r)")
    ax.set_title(f"E. VS subset vs. VTA\nMean ± SD across {agg['num_seeds']} Seeds", fontweight="normal", fontsize=10)
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(True, axis="y", alpha=0.25)

    # Bottom-right: Parameters and shift slopes
    ax = axes[1, 2]
    sc = ax.scatter(params["lambda"], betas, c=params["tau"], cmap="coolwarm", edgecolor="black", s=62, vmin=0.2, vmax=0.8)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Eligibility trace decay λ")
    ax.set_ylabel("Shift slope β (ms/trial)")
    ax.set_title("F. Parameter associations with shift slope", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Asymmetry factor τ")

    fig.suptitle("Figure 2. Heterogeneity of dopamine model channels", fontsize=13, fontweight="normal")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig2_single_neuron_heterogeneity.png"), dpi=150)
    plt.close(fig)


def _plot_fig3_bidirectional_reversal(ex: dict, agg: dict, dt: float, outcome_time: float, out_dir: str):
    """Fig 3: Bidirectional Reversal — Positive Peak Shift + Negative Airpuff Trough Shift."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=150)

    # Top-left: Positive Reversal (Nothing -> Reward) Heatmap
    ax = axes[0, 0]
    pos_vs = ex["res_rev_pos"]["vs_pop"]
    pos_pk = ex["res_rev_pos"]["vs_peaks"]
    vmax = float(np.percentile(pos_vs, 99.5))
    vmin = float(np.percentile(pos_vs, 1.0))
    ax.imshow(pos_vs, aspect="auto", extent=[-dt/2, (pos_vs.shape[1]-0.5)*dt, pos_vs.shape[0]-0.5, -0.5], cmap="viridis", vmin=vmin, vmax=max(vmax, 1e-4))
    ax.plot(outcome_time - pos_pk, np.arange(len(pos_pk)), color="red", lw=1.4, label="Peak timing")
    reg_p = ex["res_rev_pos"]["vs_reg"]
    ax.set_title(
        f"A. Positive reversal (no reward → water)\nPeak timing: slope = {reg_p['beta_ms_per_trial']:.1f} ms/trial",
        fontweight="normal",
        fontsize=10,
    )
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("Reversal Trial")
    ax.legend(loc="lower right", fontsize=8.5)

    # Top-middle: Initial Learning vs. Emergent Reversal Peak Shift Trajectories
    ax = axes[0, 1]
    init_pk = ex["res_init"]["vs_peaks"]
    n_show = min(len(init_pk), len(pos_pk))
    ax.plot(np.arange(n_show), init_pk[:n_show], color="#4c78a8", lw=2.0, label=f"Initial learning (slope={ex['init_common_beta']:.1f})")
    ax.plot(np.arange(n_show), pos_pk[:n_show], color="#e15759", lw=2.2, label=f"Reversal, NE on (slope={reg_p['beta_ms_per_trial']:.1f})")
    ax.set_xlabel("Trial")
    ax.plot(np.arange(len(ex["ctrl_peaks"])), ex["ctrl_peaks"], color="#777777", ls="--", lw=1.5, label=f"Reversal, NE off (slope={ex['ctrl_beta']:.1f})")
    ax.set_ylabel("Peak Time (s before water)")
    ax.set_ylim(-1.1, outcome_time + 0.15)
    ax.set_title("B. Initial learning and reversal\nCommon 75-trial fit", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Top-right: LC-NE Unexpected Uncertainty Signal (Initial vs. Reversal)
    ax = axes[0, 2]
    ax.plot(np.arange(len(ex["init_vols"][:n_show])), ex["init_vols"][:n_show], color="#4c78a8", ls="--", lw=2.0, label="Initial learning")
    ax.plot(np.arange(len(ex["rev_vols"])), ex["rev_vols"], color="#e15759", lw=2.2, label="Reversal learning")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Model uncertainty u(t)")
    ax.set_ylim(-0.04, 1.05)
    ax.set_title("C. Trial-wise uncertainty signal", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Bottom-left: Negative Reversal (Reward -> Airpuff) Heatmap
    ax = axes[1, 0]
    neg_vs = ex["res_rev_neg"]["vs_pop"]
    neg_pk = ex["res_rev_neg"]["vs_peaks"]
    vlim = max(abs(float(np.percentile(neg_vs, 1.0))), abs(float(np.percentile(neg_vs, 99.0))), 1e-4)
    ax.imshow(neg_vs, aspect="auto", extent=[-dt/2, (neg_vs.shape[1]-0.5)*dt, neg_vs.shape[0]-0.5, -0.5], cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax.plot(outcome_time - neg_pk, np.arange(len(neg_pk)), color="black", lw=1.4, label="Inhibitory trough")
    reg_n = ex["res_rev_neg"]["vs_reg"]
    ax.set_title(
        f"D. Negative reversal (water → air puff)\nTrough shift: slope = {reg_n['beta_ms_per_trial']:.1f} ms/trial, r={reg_n['pearson_r']:.2f}",
        fontweight="normal",
        fontsize=10,
    )
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("Reversal Trial")
    ax.legend(loc="lower right", fontsize=8.5)

    # Bottom-middle: Negative Trough Timing Trajectory
    ax = axes[1, 1]
    t_neg = np.arange(len(neg_pk))
    ax.plot(t_neg, neg_pk, color="#2b5c8f", lw=1.9, label="Trough time (s before puff)")
    fit_n = min(ex["rev_fit_trials"], len(neg_pk))
    ax.plot(t_neg[:fit_n], reg_n["intercept"] + (reg_n["beta_ms_per_trial"] / 1000.0) * t_neg[:fit_n],
            color="crimson", ls="--", lw=1.8, label=f"Linear fit (0-{fit_n})")
    ax.set_xlabel("Reversal Trial")
    ax.set_ylabel("Trough Time (s before airpuff)")
    ax.set_ylim(-1.1, outcome_time + 0.15)
    ax.set_title("E. Negative trough timing", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Bottom-right: Multi-Seed Shift Speed Summary (Initial vs. Positive Rev vs. Negative Rev)
    ax = axes[1, 2]
    labels = ["Initial", "Rev. NE on", "Rev. NE off", "Neg. rev."]
    means = [
        agg["initial_learning"]["vs_beta_common_window_mean"],
        agg["reversal_positive"]["vs_beta_common_window_mean"],
        agg["reversal_positive"]["vs_beta_no_ne_mean"],
        agg["reversal_negative"]["vs_trough_beta_mean"],
    ]
    stds = [
        agg["initial_learning"]["vs_beta_common_window_std"],
        agg["reversal_positive"]["vs_beta_common_window_std"],
        agg["reversal_positive"]["vs_beta_no_ne_std"],
        agg["reversal_negative"]["vs_trough_beta_std"],
    ]
    colors = ["#4c78a8", "#e15759", "#aaaaaa", "#6c7a89"]
    bars = ax.bar(range(4), means, yerr=stds, color=colors, capsize=5, width=0.55)
    for bar, m_val, s_val in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 1.0, f"{m_val:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.18)
    ax.set_ylabel("Shift slope β (ms/trial)")
    ax.set_title(f"F. Shift slopes ({agg['num_seeds']} seeds)\nMean ± SD", fontweight="normal", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Figure 3. Bidirectional reversal learning", fontsize=13, fontweight="normal")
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
    ax.scatter(taus, risky_v, color="#1b8a5a", edgecolor="black", s=58, zorder=4, label="Asymmetric channels (0.2/1.8)")
    ax.axhline(homo_v.mean(), color="#e15759", ls="--", lw=2.0, label=f"Symmetric model mean ({homo_v.mean():.2f})")
    ax.axhline(true_ev, color="black", ls=":", lw=1.6, label=f"Expected reward ({true_ev:.2f})")
    rho = agg["distributional"]["tau_optimism_spearman_rho_mean"]
    ax.set_xlabel("Asymmetry factor τ")
    ax.set_ylabel("Decoded Cue Value (Reward Units)")
    ax.set_title(f"A. Asymmetric value estimates\nSpearman ρ = {rho:.2f}", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Safe (Var=0) vs. Risky (Var=0.64) at Identical Expected Value (1.0)
    ax = axes[1]
    ax.plot(taus, safe_v, "o-", color="#4c78a8", markersize=5, lw=1.6, label=f"Fixed reward (1.0, SD = {np.std(safe_v):.2f})")
    ax.plot(taus, risky_v, "^-", color="#e15759", markersize=5.5, lw=1.6, label=f"Bimodal reward (0.2/1.8, SD = {np.std(risky_v):.2f})")
    ax.axhline(true_ev, color="gray", ls=":", lw=1.2)
    ax.set_xlabel("Asymmetry factor τ")
    ax.set_ylabel("Decoded Cue Value (Reward Units)")
    ax.set_title("B. Fixed and bimodal rewards", fontweight="normal", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Multi-seed Summary (Mean Accuracy & Risk Signal Spread)
    ax = axes[2]
    d = agg["distributional"]
    labels = ["Symmetric\n(bimodal)", "Asymmetric\n(fixed)", "Asymmetric\n(bimodal)"]
    stds = [d["homo_risky_std_mean"], d["tau_safe_std_mean"], d["tau_risky_std_mean"]]
    errs = [d["homo_risky_std_std"], d["tau_safe_std_std"], d["tau_risky_std_std"]]
    colors = ["#9aa5b1", "#4c78a8", "#1b8a5a"]
    bars = ax.bar(range(3), stds, yerr=errs, color=colors, capsize=5, width=0.55)
    for bar, m_val, s_val in zip(bars, stds, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 0.015, f"{m_val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(m + sd for m, sd in zip(stds, errs)) * 1.18)
    ax.set_ylabel("Across-channel value SD")
    ax.set_title(
        f"C. Across-channel value spread ({agg['num_seeds']} seeds)\nBimodal/fixed spread ratio = {d['risk_to_safe_std_ratio_mean']:.2f}x | MSE={d['tau_risky_mse_mean']:.4f}",
        fontweight="normal",
        fontsize=10,
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Figure 4. Distributional value coding", fontsize=12.5, fontweight="normal")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(out_dir, "fig4_distributional_reward_coding.png"), dpi=150)
    plt.close(fig)
