"""Publication-Style Visualization Suite for Multi-Head Dopamine TD Heterogeneity."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_raw_vs_convolved(
    raw_pop: np.ndarray,
    conv_pop: np.ndarray,
    time_axis: np.ndarray,
    save_path: str,
    title_prefix: str = "Initial Learning (VS Population)",
):
    """Compare raw TD error vs. GCaMP-convolved TD error (mimicking Fig. 6 of Amo et al., 2022)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for ax, data, subtitle in [
        (axes[0], raw_pop, f"{title_prefix} — Raw TD Error"),
        (axes[1], conv_pop, f"{title_prefix} — GCaMP-Convolved Signal"),
    ]:
        vmax = np.percentile(np.abs(data), 98) + 1e-6
        im = ax.imshow(
            data,
            aspect="auto",
            origin="upper",
            extent=[time_axis[0], time_axis[-1], len(data), 0],
            cmap="viridis",
            vmin=-0.2 * vmax,
            vmax=vmax,
        )
        ax.axvline(0.0, color="white", linestyle="--", linewidth=1.0, label="Cue onset (0 s)")
        ax.axvline(3.0, color="cyan", linestyle="--", linewidth=1.0, label="Reward (3 s)")
        ax.set_xlabel("Time from Odor Onset (s)")
        ax.set_ylabel("Trial")
        ax.set_title(subtitle, fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_single_neuron_heterogeneity(
    convolved_td: np.ndarray,
    analysis_res: dict,
    head_params: dict,
    time_axis: np.ndarray,
    save_path: str,
    title_prefix: str = "Reversal Learning (Nothing -> Reward)",
):
    """Plot example single neurons (fast, intermediate, slow shifters), beta histogram,
    and correlation between shift speed (beta) and biophysical parameters (lambda, tau).
    Mimics Fig. 5 of Amo et al. (2022).
    """
    betas = analysis_res["single_betas"]
    pvals = analysis_res["single_pvals"]
    order = np.argsort(betas)
    idx_slow = order[max(1, len(order) // 6)]
    idx_mid = order[len(order) // 2]
    idx_fast = order[min(len(order) - 2, (5 * len(order)) // 6)]

    fig = plt.figure(figsize=(14, 8), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.32)

    # Top row: 3 representative single neurons
    for col, (idx, label) in enumerate([
        (idx_slow, "Slow-Shifting Neuron"),
        (idx_mid, "Intermediate-Shifting Neuron"),
        (idx_fast, "Fast-Shifting Neuron"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        data = convolved_td[:, idx, :]
        vmax = np.percentile(np.abs(data), 98) + 1e-6
        ax.imshow(
            data,
            aspect="auto",
            origin="upper",
            extent=[time_axis[0], time_axis[-1], len(data), 0],
            cmap="viridis",
            vmin=-0.2 * vmax,
            vmax=vmax,
        )
        peaks_from_cue = 3.0 - analysis_res["single_peaks"][idx]
        ax.plot(peaks_from_cue, np.arange(len(data)), color="red", linewidth=1.2, alpha=0.8, label="Peak")
        ax.axvline(0.0, color="white", linestyle="--", linewidth=0.9)
        ax.axvline(3.0, color="cyan", linestyle="--", linewidth=0.9)
        lam = head_params["lambda"][idx]
        tau = head_params["tau"][idx]
        ax.set_title(
            f"{label} (#{idx})\n"
            f"beta={betas[idx]:.1f} ms/trial | lam={lam:.2f}, tau={tau:.2f}",
            fontsize=9,
            fontweight="bold",
        )
        ax.set_xlabel("Time from Odor Onset (s)")
        ax.set_ylabel("Trial")

    # Bottom-left: Single-neuron beta histogram (cf. Fig. 5k-l)
    ax_hist = fig.add_subplot(gs[1, 0])
    sig_mask = pvals < 0.05
    bins = np.linspace(min(-5.0, betas.min() - 2.0), max(45.0, betas.max() + 2.0), 18)
    ax_hist.hist(betas[~sig_mask], bins=bins, color="lightgray", edgecolor="black", label="n.s.")
    ax_hist.hist(betas[sig_mask], bins=bins, color="#3b6ea5", edgecolor="black", alpha=0.85, label="p < 0.05")
    ax_hist.axvline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    ax_hist.set_xlabel("Temporal Shift Slope beta (ms/trial)")
    ax_hist.set_ylabel("Neuron Count")
    ax_hist.set_title(
        f"Single-Neuron Beta Distribution (K={len(betas)})\n"
        f"Positive: {int(np.sum(betas > 0))}/{len(betas)}, Sig: {int(np.sum((betas > 0) & sig_mask))}/{len(betas)}",
        fontsize=9,
        fontweight="bold",
    )
    ax_hist.legend(fontsize=8)

    # Bottom-middle: Early vs Late activity curve (VS population, cf. Fig. 2f & 3f)
    ax_el = fig.add_subplot(gs[1, 1])
    el = analysis_res["vs_early_late"]
    trials = np.arange(len(el["early"]))
    ax_el.plot(trials, el["early"], color="#2e8b57", linewidth=2.0, label="Early (0-1 s)")
    ax_el.plot(trials, el["late"], color="#c71585", linewidth=2.0, label="Late (2-3 s)")
    ax_el.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_el.set_xlabel("Trial")
    ax_el.set_ylabel("Convolved DA Activity")
    ax_el.set_title(
        f"Early vs. Late Delay Response (VS)\n"
        f"Early-1/3 (Late-Early)={el['early_learn_mean_diff']:.3f} (p={el['early_learn_p_value']:.1e})",
        fontsize=9,
        fontweight="bold",
    )
    ax_el.legend(fontsize=8)

    # Bottom-right: Parameter mechanism (lambda vs beta colored by tau)
    ax_par = fig.add_subplot(gs[1, 2])
    sc = ax_par.scatter(
        head_params["lambda"],
        betas,
        c=head_params["tau"],
        cmap="coolwarm",
        s=55,
        edgecolor="black",
        linewidth=0.6,
    )
    ax_par.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_par.set_xlabel("Eligibility Trace Decay (lambda)")
    ax_par.set_ylabel("Temporal Shift Slope beta (ms/trial)")
    ax_par.set_title("Biophysical Mechanism:\nlambda & Optimism (tau) Drive Shift Diversity", fontsize=9, fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax_par)
    cbar.set_label("Optimism tau = a+/(a+ + a-)", fontsize=8)

    fig.suptitle(title_prefix, fontsize=12, fontweight="bold", y=0.98)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_ablation(
    homo_res: dict,
    hetero_res: dict,
    save_path: str,
):
    """Compare Homogeneous vs. Heterogeneous Multi-Head Network under bimodal/jittered reward."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)

    # Panel A: Distributional Value Estimation across Quantiles (Optimism tau)
    ax0 = axes[0]
    ax0.scatter(
        hetero_res["taus"],
        hetero_res["final_cue_values"],
        color="#3b6ea5",
        s=45,
        alpha=0.85,
        edgecolor="black",
        label="Heterogeneous Heads (Distributional)",
    )
    ax0.axhline(
        homo_res["final_cue_values"].mean(),
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label=f"Homogeneous Mean ({homo_res['final_cue_values'].mean():.2f})",
    )
    ax0.axhline(
        hetero_res["true_expected_value"],
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"True Expected Value ({hetero_res['true_expected_value']:.2f})",
    )
    ax0.set_xlabel("Neuron Optimism Factor tau = alpha+ / (alpha+ + alpha-)")
    ax0.set_ylabel("Learned Cue Value V_k(t=0)")
    ax0.set_title("Distributional Value Coding under Bimodal Reward", fontsize=10, fontweight="bold")
    ax0.legend(fontsize=8)

    # Panel B: Population Mean Value Convergence (MSE vs Trial) under Probabilistic + Jittered Reward
    ax1 = axes[1]
    trials = np.arange(len(homo_res["mean_mse_curve"]))
    ax1.plot(trials, homo_res["mean_mse_curve"], color="crimson", linewidth=1.8, alpha=0.85, label="Homogeneous Multi-Head")
    ax1.plot(trials, hetero_res["mean_mse_curve"], color="#3b6ea5", linewidth=2.0, label="Heterogeneous Distributional Multi-Head")
    ax1.set_xlabel("Trial")
    ax1.set_ylabel("Squared Value Error (Mean Pred - True E[R])^2")
    ax1.set_title("Value Stability under Probabilistic + Jittered Reward", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
