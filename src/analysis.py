"""Quantitative Neuroscience Analysis Pipeline (Aligned with Amo et al. 2022 & Dabney et al. 2020).

Pure NumPy implementation (zero SciPy required) for computing:
  - Peak / trough timing (seconds before outcome)
  - Linear temporal shift regression (slope beta in ms/trial, Pearson r)
  - Early (0-1 s) vs. Late (2-3 s) delay response comparison
  - Activity Center of Mass (CoM, s before outcome)
  - 3-trial random monotonic shift test (excluding pure amplitude shift)
  - Spearman rank correlation for distributional optimism-value coding
"""

import numpy as np


def detect_peak_timings(
    signals: np.ndarray,
    dt: float = 0.1,
    outcome_time: float = 3.0,
    mode: str = "positive",
) -> np.ndarray:
    """Detect peak (positive) or trough (negative) timing in seconds BEFORE outcome."""
    n_steps = signals.shape[1]
    if mode == "positive":
        peak_idx = np.argmax(signals, axis=1)
    elif mode == "negative":
        start_idx = int(round(0.4 / dt))
        peak_idx = np.argmin(signals[:, start_idx:], axis=1) + start_idx
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return outcome_time - peak_idx * dt


def fit_temporal_shift_regression(peak_before_outcome: np.ndarray, max_trial: int = None) -> dict:
    """Linear regression of peak/trough timing (s before outcome) vs. trial number."""
    y = np.asarray(peak_before_outcome[:max_trial] if max_trial is not None else peak_before_outcome, dtype=np.float64)
    x = np.arange(len(y), dtype=np.float64)
    if len(y) < 3 or np.std(y) < 1e-8:
        return {"beta_ms_per_trial": 0.0, "pearson_r": 0.0, "intercept": float(np.mean(y))}

    xm = x - x.mean()
    ym = y - y.mean()
    slope = float(np.dot(xm, ym) / max(np.dot(xm, xm), 1e-12))
    r = float(np.dot(xm, ym) / max(np.linalg.norm(xm) * np.linalg.norm(ym), 1e-12))
    intercept = float(y.mean() - slope * x.mean())
    return {
        "beta_ms_per_trial": slope * 1000.0,
        "pearson_r": r,
        "intercept": intercept,
    }


def compute_early_vs_late(
    signals: np.ndarray,
    dt: float = 0.1,
    early_window: tuple = (0.0, 1.0),
    late_window: tuple = (2.0, 3.0),
) -> dict:
    """Compare Early (0-1 s, cue side) vs. Late (2-3 s, reward side) mean responses."""
    e0, e1 = int(round(early_window[0] / dt)), int(round(early_window[1] / dt))
    l0, l1 = int(round(late_window[0] / dt)), int(round(late_window[1] / dt))
    early_resp = signals[:, e0:e1].mean(axis=1)
    late_resp = signals[:, l0:l1].mean(axis=1)
    diff = late_resp - early_resp
    n_early = max(3, len(signals) // 3)
    return {
        "early": early_resp,
        "late": late_resp,
        "diff_late_minus_early": diff,
        "early_third_mean_diff": float(diff[:n_early].mean()),
    }


def compute_center_of_mass(
    signals: np.ndarray,
    dt: float = 0.1,
    outcome_time: float = 3.0,
) -> dict:
    """Compute positive activity Center of Mass (s before outcome)."""
    pos = np.maximum(signals, 0.0)
    n_steps = pos.shape[1]
    time_before = outcome_time - (np.arange(n_steps) + 0.5) * dt
    wsum = pos.sum(axis=1)
    com = np.where(
        wsum > 1e-6,
        (pos * time_before[None, :]).sum(axis=1) / np.maximum(wsum, 1e-6),
        outcome_time / 2.0,
    )
    n_early = max(3, len(signals) // 3)
    return {
        "com_before_outcome": com,
        "early_third_mean_com": float(com[:n_early].mean()),
        "late_third_mean_com": float(com[-n_early:].mean()),
        "midpoint": outcome_time / 2.0,
    }


def monotonic_shift_test(
    peak_before_outcome: np.ndarray,
    outcome_time: float = 3.0,
    n_sets: int = 100,
    n_repeats: int = 50,
    seed: int = 42,
) -> dict:
    """3-trial monotonicity test (Amo et al. Extended Data Fig. 3 & 10)."""
    rng = np.random.default_rng(seed)
    N = len(peak_before_outcome)
    early_end = max(4, N // 3)
    late_start = max(early_end + 1, (2 * N) // 3)
    early_idx = np.arange(0, early_end)
    late_idx = np.arange(late_start, N)

    data_probs = np.zeros(n_repeats)
    ctrl_probs = np.zeros(n_repeats)
    for r in range(n_repeats):
        d_cnt = 0
        c_cnt = 0
        for _ in range(n_sets):
            i1, i2 = np.sort(rng.choice(early_idx, size=2, replace=False))
            i3 = rng.choice(late_idx)
            p1, p2, p3 = peak_before_outcome[i1], peak_before_outcome[i2], peak_before_outcome[i3]
            if p1 < p2 < p3:
                d_cnt += 1
            p1_ctrl = rng.uniform(0.0, outcome_time)
            if p1_ctrl < p2 < p3:
                c_cnt += 1
        data_probs[r] = d_cnt / n_sets
        ctrl_probs[r] = c_cnt / n_sets

    diff_mean = float(data_probs.mean() - ctrl_probs.mean())
    se = float(np.sqrt(data_probs.var(ddof=1) / n_repeats + ctrl_probs.var(ddof=1) / n_repeats) + 1e-12)
    z_score = diff_mean / se
    return {
        "data_prob": float(data_probs.mean()),
        "ctrl_prob": float(ctrl_probs.mean()),
        "z_score": z_score,
        "is_monotonic": bool(diff_mean > 0 and z_score > 3.0),
    }


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation in pure NumPy."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def analyze_dopamine_population(
    convolved_td: np.ndarray,
    vs_mask: np.ndarray,
    dt: float = 0.1,
    outcome_time: float = 3.0,
    fit_trials: int = 120,
    mode: str = "positive",
    monotonic_n_sets: int = 100,
    monotonic_n_repeats: int = 50,
) -> dict:
    """Analyze VS subpopulation, full VTA population, and all K individual neurons."""
    num_trials, K, _ = convolved_td.shape
    vta_pop = convolved_td.mean(axis=1)
    vs_pop = convolved_td[:, vs_mask, :].mean(axis=1)

    vta_peaks = detect_peak_timings(vta_pop, dt=dt, outcome_time=outcome_time, mode=mode)
    vs_peaks = detect_peak_timings(vs_pop, dt=dt, outcome_time=outcome_time, mode=mode)

    vta_reg = fit_temporal_shift_regression(vta_peaks, max_trial=fit_trials)
    vs_reg = fit_temporal_shift_regression(vs_peaks, max_trial=fit_trials)
    vs_early_late = compute_early_vs_late(vs_pop, dt=dt)
    vs_com = compute_center_of_mass(vs_pop, dt=dt, outcome_time=outcome_time)
    vs_mono = monotonic_shift_test(
        vs_peaks, outcome_time=outcome_time, n_sets=monotonic_n_sets, n_repeats=monotonic_n_repeats
    )

    single_betas = np.zeros(K)
    single_rs = np.zeros(K)
    single_mono = np.zeros(K, dtype=bool)
    single_peaks = np.zeros((K, num_trials))

    for k in range(K):
        pk = detect_peak_timings(convolved_td[:, k, :], dt=dt, outcome_time=outcome_time, mode=mode)
        single_peaks[k] = pk
        reg = fit_temporal_shift_regression(pk, max_trial=fit_trials)
        single_betas[k] = reg["beta_ms_per_trial"]
        single_rs[k] = reg["pearson_r"]
        single_mono[k] = monotonic_shift_test(
            pk, outcome_time=outcome_time, n_sets=monotonic_n_sets, n_repeats=monotonic_n_repeats, seed=100 + k
        )["is_monotonic"]

    return {
        "vta_pop": vta_pop,
        "vs_pop": vs_pop,
        "vta_peaks": vta_peaks,
        "vs_peaks": vs_peaks,
        "vta_reg": vta_reg,
        "vs_reg": vs_reg,
        "vs_early_late": vs_early_late,
        "vs_com": vs_com,
        "vs_mono": vs_mono,
        "single_peaks": single_peaks,
        "single_betas": single_betas,
        "single_rs": single_rs,
        "single_mono": single_mono,
        "frac_positive_beta": float(np.mean(single_betas > 0)),
        "frac_strong_shift": float(np.mean((single_betas > 0) & (single_rs > 0.35))),
        "frac_monotonic": float(np.mean(single_mono)),
    }
