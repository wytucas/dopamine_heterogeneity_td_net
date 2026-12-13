"""Quantitative Neuro-Analysis Pipeline Matching Amo et al. (2022)."""

import numpy as np
from scipy import stats


def detect_peak_timings(
    signals: np.ndarray,
    dt: float = 0.1,
    pre_cue_steps: int = 5,
    outcome_time: float = 3.0,
    mode: str = "positive",
) -> np.ndarray:
    """Detect peak (or trough) timing in seconds BEFORE water delivery during [0, outcome_time]."""
    n_delay_steps = int(round(outcome_time / dt))
    delay_win = signals[:, pre_cue_steps : pre_cue_steps + n_delay_steps]
    if mode == "positive":
        peak_idx = np.argmax(delay_win, axis=1)
    elif mode == "negative":
        start_idx = int(round(0.5 / dt))
        peak_idx = np.argmin(delay_win[:, start_idx:], axis=1) + start_idx
    else:
        raise ValueError(f"Unknown mode: {mode}")

    peak_time_from_cue = peak_idx * dt
    peak_before_water = outcome_time - peak_time_from_cue
    return peak_before_water


def fit_temporal_shift_regression(peak_before_water: np.ndarray, max_trial: int = None) -> dict:
    """Linear regression of peak timing (s before water) against trial number."""
    y = peak_before_water[:max_trial] if max_trial is not None else peak_before_water
    x = np.arange(len(y), dtype=np.float64)
    if len(y) < 3 or np.std(y) < 1e-8:
        return {"beta_ms_per_trial": 0.0, "pearson_r": 0.0, "p_value": 1.0, "intercept": float(np.mean(y))}

    res = stats.linregress(x, y)
    return {
        "beta_ms_per_trial": float(res.slope * 1000.0),
        "pearson_r": float(res.rvalue),
        "p_value": float(res.pvalue),
        "intercept": float(res.intercept),
    }


def compute_early_vs_late(
    signals: np.ndarray,
    dt: float = 0.1,
    pre_cue_steps: int = 5,
    early_window: tuple = (0.0, 1.0),
    late_window: tuple = (2.0, 3.0),
) -> dict:
    """Compute Early (0-1 s) and Late (2-3 s) mean responses per trial."""
    e0 = pre_cue_steps + int(round(early_window[0] / dt))
    e1 = pre_cue_steps + int(round(early_window[1] / dt))
    l0 = pre_cue_steps + int(round(late_window[0] / dt))
    l1 = pre_cue_steps + int(round(late_window[1] / dt))

    early_resp = signals[:, e0:e1].mean(axis=1)
    late_resp = signals[:, l0:l1].mean(axis=1)
    diff = late_resp - early_resp

    n_early_learn = max(3, len(signals) // 3)
    _, p_val = stats.ttest_1samp(diff[:n_early_learn], 0.0)
    return {
        "early": early_resp,
        "late": late_resp,
        "diff_late_minus_early": diff,
        "early_learn_mean_diff": float(diff[:n_early_learn].mean()),
        "early_learn_p_value": float(p_val),
    }


def compute_center_of_mass(
    signals: np.ndarray,
    dt: float = 0.1,
    pre_cue_steps: int = 5,
    outcome_time: float = 3.0,
) -> dict:
    """Compute activity Center of Mass (s before water) in [0, outcome_time]."""
    n_delay_steps = int(round(outcome_time / dt))
    delay_win = np.maximum(signals[:, pre_cue_steps : pre_cue_steps + n_delay_steps], 0.0)
    time_before_water = outcome_time - (np.arange(n_delay_steps) + 0.5) * dt

    weights_sum = delay_win.sum(axis=1)
    com = np.where(
        weights_sum > 1e-6,
        (delay_win * time_before_water[None, :]).sum(axis=1) / np.maximum(weights_sum, 1e-6),
        outcome_time / 2.0,
    )
    n_early_learn = max(3, len(signals) // 3)
    midpoint = outcome_time / 2.0
    _, p_val = stats.ttest_1samp(com[:n_early_learn], midpoint)
    return {
        "com_before_water": com,
        "early_learn_mean_com": float(com[:n_early_learn].mean()),
        "midpoint": midpoint,
        "early_learn_p_value": float(p_val),
    }


def monotonic_shift_test(
    peak_before_water: np.ndarray,
    outcome_time: float = 3.0,
    n_sets: int = 100,
    n_repeats: int = 50,
    seed: int = 42,
) -> dict:
    """Monotonicity test from Amo et al. (Extended Data Fig. 3 & 10)."""
    rng = np.random.default_rng(seed)
    N = len(peak_before_water)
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
            p1, p2, p3 = peak_before_water[i1], peak_before_water[i2], peak_before_water[i3]
            if p1 < p2 < p3:
                d_cnt += 1
            p1_ctrl = rng.uniform(0.0, outcome_time)
            if p1_ctrl < p2 < p3:
                c_cnt += 1
        data_probs[r] = d_cnt / n_sets
        ctrl_probs[r] = c_cnt / n_sets

    _, p_val = stats.ttest_ind(data_probs, ctrl_probs)
    return {
        "data_prob_mean": float(data_probs.mean()),
        "ctrl_prob_mean": float(ctrl_probs.mean()),
        "p_value": float(p_val),
        "is_significantly_monotonic": bool((data_probs.mean() > ctrl_probs.mean()) and (p_val < 0.05)),
    }


def analyze_population_and_single_neurons(
    convolved_td: np.ndarray,
    vs_mask: np.ndarray,
    dt: float = 0.1,
    pre_cue_steps: int = 5,
    outcome_time: float = 3.0,
    learn_phase_trials: int = None,
    mode: str = "positive",
    monotonic_n_sets: int = 100,
    monotonic_n_repeats: int = 50,
) -> dict:
    num_trials, K, _ = convolved_td.shape
    vta_pop = convolved_td.mean(axis=1)
    vs_pop = convolved_td[:, vs_mask, :].mean(axis=1)

    vta_peaks = detect_peak_timings(vta_pop, dt=dt, pre_cue_steps=pre_cue_steps, outcome_time=outcome_time, mode=mode)
    vs_peaks = detect_peak_timings(vs_pop, dt=dt, pre_cue_steps=pre_cue_steps, outcome_time=outcome_time, mode=mode)

    vta_reg = fit_temporal_shift_regression(vta_peaks, max_trial=learn_phase_trials)
    vs_reg = fit_temporal_shift_regression(vs_peaks, max_trial=learn_phase_trials)

    vs_early_late = compute_early_vs_late(vs_pop, dt=dt, pre_cue_steps=pre_cue_steps)
    vs_com = compute_center_of_mass(vs_pop, dt=dt, pre_cue_steps=pre_cue_steps, outcome_time=outcome_time)
    vs_mono = monotonic_shift_test(
        vs_peaks, outcome_time=outcome_time, n_sets=monotonic_n_sets, n_repeats=monotonic_n_repeats
    )

    single_betas = np.zeros(K)
    single_rs = np.zeros(K)
    single_pvals = np.zeros(K)
    single_mono_flags = np.zeros(K, dtype=bool)
    single_peaks = np.zeros((K, num_trials))

    for k in range(K):
        pk = detect_peak_timings(
            convolved_td[:, k, :], dt=dt, pre_cue_steps=pre_cue_steps, outcome_time=outcome_time, mode=mode
        )
        single_peaks[k] = pk
        reg = fit_temporal_shift_regression(pk, max_trial=learn_phase_trials)
        single_betas[k] = reg["beta_ms_per_trial"]
        single_rs[k] = reg["pearson_r"]
        single_pvals[k] = reg["p_value"]
        mono = monotonic_shift_test(
            pk, outcome_time=outcome_time, n_sets=monotonic_n_sets, n_repeats=monotonic_n_repeats, seed=100 + k
        )
        single_mono_flags[k] = mono["is_significantly_monotonic"]

    return {
        "vta_pop_signal": vta_pop,
        "vs_pop_signal": vs_pop,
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
        "single_pvals": single_pvals,
        "single_mono_flags": single_mono_flags,
        "frac_positive_beta": float(np.mean(single_betas > 0)),
        "frac_sig_positive": float(np.mean((single_betas > 0) & (single_pvals < 0.05))),
        "frac_sig_monotonic": float(np.mean(single_mono_flags)),
    }
