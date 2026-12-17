"""三个实验范式及对照实验；每个随机种子独立运行。"""

import numpy as np
from .env import ClassicalConditioningEnv
from .gcamp_filter import make_gcamp_kernel, convolve_td_signals
from .model import (
    AdaptiveTDNet,
    EmergentTimeCellRNN,
    encode,
    make_homogeneous_heads,
    make_pure_tau_heads,
    sample_heads,
)
from .analysis import (analyze_dopamine_population, spearman_corr,
                       detect_peak_timings, fit_temporal_shift_regression)


def make_env(c: dict, seed: int, clean: bool = False) -> ClassicalConditioningEnv:
    keys = (
        "dt",
        "pre_cue_duration",
        "cue_duration",
        "delay_duration",
        "post_reward_duration",
        "num_odors",
        "sensory_noise_std",
    )
    settings = {k: c["task"][k] for k in keys}
    if clean:
        settings["sensory_noise_std"] = 0.0
    return ClassicalConditioningEnv(**settings, seed=seed)


def _run_sequence(env: ClassicalConditioningEnv, schedule: list):
    obs, rewards, _ = zip(*(env.generate_trial(odor, value) for odor, value in schedule))
    return np.stack(obs), np.asarray(rewards)[:, env.outcome_step]


def simulate_one_seed(args):
    """Run all 3 biological dopamine paradigms for one independent seed."""
    c, seed, keep_exemplar = args
    tcfg, mcfg, acfg, gcfg, ancfg, dcfg = (
        c["task"],
        c["model"],
        c["adaptive"],
        c["gcamp"],
        c["analysis"],
        c["distributional"],
    )
    dt = float(tcfg["dt"])
    outcome_time = float(tcfg["cue_duration"] + tcfg["delay_duration"])
    K = int(mcfg["num_heads"])
    n_vs = int(round(K * mcfg["vs_canonical_fraction"]))
    vs_mask = np.zeros(K, dtype=bool)
    vs_mask[:n_vs] = True

    kernel = make_gcamp_kernel(dt, gcfg["tau_rise"], gcfg["tau_decay"], gcfg["kernel_duration"])

    # 先训练编码器，再固定权重进行TD学习。
    clean_env = make_env(c, seed, clean=True)
    rnn = EmergentTimeCellRNN.train(clean_env, mcfg, seed)

    # Diagnostic on emergent RNN trajectories
    obs_diag, _ = _run_sequence(clean_env, [(0, 1.0), (1, 1.0), (2, 1.0)])
    x_diag = encode(obs_diag, clean_env, mcfg, seed, "emergent_rnn", trained_rnn=rnn)
    sim_within = x_diag[0] @ x_diag[0].T
    sim_cross = x_diag[0] @ x_diag[1].T
    rnn_stats = {
        "active_units": int(np.sum(x_diag[0].max(axis=0) > 0.08)),
        "adjacent_sim": float(np.diag(sim_within, k=1).mean()),
        "distant_sim": float(sim_within[np.abs(np.arange(len(sim_within))[:, None] - np.arange(len(sim_within))[None, :]) >= 10].mean()),
        "cross_odor_overlap": float(sim_cross.mean()),
    }

    env = make_env(c, seed)
    heads = sample_heads(mcfg, seed)
    rng_noise = np.random.default_rng(seed + 20000)
    noise_std = float(mcfg["neural_noise_std"])
    n_delay = env.outcome_step - env.pre_cue_steps  # 30 steps

    # 实验1：气味A与水奖赏的初次关联学习
    n_init = int(tcfg["initial_learning_trials"])
    obs_init, rew_init = _run_sequence(env, [(0, float(tcfg["reward_value"]))] * n_init)
    x_init = encode(obs_init, env, mcfg, seed, "emergent_rnn", trained_rnn=rnn)

    net_init = AdaptiveTDNet(heads, x_init.shape[-1], adaptive=True, adaptive_cfg=acfg)
    # 保留t=3s终末误差；结果后补零，观察钙信号衰减。
    n_signal = n_delay + 1 + clean_env.post_steps
    def recorded_trace(sig):
        trace = np.zeros((K, n_signal), dtype=np.float32)
        trace[:, :n_delay + 1] = sig[0]
        return trace + rng_noise.normal(0.0, noise_std, size=trace.shape)

    raw_init = np.zeros((n_init, K, n_signal), dtype=np.float32)
    init_vols = np.zeros(n_init, dtype=np.float32)
    for tr in range(n_init):
        _, sig = net_init.trial(x_init[tr], rew_init[tr], gain=1.0, record=True)
        raw_init[tr] = recorded_trace(sig)
        init_vols[tr] = net_init.volatility[0]

    conv_init = convolve_td_signals(raw_init, kernel)
    res_init = analyze_dopamine_population(
        conv_init,
        vs_mask=vs_mask,
        dt=dt,
        outcome_time=outcome_time,
        fit_trials=int(ancfg["init_fit_trials"]),
        mode="positive",
        monotonic_n_sets=int(ancfg["monotonic_n_sets"]),
        monotonic_n_repeats=int(ancfg["monotonic_n_repeats"]),
    )

    # 实验2：双向反转学习
    #   Pretrain: Odor A -> Water (+1.0), Odor B -> Nothing (0.0)
    #   Reversal: Odor B -> Water (+1.0) [Positive Peak Shift]
    #             Odor A -> Airpuff (-0.5) [Negative Trough Shift]
    n_pre = int(tcfg["reversal_pretrain_trials"])
    n_rev = int(tcfg["reversal_trials"])
    pre_obs, pre_rew = _run_sequence(env, [(0, float(tcfg["reward_value"])), (1, 0.0)] * n_pre)
    rev_obs, rev_rew = _run_sequence(env, [(1, float(tcfg["reward_value"])), (0, float(tcfg["airpuff_value"]))] * n_rev)

    x_pre = encode(pre_obs, env, mcfg, seed, "emergent_rnn", trained_rnn=rnn)
    x_rev = encode(rev_obs, env, mcfg, seed, "emergent_rnn", trained_rnn=rnn)

    net_rev = AdaptiveTDNet(heads, x_pre.shape[-1], adaptive=True, adaptive_cfg=acfg)
    for tr in range(len(x_pre)):
        net_rev.trial(x_pre[tr], pre_rew[tr], gain=1.0, record=False)

    # 从相同的预训练状态分叉，关闭NE增益作为配对对照。
    net_no_ne = AdaptiveTDNet(heads, x_pre.shape[-1], adaptive=False)
    net_no_ne.copy_state_from(net_rev)
    raw_no_ne = np.zeros((n_rev, K, n_signal), dtype=np.float32)
    raw_rev_pos = np.zeros((n_rev, K, n_signal), dtype=np.float32)
    raw_rev_neg = np.zeros((n_rev, K, n_signal), dtype=np.float32)
    rev_vols = np.zeros(n_rev, dtype=np.float32)

    for tr in range(n_rev):
        # Odor B: Nothing -> Reward
        _, sig_pos = net_rev.trial(x_rev[2 * tr], rev_rew[2 * tr], gain=1.0, record=True)
        raw_rev_pos[tr] = recorded_trace(sig_pos)
        _, sig_ctrl = net_no_ne.trial(x_rev[2 * tr], rev_rew[2 * tr], record=True)
        # 共用观测噪声，两分支只在学习增益上有差异。
        raw_no_ne[tr] = raw_rev_pos[tr]
        raw_no_ne[tr, :, :n_delay + 1] += (sig_ctrl[0] - sig_pos[0])
        # Odor A: Reward -> Airpuff
        _, sig_neg = net_rev.trial(x_rev[2 * tr + 1], rev_rew[2 * tr + 1], gain=1.0, record=True)
        raw_rev_neg[tr] = recorded_trace(sig_neg)
        net_no_ne.trial(x_rev[2 * tr + 1], rev_rew[2 * tr + 1], record=False)
        rev_vols[tr] = net_rev.volatility[0]

    conv_rev_pos = convolve_td_signals(raw_rev_pos, kernel)
    ctrl_vs = convolve_td_signals(raw_no_ne, kernel)[:, vs_mask].mean(axis=1)
    ctrl_peaks = detect_peak_timings(ctrl_vs, dt, outcome_time)
    fit_common = min(int(ancfg["init_fit_trials"]), int(ancfg["rev_fit_trials"]), n_init, n_rev)
    init_common = fit_temporal_shift_regression(res_init["vs_peaks"], fit_common)["beta_ms_per_trial"]
    ctrl_beta = fit_temporal_shift_regression(ctrl_peaks, fit_common)["beta_ms_per_trial"]
    raw_beta = fit_temporal_shift_regression(
        detect_peak_timings(raw_init[:, vs_mask].mean(axis=1), dt, outcome_time),
        int(ancfg["init_fit_trials"]))["beta_ms_per_trial"]
    conv_rev_neg = convolve_td_signals(raw_rev_neg, kernel)

    res_rev_pos = analyze_dopamine_population(
        conv_rev_pos,
        vs_mask=vs_mask,
        dt=dt,
        outcome_time=outcome_time,
        fit_trials=int(ancfg["rev_fit_trials"]),
        mode="positive",
        monotonic_n_sets=int(ancfg["monotonic_n_sets"]),
        monotonic_n_repeats=int(ancfg["monotonic_n_repeats"]),
    )
    res_rev_neg = analyze_dopamine_population(
        conv_rev_neg,
        vs_mask=vs_mask,
        dt=dt,
        outcome_time=outcome_time,
        fit_trials=int(ancfg["rev_fit_trials"]),
        mode="negative",
        monotonic_n_sets=int(ancfg["monotonic_n_sets"]),
        monotonic_n_repeats=int(ancfg["monotonic_n_repeats"]),
    )

    # 实验3：相同时间抖动下，比较固定与双峰奖赏幅度
    #   Compares Safe (1.0 fixed) vs. Risky Bimodal (0.2 or 1.8, same E[R]=1.0)
    #   using Pure-tau Distributional Heads vs. Homogeneous Scalar Heads
    max_jit = int(dcfg["jitter_steps"])
    n_dist = int(dcfg["trials"])
    tail = int(dcfg["tail"])
    safe_val = float(dcfg["safe_reward"])
    bimodal = tuple(dcfg["risky_bimodal"])

    obs_two, _ = _run_sequence(clean_env, [(0, 1.0), (1, 1.0)])
    # 此处用固定时间基函数，单独研究非对称学习率，而非验证RNN泛化。
    x_dist = encode(obs_two, clean_env, mcfg, seed, "time_cells", stop_step=clean_env.outcome_step + max_jit)

    homo_heads = make_homogeneous_heads(mcfg)
    tau_heads = make_pure_tau_heads(mcfg)
    gamma_ref = float(tau_heads.gamma[0])
    lengths = np.arange(n_delay - max_jit, n_delay + max_jit + 1)
    disc_jitter = float(np.mean(gamma_ref ** (lengths - 1)))

    rng_dist = np.random.default_rng(seed + 30000)
    risky_rewards = rng_dist.choice(bimodal, size=n_dist)
    jitters = rng_dist.integers(-max_jit, max_jit + 1, size=n_dist)

    net_homo = AdaptiveTDNet(homo_heads, x_dist.shape[2], adaptive=False)
    net_dist = AdaptiveTDNet(tau_heads, x_dist.shape[2], adaptive=False)

    tail_homo_risky, tail_tau_safe, tail_tau_risky = [], [], []
    for tr in range(n_dist):
        L_jit = n_delay + int(jitters[tr])
        # Safe odor (odor 0): deterministic 1.0
        v_ds, _ = net_dist.trial(x_dist[0, :L_jit], safe_val, gain=1.0, record=False)
        net_homo.trial(x_dist[0, :L_jit], safe_val, gain=1.0, record=False)
        # Risky odor (odor 1): bimodal (0.2 / 1.8) + +-200ms jitter
        v_dr, _ = net_dist.trial(x_dist[1, :L_jit], float(risky_rewards[tr]), gain=1.0, record=False)
        v_hr, _ = net_homo.trial(x_dist[1, :L_jit], float(risky_rewards[tr]), gain=1.0, record=False)

        if tr >= n_dist - tail:
            tail_tau_safe.append(v_ds[0] / disc_jitter)
            tail_tau_risky.append(v_dr[0] / disc_jitter)
            tail_homo_risky.append(v_hr[0] / disc_jitter)

    tau_safe_arr = np.asarray(tail_tau_safe)      # (tail, K)
    tau_risky_arr = np.asarray(tail_tau_risky)    # (tail, K)
    homo_risky_arr = np.asarray(tail_homo_risky)  # (tail, K)

    tau_safe_mean_heads = tau_safe_arr.mean(axis=0)
    tau_risky_mean_heads = tau_risky_arr.mean(axis=0)
    homo_risky_mean_heads = homo_risky_arr.mean(axis=0)

    dist_stats = {
        "homo_risky_mse": float(np.mean((homo_risky_arr.mean(axis=1) - safe_val) ** 2)),
        "tau_risky_mse": float(np.mean((tau_risky_arr.mean(axis=1) - safe_val) ** 2)),
        "homo_risky_std": float(homo_risky_arr.std(axis=1).mean()),
        "tau_safe_std": float(tau_safe_arr.std(axis=1).mean()),
        "tau_risky_std": float(tau_risky_arr.std(axis=1).mean()),
        "risk_to_safe_std_ratio": float(tau_risky_arr.std(axis=1).mean() / max(tau_safe_arr.std(axis=1).mean(), 1e-6)),
        "tau_optimism_spearman_rho": spearman_corr(tau_heads.tau, tau_risky_mean_heads),
    }

    seed_metrics = {
        "seed": seed,
        "rnn": rnn_stats,
        "initial_learning": {
            "vs_beta": res_init["vs_reg"]["beta_ms_per_trial"],
            "vs_raw_beta": raw_beta,
            "vs_beta_common_window": init_common,
            "vs_r": res_init["vs_reg"]["pearson_r"],
            "vta_beta": res_init["vta_reg"]["beta_ms_per_trial"],
            "vta_r": res_init["vta_reg"]["pearson_r"],
            "early_third_late_minus_early": res_init["vs_early_late"]["early_third_mean_diff"],
            "early_third_com": res_init["vs_com"]["early_third_mean_com"],
            "late_third_com": res_init["vs_com"]["late_third_mean_com"],
            "monotonic_data_prob": res_init["vs_mono"]["data_prob"],
            "monotonic_ctrl_prob": res_init["vs_mono"]["ctrl_prob"],
            "is_monotonic": res_init["vs_mono"]["is_monotonic"],
            "single_frac_positive": res_init["frac_positive_beta"],
            "single_frac_strong": res_init["frac_strong_shift"],
            "single_frac_monotonic": res_init["frac_monotonic"],
            "single_beta_min": float(res_init["single_betas"].min()),
            "single_beta_max": float(res_init["single_betas"].max()),
            "peak_volatility": float(init_vols.max()),
        },
        "reversal_positive": {
            "vs_beta": res_rev_pos["vs_reg"]["beta_ms_per_trial"],
            "vs_beta_common_window": fit_temporal_shift_regression(res_rev_pos["vs_peaks"], fit_common)["beta_ms_per_trial"],
            "vs_beta_no_ne": ctrl_beta,
            "ne_gain_effect": fit_temporal_shift_regression(res_rev_pos["vs_peaks"], fit_common)["beta_ms_per_trial"] - ctrl_beta,
            "vs_r": res_rev_pos["vs_reg"]["pearson_r"],
            "vta_r": res_rev_pos["vta_reg"]["pearson_r"],
            "single_frac_positive": res_rev_pos["frac_positive_beta"],
            "peak_volatility": float(rev_vols.max()),
            "end_volatility": float(rev_vols[-15:].mean()),
        },
        "reversal_negative": {
            "vs_trough_beta": res_rev_neg["vs_reg"]["beta_ms_per_trial"],
            "vs_trough_r": res_rev_neg["vs_reg"]["pearson_r"],
            "single_frac_positive": res_rev_neg["frac_positive_beta"],
        },
        "distributional": dist_stats,
    }

    exemplar = None
    if keep_exemplar:
        exemplar = {
            "x_diag": x_diag,
            "raw_init_vs": raw_init[:, vs_mask, :].mean(axis=1),
            "conv_init_all": conv_init,
            "res_init": res_init,
            "init_vols": init_vols,
            "conv_rev_pos_all": conv_rev_pos,
            "conv_rev_neg_all": conv_rev_neg,
            "res_rev_pos": res_rev_pos,
            "res_rev_neg": res_rev_neg,
            "rev_vols": rev_vols,
            "ctrl_peaks": ctrl_peaks,
            "rev_fit_trials": int(ancfg["rev_fit_trials"]),
            "fit_common": fit_common,
            "init_common_beta": init_common,
            "ctrl_beta": ctrl_beta,
            "head_params": {
                "gamma": heads.gamma,
                "lambda": heads.trace,
                "alpha": heads.alpha,
                "tau": heads.tau,
                "vs_mask": vs_mask,
            },
            "dist_taus": tau_heads.tau,
            "tau_safe_heads": tau_safe_mean_heads,
            "tau_risky_heads": tau_risky_mean_heads,
            "homo_risky_heads": homo_risky_mean_heads,
        }

    return seed_metrics, exemplar
