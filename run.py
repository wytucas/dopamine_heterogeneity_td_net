"""Main Runner for Dopamine TD v3 — Biological Dopamine Mechanism Simulation.

Runs the upgraded v3 model (Emergent Time-Cell RNN + LC-NE Adaptive Reversal +
Distributional Multi-Head TD) across independent random seeds, generates 4 clear
neuroscience figures, and outputs a 6-criterion dopamine mechanism evaluation report.

Usage:
  python run.py                  # Full 10-seed simulation -> results/
  python run.py --workers 1      # Single-process CPU execution
  python run.py --out results2   # Custom output directory
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
import numpy as np

from src.experiments import simulate_one_seed
from src.plot import plot_all_neuroscience_figures


def _agg_section(seed_list: list, section: str) -> dict:
    keys = list(seed_list[0][section].keys())
    out = {}
    for k in keys:
        vals = [float(s[section][k]) for s in seed_list]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def build_mechanism_checklist(agg: dict) -> list:
    """Evaluate 6 core biological dopamine criteria against Amo (2022) & Dabney (2020)."""
    r = agg["rnn"]
    il = agg["initial_learning"]
    rp = agg["reversal_positive"]
    rn = agg["reversal_negative"]
    ds = agg["distributional"]

    return [
        {
            "id": 1,
            "mechanism": "上游涌现时间细胞（无手工时钟）",
            "pass": bool(r["adjacent_sim_mean"] > 0.70 and r["distant_sim_mean"] < 0.25 and r["cross_odor_overlap_mean"] < 0.08),
            "evidence": (
                f"活跃时间细胞 {r['active_units_mean']:.1f} 个 | 相邻步相似度 {r['adjacent_sim_mean']:.2f} | "
                f"远距离重叠 {r['distant_sim_mean']:.2f} | 跨气味重叠 {r['cross_odor_overlap_mean']:.3f}"
            ),
        },
        {
            "id": 2,
            "mechanism": "初次学习渐进时间前移 + 排除纯幅度偏移（Amo et al. Fig. 1-2, 6）",
            "pass": bool(il["vs_beta_mean"] > 12.0 and il["vs_r_mean"] > 0.75 and il["monotonic_data_prob_mean"] > il["monotonic_ctrl_prob_mean"] + 0.2),
            "evidence": (
                f"VS 斜率 beta = {il['vs_beta_mean']:.2f} +- {il['vs_beta_std']:.2f} ms/trial (r = {il['vs_r_mean']:.3f}) | "
                f"前期活动重心 CoM = {il['early_third_com_mean']:.2f}s -> 后期 {il['late_third_com_mean']:.2f}s | "
                f"单调前移概率 {il['monotonic_data_prob_mean']:.2f} vs 随机对照 {il['monotonic_ctrl_prob_mean']:.2f}"
            ),
        },
        {
            "id": 3,
            "mechanism": "VTA 单神经元异质性（Amo et al. Fig. 5）",
            "pass": bool(il["single_frac_positive_mean"] > 0.90 and (il["single_beta_max_mean"] - il["single_beta_min_mean"]) > 15.0),
            "evidence": (
                f"{il['single_frac_positive_mean']*100:.1f}% 单神经元正向偏移（{il['single_frac_monotonic_mean']*100:.1f}% 显著单调）| "
                f"单神经元速度跨度 [{il['single_beta_min_mean']:.1f}, {il['single_beta_max_mean']:.1f}] ms/trial"
            ),
        },
        {
            "id": 4,
            "mechanism": "脑区投射差异：VS 亚群相关性高于 VTA 整体（Amo et al. Fig. 5）",
            "pass": bool(il["vs_r_mean"] >= il["vta_r_mean"] and rp["vs_r_mean"] >= rp["vta_r_mean"]),
            "evidence": (
                f"初次学习 r_VS={il['vs_r_mean']:.3f} vs r_VTA={il['vta_r_mean']:.3f} | "
                f"反转学习 r_VS={rp['vs_r_mean']:.3f} vs r_VTA={rp['vta_r_mean']:.3f}"
            ),
        },
        {
            "id": 5,
            "mechanism": "双向反转学习：零手动提速下自发加速 + 负向惩罚谷值前移（Amo et al. Fig. 3-4）",
            "pass": bool(rp["vs_beta_mean"] > il["vs_beta_mean"] and rn["vs_trough_beta_mean"] > 10.0 and rp["peak_volatility_mean"] > 0.5),
            "evidence": (
                f"正向反转(无->水) beta = {rp['vs_beta_mean']:.2f} > 初次 {il['vs_beta_mean']:.2f} ms/trial "
                f"(LC-NE 峰值 u = {rp['peak_volatility_mean']:.2f} -> 末期 {rp['end_volatility_mean']:.2f}) | "
                f"负向反转(水->吹气) 谷值前移 beta = {rn['vs_trough_beta_mean']:.2f} ms/trial (r = {rn['vs_trough_r_mean']:.3f})"
            ),
        },
        {
            "id": 6,
            "mechanism": "分布式奖赏编码与风险区分（含 +-200ms 延迟抖动，Dabney et al. 2020）",
            "pass": bool(ds["tau_optimism_spearman_rho_mean"] > 0.90 and ds["risk_to_safe_std_ratio_mean"] > 2.0 and ds["tau_risky_mse_mean"] < 0.005),
            "evidence": (
                f"沿乐观因子 tau 单调相关性 Spearman rho = {ds['tau_optimism_spearman_rho_mean']:.3f} | "
                f"高风险/安全跨头离散度比 = {ds['risk_to_safe_std_ratio_mean']:.2f}x "
                f"(同质网络 = {ds['homo_risky_std_mean']:.3f}) | 均值 MSE = {ds['tau_risky_mse_mean']:.4f}"
            ),
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Dopamine TD v3: Biological Dopamine Mechanism Simulation")
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_seed = int(cfg["seed"])
    n_seeds = int(cfg["num_seeds"])
    tasks = [(cfg, base_seed + i, i == 0) for i in range(n_seeds)]

    t0 = time.time()
    print(f"正在运行 Dopamine TD v3 多巴胺机制模拟（{n_seeds} 个独立随机种子，workers={args.workers}）...")

    if args.workers <= 1:
        outputs = [simulate_one_seed(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(simulate_one_seed, tasks))

    seed_metrics = [o[0] for o in outputs]
    exemplar = outputs[0][1]

    aggregate = {
        "num_seeds": n_seeds,
        "rnn": _agg_section(seed_metrics, "rnn"),
        "initial_learning": _agg_section(seed_metrics, "initial_learning"),
        "reversal_positive": _agg_section(seed_metrics, "reversal_positive"),
        "reversal_negative": _agg_section(seed_metrics, "reversal_negative"),
        "distributional": _agg_section(seed_metrics, "distributional"),
    }
    checklist = build_mechanism_checklist(aggregate)

    report = {
        "summary_verdict": f"{sum(c['pass'] for c in checklist)}/{len(checklist)} 项核心多巴胺生理机制复现通过",
        "mechanism_checklist": checklist,
        "aggregate_stats": aggregate,
    }
    report_path = os.path.join(args.out, "dopamine_evaluation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_all_neuroscience_figures(exemplar, aggregate, cfg, args.out)
    elapsed = time.time() - t0

    print(f"\n模拟完成（耗时 {elapsed:.1f} 秒）！多巴胺机制拟真度评估结果（{report['summary_verdict']}）：\n")
    for item in checklist:
        tag = "[PASS]" if item["pass"] else "[WARN]"
        print(f"  {tag} {item['id']}. {item['mechanism']}")
        print(f"         -> {item['evidence']}")
    print(f"\n最终评估报告与 4 张神经科学结果图已保存至：{os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
