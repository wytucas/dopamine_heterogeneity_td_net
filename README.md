# Multi-Head Distributional Recurrent TD Network: 模拟中脑多巴胺“单神经元异质性”与时间差分误差偏移

本项目是一个基于 PyTorch 构建的计算神经科学人工神经网络（ANN）代码仓库，旨在从机制层面模拟并解释 **Amo et al. (2022, *Nature Neuroscience*)**《*A gradual temporal shift of dopamine responses mirrors the progression of temporal difference error in machine learning*》一文中所揭示的核心神经科学现象，特别是**中脑腹侧被盖区（VTA）多巴胺神经元在时间差分（TD）学习中的“单神经元异质性（single-neuron heterogeneity）”**及其与腹侧纹状体（VS）群体信号的联系。

---

## 一、 神经科学背景与核心研究问题

### 1. 强化学习中的 TD 误差与大脑多巴胺系统
在计算神经科学中，中脑多巴胺神经元的瞬时（phasic）发放被广泛认为编码了**奖赏预测误差（Reward Prediction Error, RPE）**，即实际获得的奖赏与预期奖赏之间的差值。机器学习中的**时间差分（Temporal Difference, TD）学习算法**能够精确解释多巴胺神经元在条件反射中的反应：

$$\delta(t) = r_t + \gamma V(S_t) - V(S_{t-1})$$

经典 TD 算法做出了一个极具辨识度的核心预测——**渐进时间偏移（gradual temporal shift）**：当动物学习将“线索（Cue）”与延迟数秒后出现的“奖赏（Reward）”关联起来时，由于价值更新沿着线索与奖赏之间的多个中间状态逐步向回传播（bootstrapping），TD 误差信号的峰值时间应当随着训练试次（trial）的增加，**从奖赏时刻逐渐向线索起始时刻倒退偏移**。这与过去许多研究仅观察到的“相对幅度偏移（amplitude shift，即奖赏反应减小、线索反应增大）”存在本质区别。

### 2. Amo et al. (2022) 的突破性发现与“单神经元异质性”难题
Amo 等人通过延长气味线索（1 秒）与水奖赏之间的延迟时间（2 秒），结合光纤光度法（GCaMP / GRAB_DA2m）与深脑双光子钙成像技术，在小鼠大脑中首次系统地证实了多巴胺信号的渐进时间偏移，并揭示了以下关键现象：

1. **多范式下的正向与负向时间偏移**：无论是未经训练小鼠的**初次关联学习**，还是训练有素小鼠的**反转学习**（无结果 → 奖赏、吹气惩罚 → 奖赏），多巴胺兴奋性峰值均呈现从奖赏向线索的渐进前移；当奖赏反转为惩罚时，多巴胺的抑制性谷值（负向 TD 误差）同样出现渐进时间前移。
2. **单神经元水平的显著异质性（本项目核心模拟目标）**：通过 GRIN 透镜对 VTA 单个多巴胺神经元进行双光子成像发现，时间偏移并非仅由不同延迟偏好的细胞拼凑出的“群体假象”，**绝大多数单个多巴胺神经元自身就会发生时间偏移**；但不同神经元之间的**偏移速度（斜率 $\beta$）、偏移幅度与相关性存在显著差异**。
3. **脑区投射差异（VS vs. VTA）**：同时记录 VTA 胞体与 VS 轴突发现，VS 多巴胺群体信号的时间偏移相关性显著高于整个 VTA 群体，提示 VTA 内部包含投射目标和学习策略各异的亚群。
4. **慢速光学传感器的卷积放大效应**：通过计算模拟表明，GCaMP 等慢动力学钙指示剂相当于对原始神经放电信号施加了低通卷积滤波，这种时间积分效应反而放大了 TD 学习过程中原本微弱的移动波峰，使其更容易被实验观测到。

### 3. 本项目要解决的建模问题
原论文仅采用了最基础的离散线性表格模型（Complete Serial Compound, CSC）演示单标量 TD 误差，并在讨论中明确指出了两个尚未被神经网络建模解答的关键问题：
* **连续神经状态表征**：大脑在线索与奖赏的延迟期内并非依赖人为划分的离散状态，而是依赖连续的循环神经动力学（recurrent dynamics）或时间细胞（time cells）。
* **单神经元异质性的计算起源与功能意义**：为何同一脑区（VTA）内的不同多巴胺神经元会表现出迥异的时间偏移速度？这种异质性是否与**分布式强化学习（Distributional RL, Dabney et al., *Nature* 2020）**中的乐观/悲观非对称学习率、多时间尺度折扣因子与资格迹衰减有关？

为此，本项目设计并实现了 **Multi-Head Distributional Recurrent TD Network（多头分布式循环 TD 神经网络）**，在统一框架下复现上述全部神经科学实验现象，并通过消融实验验证异质性网络在面对双峰概率奖赏与时间抖动不确定性时的分布式价值编码优势。

---

## 二、 模型架构与实现机制

```
原始感官流 obs(t) [气味线索(1s) + 延迟(2s) + 奖赏事件]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  1. CorticoStriatalTemporalEncoder (上游连续时间表征模块)  │
│  - 漏积分循环神经网络 (Leaky-Integrator RNN) 维持气味记忆   │
│  - 连续高斯时间细胞基 (Time Cells) 编码线索后流逝时间       │
│  - 气味记忆与时间细胞乘性绑定 -> 连续高维状态特征 phi(t)    │
└──────────────────────────────────────────────────────────┘
        │  phi(t) ∈ R^D
        ▼
┌──────────────────────────────────────────────────────────┐
│  2. MultiHeadDistributionalTDNet (K=36 多头多巴胺价值层)  │
│  - 每个头 k 独立估计状态价值: V_k(t) = w_k^T phi(t)       │
│  - 计算单神经元 TD 误差: delta_k(t) = r_t + γ_k V_k(t) - V_k(t-1)
│  - 异质性生物物理参数:                                     │
│      * 时间折扣因子 γ_k ∈ [0.95, 0.99]                    │
│      * 资格迹衰减系数 λ_k ∈ [0.00, 0.72]                  │
│      * 乐观/悲观非对称学习率 α_k+, α_k- (τ_k ∈ [0.2, 0.8]) │
│  - 亚群划分: 前 40% 模拟经典 VS 投射亚群，全部模拟 VTA 群体 │
└──────────────────────────────────────────────────────────┘
        │  原始单神经元 TD 误差 delta_k(t)
        ▼
┌──────────────────────────────────────────────────────────┐
│  3. GCaMP / GRAB_DA2m 慢速荧光卷积滤波 (gcamp_filter.py)  │
│  - 双指数钙动力学核卷积，模拟光纤光度法与双光子成像信号      │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  4. Amo et al. 神经统计分析流水线 (analysis.py)           │
│  - 峰值/谷值时间检测 (s before water)                     │
│  - 线性回归斜率 β (ms/trial) 与 Pearson r                 │
│  - Early(0-1s) vs. Late(2-3s) 反应对比 & 活动重心 (CoM)    │
│  - 3-trial 随机抽样单调性检验 (Monotonic Shift Test)      │
└──────────────────────────────────────────────────────────┘
```

---

## 三、 代码仓库结构

```text
dopamine_heterogeneity_td_net/
├── README.md                          # 本文档：神经科学背景、架构说明、配置与复现指南
├── requirements.txt                   # Python 依赖包列表
├── configs/
│   └── default_config.json            # 实验范式、神经网络异质性参数、GCaMP 核及分析配置
├── src/
│   ├── __init__.py
│   ├── env.py                         # 经典嗅觉条件反射与反转学习环境（支持概率/双峰/时间抖动奖赏）
│   ├── model.py                       # 多头分布式循环 TD 神经网络 (PyTorch)
│   ├── gcamp_filter.py                # GCaMP / GRAB_DA2m 慢动力学卷积核
│   ├── analysis.py                    # 严格对齐 Amo et al. (2022) 的定量统计指标
│   └── visualize.py                   # 论文级可视化绘图模块
├── train_and_evaluate.py              # 主实验脚本：初次学习、反转学习与单神经元异质性分析
├── run_ablation_uncertainty.py        # 消融实验脚本：同质 vs. 异质网络在不确定奖赏下的对比
└── results/                           # 运行后自动生成的统计指标 JSON 与可视化图像
```

---

## 四、 环境配置

建议使用 Python 3.9+（支持 CPU 直接运行，无需 GPU，单次完整实验耗时约 5–10 秒）。

### 1. 创建虚拟环境并安装依赖
```bash
# 方式一：使用 conda
conda create -n da_td_net python=3.10 -y
conda activate da_td_net
pip install -r requirements.txt

# 方式二：直接使用 venv
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 核心配置说明 (`configs/default_config.json`)

| 配置分组 | 关键参数 | 默认值 | 神经科学含义 |
| :--- | :--- | :--- | :--- |
| `task` | `pre_cue_duration` / `cue_duration` / `delay_duration` | `0.5` / `1.0` / `2.0` s | 线索前基线、气味呈现 1 秒与延迟期 2 秒（对齐 Amo et al.） |
| `task` | `initial_learning_trials` / `reversal_trials` | `180` / `80` | 初次学习与反转学习试次数 |
| `model` | `num_heads` | `36` | 并行多巴胺神经元头数（对齐原论文双光子成像的 35–36 个细胞） |
| `model` | `gamma_range` | `[0.95, 0.99]` | 单神经元异质性时间折扣因子范围 |
| `model` | `lambda_range` | `[0.0, 0.72]` | 资格迹衰减范围（控制快/慢时间偏移速度） |
| `model` | `asymmetry_range` | `[0.20, 0.80]` | 乐观/悲观因子 $\tau_k = \alpha_k^+ / (\alpha_k^+ + \alpha_k^-)$ |
| `model` | `vs_canonical_fraction` | `0.4` | 经典 VS 投射亚群在 VTA 总群体中的占比 |
| `gcamp` | `tau_rise` / `tau_decay` | `0.12` / `0.65` s | GCaMP 慢速钙荧光传感器的上升与衰减时间常数 |

---

## 五、 复现方法与预期输出

### 步骤 1：运行主实验（初次学习 + 反转学习 + 单神经元异质性）
```bash
python3 train_and_evaluate.py --config configs/default_config.json --out_dir results
```

**预期终端输出与复现的神经科学现象**：
* **实验 1（初次关联学习）**：
  * VS 群体与 VTA 群体均出现高度显著的渐进时间偏移（$p < 10^{-40}$），且 VS 相关性高于 VTA（$r_{\text{VS}} \approx 0.93 > r_{\text{VTA}} \approx 0.90$）。
  * 学习前 1/3 阶段，延迟后期（2–3 s）反应显著高于早期（0–1 s），活动重心偏向奖赏侧（$< 1.5\text{ s before water}$），且单调性检验显著高于随机对照，排除纯幅度偏移假说。
* **实验 2（反转学习）**：
  * **无结果 → 奖赏**：时间偏移速度明显快于初次学习（$\beta_{\text{VS}} \approx 28.9\text{ ms/trial}$），36 个单神经元呈现宽广的偏移速度分布（与原论文 Figure 5k–l 高度一致），且 VS 群体相关性明显高于 VTA 整体（$r_{\text{VS}} \approx 0.79 > r_{\text{VTA}} \approx 0.60$）。
  * **奖赏 → 吹气惩罚**：负向 TD 误差谷值同样呈现显著的时间前移（$\beta_{\text{VS}} \approx 31.3\text{ ms/trial}$）。

**生成的图表与文件**（位于 `results/` 目录）：
1. `fig1_initial_learning_raw_vs_gcamp.png`：原始 TD 误差与 GCaMP 卷积信号对比热图（对应原论文 Fig. 6）。
2. `fig2_initial_learning_single_neuron_heterogeneity.png`：初次学习下的慢/中/快偏移代表神经元、单神经元 $\beta$ 直方图、Early vs. Late 曲线及 $(\lambda, \tau)$ 参数机制散点图。
3. `fig3_reversal_nothing_to_reward_heterogeneity.png`：反转学习下的单神经元异质性全景图（对应原论文 Fig. 5）。
4. `metrics_summary.json`：所有定量回归斜率、相关系数与单神经元比例汇总。

### 步骤 2：运行不确定性消融实验（同质 vs. 异质网络）
```bash
python3 run_ablation_uncertainty.py --config configs/default_config.json --out_dir results
```

**预期结果与生成图表**：
* 在双峰奖赏（以 50% 概率给予 0.2 或 1.8）叠加延迟时间抖动（$\pm 200\text{ ms}$）的环境下，生成 `results/fig4_ablation_uncertainty_distributional.png`。
* **同质网络（Homogeneous）**所有头坍缩到单一标量均值（跨头标准差 $\text{Std} = 0.0$），丢失了奖赏分布信息；**异质分布式网络（Heterogeneous）**则沿着乐观因子 $\tau_k$ 自发编码出完整的奖赏价值分布（跨头标准差 $\text{Std} \approx 0.50$），从计算功能上解释了 VTA 多巴胺单神经元异质性的进化与算法意义。

---