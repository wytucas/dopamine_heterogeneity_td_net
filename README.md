# 多巴胺时间差分学习与单神经元异质性计算模型

## 1. 研究问题

多巴胺奖赏预测误差（reward prediction error, RPE）在关联学习中如何从奖赏时刻逐渐移向线索时刻？不同多巴胺神经元的学习动态又为什么不完全相同？本项目参考Amo等[1]和Dabney等[2]的研究，利用NumPy建立一个简化的时间差分（TD）学习模型，分别考察初次学习、反转学习和不确定奖赏下的价值编码。反转实验中的学习率调节规则受Yu和Dayan[3]启发。

文中的神经元指模型价值通道，数据来自数值模拟。

## 2. 模型

### 时间表征

模拟嗅觉踪迹条件反射：0.5 s基线、1 s气味线索、2 s延迟，随后给出结果。时间步长为0.1 s。采用160维漏积分ReLU循环网络，将感官序列编码为时间状态：

$$h_{t+1}=(1-\ell)h_t+\ell\operatorname{ReLU}(W_{in}u_t+W_{rec}h_t),\qquad \ell=\Delta t/\tau_{mem}.$$

训练使用BPTT和Adam。读出目标在结果前最后一个状态为气味身份，其余时刻为零；另加群体范数、远距离状态去相关、跨气味状态分离和稀疏约束。模型推理不接收显式时钟，但训练损失含时间结构，因此时间细胞是受这些约束学习得到的。编码器训练结束后固定，再进行TD学习。

### 多头TD学习

每个通道有独立的折扣因子 $\gamma_k$、资格迹衰减 $\lambda_k$、基础学习率 $\alpha_k$ 和非对称因子（乐观因子）$\tau_k$。状态向量为 $x_t$，价值估计为 $V_k(x_t)=w_k^\top x_t$。

$$\delta_{k,t+1}=r_{t+1}+\gamma_k V_k(x_{t+1})-V_k(x_t),\quad e_{k,t}=\gamma_k\lambda_k e_{k,t-1}+x_t.$$

$$w_k\leftarrow w_k+g_t\alpha_{k,\pm}\delta_{k,t+1}e_{k,t},\quad \alpha_{k,+}=2\alpha_k\tau_k,\quad \alpha_{k,-}=2\alpha_k(1-\tau_k).$$

计算TD误差时，当前状态和下一状态的价值均使用同一份更新前权重。结果交付后后继价值为零，资格迹在每个试次开始时清零。36个价值通道中，前14个使用较窄的参数分布模拟腹侧纹状体（VS）投射子群，全部通道作为腹侧被盖区（VTA）模型群体。VS子群由参数范围预先划分。

### 学习增益与观测信号

反转实验引入受蓝斑核去甲肾上腺素（LC-NE）启发的启发式增益 $g=1+\kappa u$。试次末根据预先估计的结果价值与实际结果的矛盾程度，扣除运行平均误差构成的阈值，更新 $u$；新增益从下一试次起作用。参数详见`config.json`和`src/model.py`。

为了比较瞬时TD误差和慢速钙信号，采用归一化因果核卷积：

$$k(t)\propto(1-e^{-t/\tau_{rise}})e^{-t/\tau_{decay}},\qquad t\ge 0.$$

分析时间窗包含线索开始、3 s结果交付时刻和结果后1 s。保留终末TD误差，补零后卷积；观测噪声不参与学习。

## 3. 实验设置

| 实验 | 训练安排 | 主要比较 |
|---|---|---|
| 初次学习 | 气味A→水奖赏，180试次 | 原始TD误差、卷积信号、群体与单通道时间前移 |
| 双向反转 | 预训练A→水、B→无结果，各100次；反转A→吹气、B→水，各120次 | 正峰与负谷、NE增益开启/关闭的配对对照 |
| 分布式价值 | 固定奖赏1.0或等概率奖赏0.2/1.8，各450次 | 非对称学习率与同质学习率；两气味使用相同±200 ms时间抖动 |

反转对照从相同的预训练权重分叉，使用相同刺激顺序和观测噪声，只关闭NE学习增益。比较初次与反转速度时统一拟合前75个试次。分布式实验使用固定高斯时间基而非训练后的RNN，以单独考察非对称学习率；关闭NE调节。最后50试次的线索价值除以相应平均折扣因子，得到近似奖赏尺度的值。非对称TD估计expectile，而非quantile。

## 4. 结果

默认种子42–51，共10次独立模拟。表中±为跨种子标准差（总体SD，ddof=0），不是置信区间。各热图和单通道曲线来自种子42；多种子汇总面板另行标注。

| 指标 | 结果 |
|---|---:|
| 活跃RNN单元（气味A） | 48.6 ± 9.5 |
| 相邻状态余弦相似度 | 0.804 ± 0.041 |
| 相隔至少10步的状态相似度 | 0.021 ± 0.011 |
| A/B跨气味状态平均相似度 | 0.015 ± 0.010 |
| 初次学习VS斜率（原始TD，前120次） | 35.74 ± 1.60 ms/trial |
| 初次学习VS斜率（钙信号，前120次） | 25.82 ± 3.96 ms/trial |
| 前/后1/3试次活动重心 | 0.32 → 2.06 s（距奖赏） |
| 单调前移三元组比例 / 乱序对照 | 0.684 / 0.094 |
| 单通道正斜率比例 | 98.1% |
| 初次学习VS / VTA相关系数 | 0.945 / 0.925 |
| 正向反转VS / VTA相关系数 | 0.784 / 0.721 |
| 初次学习VS斜率（统一前75次） | 22.82 ± 11.11 ms/trial |
| 正向反转NE开启斜率（前75次） | 32.75 ± 16.48 ms/trial |
| 正向反转NE关闭斜率（前75次） | 14.66 ± 12.78 ms/trial |
| 配对斜率差（开启−关闭） | 18.09 ± 14.27 ms/trial |
| 负向反转谷值前移斜率 | 27.89 ± 11.40 ms/trial |
| 双峰/固定奖赏跨通道离散度比 | 3.49 ± 0.12 |
| 乐观因子与双峰价值Spearman相关 | 1.000 |
| 双峰奖赏平均价值估计MSE | 0.0024 |

![初次学习](results/fig1_initial_learning_dopamine.png)

初次学习中，原始TD信号和卷积信号均出现时间前移。钙信号的峰值前移斜率低于原始信号。活动重心和乱序三元组对照也用于描述时间前移。

![单神经元异质性](results/fig2_single_neuron_heterogeneity.png)

单个通道的偏移速度存在差别。VS子群的时间前移相关性略高于VTA总体。该子群采用预设参数范围，散点图给出资格迹、非对称因子与前移斜率的关系。

![双向反转](results/fig3_reversal_positive_and_negative.png)

统一前75次拟合窗口后，NE开启分支平均前移速度较高，配对关闭对照支持该增益在模型中的作用。负向谷值同样向线索移动。不同种子之间速度波动较大。

![分布式价值](results/fig4_distributional_reward_coding.png)

固定和双峰奖赏的理论均值均为1.0，两者使用相同时间抖动。双峰条件下跨头价值离散度更高，说明该模型能表征奖赏波动的差异。固定奖赏幅度下仍存在离散度，与时间抖动及有限训练有关。MSE使用各试次跨头平均值的近似奖赏估计与理论均值比较。

各项描述性指标和预设阈值见`results/dopamine_evaluation.json`。后续可对时间状态正则项做消融，并测试不同延迟和气味下的编码效果。

## 5. 运行

Python 3.9及以上，CPU即可运行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --workers 4
```

可使用`--workers 1`单进程运行，或`--out results_custom`另存结果。默认参数及随机种子在`config.json`中，提交结果在Python 3.13.5环境下以NumPy 2.3.5、Matplotlib 3.10.8生成。不同计算环境可能有小幅数值差异。JSON保存配置、逐种子结果、汇总统计和检查清单。

```text
README.md
config.json
requirements.txt
run.py
src/          # 环境、模型、实验流程、滤波、统计和绘图
tests/       # 核心计算的回归测试
results/      # 四张图及定量JSON
```

## 参考文献

[1] Amo R, Matias S, Yamanaka A, et al. A gradual temporal shift of dopamine responses mirrors the progression of temporal difference error in machine learning. *Nature Neuroscience*, 2022, 25: 1082–1092. https://doi.org/10.1038/s41593-022-01109-2

[2] Dabney W, Kurth-Nelson Z, Uchida N, et al. A distributional code for value in dopamine-based reinforcement learning. *Nature*, 2020, 577: 671–675. https://doi.org/10.1038/s41586-019-1924-6

[3] Yu A J, Dayan P. Uncertainty, neuromodulation, and attention. *Neuron*, 2005, 46(4): 681–692. https://doi.org/10.1016/j.neuron.2005.04.026
