# 融合电化学极化对齐与不确定性量化的锂离子电池跨工况早期寿命预测

[下载论文 PDF（A4，11 页）](https://raw.githubusercontent.com/Voss0919/battery-early-life-uq-paper/main/battery-early-life-uq-paper.pdf)

[实验复现步骤](#实验复现)

**Early-life prediction of lithium-ion batteries across operating conditions with electrochemical polarization alignment and uncertainty quantification**

*研究稿 · 2026 年 12 月 · 未经同行评审*

## 摘要

锂离子电池的早期放电曲线同时受退化、放电倍率和截止电压影响，基于单一工况训练的寿命预测模型容易产生跨域系统偏差。本文基于 CALCE 和 NASA PCoE 的 16 只电芯及 16,565 个有效放电循环，以持续三圈低于容量阈值作为寿命终点，采用早期 30 或 50 圈提取放电曲线特征。在 21 个整电芯外层折中，对比纯数据基线、额定容量归一化、基于 PyBaMM 的极化对齐及容量回升鲁棒特征，并评估标准与域偏移感知的 Jackknife+ 区间。极化对齐将跨倍率平均放电电压的一阶 Wasserstein 距离由 103.93 mV 降至 15.17 mV。完整模型相较内层选模的纯数据基线，在 CALCE 留一验证中的平均绝对误差由 79.13 圈降至 51.86 圈，在七组协议中改善四组。加入极化偏移后，同候选族消融的七组误差均下降，随后加入鲁棒斜率和回升频次仅改善两组。95% 标称水平的正式有限样本秩在全部 41 条测试实例上产生无界区间。经验有限区间中，距离缩放未改善两个主要外推场景的覆盖率。结果支持将极化对齐用于缓解特定特征漂移，并表明可靠的跨域寿命区间还需要目标域电芯及充分的校准样本。

**关键词**　锂离子电池 · 剩余寿命 · 跨工况预测 · 增量容量 · 电化学极化 · Jackknife+

## Abstract

Early discharge curves encode both degradation and operating conditions, introducing systematic bias when battery-life predictors are transferred across domains. We studied 16 cells from CALCE and NASA PCoE using 16,565 retained discharge cycles, a sustained three-cycle end-of-life definition, and early observation windows of 30 or 50 cycles. Whole-cell nested validation across 21 outer folds compared data-driven baselines, rated-scale normalization, PyBaMM-based polarization alignment, and regeneration-aware features. Polarization alignment reduced the cross-rate Wasserstein distance of mean discharge voltage from 103.93 to 15.17 mV. The full model reduced CALCE leave-one-cell-out MAE from 79.13 to 51.86 cycles and improved four of seven evaluation groups. Formal 95% Jackknife+ ranks yielded unbounded intervals in all 41 evaluation instances. Distance adaptation did not improve empirical coverage in the two principal extrapolation cases. The findings support polarization alignment for reducing specific feature shifts and identify limits to interval calibration with few cells and unobserved target-domain outcomes.

## 1. 引言

基于前期放电曲线差异的统计量可以预报长周期寿命 [1]。跨工况时，倍率和截止电压也改变放电曲线及其积分、微分特征。同一统计量因此可能同时响应健康状态和试验设定。本文检验三个问题：参考电化学模型能否缩小实测电压特征漂移，物理特征对齐能否降低留出工况的预测误差，以及仅依赖特征距离能否校准外推区间。对齐、点预测和区间覆盖分别评估，所有结果在整电芯留出的外层测试集上计分。

## 2. 数据与方法

### 2.1 数据、清洗和寿命标签

| 数据来源 | 电芯 | 额定容量 | 放电工况 | EOL 阈值 | 观察末圈 |
| --- | --- | ---: | --- | ---: | ---: |
| CALCE CS2 [2–5] | CS2_33–38 | 1.10 Ah | 33/34 为 0.5C，其余为 1C | 0.88 Ah | 50 |
| CALCE CX2 [2–5] | CX2_33–38 | 1.35 Ah | 33/35 为 0.5C，其余为 1C | 1.08 Ah | 50 |
| NASA FY08Q4 [6] | B0005、B0006、B0007、B0018 | 2.00 Ah | 2 A、24 °C，截止分别为 2.7、2.5、2.2、2.5 V | 1.50 Ah | 30 |

依据原始放电电流判定倍率。CX2_16 的混合电流记录未纳入主样本，CX2_33 使用 Arbin 记录。处理合计去除重复导出的 100 圈、无持续放电的 83 圈及未达到截止电压容差的 40 圈，另剔除 CX2_37 的单个 −5.946 A 电流毛刺。有效放电末端须达到对应截止电压加 0.05 V 的容差。保留真实容量回升点，相邻保留圈回升严格超过额定容量的 0.5% 或 1.0% 分别识别出 1,638 或 843 次事件。

EOL 为连续三个保留循环的放电容量均低于阈值的首圈编号。剩余寿命定义为 EOL 减观察末圈，单位为圈。CALCE 与 NASA 的最早持续 EOL 分别为第 524 圈和第 74 圈。NASA 使用档案内按 2.7 V 口径记录的容量标签，实际截止电压仍用于定义工况。B0007 最低记录容量为 1.400455 Ah，采用 1.40 Ah 阈值时将右删失，其在本文阈值下的 EOL 为 126 圈。NASA 的 75% 阈值是本样本的回顾性分析选择。

![清洗后的四组放电容量轨迹](figures/cleaned_capacity_comparison.png)

**图 1.** 清洗后的放电容量轨迹及代表性容量回升。CX2 同一面板内区分两个实测倍率。

### 2.2 早期曲线特征和极化校准

在统一的 2.7–3.9 V 网格上以 5 mV 间隔插值容量曲线。特征涵盖早期容量斜率、窗口内首末放电的容量差分布、放电能量、平均电压和增量容量主峰。增量容量用三阶 Savitzky–Golay 滤波和微分得到 [7]。11、21、31 点窗口的高频噪声代理抑制率分别为 70.9%、80.9% 和 84.9%，峰高削弱分别约 0.6%、2.5% 和 5.1%。以 21 点为主要口径，以 11 点进行稳健性核查。

使用 PyBaMM 26.11.0.1、IDAKLU、带电解液的单粒子模型（SPMe）和 OKane2022 参数 [8,9]。溶剂扩散限制型固体电解质界面膜（SEI）生长消耗活性锂，由模型记录锂库存损失。保持等温，CALCE 对照采用 25 °C 仿真设定，NASA 对照采用 24 °C。每个场景仿真 60 圈，单场景耗时 18.76–22.52 s。取首圈平均放电电压相对同体系参考场景的差值作为固定偏移量。倍率对照以 0.5C 为参考，截止电压对照以 2.7 V 为参考。实测平均放电电压和 IC 峰位减去该偏移量。仿真容量衰减和锂库存损失只用于机理诊断。

额定容量归一化按特征量纲执行，例如容量差方差以额定容量平方作分母，能量以额定容量与 4.2 V 的乘积作分母。对早期容量斜率，完整模型排除显著容量回升的跳变点后拟合 Theil–Sen 斜率，同时保留回升频次作为单独特征。容量曲线及寿命标签保留原有回升点。

![典型电芯 SG 窗口敏感性](figures/ic_filter_sensitivity.png)

**图 2.** 典型 CALCE 和 NASA 电芯的 IC 曲线滤波敏感性。

### 2.3 整电芯验证与消融

外层共 21 折，分为 CALCE 留一 12 折、NASA 留一 4 折、倍率双向各一折、规格双向各一折，以及三颗 NASA 电芯训练至 B0007 的截止电压留出测试一折。共计 41 条测试实例，同一电芯可在不同协议重复出现。缺失填补、标准化、模型和超参数选择均在外层训练池内完成。内层按电芯留一，以 MAE 选模，最后用全部外层训练电芯重训。随机种子为 42。

M0 从 ElasticNet 原尺度及对数版本、RBF-SVR、ExtraTrees、轻量残差 MLP 中进行内层选模。C0 将候选限制为 Ridge 和 RBF-SVR 的原尺度与对数目标版本，保持原始特征。M1 在 C0 上加入额定归一，M2 加入极化偏移，M3 加入 Theil–Sen 斜率和回升频次。M3-SG11 重用匹配的早期 SG11 特征并独立做内层选参。以 MAE、RMSE、MAPE 及 Bias 报告误差。Bias 为预测减实际的均值，负值表示低估。Wasserstein 漂移诊断使用一阶距离，电压以 mV 报告，尺度特征同时比较按训练域标准差归一化的距离。

### 2.4 预测区间及有限样本秩

方法 A 使用 M3 候选族的 Jackknife+，以训练池逐芯留一残差和对应的测试预测形成两侧候选边界 [10]。方法 B 将留一残差按标准化特征空间至训练中心的距离缩放，再按测试点的距离恢复边界尺度。距离尺度在训练子集拟合，缩放系数由外层训练池内再次逐芯留一选择，以两档经验 Winkler 分数均值为准。该方法的距离因子是启发式，未使用协变量密度比。加权保形预测在协变量偏移下的保证另有前提 [11]。

设校准池有 n 只电芯，标称水平为 1−α。上侧秩为 ceil((n+1)(1−α))，越出样本支持时报告无界区间，下界按 RUL 非负截为零。标准 Jackknife+ 在可交换性下的通用最坏覆盖下界为 1−2α。名义 95% 的秩要得到有限边界至少需要 19 只校准电芯。若按最坏界倒推 95% 保证，则 α≤0.025，对应有限秩至少 39 只。两者均不解决跨域可交换性问题。

PICP 为真实值落入闭区间的比例。PINAW 为区间宽度除以该外层训练池 RUL 极差后取均值。Winkler 分数对未覆盖观测加上 2/α 倍的超界距离。另报告插值经验分位数的有限区间作为敏感性诊断。方法 B 对每个留一模型使用半宽 rᵢ(1+γdₓ)/(1+γdᵢ)，其中 rᵢ 为留一残差绝对值，dₓ 和 dᵢ 分别为测试点和留出训练点到该拟合子集的距离。距离用加尺度下限的训练标准差标准化，将标准化坐标截至 ±5 后计算均方根。γ 在 0、0.1、0.25、0.5、1 和 2 中选择。

## 3. 结果

### 3.1 极化趋势与特征漂移

| 工况变化 | 仿真首圈平均电压变化（mV） | 实测首圈平均电压变化（mV） |
| --- | ---: | ---: |
| CALCE 0.5C → 1C | −99.30 | −90.27 |
| NASA 2.7 → 2.5 V | −10.65 | −9.32 |
| NASA 2.5 → 2.2 V | −15.23 | −0.34 |

前两组电压变化方向一致且量级接近，最深截止电压的实测响应明显弱于仿真。纯等温 SEI 的衰减斜率未复现实测倍率趋势。模型参数、热响应、颗粒开裂和活性材料损失均可能影响这种差异，本实验无法分离其贡献。倍率间平均放电电压 Wasserstein 距离从 103.93 mV 降至 15.17 mV，规格间绝对距离保持 55.42 mV。额定归一使跨规格能量及 IC 峰面积的主要标准化漂移降低约 81%–85%。

![极化仿真与实测对照](figures/pybamm_mechanism_validation.png)

**图 3.** 仿真与实测工况响应，包括电压偏移及容量斜率诊断。

### 3.2 消融与滤波稳健性

| 评估组 | 测试实例 | M0 | C0 | M1 | M2 | M3 | M3-SG11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CALCE 留一 | 12 | 79.13 | 73.66 | 57.08 | 57.00 | 51.86 | 50.41 |
| NASA 留一 | 4 | 20.22 | 15.03 | 15.03 | 8.17 | 16.69 | 19.47 |
| 1C → 0.5C | 4 | 100.70 | 107.87 | 107.57 | 106.91 | 107.58 | 107.54 |
| 0.5C → 1C | 8 | 46.66 | 46.58 | 50.36 | 37.35 | 41.28 | 42.10 |
| CS2 → CX2 | 6 | 140.11 | 179.54 | 158.48 | 154.82 | 151.94 | 173.07 |
| CX2 → CS2 | 6 | 113.40 | 85.05 | 87.37 | 84.08 | 85.75 | 85.88 |
| 2.7/2.5 V → B0007 | 1 | 24.10 | 23.76 | 23.76 | 8.21 | 42.00 | 41.67 |

**表 2.** MAE，单位为圈。完整 [四项指标及分组表](tables/ablation_summary.md)。

额定归一相对同候选族 C0 改善三组，跨规格两个方向的效果不同。加入极化对齐后，七组 MAE 均下降 0.08–15.56 圈。鲁棒斜率和回升频次作为联合组件仅改善两组，使 B0007 的误差增加 33.79 圈。M3 对 M0 的改进方向在 SG11 和 SG21 下七组均一致，但 CS2→CX2 的 SG11 误差增加 21.13 圈。上述变化属于固定消融顺序下的描述性结果，受同一电芯重复评估及小样本影响。

带排序惩罚的残差 MLP 在 1C→0.5C 的 MAE 达到 253.41 圈，且在对退化速率作局部扰动的 41 个测试实例中，22 个仍呈正向响应。该诊断表明软约束对局部单调性的约束能力有限，故区间实验使用 M3 的正则回归候选族。

![消融和 SG11 稳健性](figures/ablation_study.png)

**图 4.** 各评估组的递增组件消融和 SG11 稳健性对比。

### 3.3 区间覆盖与目标外推

正式有限样本秩在标称 90% 时产生 12/41 条有限区间，95% 时为 0/41。无界区间的完整覆盖不能提供有用的寿命上界。采用经验插值的有限区间时，结果如下。

| 评估组 | 90% 覆盖 A → B | 90% Winkler A → B（圈） |
| --- | --- | --- |
| CALCE 留一 | 10/12 → 10/12 | 见补充表 |
| NASA 留一 | 3/4 → 3/4 | 见补充表 |
| CS2 → CX2 | 3/6 → 3/6 | 949.5 → 949.5 |
| 截止电压留出 B0007 | 0/1 → 0/1 | 275.4 → 343.7 |

完整七组、两档标称水平的覆盖和宽度指标见 [区间指标补充表](tables/uq_metrics.csv)。CS2→CX2 的三个漏覆盖实例均落在区间上方，训练内选择的距离缩放系数为零。B0007 的真实 RUL 为 96 圈，高于训练电芯范围 44–69 圈。其经验 90% 区间由 [6.82, 86.20] 收窄至 [8.62, 82.51]，漏覆盖加重。仅使用标准化特征距离无法识别这种目标外推风险。单电芯测试的覆盖只能取 0 或 1。

![早期剩余寿命与预测区间](figures/uq_intervals_comparison.png)

**图 5.** 电芯真实 RUL、点预测及 90% 区间对比。有限经验区间用于诊断，正式秩对应的无界区间单独报告。

## 4. 讨论与局限性

第一，电压对齐减少了某些方向的可观测漂移，但跨规格仍存在低估，且深截止电压仅由一只电芯代表。工况、规格及个体效应无法充分区分。第二，仿真参数来自参考电芯，温度、接触电阻及缺失老化路径可能影响对齐幅度。第三，剩余寿命结果依赖数据源的容量记录口径和持续阈值，NASA 的 75% 结论应在按预先规定阈值采集的独立样本中检验。第四，距离缩放只使用特征，无法直接识别目标关系变化，且校准电芯数过少。后续应引入更多独立电芯覆盖不同批次和工况，预先登记阈值与留域划分，保留独立目标域校准集，并在有删失的样本上采用适当的寿命估计方法。

## 5. 结论

固定的参考极化偏移可显著缩小跨倍率电压特征差异，其消融结果在本数据的七个协议中均降低了 MAE。完整模型对多组协议有益，稳健容量特征仍可能加重单芯外推误差。样本秩不足与外推低估是区间预测的主要障碍，距离自适应未在主要留域场景中改善覆盖。

## 数据与复现

原始数据由 CALCE 与 NASA PCoE 提供，电芯和来源见 [数据入库与核验](tables/data-acquisition.md)。公开稿附 [固定切分配置](tables/split_protocol.json)、[消融指标](tables/ablation_metrics.csv) 和 [区间指标](tables/uq_metrics.csv)。实验环境为 Windows、Python 3.11.9、PyBaMM 26.11.0.1，PyTorch 在 RTX 4060 CUDA 环境完成验证。独立统计单位为电芯。

## 实验复现

复跑环境为 Windows x64、CPython 3.11.9 x64 和 `uv`。仓库提供带 SHA-256 的[依赖锁](requirements-lock.txt)和[固定切分协议](experiments/split_protocol.json)。锁定版本包括 PyTorch 2.13.0+cu130 和 PyBaMM 26.11.0.1。论文建模脚本使用 CPU，仍需满足锁定 PyTorch wheel 的 Windows 运行依赖。

**1. 克隆仓库。** 在 PowerShell 中运行。

```powershell
git clone https://github.com/Voss0919/battery-early-life-uq-paper.git
Set-Location battery-early-life-uq-paper
```

**2. 在本地准备实测数据。** 按[数据来源与下载清单](tables/data-acquisition.md)获取。仓库中的校验清单用于核对下载文件。

| 数据 | 需要的本地文件 | 相对仓库根目录的放置位置 |
| --- | --- | --- |
| NASA FY08Q4 | B0005、B0006、B0007、B0018 的 `.mat`，以及随附 `README.txt` | `data/raw/nasa_pcoe/extracted/fy08q4/` |
| CALCE CS2 | 官方 `CS2_33.zip` 至 `CS2_38.zip` 解包文件 | `data/raw/calce/cs2/extracted/CS2_编号/` |
| CALCE CX2 | 官方 `CX2_33.zip` 至 `CX2_38.zip` 解包文件 | `data/raw/calce/cx2/extracted/CX2_编号/` |

解包时保留 ZIP 内部层级。CALCE ZIP 如放在同系列的 `archives/` 下，脚本会将其 SHA-256 与 [CALCE 入库清单](tables/calce-ingest.json)比对。脚本也会校验 5 份 [NASA 入库文件](tables/nasa-ingest.json)。如需重做包含排除电芯的原始工况盘点，另准备 `CX2_16` 并在复跑时加 `-AuditRaw`。

**3. 一键复跑。** 数据就位后，在仓库根目录运行。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1
```

脚本创建或复用 `.venv`，按锁文件安装依赖，然后依次执行原始数据清洗、早期特征与 SG11/SG21 分析、PyBaMM 机理仿真、数据基线、物理对齐模型、保形区间及消融。已有按此锁文件安装的 Python 环境时，可传入 `-Python <python.exe 路径>` 复用该环境。

生成的指标及逐电芯结果写入 `experiments/`，图表写入 `paper/`，汇总写入 `reports/`。可将 `experiments/ablation_metrics.csv` 和 `experiments/uq_metrics.csv` 与仓库的 [归档消融指标](tables/ablation_metrics.csv)及[归档区间指标](tables/uq_metrics.csv)对照。原始数据、派生数据和会话轨迹保存在本地。

## 参考文献

1. Severson KA, et al. Data-driven prediction of battery cycle life before capacity degradation. *Nature Energy*, 4, 383–391, 2019. [DOI](https://doi.org/10.1038/s41560-019-0356-8)
2. University of Maryland CALCE. Battery Research Data, CS2 and CX2. [数据目录](https://calce.umd.edu/data)
3. He W, Williard N, Osterman M, Pecht M. Prognostics of lithium-ion batteries based on Dempster–Shafer theory and the Bayesian Monte Carlo method. *Journal of Power Sources*, 196, 10314–10321, 2011. [DOI](https://doi.org/10.1016/j.jpowsour.2011.08.040)
4. Xing Y, Ma E, Tsui KL, Pecht M. An ensemble model for predicting the remaining useful performance of lithium-ion batteries. *Microelectronics Reliability*, 53, 811–820, 2013. [DOI](https://doi.org/10.1016/j.microrel.2012.12.003)
5. Williard N, He W, Osterman M, Pecht M. Comparative analysis of features for determining state of health in lithium-ion batteries. *International Journal of Prognostics and Health Management*, 4(1), 2013. [DOI](https://doi.org/10.36001/ijphm.2013.v4i1.1437)
6. NASA Ames Prognostics Center of Excellence. Battery Data Set, FY08Q4. [数据目录](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
7. Dubarry M, Anseán D. Best practices for incremental capacity analysis. *Frontiers in Energy Research*, 10, 1023555, 2022. [DOI](https://doi.org/10.3389/fenrg.2022.1023555)
8. Sulzer V, Marquis SG, Timms R, Robinson M, Chapman SJ. Python Battery Mathematical Modelling (PyBaMM). *Journal of Open Research Software*, 9, 14, 2021. [DOI](https://doi.org/10.5334/jors.309)
9. O’Kane SEJ, et al. Lithium-ion battery degradation: how to model it. *Physical Chemistry Chemical Physics*, 24, 7909–7922, 2022. [预印本](https://arxiv.org/abs/2112.02037)
10. Barber RF, Candès EJ, Ramdas A, Tibshirani RJ. Predictive inference with the jackknife+. *The Annals of Statistics*, 49, 486–507, 2021. [DOI](https://doi.org/10.1214/20-AOS1965)
11. Tibshirani RJ, Barber RF, Candès EJ, Ramdas A. Conformal prediction under covariate shift. *NeurIPS*, 2019. [论文](https://arxiv.org/abs/1904.06019)
