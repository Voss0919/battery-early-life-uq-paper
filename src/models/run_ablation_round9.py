"""Stage 9 ablation under the frozen nested whole-cell protocol."""

from pathlib import Path
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut

from run_baselines import ROOT, SEED, FEATURES, DIRECTIONS, LABELS, fold_entries, preprocess, read_inputs, summarize
from run_physics_informed import METHODS, RATE, inner_select, physics_features, predict


GROUPS = ('CALCE_LOCO','NASA_LOCO',*DIRECTIONS)
TITLES = ('CALCE LOCO','NASA LOCO',*LABELS)
VARS = ('M0','M1','M2','M3','M3-SG11','C0')


def baseline():
    result = pd.read_parquet(ROOT/'experiments/baseline_predictions.parquet')
    choice = (result[['fold','model','inner_loco_mae']].drop_duplicates()
              .sort_values(['inner_loco_mae','model']).drop_duplicates('fold'))
    return result.merge(choice[['fold','model']],on=['fold','model']).assign(model='M0')


def run_variant(name, protocol, source, x, y):
    rows = []
    idx = x.columns.get_loc(RATE) if RATE in x else 0
    for group, fold, train, test in fold_entries(protocol,source.dataset):
        start = perf_counter()
        xt, yt = x.loc[train], y.loc[train].to_numpy(dtype=float)
        aux = xt['regen_rate'].to_numpy() if 'regen_rate' in xt else np.zeros(len(train))
        inner = []
        for t,v in LeaveOneOut().split(train):
            pre = preprocess(xt.iloc[t])
            inner.append((pre.transform(xt.iloc[t]),yt[t],aux[t],pre.transform(xt.iloc[v]),yt[v]))
        # Overflowing log candidates receive infinite inner MAE and cannot win.
        with np.errstate(over='ignore'):
            score, params, _ = inner_select(METHODS[0],inner,idx)
        if not np.isfinite(score):
            raise ValueError(f'No finite inner candidate in {name}/{fold}')
        pre = preprocess(xt)
        pred = predict(params,pre.transform(xt),yt,aux,pre.transform(x.loc[test]),idx,SEED)[0]
        seconds = perf_counter()-start
        if not np.isfinite(pred).all():
            raise ValueError(f'Nonfinite forecast in {name}/{fold}')
        for cell,forecast in zip(test,pred,strict=True):
            truth = float(y.loc[cell])
            rows.append(dict(protocol=group,fold=fold,cell_id=cell,model=name,actual_rul=truth,
                             predicted_rul=float(forecast),error=float(forecast-truth),
                             train_eval_seconds=seconds,inner_loco_mae=score))
    return pd.DataFrame(rows)


def evaluate():
    p, source, raw, y = read_inputs()
    m1,m2,m3 = physics_features(source,raw,intermediate=True)
    f11 = pd.read_parquet(ROOT/p['predictors_path']).query('sg_window_points == 11').set_index('cell_id').loc[raw.index]
    assert f11.index.is_unique and f11.observation_cycles.eq(source.observation_cycles).all()
    _,_,sg11 = physics_features(f11,f11.loc[:,FEATURES],intermediate=True)
    choices = dict(M1=m1,M2=m2,M3=m3,**{'M3-SG11':sg11},C0=raw)
    predictions=[baseline(),*[run_variant(k,p,source,v,y) for k,v in choices.items()]]
    keys = ['protocol','fold','cell_id','actual_rul']
    checks = set(map(tuple,predictions[0][keys].to_numpy()))
    assert all(len(g)==41 and set(map(tuple,g[keys].to_numpy()))==checks for g in predictions)
    archived = pd.read_parquet(ROOT/'experiments/pi_predictions.parquet')
    official = archived[archived.model.eq(METHODS[0])]
    repeated = predictions[3].merge(official,on=keys,validate='one_to_one')
    assert len(repeated)==len(official)==41
    np.testing.assert_allclose(repeated.predicted_rul_x,repeated.predicted_rul_y,rtol=1e-11,atol=1e-11)
    metrics = summarize(pd.concat(predictions,ignore_index=True))
    roles = dict.fromkeys(VARS,'main')
    roles.update(C0='matched_backbone_control',**{'M3-SG11':'filter_robustness'})
    metrics.insert(2,'role',metrics.model.map(roles))
    assert len(metrics)==42
    return metrics


def pivot(metrics):
    return metrics.pivot(index='protocol',columns='model',values='mae_cycles').loc[list(GROUPS)]


def delta_table(p):
    lines=['| 协议 | C0→M1 归一化 | M1→M2 电压对齐 | M2→M3 鲁棒斜率与回升频次 | SG11−SG21 |',
           '| --- | ---: | ---: | ---: | ---: |']
    for name,r in p.iterrows():
        lines.append(f'| {name} | {r.M1-r.C0:+.2f} | {r.M2-r.M1:+.2f} | {r.M3-r.M2:+.2f} | {r["M3-SG11"]-r.M3:+.2f} |')
    return '\n'.join(lines)


def four_metrics(metrics):
    rows=['| 协议 | 配置 | 测试实例 | MAE（圈） | RMSE（圈） | MAPE | Bias（圈） |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for protocol in GROUPS:
        for variant in ('M0','M1','M2','M3','M3-SG11','C0'):
            r=metrics[metrics.protocol.eq(protocol)&metrics.model.eq(variant)].iloc[0]
            rows.append(f'| {protocol} | {variant} | {r.n_test} | {r.mae_cycles:.2f} | {r.rmse_cycles:.2f} | {r.mape_pct:.2f}% | {r.mean_bias_cycles:+.2f} |')
    return '\n'.join(rows)


def summarize_changes(p):
    steps={'额定归一':p.M1-p.C0,'极化对齐':p.M2-p.M1,'鲁棒斜率和回升频次':p.M3-p.M2}
    lines=[]
    sl=p['M3-SG11']-p.M3
    for label,d in steps.items():
        good,bad=d.idxmin(),d.idxmax()
        lines.append(f'{label}在 {int((d<-1e-8).sum())}/7 组降低 MAE。差值最小为 {good}（{d[good]:+.2f} 圈），最大为 {bad}（{d[bad]:+.2f} 圈）。')
    biggest=sl.abs().idxmax()
    stays=(np.sign(p.M3-p.M0)==np.sign(p['M3-SG11']-p.M0)).sum()
    lines.append(f'SG11 相对 SG21 的最大绝对变化为 {abs(sl[biggest]):.2f} 圈（{biggest}，{sl[biggest]:+.2f}）。相对 M0 的改善/退化方向在 {stays}/7 组保持一致。')
    return lines


def summary(metrics):
    p=pivot(metrics)
    changes='\n'.join('- '+line for line in summarize_changes(p))
    return f"""# 第 9 轮组件消融与 SG11 稳健性

固定第 4 轮 21 个整电芯外层折、目标 RUL、随机种子 {SEED} 与第 7 轮 PI-SVR/Ridge 候选网格。各折填补、标准化、模型族/参数和 raw/log 目标均在训练电芯内层 LOCO 选择。SG11 与 SG21 仅更换第 4 轮对应滤波特征；各自独立内层选参。留出的测试电芯只用于评分。极小训练子集中反变换溢出的 log 候选以非有限内层误差淘汰。

- M0 为第 6 轮按每个外层训练折的内层 MAE 选中的纯数据基线，可能选到五个版本之一。
- C0 用同一 PI-SVR/Ridge 候选族重跑第 6 轮原始 SG21 特征，用于控制模型族变化。M1 相对 C0 只增加额定归一。M0→M1 同时改变特征与候选族。
- M1 保留全部原始特征的对应项和 OLS 斜率，以额定容量及 4.2 V 归一。M2 进一步以 PyBaMM 工况偏移平移平均电压与 IC 峰位坐标。M3 将 OLS 换为排除显著回升跳变点后的 Theil–Sen 有效衰减速率，并加入早期显著回升频次。
- M3-SG11 只改变滤波窗口。M3 的 41 条留出预测通过与第 7 轮存档的逐项一致性校验。组件差值是在该顺序下的条件增量，Theil–Sen 和回升频次作为一组，未分别消融。

## 主表与补充对照

{four_metrics(metrics)}

## 组件增量与滤波敏感性

下表均为后项减前项的 MAE（圈）。负值代表误差降低。

{delta_table(p)}

{changes}
"""


def milestone(metrics):
    p=pivot(metrics)
    changes='\n'.join('- '+line for line in summarize_changes(p))
    case='0.5C_to_1C'
    return f"""# 前 9 轮阶段性科研总汇报

课题《融合电化学退化机理与不确定性量化的锂离子电池跨工况早期寿命预测方法》

阶段结论：额定容量归一和参考电芯极化偏移能缩小部分物理特征的跨域漂移。误差收益取决于迁移方向、特征口径和模型。小样本独立电芯数限制了有限区间的置信层级，单纯距离缩放未修复目标外推中的欠覆盖。

## 第 1–9 轮证据链

| 轮次 | 完成工作 | 定量证据 |
| --- | --- | --- |
| 1 | 初始化、环境诊断和数据入口检查 | Windows x64，i7-13700H、16 GB、RTX 4060 Laptop 约 8 GB。NASA 官方 ZIP 在本机返回 403，记录第三方高校存档备选。 |
| 2 | 安装、求解器验证和实测入库 | Python 3.11.9 + uv，PyTorch 2.13.0+cu130 实测 CUDA 矩阵乘法正确，PyBaMM 26.11.0.1 的默认 IDAKLU 完成 SPM 1C 放电。NASA 5 文件通过 SHA-256，CALCE 13 个官方 ZIP 通过 CRC，保留 482 个解包文件。 |
| 3 | 原始工况核查、清洗和轻量落盘 | 16 芯、16,565 圈、2,160,565 个带载点。重复导出去除 100 圈，无持续放电 83 圈、未达截止 40 圈。CX2_33/35 实测 0.5C，另外四只 CX2 为 1C；CX2_16 单列。 |
| 4 | 持续 EOL、冻结整电芯切分和早期特征 | 连续三圈低于阈值，CALCE 0.88/1.08 Ah，NASA 1.50 Ah。最早 EOL 524/74 圈；早期窗口 50/30 圈。21 折包含 16 个 LOCO 和 5 个跨域折。SG21 抑制高频代理 80.9%，中位峰位偏移 5 mV、峰高变化 −2.5%；11 点留作稳健性，显著回升 1,638 次。 |
| 5 | SPMe + 溶剂扩散受限 SEI 协议仿真 | OKane2022、IDAKLU，五工况各 60 圈，18.76–22.52 秒。CALCE 升倍率首圈平均电压差仿真/实测 −99.30/−90.27 mV，NASA 2.7→2.5 V 为 −10.65/−9.32 mV。SEI-only 容量斜率在部分对照方向相反。 |
| 6 | 四类纯数据基线、五个估计版本 | 205 条留出预测。按外层训练内层选模，CALCE LOCO MAE 79.13，0.5C→1C 46.66，CX2→CS2 113.40；CS2→CX2 全版本低估。 |
| 7 | 额定归一、极化对齐和鲁棒退化输入 | 跨倍率平均电压 Wasserstein 绝对距离 103.93→15.17 mV。PI-SVR/Ridge 对应 MAE 51.86、41.28、85.75。PI-ResMLP 在 1C→0.5C 为 253.41 圈，留出样本 22/41 仍有正偏导。 |
| 8 | 训练内嵌套 Jackknife+ 与距离缩放 | 严格秩 90% 仅 12/41 为有限区间，95% 为 0/41。有限经验 90% CS2→CX2 两法均覆盖 3/6，B0007 均 0/1，Winkler 275.4→343.7。 |
| 9 | 逐步消融与 SG11 对照 | 复核 M3 全部 41 条留出预测与第 7 轮一致，补做同模型族 C0，形成 7 组×6 配置对照。0.5C→1C MAE 的 M0/M1/M2/M3 为 {p.loc[case,'M0']:.2f}/{p.loc[case,'M1']:.2f}/{p.loc[case,'M2']:.2f}/{p.loc[case,'M3']:.2f} 圈。 |

环境依赖已锁定，含 PyArrow 26.0.1，实装 52 项。原始数据保留，后续直接读取循环和放电曲线 Parquet。RUL 为持续 EOL 清洗圈减早期窗口末圈。外层单位为电芯，内层选参、缩放、填补均仅使用外层训练电芯。 [依赖锁](../requirements-lock.txt) · [切分](../experiments/split_protocol.json) · [原始盘点](raw-conditions.md)

## 消融净增量与稳健性

{delta_table(p)}

{changes}

C0 使用同一 PI-SVR/Ridge 搜索空间和纯数据特征。M0 是第 6 轮跨模型族的内层选模历史参照。完整 MAE、RMSE、MAPE、Bias 及 SG11 结果见 [总表](../paper/tables/ablation_summary.md)。该结果描述本数据和当前加入顺序下的净变化，未作统计显著性结论。

## 可纳入论文讨论的局限性

**机理表达与小样本模型。** 5 Ah OKane2022 参考电芯按倍率与截止协议对齐，未对实测电芯的化学体系、几何与接触电阻逐只标定。等温 SEI 模型缺少倍率温升反馈、颗粒开裂和 LAM，适合提供协议级极化偏移，容量斜率和 LLI 未作为实测标签。软单调网络出现跨域大误差，且观测位置仍可能违反单调性；当前主干采用小样本更可控的 PI-SVR/Ridge。电芯数很少，部分方向只有 1 只外部测试电芯，不宜把方向差异当作普适规律。 [机理报告](pybamm-mechanism-round5.md) · [物理模型报告](physics-informed-round7.md)

**有限样本预测区间。** 当前 Jackknife+ 上侧秩为 ceil((n+1)(1−α))。当秩超过 n 时报告 [0,+∞)，避免用最大有限残差冒充保形上界。名义 95% 的该秩至少要求 19 个独立校准电芯；若用普通 Jackknife+ 的通用覆盖下界 1−2α 要求达到 95%，取 α≤0.025，有限秩至少需要 39 个。样本数达到门槛只解决秩的可用性，覆盖仍依赖适用假设，跨域可交换性未证实。经验插值仅用于诊断。 [Jackknife+ 理论](https://arxiv.org/abs/1905.02928)

**目标外推与距离缩放的阴性结果。** B0007 实际 RUL 96 圈，训练 RUL 上界 69 圈，主干点预测 54 圈。经验 90% 标准区间上界 86.20 圈，距离自适应反而降到 82.51 圈。CS2→CX2 内层选 γ=0，两档均漏掉 3/6，实际值全部在上界之外。目标超出训练范围时，即使特征距离没有相应增大，双侧尺度也不能自动纠正方向性偏差。本结果说明距离代理没有捕获本例外推风险，现有样本不足以确认没有协变量漂移或存在纯标签漂移。后续应增加同域校准电芯，预先规定外推判别和残差方向检验，保留独立外部测试。 [区间报告](uq-round8.md)

## 五张正文候选图

1. [清洗后四工况容量衰减](../paper/figures/cleaned_capacity_comparison.png)
2. [IC 滤波敏感性](../paper/figures/ic_filter_sensitivity.png)
3. [机理与实测趋势](../paper/figures/pybamm_mechanism_validation.png)
4. [标称 90% 有限经验区间](../paper/figures/uq_intervals_comparison.png)
5. [消融与滤波稳健性](../paper/figures/ablation_study.png)

目录另保留 [第 6 轮基线对比图](../paper/figures/baseline_cross_condition_errors.png) 和 [第 7 轮 PI 对比图](../paper/figures/pi_vs_baseline_comparison.png) 作补充。

## 第 10–18 轮计划

| 轮次 | 计划交付 |
| --- | --- |
| 10 | 审核扩展数据的许可证、原始文件、化学体系与充放电覆盖。候选包括 Severson 等的 124 芯、以及 228 芯 NMC/C-SiO 老化集。单独检查 2.7–3.9 V 网格可用性，跨化学体系保留为外部域。 [124 芯原论文](https://doi.org/10.1038/s41560-019-0356-8) · [228 芯原论文](https://www.nature.com/articles/s41597-024-03831-x) |
| 11 | 扩展入库、清洗与 EOL 协议对照，审计单位、完整度及跨档案重复。 |
| 12 | 冻结域/批次/电芯级外层划分，事先保留同域校准池和外部测试；逐折核算 19/39 的有效独立校准样本门槛。 |
| 13 | 比较点预测强基线、极化对齐与其他退化机理敏感性，冻结最终特征和消融顺序。 |
| 14 | 重做保形校准，引入训练内的单侧残差或外推诊断，检验覆盖、上界漏覆盖和区间宽度。 |
| 15 | 在未见域运行一次锁定评估，汇总误差、阴性结果和审计证据。 |
| 16 | 完成期刊论文初稿，写全方法、数据、消融、覆盖及局限。 |
| 17 | 按目标期刊规范统一图表、统计口径、引文、补充材料和复现流程。 |
| 18 | 整理最终提交包，核查稿件、图源、代码、依赖锁、数据可用性声明及文件清单。 |
"""


def plot(metrics,path):
    p=pivot(metrics)
    fig,(a,b)=plt.subplots(2,1,figsize=(11.5,7),sharex=True,layout='constrained')
    x=np.arange(len(p))
    for i,(name,color) in enumerate(zip(('M0','M1','M2','M3'),('#758598','#56B4E9','#009E73','#D55E00'))):
        a.bar(x+(i-1.5)*.19,p[name],width=.17,label=name,color=color)
    a.scatter(x+.285,p['M3-SG11'],facecolors='white',edgecolors='#532f63',s=43,marker='D',
              zorder=4,label='M3 · SG11')
    for ax in (a,b):
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    a.set_ylabel('MAE (cycles)')
    a.legend(ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16))
    delta=p['M3-SG11']-p.M3
    b.bar(x,delta,color=np.where(delta<=0,'#0072B2','#BA5724'),width=.45)
    b.axhline(0,color='#31404c',lw=.85)
    b.set_ylabel('SG11 − SG21 MAE (cycles)')
    b.set_xticks(x,TITLES,rotation=10)
    fig.savefig(path,dpi=300,facecolor='white')
    plt.close(fig)


def main():
    start=perf_counter()
    metrics=evaluate()
    elapsed=perf_counter()-start
    with tempfile.TemporaryDirectory(prefix='.round9-',dir=ROOT/'experiments') as tmp:
        base=Path(tmp)
        files={'ablation_metrics.csv':'experiments','ablation_summary.md':'paper/tables',
               'ablation_study.png':'paper/figures','milestone-round9-summary.md':'reports'}
        metrics.to_csv(base/'ablation_metrics.csv',index=False,encoding='utf-8-sig')
        (base/'ablation_summary.md').write_text(summary(metrics),encoding='utf-8')
        (base/'milestone-round9-summary.md').write_text(milestone(metrics),encoding='utf-8')
        plot(metrics,base/'ablation_study.png')
        for name,folder in files.items():
            (base/name).replace(ROOT/folder/name)
    print('【第 9 轮及阶段总汇报】')
    print('项目目录：battery-early-life-uq')
    print(f'实测主集 16 芯、16,565 圈，沿用 21 外层折。消融评估耗时 {elapsed:.2f} 秒（不含启动、绘图与写盘）。')
    print(pivot(metrics).round(2).to_string())
    print('\n'.join('- '+line for line in summarize_changes(pivot(metrics))))
    print('前八轮要点：跨倍率电压漂移 103.93→15.17 mV；机理容量斜率存在反向对照；经验区间 CS2→CX2 覆盖 3/6、B0007 0/1。')
    print('正式 90% 顺序统计量有限 12/41，95% 有限 0/41。计划第 10–18 轮扩充校准样本、锁定外部验证、论文初稿与投稿包。')
    print("Set-Location -LiteralPath 'battery-early-life-uq'")
    print(r"& '.\.venv\Scripts\python.exe' -B '.\src\models\run_ablation_round9.py'")


if __name__=='__main__':
    main()
