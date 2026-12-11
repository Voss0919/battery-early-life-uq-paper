"""Evaluate normalized, polarization-aligned models under the frozen cell protocol."""

import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import theilslopes, wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.svm import SVR
import torch
from torch import nn

from run_baselines import (ROOT, SEED, FEATURES, DIRECTIONS, LABELS, ResidualMLP,
                           fold_entries, preprocess, read_inputs, score_table, summarize)


V_REF = 4.2
RATE = 'effective_fade_rate_per_cycle'
METHODS = ('PI-SVR/Ridge', 'PI-ResMLP')
DRIFT = {
    'average_voltage_v': '平均放电电压',
    'discharge_energy_wh': '末圈放电能量',
    'ic_peak_area_ah': 'IC 峰面积',
    'ic_peak_area_ah_change': 'IC 峰面积变化',
    'ic_peak_height_ah_per_v': 'IC 峰高',
}
GRID = {
    METHODS[0]: [dict(family=family, strength=strength, target=target)
                 for family, strengths in [('ridge', (.3, 3., 15.)), ('svr', (.3, 1., 3.))]
                 for strength in strengths for target in ('raw', 'log')],
    METHODS[1]: [dict(family='resmlp', penalty=lam, target=target)
                 for lam in (.25, 1.0) for target in ('raw', 'log')],
}
DISPLAY = ('R6 lowest test MAE', 'R6 inner selection', *METHODS)


def physics_features(source, raw, *, intermediate=False):
    cols = ['cell_id', 'cycle_index', 'nominal_capacity_ah', 'nominal_discharge_c_rate',
            'program_discharge_cutoff_v', 'capacity_ah', 'is_regen']
    cycles = pd.read_parquet(ROOT/'data/processed/benchmark_cycles.parquet', columns=cols,
                            filters=[('cycle_index', '<=', 50)])
    priors = pd.read_parquet(ROOT/'simulations/pybamm/condition_physics_priors.parquet', columns=[
        'condition_id', 'dataset', 'discharge_c_rate', 'discharge_cutoff_v', 'initial_average_voltage_v',
    ]).set_index('condition_id')
    if not priors.index.is_unique:
        raise ValueError('Duplicate condition prior')
    metadata = []
    for cell, g in cycles.groupby('cell_id', sort=False):
        spec = source.loc[cell]
        g = g[g.cycle_index.le(spec.observation_cycles)].sort_values('cycle_index')
        assert np.array_equal(g.cycle_index, np.arange(1, spec.observation_cycles+1))
        match = priors[(priors.dataset == spec.dataset)
                       & np.isclose(priors.discharge_c_rate, g.nominal_discharge_c_rate.iloc[0])
                       & np.isclose(priors.discharge_cutoff_v, g.program_discharge_cutoff_v.iloc[0])]
        if len(match) != 1:
            raise ValueError(f'Expected one prior for {cell}')
        ref = 'CALCE_0.5C' if spec.dataset == 'CALCE' else 'NASA_2.7V'
        shift = float(match.initial_average_voltage_v.iloc[0]-priors.loc[ref, 'initial_average_voltage_v'])
        keep = g.loc[~g.is_regen]
        assert len(keep) >= 2
        nominal = g.nominal_capacity_ah.iloc[0]
        slope = theilslopes(keep.capacity_ah.to_numpy()/nominal, keep.cycle_index.to_numpy()).slope
        metadata.append(dict(cell_id=cell, nominal_ah=nominal, condition_id=match.index[0], voltage_shift_v=shift,
                             regen_count=int(g.is_regen.sum()), regen_rate=float(g.is_regen.iloc[1:].mean()),
                             robust_points=len(keep), effective_fade_rate_per_cycle=-float(slope)))
    meta = pd.DataFrame(metadata).set_index('cell_id').loc[raw.index]
    assert len(meta) == len(raw)
    q, shift = meta.nominal_ah, meta.voltage_shift_v
    x = raw.copy()
    for col in ('capacity_slope_ah_per_cycle', 'capacity_change_ah', 'delta_q_mean_ah',
                'ic_peak_area_ah', 'ic_peak_area_ah_change'):
        x[col] = raw[col]/q
    x['delta_q_variance_ah2'] = raw.delta_q_variance_ah2/q**2
    for col in ('discharge_energy_wh', 'discharge_energy_wh_change'):
        x[col] = raw[col]/(V_REF*q)
    for col in ('ic_peak_height_ah_per_v', 'ic_peak_height_ah_per_v_change'):
        x[col] = raw[col]*V_REF/q
    normalized = x.copy() if intermediate else None
    for col in ('average_voltage_v', 'ic_peak_voltage_v'):
        x[col] = raw[col]-shift
    voltage_aligned = x.copy() if intermediate else None
    # Replace the OLS slope with a robust effective fade rate; preserve both for audit.
    x['capacity_slope_ah_per_cycle'] = -meta[RATE]
    predictors = x.drop(columns='capacity_slope_ah_per_cycle').join(meta[[RATE, 'regen_rate']])
    if intermediate:
        return normalized, voltage_aligned, predictors
    return predictors, x, meta


def mlp_fit(x, y, regen, x_out, cfg, rate_idx, seed, center, spread,
            validation=None, epochs=80):
    torch.manual_seed(seed)
    net = ResidualMLP(x.shape[1])
    features = torch.as_tensor(x, dtype=torch.float32).requires_grad_(True)
    target = torch.as_tensor(y, dtype=torch.float32)
    output = torch.as_tensor(x_out, dtype=torch.float32)
    weights = torch.as_tensor(1/(1+5*regen), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=.015, weight_decay=.05)
    best, best_error, used = None, float('inf'), 0
    inverse = np.exp if cfg['target'] == 'log' else np.asarray
    for epoch in range(1, epochs+1):
        opt.zero_grad()
        features.grad = None
        pred = net(features)
        gradient = torch.autograd.grad(pred.sum(), features, create_graph=True)[0][:, rate_idx]
        penalty = (weights*gradient.relu().square()).mean()
        (nn.functional.mse_loss(pred, target) + cfg['penalty']*penalty).backward()
        opt.step()
        if validation is not None:
            with torch.no_grad():
                forecast = inverse(net(output).numpy().astype(float)*spread+center)
            loss = float(np.abs(forecast-validation).mean())
            if loss < best_error-1e-6:
                best, best_error, used = forecast, loss, epoch
            if epoch-used >= 12:
                break
    if validation is not None:
        return best, used, None
    output.requires_grad_(True)
    final = net(output)
    partial = torch.autograd.grad(final.sum(), output)[0][:, rate_idx].detach().numpy()
    return inverse(final.detach().numpy().astype(float)*spread+center), epochs, partial


def predict(cfg, x, y, regen, query, rate_idx, seed, validation=None, epochs=None):
    log = cfg['target'] == 'log'
    target = np.log(y) if log else y
    center, spread = target.mean(), target.std() or 1.
    target = (target-center)/spread
    if cfg['family'] == 'resmlp':
        return mlp_fit(x, target, regen, query, cfg, rate_idx, seed, center, spread, validation, epochs or 80)
    model = (Ridge(alpha=cfg['strength']) if cfg['family'] == 'ridge' else
             SVR(kernel='rbf', C=cfg['strength'], gamma='scale', epsilon=.1))
    pred = model.fit(x, target).predict(query)*spread+center
    return (np.exp(pred) if log else pred), None, None


def inner_select(name, validation, rate_idx):
    best = None
    for cfg in GRID[name]:
        values, used = [], []
        for i, (x, y, regen, probe, truth) in enumerate(validation):
            prediction, count, _ = predict(cfg, x, y, regen, probe, rate_idx, SEED+i, truth)
            values.extend(np.abs(prediction-truth))
            if count:
                used.append(count)
        mae = float(np.mean(values))
        if best is None or mae < best[0]:
            best = mae, cfg, int(np.rint(np.median(used))) if used else None
    return best


def evaluate(protocol, source, x, y, meta):
    rows = []
    rate_idx = x.columns.get_loc(RATE)
    for group, fold, train, test in fold_entries(protocol, source.dataset):
        xt, yt = x.loc[train], y.loc[train].to_numpy(dtype=float)
        regen = meta.loc[train, 'regen_rate'].to_numpy()
        inner = []
        for t, v in LeaveOneOut().split(train):
            trans = preprocess(xt.iloc[t])
            inner.append((trans.transform(xt.iloc[t]), yt[t], regen[t], trans.transform(xt.iloc[v]), yt[v]))
        transform = preprocess(xt)
        xt_num, query = transform.transform(xt), transform.transform(x.loc[test])
        for model in METHODS:
            start = perf_counter()
            score, cfg, epochs = inner_select(model, inner, rate_idx)
            predictions, _, partial = predict(cfg, xt_num, yt, regen, query, rate_idx, SEED, epochs=epochs)
            seconds = perf_counter()-start
            for j, (cell, prediction) in enumerate(zip(test, predictions, strict=True)):
                actual = float(y.loc[cell])
                rows.append(dict(protocol=group, fold=fold, model=model, cell_id=cell, actual_rul=actual,
                                 predicted_rul=float(prediction), error=float(prediction-actual),
                                 train_n=len(train), test_n=len(test), train_min_rul=float(yt.min()),
                                 train_max_rul=float(yt.max()), inner_loco_mae=score,
                                 hyperparameters=json.dumps(cfg, sort_keys=True), refit_epochs=epochs,
                                 train_eval_seconds=seconds,
                                 monotone_partial_scaled=float(partial[j]) if partial is not None else np.nan,
                                 **meta.loc[cell].to_dict()))
    frame = pd.DataFrame(rows)
    assert len(frame) == 82 and np.isfinite(frame.predicted_rul).all()
    assert not frame.duplicated(['fold', 'model', 'cell_id']).any()
    return frame


def baseline_reference(predictions):
    baseline = pd.read_parquet(ROOT/'experiments/baseline_predictions.parquet')
    key = ['protocol', 'fold', 'cell_id', 'actual_rul', 'train_n', 'test_n']
    pi_keys = set(map(tuple, predictions[key].drop_duplicates().to_numpy()))
    assert len(baseline)==205 and pi_keys == set(map(tuple, baseline[key].drop_duplicates().to_numpy()))
    best = summarize(baseline).sort_values('mae_cycles').drop_duplicates('protocol')
    oracle = baseline.merge(best[['protocol', 'model']], on=['protocol', 'model'])
    inner_choices = (baseline[['fold', 'model', 'inner_loco_mae']].drop_duplicates()
                     .sort_values(['inner_loco_mae', 'model']).drop_duplicates('fold'))
    inner = baseline.merge(inner_choices[['fold', 'model']], on=['fold', 'model'])
    sets = [predictions]
    for label, table in zip(DISPLAY[:2], (oracle, inner)):
        assert len(table)==41
        sets.append(table.assign(reference_model=table.model, model=label))
    return pd.concat(sets, ignore_index=True)


def drift_rows(protocol, raw, aligned):
    records = []
    for f in protocol['Cross-Condition'][:4]:
        train, test = f['train_cells'], f['test_cells']
        for name in DRIFT:
            def distance(table):
                a, b = table.loc[train, name].dropna(), table.loc[test, name].dropna()
                sigma = a.std(ddof=1)
                return wasserstein_distance(a, b)/sigma if sigma>1e-12 else np.nan
            before, after = distance(raw), distance(aligned)
            records.append((f['name'], name, before, after, (after/before-1)*100))
    return records


def drift_table(rows):
    heading = ['| 方向 | 特征 | 对齐前 W1 / 训练 σ | 对齐后 W1 / 训练 σ | 变化 |',
               '| --- | --- | ---: | ---: | ---: |']
    return '\n'.join(heading + [f'| {f} | {DRIFT[k]} | {before:.2f} | {after:.2f} | {change:+.1f}% |'
                                for f,k,before,after,change in rows])


def voltage_drift_table(protocol, raw, aligned):
    rows = ['| 方向 | W1 前 / 后 (mV) | 训练 σ 前 / 后 (mV) |',
            '| --- | ---: | ---: |']
    for fold in protocol['Cross-Condition'][:4]:
        values = []
        for table in (raw, aligned):
            train = table.loc[fold['train_cells'], 'average_voltage_v']
            test = table.loc[fold['test_cells'], 'average_voltage_v']
            values.append((1000*wasserstein_distance(train,test), 1000*train.std(ddof=1)))
        (a,s), (b,t) = values
        rows.append(f"| {fold['name']} | {a:.2f} / {b:.2f} | {s:.2f} / {t:.2f} |")
    return '\n'.join(rows)


def observations(metrics, rows, predictions):
    wide = metrics.pivot(index='protocol', columns='model', values='mae_cycles')
    cross = wide.loc[list(DIRECTIONS)]
    wins = [{k: round(v,2) for k,v in (cross[model]-cross[DISPLAY[0]]).items() if v<0}
            for model in METHODS]
    voltage = {p:(a,b) for p,k,a,b,_ in rows if k=='average_voltage_v'}
    nasa = predictions[predictions.protocol.eq(DIRECTIONS[-1])].set_index('model')
    return [
        f'跨倍率平均电压漂移（1C→0.5C / 0.5C→1C）从 {voltage[DIRECTIONS[0]][0]:.2f}/{voltage[DIRECTIONS[1]][0]:.2f} '
        f'变为 {voltage[DIRECTIONS[0]][1]:.2f}/{voltage[DIRECTIONS[1]][1]:.2f} 个训练标准差。',
        f'相对第 6 轮各协议最低 MAE，PI-SVR/Ridge 与 PI-ResMLP 分别改善 {len(wins[0])}/5 和 {len(wins[1])}/5 个迁移方向。'
        f'改善方向及 MAE 变化（圈）：{wins[0]}；{wins[1]}。',
        f'B0007 实际 RUL 96 圈，训练上界 69 圈，两种 PI 预测各 {nasa.loc[METHODS[0],"predicted_rul"]:.1f}、'
        f'{nasa.loc[METHODS[1],"predicted_rul"]:.1f} 圈。该方向仅一只测试电芯。',
    ]


def report(metrics, predictions, drift, meta, voltage_table):
    pi = predictions[predictions.model.isin(METHODS)]
    gradients = pi[pi.model.eq(METHODS[1])].monotone_partial_scaled
    family = pi[pi.model.eq(METHODS[0])].drop_duplicates('fold').hyperparameters.map(lambda p:json.loads(p)['family']).value_counts()
    comments = '\n'.join('- '+line for line in observations(metrics, drift, pi))
    alignment = '\n'.join(f'| {cell} | {r.condition_id} | {r.voltage_shift_v*1000:+.3f} | {r.regen_count} | {r.robust_points} | {r.effective_fade_rate_per_cycle:.6g} |'
                          for cell,r in meta.iterrows())
    reference_rows = predictions[predictions.model.eq(DISPLAY[0])].groupby('protocol').reference_model.first()
    reference_text = ', '.join(f'{group}={model}' for group,model in reference_rows.items())
    return f"""# 第 7 轮物理对齐与单调正则

## 物理输入

只取 SG21 和原训练协议规定的 CALCE 50 圈、NASA 30 圈。容量变化、ΔQ 均值和 IC 峰面积除以额定 Ah；ΔQ 方差除以额定 Ah 的平方，偏度和峰度本身无量纲；能量除以额定 Ah × 4.2 V；峰高乘 4.2 V 后除以额定 Ah。斜率用早期容量除以额定 Ah、排除 `is_regen` 跳变当圈后在原圈号上做 Theil–Sen，取相反数作为退化速率。再生频次为窗口内事件数 / 相邻循环数。排除只发生在斜率拟合，原观测保留。 [Theil–Sen 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.theilslopes.html)

V_aligned = V_meas − (PyBaMM 工况首圈平均电压 − 同体系参考工况首圈平均电压)，CALCE 参考 0.5C，NASA 参考 2.7 V。常数用于平均放电电压与已识别主峰的电压坐标平移；圈间电压变化不变。ΔQ 统计仍来自原 SG21 电压网格，没有重新判峰或重新插值。只读取 PyBaMM 的工况键和首圈平均电压，SEI 容量斜率与 LLI 均没有用作预测标签或输入。

| 电芯 | 工况键 | 扣除偏移 (mV) | 再生事件 | 斜率拟合点 | 有效退化率（额定比例/圈） |
| --- | --- | ---: | ---: | ---: | ---: |
{alignment}

## 完全配对的比较协议

外层沿用 21 折。每折填补和 StandardScaler 仅拟合子集训练电芯。内层训练电芯 LOCO 按原尺度 MAE 选择 PI-SVR/Ridge 的模型族、强度与 raw/log 目标。Ridge 入选 {family.get('ridge',0)} 折，SVR 入选 {family.get('svr',0)} 折。PI-ResMLP 使用线性旁路和 8 个 Tanh 隐单元、AdamW（权重衰减 0.05）、CPU 单线程、种子 {SEED}。损失为 MSE 加 λ × mean[w × ReLU(∂预测/∂有效退化率)²]，w = 1/(1+5×再生占比)，只对违反递减方向的一侧惩罚。内层最多 80 轮，以原尺度验证 MAE 早停（耐心 12），选内层最佳轮数中位数重训。候选为 `{json.dumps(GRID)}`。正则是软约束，{int((gradients>1e-6).sum())}/{len(gradients)} 条 PI-ResMLP 留出预测在观测点仍有正偏导。特征中未加入测试标签，漂移分析在预测后执行。

R6 lowest test MAE 是按每个协议事后取最低 MAE 的描述性参照，不能视为可部署的选模结果。各组对应模型为 {reference_text}。R6 inner selection 则只按第 6 轮各外层折的训练内层误差选模型，提供没有外层选模的对照。所有行用同一批测试电芯和同一 RUL 标签。

{score_table(metrics)}

## 漂移诊断

W1 为一维 Wasserstein 距离，分别用对齐前后各自训练电芯样本标准差归一，从而复用第 6 轮口径。百分比是描述性变化，受小样本和训练方差影响。

{drift_table(drift)}

以 mV 复核平均放电电压的绝对漂移：

{voltage_table}

在两个跨倍率方向，平均电压的绝对距离都下降。跨规格时，电压绝对距离在显示精度内相等，标准化距离上升伴随训练组电压离散程度缩小。能量和 IC 面积的额定容量归一在跨规格方向降低漂移，但在跨倍率方向会放大这两项的标准化距离。两类对齐具有不同的适用范围。

## 核心发现

{comments}

不确定性区间本轮留空。PI 方案同时改变特征与估计器，该对比不能分离某一机理操作的独立因果贡献。
"""


def plot(metrics, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, layout='constrained')
    k = np.arange(len(DIRECTIONS))
    for ax, metric, label in zip(axes, ('mae_cycles','mean_bias_cycles'), ('MAE (cycles)', 'Mean bias (cycles)')):
        for j, (method, color) in enumerate(zip(DISPLAY, ('#718096','#a0aec0','#0072B2','#D55E00'))):
            g = metrics[metrics.model.eq(method)].set_index('protocol')
            ax.bar(k+(j-1.5)*.18, g.loc[list(DIRECTIONS),metric], width=.17, label=method, color=color)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.2)
        ax.axhline(0, color='#505659', lw=.7)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(ncol=4, loc='upper center', bbox_to_anchor=(.5,1.16), frameon=False)
    axes[-1].set_xticks(k, [f'{name}\n(n={n})' for name,n in zip(LABELS,(4,8,6,6,1))])
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol, source, raw, y = read_inputs()
    x, aligned, meta = physics_features(source, raw)
    pi = evaluate(protocol, source, x, y, meta)
    predictions = baseline_reference(pi)
    metrics = summarize(predictions)
    rows = drift_rows(protocol, raw, aligned)
    assert len(metrics)==28 and len(predictions)==164
    with tempfile.TemporaryDirectory(prefix='.round7-', dir=ROOT/'experiments') as tmp:
        stage = Path(tmp)
        files = {'pi_predictions.parquet':'experiments','pi_metrics.csv':'experiments',
                 'physics-informed-round7.md':'reports','pi_vs_baseline_comparison.png':'paper/figures'}
        predictions.to_parquet(stage/'pi_predictions.parquet', index=False, compression='zstd')
        metrics.to_csv(stage/'pi_metrics.csv', index=False, encoding='utf-8-sig')
        voltage_table = voltage_drift_table(protocol,raw,aligned)
        (stage/'physics-informed-round7.md').write_text(report(metrics,predictions,rows,meta,voltage_table),encoding='utf-8')
        plot(metrics,stage/'pi_vs_baseline_comparison.png')
        for name, folder in files.items():
            (stage/name).replace(ROOT/folder/name)
    print(drift_table(rows))
    print(score_table(metrics))
    print('\n'.join('- '+line for line in observations(metrics, rows, pi)))


if __name__ == '__main__':
    main()
