"""Evaluate early cell-level, data-only baselines with nested cell splits."""

import json
from pathlib import Path
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FEATURES = (
    'capacity_slope_ah_per_cycle', 'capacity_change_ah', 'delta_q_mean_ah', 'delta_q_variance_ah2',
    'delta_q_skew', 'delta_q_excess_kurtosis', 'discharge_energy_wh', 'average_voltage_v',
    'ic_peak_height_ah_per_v', 'ic_peak_voltage_v', 'ic_peak_area_ah', 'discharge_energy_wh_change',
    'average_voltage_v_change', 'ic_peak_height_ah_per_v_change', 'ic_peak_voltage_v_change',
    'ic_peak_area_ah_change',
)
MODELS = {
    'ElasticNet': [{'alpha': a, 'l1_ratio': l} for a in (.03, .15, .5) for l in (.2, .8)],
    'ElasticNet-log': [{'alpha': a, 'l1_ratio': l} for a in (.03, .15, .5) for l in (.2, .8)],
    'SVR-RBF': [{'C': c, 'gamma': g} for c in (.3, 1., 3.) for g in ('scale', .025)],
    'ExtraTrees': [{'max_depth': d, 'min_samples_leaf': leaf} for d, leaf in ((2, 1), (3, 1), (3, 2))],
    'ResidualMLP': [{'weight_decay': wd} for wd in (.02, .10)],
}
DIRECTIONS = ('1C_to_0.5C', '0.5C_to_1C', 'CS2_to_CX2', 'CX2_to_CS2', 'NASA_other_cutoffs_to_2.2V')
LABELS = ('1C → 0.5C', '0.5C → 1C', 'CS2 → CX2', 'CX2 → CS2', 'NASA → 2.2 V')


def read_inputs():
    p = json.loads((ROOT / 'experiments/split_protocol.json').read_text(encoding='utf-8'))
    if p['unit'] != 'cell_id' or p['cycle_random_split'] or p['primary_sg_window_points'] != 21:
        raise ValueError('Unexpected split unit or primary filter settings')
    features = pd.read_parquet(ROOT / p['predictors_path'])
    at_21 = features.loc[features.sg_window_points.eq(21)].set_index('cell_id')
    labels = pd.read_parquet(ROOT / p['label_path']).set_index('cell_id')
    if not at_21.index.is_unique or not labels.index.is_unique:
        raise ValueError('Duplicate cells in features or in lifetime labels')
    end = at_21.dataset.map(p['early_window_cycles'])
    y = labels.loc[at_21.index, 'sustained_eol_cycle'] - end
    if len(at_21) != 16 or not at_21.observation_cycles.eq(end).all() or not (y > 0).all():
        raise ValueError('Invalid early observations or RUL')
    if not labels.loc[at_21.index, 'rul_cycles_at_window'].eq(y).all():
        raise ValueError('Parsed RUL differs from source labels')
    loco_counts = at_21.dataset.value_counts().to_dict()
    assert loco_counts == {'CALCE': 12, 'NASA': 4}
    assert tuple(f['name'] for f in p['Cross-Condition']) == DIRECTIONS
    for *_, train, test in fold_entries(p, at_21.dataset):
        assert set(train).isdisjoint(test) and len(train) == len(set(train)) and len(test) == len(set(test))
    return p, at_21, at_21.loc[:, FEATURES].replace([np.inf, -np.inf], np.nan), y


def fold_entries(protocol, source):
    seen = set()
    for f in protocol['LOCO']:
        train, test = f['train_cells'], f['test_cells']
        assert len(test) == 1 and test[0] not in seen
        seen.update(test)
        dataset = source.loc[test[0]]
        assert set(train+test) == set(source.index[source.eq(dataset)])
        yield f'{dataset}_LOCO', f['name'], train, test
    assert seen == set(source.index)
    for f in protocol['Cross-Condition']:
        train, test = f['train_cells'], f['test_cells']
        dataset = source.loc[test[0]]
        assert set(train+test) == set(source.index[source.eq(dataset)])
        yield f['name'], f['name'], train, test


def preprocess(x):
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()).fit(x)


class ResidualMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
        self.residual = nn.Sequential(nn.Linear(n_features, 8), nn.Tanh(), nn.Linear(8, 1))

    def forward(self, x):
        return (self.linear(x) + self.residual(x)).squeeze(-1)


def fit_mlp(x, y, x_out, wd, seed, y_validate=None, epochs=80):
    torch.manual_seed(seed)
    net = ResidualMLP(x.shape[1])
    a, b, c = (torch.as_tensor(v, dtype=torch.float32) for v in (x, y, x_out))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.015, weight_decay=wd)
    best_error, best_epoch, best_prediction = float('inf'), 0, None
    for epoch in range(1, epochs+1):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(net(a), b)
        loss.backward()
        optimizer.step()
        if y_validate is not None:
            with torch.no_grad():
                prediction = net(c).numpy()
            error = np.abs(prediction-y_validate).mean()
            if error < best_error - 1e-6:
                best_error, best_epoch, best_prediction = error, epoch, prediction
            if epoch-best_epoch >= 12:
                break
    if y_validate is not None:
        return best_prediction, best_epoch
    with torch.no_grad():
        return net(c).numpy(), epochs


def fit_one(name, parameters, xs, ys, x_out, seed, y_validate=None, epochs=None):
    logarithmic = name == 'ElasticNet-log'
    transform = np.log if logarithmic else np.asarray
    yt = transform(ys)
    mid, scale = yt.mean(), yt.std()
    scale = scale or 1.
    normalized = (yt-mid)/scale
    if name == 'ResidualMLP':
        validation = (transform(y_validate)-mid)/scale if y_validate is not None else None
        pred, used = fit_mlp(xs, normalized, x_out, parameters['weight_decay'], seed, validation, epochs or 80)
    else:
        if name.startswith('ElasticNet'):
            predictor = ElasticNet(**parameters, max_iter=10000, tol=1e-5)
        elif name == 'SVR-RBF':
            predictor = SVR(**parameters, kernel='rbf', epsilon=.1)
        else:
            predictor = ExtraTreesRegressor(**parameters, n_estimators=48, random_state=seed, n_jobs=1)
        pred = predictor.fit(xs, normalized).predict(x_out)
        used = None
    pred = np.asarray(pred, dtype=float)*scale+mid
    return (np.exp(pred) if logarithmic else pred), used


def tune_and_predict(name, validation_folds, train_x, train_y, test_x):
    start = perf_counter()
    best = None
    for parameters in MODELS[name]:
        errors, epochs = [], []
        for i, (xt, yt, xv, yv) in enumerate(validation_folds):
            p, epoch = fit_one(name, parameters, xt, yt, xv, SEED+i, yv)
            errors.extend(np.abs(p-yv))
            if epoch:
                epochs.append(epoch)
        score = float(np.mean(errors))
        if best is None or score < best[0]:
            best = score, parameters, int(np.rint(np.median(epochs))) if epochs else None
    score, parameters, epochs = best
    predictions, _ = fit_one(name, parameters, train_x, train_y, test_x, SEED, epochs=epochs)
    return predictions, score, parameters, epochs, perf_counter()-start


def evaluate(protocol, source, x, y):
    rows = []
    for group, fold, train, test in fold_entries(protocol, source):
        x_train = x.loc[train]
        yt = y.loc[train].to_numpy(dtype=float)
        validation = []
        for t, v in LeaveOneOut().split(train):
            trans = preprocess(x_train.iloc[t])
            validation.append((trans.transform(x_train.iloc[t]), yt[t],
                               trans.transform(x_train.iloc[v]), yt[v]))
        trans = preprocess(x_train)
        train_x, test_x = trans.transform(x_train), trans.transform(x.loc[test])
        for model in MODELS:
            predictions, inner, params, epochs, seconds = tune_and_predict(model, validation, train_x, yt, test_x)
            # Test outcomes are attached only after the predictions are computed.
            for cell, predicted in zip(test, predictions, strict=True):
                actual = float(y.loc[cell])
                rows.append(dict(protocol=group, fold=fold, model=model, cell_id=cell, actual_rul=actual,
                                 predicted_rul=float(predicted), error=float(predicted-actual),
                                 train_n=len(train), test_n=len(test), train_min_rul=float(yt.min()),
                                 train_max_rul=float(yt.max()), inner_loco_mae=inner,
                                 hyperparameters=json.dumps(params, sort_keys=True), refit_epochs=epochs,
                                 train_eval_seconds=seconds))
    frame = pd.DataFrame(rows)
    assert len(frame) == 205 and np.isfinite(frame.predicted_rul).all()
    assert not frame.duplicated(['fold', 'model', 'cell_id']).any()
    return frame


def summarize(predictions):
    rows = []
    for (protocol, model), g in predictions.groupby(['protocol', 'model'], sort=False):
        err = g.error.to_numpy()
        rows.append(dict(protocol=protocol, model=model, folds=g.fold.nunique(), n_test=len(g),
                         mae_cycles=np.abs(err).mean(), rmse_cycles=np.sqrt(np.mean(err**2)),
                         mape_pct=100*np.mean(np.abs(err)/g.actual_rul), mean_bias_cycles=err.mean(),
                         high_count=int((err>0).sum()), low_count=int((err<0).sum()),
                         max_fold_seconds=g.train_eval_seconds.max()))
    return pd.DataFrame(rows)


def drift_analysis(protocol, x):
    result = {}
    for fold in protocol['Cross-Condition']:
        train, test = x.loc[fold['train_cells']], x.loc[fold['test_cells']]
        rows = []
        for feature in FEATURES:
            a, b = train[feature].dropna().to_numpy(), test[feature].dropna().to_numpy()
            sigma = a.std(ddof=1) if len(a)>1 else 0
            if b.size and sigma > 1e-12:
                rows.append((feature, a.mean(), b.mean(), sigma, (b.mean()-a.mean())/sigma,
                             wasserstein_distance(a, b)/sigma))
        result[fold['name']] = sorted(rows, key=lambda row: row[-1], reverse=True)
    return result


def diagnostics(predictions, metrics, drift):
    lines = []
    for direction, label in zip(DIRECTIONS, LABELS):
        scores = metrics[metrics.protocol.eq(direction)]
        best = scores.loc[scores.mae_cycles.idxmin()]
        subset = predictions[predictions.protocol.eq(direction)].drop_duplicates('cell_id')
        above = int((subset.actual_rul>subset.train_max_rul).sum())
        below = int((subset.actual_rul<subset.train_min_rul).sum())
        high, low = int((scores.mean_bias_cycles>0).sum()), int((scores.mean_bias_cycles<0).sum())
        top = drift[direction][0]
        lines.append(f'{label}（测试 {len(subset)} 芯）：{high}/5 个方法高估、{low}/5 个低估；最低 MAE '
                     f'{best.mae_cycles:.1f} 圈（{best.model}）；真实 RUL 超出训练上/下界 {above}/{below} 芯；'
                     f'最大漂移 {top[0]}（{top[-1]:.2f} 个训练标准差）。')
    return lines


def score_table(metrics):
    lines = ['| 协议 | 模型 | 折 / 测试预测数 | MAE（圈） | RMSE（圈） | MAPE | Bias（圈） |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in metrics.itertuples():
        lines.append(f'| {r.protocol} | {r.model} | {r.folds} / {r.n_test} | {r.mae_cycles:.2f} | '
                     f'{r.rmse_cycles:.2f} | {r.mape_pct:.2f}% | {r.mean_bias_cycles:+.2f} |')
    return '\n'.join(lines)


def report(metrics, drift, conclusions):
    drift_table = ['| 迁移 | 特征 | 训练均值 | 测试均值 | 训练标准差 | 均值偏移 / σ | Wasserstein / σ |',
                   '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for direction, features in drift.items():
        for name, a, b, sd, signed, distance in features:
            drift_table.append(f'| {direction} | `{name}` | {a:.6g} | {b:.6g} | {sd:.6g} | {signed:+.2f} | {distance:.2f} |')
    lines = '\n'.join('- '+line for line in conclusions)
    inputs = ', '.join(f'`{name}`' for name in FEATURES)
    grid = json.dumps(MODELS, ensure_ascii=False)
    return f"""# 第 6 轮纯数据基线与跨工况诊断

## 设计

RUL = Sustained EOL 清洗圈号 − 早期窗口末圈号，CALCE 为 50，NASA 为 30。只取 SG21 的电芯级特征，每只电芯一行。16 个整电芯 LOCO 与 5 个跨工况外层折，四类模型（ElasticNet 对照原始与 log RUL 两种目标）。输入为 {inputs}。目标单独读自标签文件，模型输入不含工况、标识符、寿命描述或 PyBaMM 数据。四类模型均用同一批列，残差 MLP 用电芯级输入。

内层对外层训练电芯逐芯留一，按原尺度 MAE 选参数。填补与标准化在每次拟合的训练子集内完成，外层最后重新拟合。目标在拟合子集内标准化，ElasticNet-log 先取对数，预测经指数函数还原，未做偏差修正或预测裁剪。轻量残差 MLP 在 CPU 使用线性支路与 8 隐单元 Tanh 支路、AdamW、学习率 0.015，内层验证最多 80 轮、耐心 12，选定参数后用内层最佳轮数的中位数在全部外层训练电芯上重训。随机种子 {SEED}，内层 MLP 按验证折递增，CPU 单线程。候选网格为 `{grid}`；SVR epsilon 为标准化目标的 0.1，ExtraTrees 为 48 棵树。未使用物理约束和不确定性量化。 [折内预处理方法](https://scikit-learn.org/stable/common_pitfalls)

## 指标

LOCO 将各折留出的电芯合并再计算指标；每个跨工况方向独立汇总。Bias = 预测−实际，正值为高估，负值为低估。MAPE 以各电芯实际 RUL 为分母。各协议可能复用电芯，未将跨方向预测当作独立样本合并。模型最低 MAE 仅是各个已报告方向的描述。NASA 截止迁移只有一个外部测试电芯，MAE 与 RMSE 在该折相等。

{score_table(metrics)}

## 失效诊断

{lines}

均值偏移与一维 Wasserstein 距离均以训练电芯上的样本标准差为单位。诊断在预测结束后计算，只供解释。极小的训练方差会放大排名，小样本差异不能单独证明因果。能量与电压是第 4 轮覆盖的带载区间汇总，NASA 跨截止时也反映电压区间差异。训练范围比较仅用于判断真实目标是否落在训练支持外。树模型在叶节点平均下受训练标签范围限制；回归模型即使能外推，也可能受小样本和输入漂移影响。

{chr(10).join(drift_table)}
"""


def plot(metrics, path):
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.6), sharex=True, layout='constrained')
    colors = ['#0072B2', '#56B4E9', '#009E73', '#D55E00', '#9A4E94']
    x = np.arange(len(DIRECTIONS))
    for ax, field, ylabel in zip(axes, ['mae_cycles', 'mean_bias_cycles'], ['MAE (cycles)', 'Mean bias (cycles)']):
        for i, (model, color) in enumerate(zip(MODELS, colors)):
            scores = metrics[metrics.model.eq(model)].set_index('protocol').loc[list(DIRECTIONS), field]
            ax.bar(x+(i-2)*.15, scores, width=.14, color=color, label=model)
        ax.axhline(0, color='#404752', lw=.75)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=5, frameon=False)
    counts = metrics.drop_duplicates('protocol').set_index('protocol').loc[list(DIRECTIONS), 'n_test']
    axes[1].set_xticks(x, [f'{name}\n(n={n})' for name, n in zip(LABELS, counts)])
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol, source, x, y = read_inputs()
    predictions = evaluate(protocol, source.dataset, x, y)
    metrics = summarize(predictions)
    drift = drift_analysis(protocol, x)
    conclusions = diagnostics(predictions, metrics, drift)
    with tempfile.TemporaryDirectory(prefix='.round6-', dir=ROOT/'experiments') as stage:
        base = Path(stage)
        outputs = {'baseline_predictions.parquet': 'experiments', 'baseline_metrics.csv': 'experiments',
                   'baselines-round6.md': 'reports', 'baseline_cross_condition_errors.png': 'paper/figures'}
        predictions.to_parquet(base/'baseline_predictions.parquet', index=False, compression='zstd')
        metrics.to_csv(base/'baseline_metrics.csv', index=False, encoding='utf-8-sig')
        (base/'baselines-round6.md').write_text(report(metrics, drift, conclusions), encoding='utf-8')
        plot(metrics, base/'baseline_cross_condition_errors.png')
        for name, directory in outputs.items():
            (base/name).replace(ROOT/directory/name)
    print(score_table(metrics))
    print('\n'.join('- '+line for line in conclusions))


if __name__ == '__main__':
    main()
