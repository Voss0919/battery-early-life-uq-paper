"""Calibrate training-only jackknife+ and distance-scaled predictive intervals."""

from math import ceil
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut

from run_baselines import ROOT, SEED, DIRECTIONS, LABELS, fold_entries, preprocess, read_inputs
from run_physics_informed import METHODS, RATE, inner_select, physics_features, predict


LEVELS = (.90, .95)
GAMMAS = (0., .1, .25, .5, 1., 2.)
METHOD_NAMES = ('A Jackknife+', 'B Shift-aware')
MODES = ('finite_rank', 'empirical_interpolated')
KEYS = ('protocol', 'fold', 'cell_id')


def scores(lower, upper, actual, alpha):
    return upper-lower + 2/alpha*(np.maximum(lower-actual, 0)+np.maximum(actual-upper, 0))


def endpoints(center, radius, level, mode):
    if mode == MODES[0]:
        n = len(center)
        rank = ceil((n+1)*level-1e-12)
        if rank > n:
            return 0., np.inf
        lower, upper = np.sort(center-radius)[n-rank], np.sort(center+radius)[rank-1]
    else:
        lower = np.quantile(center-radius, 1-level, method='linear')
        upper = np.quantile(center+radius, level, method='linear')
    return float(max(0., lower)), float(max(0., upper))


class Calibration:
    def __init__(self, features, target, meta):
        self.x = features
        self.y = target
        self.meta = meta
        self.rate_idx = self.x.columns.get_loc(RATE)
        self.fits = {}

    def fit(self, train):
        key = tuple(train)
        if key not in self.fits:
            if len(set(key))!=len(key) or len(key)<2:
                raise ValueError('Expected at least two distinct point-training cells')
            x = self.x.loc[list(key)]
            y = self.y.loc[list(key)].to_numpy(dtype=float)
            regen = self.meta.loc[list(key), 'regen_rate'].to_numpy()
            trials = []
            for t, v in LeaveOneOut().split(key):
                pre = preprocess(x.iloc[t])
                trials.append((pre.transform(x.iloc[t]), y[t], regen[t], pre.transform(x.iloc[v]), y[v]))
            # An overflowing log candidate has infinite inner MAE and cannot win.
            with np.errstate(over='ignore'):
                best_mae, params, _ = inner_select(METHODS[0], trials, self.rate_idx)
            if not np.isfinite(best_mae):
                raise ValueError(f'No numerically valid point candidate for {key}')
            pre = preprocess(x)
            self.fits[key] = pre, pre.transform(x), y, regen, params
        return self.fits[key]

    def point(self, train, probe):
        if not set(train).isdisjoint(probe):
            raise ValueError('Query cells overlap point fit')
        if len(train)==1:
            # All standardized constant-target candidates reduce to this value.
            return np.full(len(probe), float(self.y.loc[train[0]]))
        pre, x, y, regen, params = self.fit(train)
        with np.errstate(over='ignore'):
            result = predict(params, x, y, regen, pre.transform(self.x.loc[probe]), self.rate_idx, SEED)[0]
        if not np.isfinite(result).all():
            raise ValueError(f'Selected point fit produced nonfinite forecasts for {probe}')
        return result

    def distance(self, train, probe):
        if not set(train).isdisjoint(probe):
            raise ValueError('Query cells overlap distance fit')
        # This feature-space regularization remains defined with one training cell.
        a = self.x.loc[train].to_numpy(dtype=float)
        b = self.x.loc[probe].to_numpy(dtype=float)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Distance requires the finite round-7 physical features')
        center = np.mean(a, axis=0)
        floor = .1*np.maximum(np.mean(np.abs(a), axis=0), 1e-6)
        scale = np.hypot(np.std(a, axis=0), floor)
        z = np.clip((b-center)/scale,-5.,5.)
        return np.sqrt(np.mean(z**2, axis=1))

    def leave_one(self, train, probe):
        if not set(train).isdisjoint(probe):
            raise ValueError('Calibration query overlaps calibration pool')
        residual, di, dp, centers = [], [], [], []
        for held in train:
            sub = [cell for cell in train if cell != held]
            pred = self.point(sub, [held, *probe])
            distances = self.distance(sub, [held, *probe])
            residual.append(abs(float(self.y.loc[held])-pred[0]))
            di.append(distances[0])
            dp.append(distances[1:])
            centers.append(pred[1:])
        return (np.asarray(v) for v in (residual, di, dp, centers))

    def crossfit_gamma(self, train):
        comparisons = []
        for held in train:
            subset = [cell for cell in train if cell!=held]
            residual, di, dp, center = self.leave_one(subset, [held])
            comparisons.append((residual, di, dp[:,0], center[:,0], float(self.y.loc[held])))
        loss = []
        for gamma in GAMMAS:
            all_scores = []
            for r, di, dp, center, truth in comparisons:
                half = r*(1+gamma*dp)/(1+gamma*di)
                for level in LEVELS:
                    lo, hi = endpoints(center,half,level,MODES[1])
                    all_scores.append(scores(lo,hi,truth,1-level))
            loss.append(float(np.mean(all_scores)))
        i = int(np.argmin(loss))
        return GAMMAS[i], loss[i], loss[0]


def evaluate(protocol, source, features, target, meta):
    rows = []
    # Cache entries are keyed by the exact fitted cell tuple, never by test fold.
    algorithm = Calibration(features, target, meta)
    for group, fold, train, test in fold_entries(protocol, source.dataset):
        gamma, loss_gamma, loss_zero = algorithm.crossfit_gamma(train)
        residual, di, dp, centers = algorithm.leave_one(train, test)
        full = algorithm.point(train, test)
        d_full = algorithm.distance(train, test)
        span = float(target.loc[train].max()-target.loc[train].min())
        if span <= 0:
            raise ValueError(f'{fold}: undefined PINAW reference')
        for j, test_cell in enumerate(test):
            candidate = []
            for method, applied in zip(METHOD_NAMES,(0.,gamma)):
                adjusted = residual*(1+applied*dp[:,j])/(1+applied*di)
                for level in LEVELS:
                    for mode in MODES:
                        lo, hi = endpoints(centers[:,j],adjusted,level,mode)
                        candidate.append(dict(method=method,level=level,quantile_mode=mode,lower_rul=lo,
                                              upper_rul=hi,gamma=applied))
            # Test outcomes are read only after both methods' endpoints are determined.
            true = float(target.loc[test_cell])
            for bounds in candidate:
                lo, hi = bounds['lower_rul'],bounds['upper_rul']
                rows.append(dict(protocol=group,fold=fold,cell_id=test_cell,actual_rul=true,
                                 predicted_rul=float(full[j]),calibration_n=len(train),train_rul_span=span,
                                 d_shift=float(d_full[j]),unbounded=not np.isfinite(hi),
                                 width_rul=hi-lo,covered=lo<=true<=hi,
                                 winkler=float(scores(lo,hi,true,1-bounds['level'])),
                                 tuning_winkler_gamma=loss_gamma,tuning_winkler_zero=loss_zero,**bounds))
    frame = pd.DataFrame(rows)
    if len(frame)!=328 or frame.duplicated([*KEYS,'method','level','quantile_mode']).any():
        raise ValueError('Unexpected interval count or duplicate interval keys')
    saved = pd.read_parquet(ROOT/'experiments/pi_predictions.parquet')
    chosen = saved[saved.model.eq(METHODS[0])]
    actual = frame[[*KEYS,'predicted_rul','actual_rul']].drop_duplicates()
    paired = actual.merge(chosen[[*KEYS,'predicted_rul','actual_rul']],on=KEYS,validate='one_to_one')
    assert len(paired)==len(chosen)==len(actual)==41
    np.testing.assert_allclose(paired.predicted_rul_x,paired.predicted_rul_y,rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(paired.actual_rul_x,paired.actual_rul_y)
    return frame


def summarize(intervals):
    rows = []
    for keys,g in intervals.groupby(['protocol','quantile_mode','level','method'],sort=False):
        protocol, mode, level, method = keys
        rows.append(dict(protocol=protocol,quantile_mode=mode,level=level,method=method,n_test=len(g),
                         covered_count=int(g.covered.sum()),finite_count=int((~g.unbounded).sum()),
                         picp_pct=100*g.covered.mean(),mean_width_cycles=g.width_rul.mean(),
                         pinaw_pct=100*(g.width_rul/g.train_rul_span).mean(),mean_winkler_cycles=g.winkler.mean()))
    return pd.DataFrame(rows)


def comparison_table(metrics, mode):
    lines = ['| 协议 | 标称 | n | A/B PICP | A/B PINAW | A/B Winkler（圈） | A/B 有限数量 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for (case,level),g in metrics[metrics.quantile_mode.eq(mode)].groupby(['protocol','level'],sort=False):
        a,b = [g[g.method.eq(m)].iloc[0] for m in METHOD_NAMES]
        def pair(key):
            return '/'.join('∞' if not np.isfinite(r[key]) else f'{r[key]:.1f}' for r in (a,b))
        lines.append(f'| {case} | {level:.0%} | {a.n_test} | {pair("picp_pct")}% | {pair("pinaw_pct")}% | '
                     f'{pair("mean_winkler_cycles")} | {a.finite_count}/{b.finite_count} |')
    return '\n'.join(lines)


def findings(metrics, frame):
    def grab(case, method):
        rows = metrics[metrics.protocol.eq(case)&metrics.method.eq(method)&metrics.level.eq(.90)
                       &metrics.quantile_mode.eq(MODES[1])]
        return rows.iloc[0]
    a,b = [grab('CS2_to_CX2',m) for m in METHOD_NAMES]
    c,d = [grab(DIRECTIONS[-1],m) for m in METHOD_NAMES]
    lo = [grab('CALCE_LOCO',m) for m in METHOD_NAMES]
    na = [grab('NASA_LOCO',m) for m in METHOD_NAMES]
    strict = frame[frame.quantile_mode.eq(MODES[0])&frame.method.eq(METHOD_NAMES[0])]
    return [
        f'有限样本秩口径，90% 有限 {int((~strict.loc[strict.level.eq(.90),"unbounded"]).sum())}/41，95% 有限 0/41；无界区间的覆盖不代表有辨识力。',
        f'经验 90%：CS2→CX2 覆盖 {a.covered_count}/{a.n_test} → {b.covered_count}/{b.n_test}、Winkler {a.mean_winkler_cycles:.1f} → {b.mean_winkler_cycles:.1f}；'
        f'B0007 覆盖 {c.covered_count}/1 → {d.covered_count}/1、Winkler {c.mean_winkler_cycles:.1f} → {d.mean_winkler_cycles:.1f}。',
        f'经验 90% LOCO 平均宽度：CALCE {lo[0].mean_width_cycles:.1f} → {lo[1].mean_width_cycles:.1f} 圈；'
        f'NASA {na[0].mean_width_cycles:.1f} → {na[1].mean_width_cycles:.1f} 圈。',
    ]


def report(metrics, frame):
    gamma_rows = []
    for fold, row in frame[frame.method.eq(METHOD_NAMES[1])].groupby('fold',sort=False).first().iterrows():
        gamma_rows.append(f'| {fold} | {row.calibration_n} | {row.gamma:g} | {row.tuning_winkler_zero:.2f} | {row.tuning_winkler_gamma:.2f} |')
    notes = '\n'.join('- '+line for line in findings(metrics,frame))
    return f"""# 第 8 轮 PI-SVR/Ridge 区间校准

## 校准设计和有限样本界限

沿用全部 21 个整电芯外层折。点预测与第 7 轮 PI-SVR/Ridge 逐条对齐。嵌套子集重跑同一主干，填补、缩放、参数和 raw/log 选择均在当次拟合电芯上完成。目标残差与区间统一使用原 RUL 圈数，端点截断至非负。仅一只电芯可用于拟合的最内层，点预测退化为这只电芯的 RUL。极小子集上指数溢出的 log 候选以无限内层误差淘汰，选中候选及其区间计算的点预测均须有限。

A 用 Jackknife+：删 i 后计算残差 r_i 和测试点预测 f_−i(x)，以 f_−i(x) ± r_i 形成候选端点。B 围绕同一留一预测，用 s_i = r_i/(1+γ d_−i(x_i)) 校准，测试候选半宽用 s_i(1+γ d_−i(x))。距离为物理特征到对应子训练中心的标准化 RMS 欧氏距离，每列尺度为总体标准差与 0.1×max(训练绝对均值,1e−6) 的平方和开方，逐列标准化偏差截断到 ±5。该规则仅使用子训练统计，测试特征只用于测距。

γ 候选为 {GAMMAS}，每个外层训练集再留一，用剩下的电芯重新拟合和校准，比较标称 90% 与 95% 的平均经验 Winkler 分数，取最小者，相等选较小 γ。正式校准再用完整外层训练池的逐芯留一。最内层有限样本秩无法产生可优化的有限 Winkler 值，γ 用经验分位数口径选择，同一 γ 用于两档区间。测试标签在所有候选区间生成后才附加。

有限样本秩口径使用 k = ceil((n+1)×标称水平)，下端取相应下侧顺序统计量。若 k>n，报告 [0,+∞)，宽度、PINAW 与 Winkler 记为 ∞。A 的 Jackknife+ 分布无关最坏界在可交换前提下为至少 1−2α，不能把表中标称 90%/95% 直接当作严格覆盖保证。B 是训练内调出的距离自适应方法，未估计密度比，也没有额外的跨域覆盖保证。

为比较有限区间，另外用候选端点的线性经验分位数 α、1−α 出具诊断，图使用该口径的标称 90%。它不替代有限样本顺序统计量。跨域电芯与训练样本不保证可交换，样本数为 1 的覆盖只能为 0% 或 100%。 [Jackknife+ 原文](https://arxiv.org/abs/1905.02928) · [协变量偏移下的加权保形方法](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)

## 评价指标

PICP 为实际 RUL 落在闭区间的比例。PINAW 为每条区间宽度除以其外层训练 RUL 极差后再取均值（%），所以在 B0007 单芯测试也有分母。Winkler 为宽度加 2/α 倍的区间外距离，单位为圈，越小越好。表中 A/B 分别指标准与距离自适应。

### 有限样本秩

{comparison_table(metrics,MODES[0])}

### 有限经验分位数诊断

{comparison_table(metrics,MODES[1])}

## 核心发现

{notes}

## 距离系数的训练内审计

| 外层折 | 校准芯数 | γ | 训练内 Winkler（γ=0） | 训练内最小 Winkler |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(gamma_rows)}
"""


def plot(frame, path):
    subset = frame[frame.quantile_mode.eq(MODES[1]) & frame.level.eq(.90)]
    groups = ('CALCE_LOCO','NASA_LOCO',*DIRECTIONS)
    titles = ('CALCE LOCO','NASA LOCO',*LABELS)
    fig, axes = plt.subplots(2,4,figsize=(15.8,8),layout='constrained')
    for ax, group, title in zip(axes.flat,groups,titles):
        data = subset[subset.protocol.eq(group)]
        a,b = [data[data.method.eq(m)].sort_values('cell_id') for m in METHOD_NAMES]
        x = np.arange(len(a))
        for data, offset, color, label in [(a,-.13,'#0072B2','A Jackknife+'),
                                            (b,.13,'#D55E00','B Shift-aware')]:
            p = x+offset
            ax.vlines(p,data.lower_rul,data.upper_rul,color=color,lw=1.7,label=label)
            ax.scatter(p,data.lower_rul,marker='_',s=28,color=color)
            ax.scatter(p,data.upper_rul,marker='_',s=28,color=color)
        ax.scatter(x,a.predicted_rul,marker='x',s=34,color='#759043',label='Point prediction',zorder=3)
        ax.scatter(x,a.actual_rul,marker='D',s=25,color='#242631',label='Observed RUL',zorder=4)
        ax.set(xticks=x,xticklabels=a.cell_id,title=f'{title} (n={len(a)})',ylabel='RUL (cycles)')
        ax.tick_params(axis='x',labelrotation=55,labelsize=7)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    blank = axes.flat[-1]
    blank.axis('off')
    handles,labels = axes.flat[0].get_legend_handles_labels()
    blank.legend(handles,labels,loc='center',frameon=False)
    fig.suptitle('Nominal 90% intervals · finite empirical diagnostic',fontsize=15)
    fig.savefig(path,dpi=300,facecolor='white')
    plt.close(fig)


def main():
    protocol,source,raw,target = read_inputs()
    features,_,meta = physics_features(source,raw)
    frame = evaluate(protocol,source,features,target,meta)
    metrics = summarize(frame)
    assert len(metrics)==56
    outputs = {'uq_intervals.parquet':'experiments','uq_metrics.csv':'experiments',
               'uq-round8.md':'reports','uq_intervals_comparison.png':'paper/figures'}
    with tempfile.TemporaryDirectory(prefix='.round8-',dir=ROOT/'experiments') as tmp:
        stage = Path(tmp)
        frame.to_parquet(stage/'uq_intervals.parquet',index=False,compression='zstd')
        metrics.to_csv(stage/'uq_metrics.csv',index=False,encoding='utf-8-sig')
        (stage/'uq-round8.md').write_text(report(metrics,frame),encoding='utf-8')
        plot(frame,stage/'uq_intervals_comparison.png')
        for name,folder in outputs.items():
            (stage/name).replace(ROOT/folder/name)
    print(comparison_table(metrics,MODES[1]))
    print('\n'.join('- '+text for text in findings(metrics,frame)))


if __name__=='__main__':
    main()
