"""Extract fixed-window features and diagnose IC smoothing from clean Parquet."""

import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.stats import kurtosis, skew


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
WINDOW = {'CALCE': 50, 'NASA': 30}
SG = (11, 21, 31)
STEP = .005
GRID = np.arange(540, 781) * STEP
INTERIOR = slice(15, -15)


def describe_lifetime(cycles):
    cycles = cycles.sort_values(['cell_id', 'cycle_index']).copy()
    delta = cycles.groupby('cell_id')['capacity_ah'].diff()
    cycles['is_regen_positive'] = delta > 0
    cycles['is_regen'] = delta > cycles['nominal_capacity_ah'] * .005
    cycles['is_regen_1pct'] = delta > cycles['nominal_capacity_ah'] * .01
    result = []
    for cell, group in cycles.groupby('cell_id', sort=True):
        dataset = group.dataset.iloc[0]
        threshold = 1.50 if dataset == 'NASA' else (.88 if cell.startswith('CS2') else 1.08)
        clean = group.cycle_index.to_numpy()
        if not np.array_equal(clean, np.arange(1, len(clean)+1)):
            raise ValueError(f'Missing or unordered retained cycles for {cell}')
        q = group.capacity_ah.to_numpy()
        below = q < threshold
        crossings = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
        if not len(crossings):
            raise ValueError(f'No observed sustained EOL for {cell}')
        start = int(crossings[0])
        k = WINDOW[dataset]
        if clean[start] <= k + 5:
            raise ValueError(f'{cell}: sustained EOL {clean[start]} is too close to observation window {k}')
        result.append(dict(cell_id=cell, dataset=dataset, threshold_ah=threshold,
                           sustained_eol_cycle=int(clean[start]),
                           sustained_eol_source_cycle=int(group.source_cycle_index.iloc[start]),
                           confirmed_at_cycle=int(clean[start+2]),
                           observation_cycles=k, rul_cycles_at_window=int(clean[start]-k),
                           eol_capacity_ah=float(q[start]), minimum_capacity_ah=float(q.min()),
                           positive_count=int(group.is_regen_positive.sum()),
                           regen_05_count=int(group.is_regen.sum()), regen_10_count=int(group.is_regen_1pct.sum())))
    return cycles, pd.DataFrame(result)


def split_protocol(cycles):
    fields = ['cell_id', 'dataset', 'protocol_group', 'nominal_discharge_c_rate']
    cells = cycles[fields].drop_duplicates().set_index('cell_id')
    nasa = sorted(cells.index[cells.dataset == 'NASA'])
    calce = sorted(cells.index[cells.dataset == 'CALCE'])
    groups = {'CALCE': calce, 'NASA': nasa}
    assert len(calce) == 12 and len(nasa) == 4 and len(cells) == 16

    def split(name, train, test, universe):
        assert set(train).isdisjoint(test) and set(train + test) == set(universe)
        return {'name': name, 'train_cells': sorted(train), 'test_cells': sorted(test)}

    loco = [split(f'{dataset}_LOCO_{test}', sorted(set(ids)-{test}), [test], ids)
            for dataset, ids in groups.items() for test in ids]
    half = sorted(c for c in calce if cells.loc[c, 'nominal_discharge_c_rate'] == .5)
    one = sorted(set(calce)-set(half))
    cs = sorted(c for c in calce if c.startswith('CS2_'))
    cx = sorted(set(calce)-set(cs))
    assert (len(one), len(half), len(cs), len(cx)) == (8, 4, 6, 6)
    cross = [split(name, train, test, calce)
             for name, train, test in [('1C_to_0.5C', one, half), ('0.5C_to_1C', half, one),
                                       ('CS2_to_CX2', cs, cx), ('CX2_to_CS2', cx, cs)]]
    cross.append(split('NASA_other_cutoffs_to_2.2V', sorted(set(nasa)-{'B0007'}), ['B0007'], nasa))
    return {'unit': 'cell_id', 'cycle_random_split': False, 'early_window_cycles': WINDOW,
            'label_path': 'data/processed/sustained_eol.parquet',
            'label_rule': 'first of three consecutive retained cycles strictly below the fixed threshold',
            'label_threshold_ah': {'CALCE-CS2': .88, 'CALCE-CX2': 1.08, 'NASA': 1.50},
            'filter_candidates': {'voltage_grid_step_v': STEP, 'sg_order': 3, 'sg_window_points': list(SG)},
            'predictors_path': 'data/processed/early_cell_features.parquet',
            'filter_status': '21 points primary; 11 points robustness; 31 points descriptive sensitivity',
            'primary_sg_window_points': 21, 'robustness_sg_window_points': 11,
            'fit_policy': 'Fit any scaler, imputation, feature selection, and data-driven filter/model tuning on training cells only; nest any tuning within training cells. Pooled and plotted test-cell sensitivity is descriptive, not a tuning set for an unbiased performance claim.',
            'label_policy': 'Join by cell_id for supervision/evaluation only. Exclude lifetime fields, EOL and later-cycle information from predictors.',
            'LOCO': loco, 'Cross-Condition': cross}


def peak(derivative):
    y = derivative[INTERIOR]
    v = GRID[INTERIOR]
    candidates = find_peaks(y)[0]
    if not len(candidates):
        raise ValueError('No interior IC peak found')
    i = int(candidates[np.argmax(y[candidates])])
    _, _, left, right = peak_widths(y, [i], rel_height=.5)
    coordinates = np.arange(len(v))
    middle = coordinates[(coordinates > left[0]) & (coordinates < right[0])]
    integration = np.r_[left[0], middle, right[0]]
    area = np.trapezoid(np.maximum(np.interp(integration, coordinates, y), 0),
                        np.interp(integration, coordinates, v))
    return dict(ic_peak_height_ah_per_v=float(y[i]), ic_peak_voltage_v=float(v[i]),
                ic_peak_area_ah=float(area))


def hf_rms(derivative):
    return float(np.sqrt(np.mean(np.diff(derivative[INTERIOR], n=2)**2)))


def feature_tables(cycles):
    trace = pd.read_parquet(DATA / 'discharge_curves.parquet', filters=[('cycle_index', '<=', max(WINDOW.values()))])
    cycle_rows, cells, diagnostics = [], [], {}
    for cell, lifetime in cycles.groupby('cell_id', sort=True):
        k = WINDOW[lifetime.dataset.iloc[0]]
        early = lifetime.iloc[:k]
        per_cell = []
        baseline = None
        cell_trace = trace[(trace.cell_id == cell) & (trace.cycle_index <= k)]
        for index, samples in cell_trace.groupby('cycle_index', sort=True):
            samples = samples.sort_values('sample_index')
            v = samples.voltage_v.to_numpy()
            q = samples.discharge_capacity_ah.to_numpy()
            volts, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
            if volts[0] > GRID[0] or volts[-1] < GRID[-1]:
                raise ValueError(f'{cell}/{index}: lacks full fixed voltage grid; extrapolation disabled')
            interpolated = np.interp(GRID, volts, np.bincount(inverse, weights=q)/counts)
            if baseline is None:
                baseline = interpolated
            dq = interpolated - baseline
            energy = float(np.trapezoid(v, q))
            average = energy / (q[-1] - q[0])
            raw = -np.gradient(interpolated, STEP)
            raw_peak = peak(raw)
            raw_hf = hf_rms(raw)
            if cell in ('CS2_35', 'B0005') and index == k:
                diagnostics[cell] = {'cycle': k, 'raw': raw}
            for window in SG:
                ic = -savgol_filter(interpolated, window, 3, deriv=1, delta=STEP, mode='interp')
                stat = peak(ic)
                if cell in diagnostics and index == k:
                    diagnostics[cell][window] = ic
                per_cell.append(dict(cell_id=cell, dataset=early.dataset.iloc[0], cycle_index=int(index),
                    sg_window_points=window, delta_q_mean_ah=float(dq.mean()), delta_q_variance_ah2=float(dq.var()),
                    delta_q_skew=float(skew(dq, bias=False)) if np.ptp(dq) else None,
                    delta_q_excess_kurtosis=float(kurtosis(dq, bias=False)) if np.ptp(dq) else None,
                    discharge_energy_wh=energy, average_voltage_v=float(average),
                    **stat, ic_raw_peak_voltage_v=raw_peak['ic_peak_voltage_v'],
                    ic_peak_shift_mv=1000*(stat['ic_peak_voltage_v']-raw_peak['ic_peak_voltage_v']),
                    ic_peak_height_change_pct=100*(stat['ic_peak_height_ah_per_v']/raw_peak['ic_peak_height_ah_per_v']-1),
                    ic_noise_remaining_ratio=hf_rms(ic)/raw_hf))
        if len(per_cell) != k*len(SG):
            raise ValueError(f'Missing requested early curves for {cell}')
        cycle_rows.extend(per_cell)
        early_ic = pd.DataFrame(per_cell)
        for window, subset in early_ic.groupby('sg_window_points'):
            first, end = subset.iloc[0], subset.iloc[-1]
            keys = ('delta_q_mean_ah', 'delta_q_variance_ah2', 'delta_q_skew', 'delta_q_excess_kurtosis',
                    'discharge_energy_wh', 'average_voltage_v', 'ic_peak_height_ah_per_v',
                    'ic_peak_voltage_v', 'ic_peak_area_ah')
            cells.append({'cell_id': cell, 'dataset': early.dataset.iloc[0],
                          'protocol_group': early.protocol_group.iloc[0], 'observation_cycles': k,
                          'sg_window_points': int(window),
                          'capacity_slope_ah_per_cycle': float(np.polyfit(early.cycle_index, early.capacity_ah, 1)[0]),
                          'capacity_change_ah': float(early.capacity_ah.iloc[-1]-early.capacity_ah.iloc[0]),
                          **{field: end[field] for field in keys},
                          **{field + '_change': end[field]-first[field] for field in
                             ('discharge_energy_wh', 'average_voltage_v', 'ic_peak_height_ah_per_v',
                              'ic_peak_voltage_v', 'ic_peak_area_ah')}})
    return pd.DataFrame(cycle_rows), pd.DataFrame(cells), diagnostics


def plot_ic(diagnostics, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharex=True, layout='constrained')
    colors = {11: '#0072B2', 21: '#009E73', 31: '#D55E00'}
    for ax, (cell, curves) in zip(axes, sorted(diagnostics.items(), reverse=True)):
        ax.plot(GRID[INTERIOR], curves['raw'][INTERIOR], color='#989da6', lw=.9, alpha=.75, label='Unfiltered')
        for window in SG:
            curve = curves[window]
            ax.plot(GRID[INTERIOR], curve[INTERIOR], lw=1.65, color=colors[window], label=f'SG {window}')
            mark = peak(curve)
            ax.scatter(mark['ic_peak_voltage_v'], mark['ic_peak_height_ah_per_v'], s=24, color=colors[window], zorder=4)
        ax.set(title=f"{cell} · cycle {curves['cycle']}", xlabel='Discharge voltage (V)', ylabel='−dQ/dV (Ah/V)')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def markdown_report(labels, metrics):
    header = '| 电芯 | 持续 EOL（清洗圈 / 源圈） | 跨过窗口的余量 | 容量回升 >0.5% / >1.0% |\n| --- | ---: | ---: | ---: |'
    lifetime = [f'| {r.cell_id} | {r.sustained_eol_cycle} / {r.sustained_eol_source_cycle} | {r.rul_cycles_at_window} | {r.regen_05_count} / {r.regen_10_count} |'
                for r in labels.itertuples()]
    head = '| 样本范围 | SG 点数 | 剩余高频 RMS / 原始 | 抑制率 | 主峰位置绝对偏移中位 / P90 (mV) | 峰高中位变化 |\n| --- | ---: | ---: | ---: | ---: | ---: |'
    rows = []
    for scope, subset in [('全部', metrics), *list(metrics.groupby('dataset'))]:
        for window, g in subset.groupby('sg_window_points'):
            r = g.ic_noise_remaining_ratio.median()
            shift = g.ic_peak_shift_mv.abs()
            rows.append(f'| {scope}（{len(g)} 圈） | {window} | {r:.3f} | {(1-r)*100:.1f}% | {shift.median():.1f} / {shift.quantile(.9):.1f} | {g.ic_peak_height_change_pct.median():+.1f}% |')
    body = """# 第 4 轮早期特征与 IC 敏感性

## 持续 EOL 与容量回升

CALCE 使用额定 80%（CS2 0.88 Ah，CX2 1.08 Ah），NASA 使用 1.50 Ah。EOL 为连续三个保留循环严格低于阈值的首圈。各电芯均观测到，确认圈为起始圈加 2。余量为 EOL 减去观察窗口长度。容量回升按各电芯相邻保留循环差值严格大于额定容量的 0.5% / 1.0% 标记，仅描述观测事件。

"""
    body += '\n'.join([header, *lifetime, '', '## IC 窗口对比', '', head, *rows]) + """

在固定的 2.700–3.900 V、5 mV 网格上，将同一电压的 Q 取均值，再作线性插值，不使用外推。放电 IC 取 −dQ/dV。SG 为三阶，窗口 11/21/31 点，首末点跨度 50/100/150 mV。以未平滑插值曲线的中心差分为基线。各窗口和原始曲线统一在 2.775–3.825 V 内找高度最高的局部峰，以及计算二阶差分 RMS 的比值。该比值是高频变化代理量，两种峰可能发生换峰，不能把偏移视为单一电化学峰的真实位移。峰面积用半突出度边界内正 IC 的积分，单位 Ah。

## 特征范围与防泄漏

- CALCE 取前 50 圈，NASA 取前 30 圈。容量斜率用窗口内所有循环做一次线性拟合。ΔQ(V) 用当圈减第 1 圈，统计均值、总体方差、修正偏度和超额峰度。第 1 圈 ΔQ 全为 0，偏度和峰度留空。
- 能量按全主放电段 ∫VdQ；平均电压为能量除以该曲线覆盖容量。保留末圈值及末减首的变化。该能量覆盖不同试验实际放电范围，尤其 NASA 的曲线终止条件有差异。NASA 的 EOL 仍使用清洗表中的原容量字段。
- 切分按整只电芯，含 16 个 LOCO 折和 5 个 Cross-Condition 折。特征与 EOL 标签分文件。所有数据驱动的预处理、滤波参数评估及调参，仅用各折训练电芯；本报告汇总与图仅作描述性诊断。

方法参考 [SciPy Savitzky–Golay 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html) 与 [IC 分析实践](https://doi.org/10.3389/fenrg.2022.1023555)。
"""
    return body


def main():
    cycles, labels = describe_lifetime(pd.read_parquet(DATA / 'benchmark_cycles.parquet'))
    protocol = split_protocol(cycles)
    metrics, features, figure = feature_tables(cycles)
    assert len(labels) == 16 and len(metrics) == 2160 and len(features) == 48
    with tempfile.TemporaryDirectory(prefix='.round4-', dir=DATA) as tmp:
        stage = Path(tmp)
        destinations = {}
        for name, frame in [('benchmark_cycles', cycles), ('sustained_eol', labels),
                            ('early_cycle_ic_features', metrics), ('early_cell_features', features)]:
            output = stage / f'{name}.parquet'
            frame.to_parquet(output, index=False, compression='zstd')
            destinations[output] = DATA / output.name
        for name, content, directory in [
            ('split_protocol.json', json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', 'experiments'),
            ('early-features-round4.md', markdown_report(labels, metrics), 'reports')]:
            output = stage / name
            output.write_text(content, encoding='utf-8')
            destinations[output] = ROOT / directory / name
        fig = stage / 'ic_filter_sensitivity.png'
        plot_ic(figure, fig)
        destinations[fig] = ROOT / 'paper' / 'figures' / fig.name
        for output, destination in destinations.items():
            output.replace(destination)
    print(labels[['cell_id', 'sustained_eol_cycle', 'regen_05_count', 'regen_10_count']].to_string(index=False))
    summary = metrics.assign(ic_abs_peak_shift_mv=metrics.ic_peak_shift_mv.abs())
    print(summary.groupby('sg_window_points')[['ic_noise_remaining_ratio', 'ic_abs_peak_shift_mv',
                                              'ic_peak_height_change_pct']].median().round(3))


if __name__ == '__main__':
    main()
