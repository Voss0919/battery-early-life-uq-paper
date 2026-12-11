"""Prepare audited cycle and discharge-curve Parquet files without modifying raw data."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.io import loadmat

from audit_raw_conditions import ACTIVE_A, arbin_capacity
from calce_cycle_source import CALCE_DUPLICATE_CYCLES, CALCE_DUPLICATE_WORKBOOKS, iter_calce_cycles
from cleaned_capacity_outputs import eol_comparison, format_eol_table, save_capacity_figure


ROOT = Path(__file__).resolve().parents[1]
CALCE_GROUPS = {
    'CALCE-CS2-0.5C': ('CS2_33', 'CS2_34'),
    'CALCE-CS2-1C': ('CS2_35', 'CS2_36', 'CS2_37', 'CS2_38'),
    'CALCE-CX2-0.5C': ('CX2_33', 'CX2_35'),
    'CALCE-CX2-1C': ('CX2_34', 'CX2_36', 'CX2_37', 'CX2_38'),
}
NASA_CUTOFF_V = {'B0005': 2.7, 'B0006': 2.5, 'B0007': 2.2, 'B0018': 2.5}
CELL_GROUP = {cell: group for group, cells in CALCE_GROUPS.items() for cell in cells}
CELL_GROUP.update({cell: 'NASA-18650-2A' for cell in NASA_CUTOFF_V})
CUTOFF_MARGIN_V = 0.05
SPIKE_FILE = 'CX2_37_11_01_10.xlsx'
SPIKE_POINT = 4916
SPIKE_CURRENT_A = -5.945730686187744


def nasa_cycles(raw_dir, cell):
    path = raw_dir / 'nasa_pcoe' / 'extracted' / 'fy08q4' / f'{cell}.mat'
    cycles = loadmat(path, simplify_cells=True)[cell]['cycle']
    relative = path.relative_to(raw_dir).as_posix()
    index = 0
    for operation, cycle in enumerate(cycles, start=1):
        if cycle['type'] != 'discharge':
            continue
        index += 1
        time_parts = np.asarray(cycle['time'], dtype=float)
        start = datetime(*(int(x) for x in time_parts[:5])) + timedelta(seconds=float(time_parts[5]))
        data = cycle['data']
        time_s = np.asarray(data['Time'], dtype=float).reshape(-1)
        yield {'source_cycle_index': index, 'timestamp_ns': int(pd.Timestamp(start).value),
               'reference': f'{relative}#operation={operation}:discharge={index}',
               'source_file': relative, 'points': np.arange(1, time_s.size + 1), 'time_s': time_s,
               'current_a': np.asarray(data['Current_measured'], dtype=float).reshape(-1),
               'voltage_v': np.asarray(data['Voltage_measured'], dtype=float).reshape(-1),
               'capacity_ah': float(data['Capacity']), 'ambient_temperature_c': float(cycle['ambient_temperature'])}


def longest_discharge(time_s, current_a, voltage_v):
    loaded = (np.isfinite(time_s) & np.isfinite(current_a) & np.isfinite(voltage_v)
              & (current_a < -ACTIVE_A))
    edge = np.diff(np.r_[False, loaded, False].astype(np.int8))
    starts = np.flatnonzero(edge == 1)
    ends = np.flatnonzero(edge == -1) - 1
    if not starts.size:
        return None
    lengths = time_s[ends] - time_s[starts]
    index = int(np.argmax(lengths))
    if ends[index] == starts[index] or lengths[index] <= 0:
        return None
    return slice(int(starts[index]), int(ends[index]) + 1)


def announce_spike(cell, raw, keep, events):
    if cell != 'CX2_37' or Path(raw['source_file']).name != SPIKE_FILE:
        return
    where = np.flatnonzero(raw['points'] == SPIKE_POINT)
    if not where.size:
        return
    ix = int(where[0])
    current = float(raw['current_a'][ix])
    if not np.isclose(current, SPIKE_CURRENT_A, atol=1e-8, rtol=0):
        raise ValueError('CX2_37 focal spike changed, verify original record')
    keep[ix] = False
    events.append({'cell_id': cell, 'rule': 'isolated_current_spike_removed', 'reference': raw['reference'],
                   'source_cycle_index': raw['source_cycle_index'], 'source_point': SPIKE_POINT,
                   'current_before_a': current, 'current_after_a': None, 'action': 'removed_sample',
                   'previous_sample_a': float(raw['current_a'][ix - 1]) if ix else None,
                   'voltage_before_v': float(raw['voltage_v'][ix])})


def monotonic_sample_positions(time):
    return np.r_[True, time[1:] > np.maximum.accumulate(time[:-1])]


def capacity_axis(time, current, counter, segment):
    if counter is None:
        area = -(current[1:] + current[:-1]) * np.diff(time) / 7200
        return np.r_[0.0, np.cumsum(area)]
    start = max(segment.start - 1, 0)
    raw_span = counter[start:segment.stop]
    if not np.all(np.isfinite(raw_span)):
        raise ValueError('A retained CALCE discharge has a missing capacity counter')
    delta = np.diff(raw_span)
    change = np.where(delta < -1e-6, raw_span[1:], delta)
    axis = np.r_[0.0, np.cumsum(change)]
    return axis[segment.start - start:]


def prepare_cycle(cell, raw, cutoff, events):
    info = {'cell_id': cell, 'source_cycle_index': raw['source_cycle_index'], 'reference': raw['reference']}
    keep = np.ones(raw['time_s'].size, dtype=bool)
    announce_spike(cell, raw, keep, events)
    time, current, voltage, points = (raw[k][keep] for k in ('time_s', 'current_a', 'voltage_v', 'points'))
    counter = raw.get('capacity_counter_ah')
    if counter is not None:
        counter = counter[keep]
    segment = longest_discharge(time, current, voltage)
    if segment is None:
        events.append({**info, 'rule': 'no_sustained_discharge'})
        return None, None, 'no_sustained_discharge'
    t, i, v, p = (values[segment] for values in (time, current, voltage, points))
    end, minimum, duration = float(v[-1]), float(v.min()), float(t[-1] - t[0])
    cap = arbin_capacity(counter)[0] if counter is not None else raw['capacity_ah']
    evidence = {**info, 'terminal_voltage_v': end, 'minimum_loaded_voltage_v': minimum,
                'cutoff_v': cutoff, 'duration_s': duration,
                'raw_cycle_capacity_ah': cap if cap is not None and np.isfinite(cap) else None}
    if minimum > cutoff + CUTOFF_MARGIN_V:
        events.append({**evidence, 'rule': 'cutoff_not_reached'})
        return None, None, 'cutoff_not_reached'
    if cap is None or not np.isfinite(cap) or cap <= 0:
        events.append({**evidence, 'rule': 'missing_positive_capacity'})
        return None, None, 'missing_positive_capacity'

    valid = monotonic_sample_positions(t)
    if not np.all(valid):
        removed = [int(point) for point in p[~valid]]
        events.append({**info, 'rule': 'nonincreasing_sample_time', 'source_points': removed})
    axis = capacity_axis(t[valid], i[valid], counter, segment)
    if counter is not None:
        axis = axis[valid]
    curve = {'sample_index': np.arange(1, np.count_nonzero(valid) + 1, dtype=np.int32),
             'source_point': p[valid].astype(np.int32), 'elapsed_s': t[valid] - t[valid][0],
             'voltage_v': v[valid], 'current_a': i[valid], 'discharge_capacity_ah': axis}
    row = {'cell_id': cell, 'source_cycle_index': raw['source_cycle_index'],
           'source_reference': raw['reference'], 'cycle_started_at': pd.Timestamp(raw['timestamp_ns'], unit='ns'),
           'capacity_ah': cap, 'ambient_temperature_c': raw.get('ambient_temperature_c'),
           'discharge_duration_s': duration, 'observed_terminal_voltage_v': end,
           'observed_minimum_voltage_v': minimum, 'curve_sample_count': len(axis),
           'observed_discharge_current_median_a': float(np.median(-i))}
    return row, curve, None


def clean_cell(raw_dir, cell, events):
    group = CELL_GROUP[cell]
    nasa = cell in NASA_CUTOFF_V
    cutoff = NASA_CUTOFF_V[cell] if nasa else 2.7
    nominal = 2.0 if nasa else (1.1 if cell.startswith('CS2') else 1.35)
    protocol_c = 1.0 if nasa or group.endswith('-1C') else 0.5
    display = 'CALCE-CX2' if cell.startswith('CX2') else group
    raw_cycles = nasa_cycles(raw_dir, cell) if nasa else iter_calce_cycles(raw_dir, cell)
    records, curves = [], []
    discarded = Counter()
    n_source = 0
    for n_source, raw in enumerate(raw_cycles, start=1):
        row, curve, reason = prepare_cycle(cell, raw, cutoff, events)
        if reason:
            discarded[reason] += 1
            continue
        index = len(records) + 1
        curve['cycle_index'] = np.full(len(curve['sample_index']), index, dtype=np.int32)
        curves.append(curve)
        records.append({**row, 'dataset': 'NASA' if nasa else 'CALCE', 'protocol_group': group,
                        'display_panel': display, 'cycle_index': index, 'nominal_capacity_ah': nominal,
                        'nominal_discharge_c_rate': protocol_c, 'program_discharge_cutoff_v': cutoff,
                        'cycle_capacity_basis': 'nasa_reported_at_2p7v' if nasa else 'arbin_cycle_counter_delta',
                        'curve_capacity_basis': 'nasa_loaded_current_integral' if nasa else 'arbin_discharge_counter_delta'})

    frame = pd.DataFrame(records)
    if len(frame) < 5 or not frame['cycle_started_at'].is_monotonic_increasing or frame['cycle_started_at'].duplicated().any():
        raise ValueError(f'{cell}: clean cycle timestamp or count validation failed')
    if not frame['source_cycle_index'].is_monotonic_increasing or frame['source_cycle_index'].duplicated().any():
        raise ValueError(f'{cell}: non-monotonic source cycle order')
    frame['capacity_change_ah'] = frame['capacity_ah'].diff()
    frame['is_regen'] = frame['capacity_change_ah'].gt(0)
    frame['ambient_temperature_c'] = pd.to_numeric(frame['ambient_temperature_c']).astype(float)
    stat = {'cell_id': cell, 'original_export_cycles': n_source + CALCE_DUPLICATE_CYCLES.get(cell, 0),
            'duplicate_cycles': CALCE_DUPLICATE_CYCLES.get(cell, 0), **discarded,
            'retained_cycles': len(frame), 'regen_count': int(frame['is_regen'].sum()),
            'retained_curve_points': int(frame['curve_sample_count'].sum()),
            'observed_current_median_a': float(frame['observed_discharge_current_median_a'].median())}
    if stat['original_export_cycles'] != stat['retained_cycles'] + stat['duplicate_cycles'] + sum(discarded.values()):
        raise ValueError(f'{cell}: unmatched cleaning accounting')
    curve_data = {key: np.concatenate([curve[key] for curve in curves]) for key in curves[0]}
    curve_data['cell_id'] = pa.array([cell] * len(curve_data['cycle_index'])).dictionary_encode()
    return frame, pa.table(curve_data), stat


def cleaning_table(stats):
    result = ['| 电芯 | 源导出周期 | 重复 | 无持续放电 | 未达截止 | 容量不可用 | 保留 | 容量回升 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    keys = ('cell_id', 'original_export_cycles', 'duplicate_cycles', 'no_sustained_discharge',
            'cutoff_not_reached', 'missing_positive_capacity', 'retained_cycles', 'regen_count')
    result.extend('| ' + ' | '.join(str(row.get(key, 0)) for key in keys) + ' |' for row in stats)
    return '\n'.join(result)


def cleaning_report(stats, eol, points, split_cx2):
    panels = '5 个实测倍率面板' if split_cx2 else '4 个对比面板，CX2 面板内显示两种实测倍率'
    return f"""# 第 3 轮清洗与 EOL 对照

主基准集含 16 只电芯和 {sum(s['retained_cycles'] for s in stats):,} 条保留循环，共 {points:,} 个带载曲线点。
CX2_33、CX2_35 按 Arbin 实测约 0.675 A 记录为 0.5C。CX2_34/36/37/38 按约 1.35 A 记录为 1C。
图采用{panels}。跨工况训练与测试切分待确认。

CX2_16 因 Arbin 放电电流混合、CADEX 容量单位不明确而排除。CX2_33 主基准使用 Arbin 原始工作簿，
其独立 CADEX 日志无可直接比对的 Ah 字段和绝对时间，保留在原始目录，未拼接入同一退化序列。

## 清洗规则

- 工作簿级重复仅移除经原始通道逐点证实完全相同的导出。CS2_35、CS2_38 各少 50 个重复循环，原文件保留。
- 对 CX2_37 `CX2_37_11_01_10.xlsx` 的原始点 4916，剔除 −5.945730686 A 单点。剔除后该点缺失，未插值。该循环无持续放电。
- 以小于 −{ACTIVE_A:.2f} A 的连续带载样本识别主放电段，取持续时间最长的一段。至少需两个样本且持续时间大于 0 s。
- 主段带载最低电压仍高于各电芯规程截止电压加 {CUTOFF_MARGIN_V:.2f} V 时，作为未观测到截止的截断周期剔除。CALCE 采用 2.70 V，NASA 按电芯采用 2.70、2.50、2.20、2.50 V。
  单纯容量小或持续时间短不会触发删除。每条剔除记录附带可用的时长、电压和原始位置，异常原因仅限记录能证明的范围。
- `is_regen` 标记相邻两条保留循环的容量严格上升。全部正增量都保留并统计，标记代表观测回升候选，未做平滑或机理归因。
  若两条保留记录间隔了被剔除周期，可用 `source_cycle_index` 判断。

## 清洗统计

{cleaning_table(stats)}

## EOL 对照

EOL 暂定义为保留序列中首次容量严格低于比较阈值。表同时提供清洗圈号及源圈号。
`source_cycle_index` 在工作簿去重后、异常循环剔除前编号。NASA 源圈号按放电记录编号。未观测到跌破时记为右删失。

{format_eol_table(eol)}

## 落盘字段

- `data/processed/benchmark_cycles.parquet` 每行一条保留循环，以 `cell_id` 和 `cycle_index` 唯一定位。保留源索引与原始文件定位。
  `cycle_started_at` 是无时区的源仪器时间，各电芯内严格递增。NASA `capacity_ah` 使用 MAT 中原始 `Capacity`，随附说明定义其为放到 2.7 V 的容量。
  CALCE `capacity_ah` 使用 Arbin 计数器的循环内净增量。两者均未削峰、平滑或强制单调。
- `data/processed/discharge_curves.parquet` 记录每条保留循环的主放电带载采样，按电芯分行组，可按电芯过滤读取。
  `elapsed_s` 相对主段首个采样点，`current_a` 保持仪器负号。CALCE 横坐标来自计数器净增量，NASA 来自该主放电段的电流梯形积分。
  NASA 曲线积分到各自的主带载段末端，口径与用于 EOL 的原始容量字段分别记录。
- `reports/cleaning-events.json` 保存逐条剔除、毛刺和校验信息，`paper/figures/cleaned_capacity_comparison.png` 为容量衰减对照图。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-cx2', action='store_true', help='Draw five rate-specific panels.')
    args = parser.parse_args()
    raw_dir = ROOT / 'data' / 'raw'
    processed = ROOT / 'data' / 'processed'
    names = ('benchmark_cycles.parquet', 'discharge_curves.parquet', 'cleaning-round3.md',
             'cleaning-events.json', 'cleaned_capacity_comparison.png')
    targets = (processed / names[0], processed / names[1], ROOT / 'reports' / names[2],
               ROOT / 'reports' / names[3], ROOT / 'paper' / 'figures' / names[4])
    events, frames, stats = [], [], []
    with tempfile.TemporaryDirectory(prefix='.round3-', dir=processed) as temporary:
        stage = Path(temporary)
        with ExitStack() as stack:
            writer = None
            for cell in CELL_GROUP:
                frame, table, stat = clean_cell(raw_dir, cell, events)
                frames.append(frame)
                stats.append(stat)
                if writer is None:
                    writer = stack.enter_context(pq.ParquetWriter(stage / names[1], table.schema, compression='zstd'))
                writer.write_table(table)
        all_cycles = pd.concat(frames, ignore_index=True)
        all_cycles.to_parquet(stage / names[0], compression='zstd', index=False)
        eol = eol_comparison(all_cycles)
        save_capacity_figure(all_cycles, stage / names[4], split_cx2=args.split_cx2)
        total_points = int(all_cycles['curve_sample_count'].sum())
        if (all_cycles['cell_id'].nunique() != 16 or pq.ParquetFile(stage / names[1]).metadata.num_rows != total_points
                or sum(event['rule'] == 'isolated_current_spike_removed' for event in events) != 1):
            raise ValueError('Benchmark membership, curve linkage, or spike verification failed')
        (stage / names[2]).write_text(cleaning_report(stats, eol, total_points, args.split_cx2), encoding='utf-8')
        (stage / names[3]).write_text(json.dumps({'cutoff_tolerance_v': CUTOFF_MARGIN_V,
                                                 'active_discharge_current_a': -ACTIVE_A,
                                                 'excluded_cells': ['CX2_16'],
                                                 'duplicate_workbook_names': CALCE_DUPLICATE_WORKBOOKS,
                                                 'cells': stats, 'events': events}, ensure_ascii=False,
                                                indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for name, target in zip(names, targets):
            (stage / name).replace(target)
    print(cleaning_table(stats))
    print()
    print(format_eol_table(eol))


if __name__ == '__main__':
    main()
