"""Read raw NASA PCoE and CALCE logs and write an auditable conditions inventory."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from python_calamine import CalamineWorkbook, SheetTypeEnum
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_A = 0.01
NASA_CELLS = ('B0005', 'B0006', 'B0007', 'B0018')
CALCE_CELLS = tuple(f'CS2_{i}' for i in range(33, 39)) + tuple(
    f'CX2_{i}' for i in (16, 33, 34, 35, 36, 37, 38)
)
NOMINAL_AH = {'NASA': 2.0, 'CS2': 1.10, 'CX2': 1.35}
ARBIN_FIELDS = ('Data_Point', 'Test_Time(s)', 'Cycle_Index', 'Current(A)', 'Voltage(V)',
                'Discharge_Capacity(Ah)', 'Date_Time')
CADEX_FIELDS = ('Time', 'Status category', 'Pgm cycle', 'Discharge count', 'Duration',
                'mA', 'mV', 'Temperature', 'Capacity')


def finite(values):
    numbers = np.asarray(values, dtype=float)
    return numbers[np.isfinite(numbers)]


def stats(values):
    numbers = finite(values)
    if not numbers.size:
        return None
    low, median, high = np.percentile(numbers, (10, 50, 90))
    return dict(n=int(numbers.size), mean=float(numbers.mean()), median=float(median),
                p10=float(low), p90=float(high), min=float(numbers.min()), max=float(numbers.max()))


def current_stats(batches, nominal_ah, charging=False):
    if not batches:
        return None
    values = np.concatenate(batches)
    result = stats(values)
    if result is None:
        return None
    result['median_c_rate'] = result['median'] / nominal_ah
    if charging:
        plateau = values[values >= 0.9 * result['p90']]
        result['high_current_median_a'] = float(np.median(plateau))
        result['high_current_c_rate'] = result['high_current_median_a'] / nominal_ah
    return result


def relative(path, root):
    return path.relative_to(root).as_posix()


def format_counts(paths):
    return dict(sorted(Counter(p.suffix.lower() or '(无扩展名)' for p in paths).items()))


def dominant_discharge(time_s, current_a, voltage_v, active):
    """Identify the sustained discharge by elapsed time and take its loaded endpoint."""
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    durations = time_s[stops] - time_s[starts]
    rank = np.where(np.isfinite(durations) & (durations >= 0), durations, 0)
    longest = int(np.lexsort((stops - starts, rank))[-1])
    start, stop = starts[longest], stops[longest]
    valid_voltage = np.flatnonzero(np.isfinite(voltage_v[start:stop + 1]))
    return {
        'end_voltage_v': float(voltage_v[start + valid_voltage[-1]]) if valid_voltage.size else None,
        'duration_s': float(rank[longest]),
        'median_discharge_a': float(np.median(-current_a[start:stop + 1])),
        'first_sample_in_record': int(start) + 1,
        'last_sample_in_record': int(stop) + 1,
    }


@dataclass
class Measurements:
    charging: list = field(default_factory=list)
    discharging: list = field(default_factory=list)
    discharge_records: list = field(default_factory=list)
    nonfinite_current: int = 0

    def add(self, time, current, voltage, reference, charge_mask, discharge_mask,
            reported_capacity=None, integrated_capacity=False):
        valid_current = np.isfinite(current)
        self.nonfinite_current += int(np.count_nonzero(~valid_current))
        charge_mask &= valid_current
        discharge_mask &= valid_current
        if np.any(charge_mask):
            self.charging.append(current[charge_mask])
        if not np.any(discharge_mask):
            return
        self.discharging.append(-current[discharge_mask])
        record = dict(reference=reference, **dominant_discharge(time, current, voltage, discharge_mask))
        if reported_capacity is not None:
            capacities = finite(reported_capacity)
            if capacities.size:
                record['capacity_ah'] = float(capacities[-1])
        if integrated_capacity:
            intervals = discharge_mask[:-1] & discharge_mask[1:]
            seconds = np.diff(time)
            valid = intervals & np.isfinite(seconds) & (seconds > 0)
            if valid.any():
                mean_a = -(current[:-1][valid] + current[1:][valid]) / 2
                record['observed_integral_ah'] = float(np.dot(seconds[valid], mean_a) / 3600)
        self.discharge_records.append(record)

    def finish(self, nominal_ah):
        records = self.discharge_records
        end_voltages = [r['end_voltage_v'] for r in records if r['end_voltage_v'] is not None]
        cycle_discharge_medians = [r['median_discharge_a'] for r in records]
        current_bands = Counter(round(value, 2) for value in cycle_discharge_medians)
        return {
            'charge': current_stats(self.charging, nominal_ah, charging=True),
            'discharge': current_stats(self.discharging, nominal_ah),
            'discharge_records': len(records),
            'principal_discharge_end_voltage_v': stats(end_voltages),
            'principal_discharge_median_a_bands': current_bands.most_common(8),
            'single_sample_discharge_records': [r for r in records if
                                                r['first_sample_in_record'] == r['last_sample_in_record']],
            'nonfinite_current_samples': self.nonfinite_current,
            'capacity_endpoints': endpoints(records, 'capacity_ah'),
            'integrated_capacity_endpoints': endpoints(records, 'observed_integral_ah'),
        }


def endpoints(records, key):
    usable = [r for r in records if key in r and r[key] > 0]
    if not usable:
        return None
    return {
        'first': {**usable[0], 'value_ah': usable[0][key]},
        'last': {**usable[-1], 'value_ah': usable[-1][key]},
        'first_five_ah': [r[key] for r in usable[:5]],
        'last_five_ah': [r[key] for r in usable[-5:]],
    }


def audit_nasa(root, cell):
    path = root / 'nasa_pcoe' / 'extracted' / 'fy08q4' / f'{cell}.mat'
    cycles = loadmat(path, simplify_cells=True)[cell]['cycle']
    trace = Measurements()
    types = Counter(row['type'] for row in cycles)
    ambient = Counter(float(row['ambient_temperature']) for row in cycles)
    for order, cycle in enumerate(cycles, start=1):
        kind = cycle['type']
        if kind not in ('charge', 'discharge'):
            continue
        data = cycle['data']
        current = np.asarray(data['Current_measured'], dtype=float).reshape(-1)
        date_vector = tuple(int(x) for x in cycle['time'])
        capacity = np.atleast_1d(data['Capacity']) if kind == 'discharge' else None
        trace.add(np.atleast_1d(data['Time']), current, np.atleast_1d(data['Voltage_measured']),
                  {'file': relative(path, root), 'operation': order,
                   'timestamp': datetime(*date_vector).isoformat(sep=' ')},
                  (current > ACTIVE_A) & (kind == 'charge'),
                  (current < -ACTIVE_A) & (kind == 'discharge'),
                  reported_capacity=capacity)
    return {'cell': cell, 'source': 'NASA PCoE', 'file_formats': {'.mat': 1},
            'common_attachment': 'nasa_pcoe/extracted/fy08q4/README.txt',
            'nominal_ah': NOMINAL_AH['NASA'], 'operation_counts': types,
            'total_logged_operations': len(cycles), 'ambient_temperature_c_counts': dict(ambient),
            **trace.finish(NOMINAL_AH['NASA'])}


def column_indices(header, fields):
    normalized = {re.sub(r'[^a-z0-9]', '', str(value).casefold()): i
                  for i, value in enumerate(header)}
    return [normalized.get(re.sub(r'[^a-z0-9]', '', label.casefold())) for label in fields]


def time_text(value):
    if not isinstance(value, datetime):
        raise ValueError(f'expected datetime, got {value!r}')
    return value.isoformat(sep=' ')


def arbin_capacity(capacity):
    values = finite(capacity)
    if values.size < 2:
        return None, {}
    delta = np.diff(values)
    resets = delta < -1e-6
    change = float(values[-1] - values[0] + np.sum(values[:-1][resets]))
    return max(0.0, change), {'capacity_counter_start_ah': float(values[0]),
                              'capacity_counter_end_ah': float(values[-1]),
                              'capacity_counter_resets': int(np.count_nonzero(resets))}


def floats(column):
    try:
        return column.astype(float)
    except (TypeError, ValueError):
        return np.asarray([np.nan if value in ('', None) else float(value) for value in column])


def arbin_frames(path, temperature_headers):
    book = CalamineWorkbook.from_path(path.resolve())
    try:
        for metadata in book.sheets_metadata:
            if metadata.typ != SheetTypeEnum.WorkSheet:
                continue
            name = metadata.name
            sheet = book.get_sheet_by_name(name)
            rows = sheet.iter_rows()
            header = next(rows, [])
            indices = column_indices(header, ARBIN_FIELDS)
            if None in indices:
                if re.match(r'^channel_\d+-\d+', name, re.I):
                    raise ValueError(f'{path.name}:{name}: required Arbin columns missing')
                continue
            temperature_headers.update(str(value) for value in header if 'temp' in str(value).lower())
            values = [[row[i] for i in indices] for row in rows if row[indices[0]] not in (None, '')]
            if values:
                yield name, np.asarray(values, dtype=object)
    finally:
        book.close()


def ranges(boundary):
    stops = np.r_[np.flatnonzero(boundary) + 1, boundary.size + 1]
    return zip(np.r_[0, stops[:-1]], stops)


def audit_arbin(paths, root, nominal):
    trace = Measurements()
    evidence = []
    temperature_headers = set()
    verified_exports = {}
    duplicates = []
    total_cycles = 0
    all_export_cycles = 0
    for path in paths:
        frames = list(arbin_frames(path, temperature_headers))
        if not frames:
            raise ValueError(f'{path.name}: no Arbin data channel found')
        first = min(time_text(data[0, 6]) for _, data in frames)
        last = max(time_text(data[-1, 6]) for _, data in frames)
        # One workbook is an export of an instrument run. Contiguous worksheet
        # fragments share monotonically increasing point numbers and elapsed time.
        evidence_item = {'file': relative(path, root), 'first_datetime': first,
                         'last_datetime': last, 'channels': [name for name, _ in frames]}
        evidence.append(evidence_item)
        tables = []
        for name, frame in sorted(frames, key=lambda item: time_text(item[1][0, 6])):
            channel = re.sub(r'(_\d+|\s+\(\d+\))$', '', name)
            if tables:
                old_channel, names, old = tables[-1]
                continuous = (channel == old_channel and float(frame[0, 0]) == float(old[-1, 0]) + 1
                              and float(frame[0, 1]) > float(old[-1, 1]))
                if continuous:
                    tables[-1] = (channel, names + [name], np.concatenate((old, frame)))
                    continue
            tables.append((channel, [name], frame))
        signal_tables = [(channel, names, np.column_stack([floats(column) for column in frame[:, :6].T]), frame[:, 6])
                         for channel, names, frame in tables]
        fingerprint = hashlib.sha256()
        for channel, _, data, dates in signal_tables:
            fingerprint.update(f'{channel}:{len(data)}\n'.encode())
            fingerprint.update(data.astype('<f8', copy=False).tobytes())
            fingerprint.update(np.asarray(dates, dtype='datetime64[us]').tobytes())
        signature = fingerprint.hexdigest()
        if signature in verified_exports:
            kept = verified_exports[signature]
            all_export_cycles += kept['source_cycle_records']
            evidence_item.update(source_cycle_records=kept['source_cycle_records'],
                                 duplicate_of=kept['file'])
            duplicates.append({'file': evidence_item['file'], 'same_as': kept['file'],
                               'matching_rows': sum(len(data) for _, _, data, _ in signal_tables),
                               'matching_cycle_records': kept['source_cycle_records'],
                               'matched_columns': ARBIN_FIELDS})
            continue
        counts = Counter()
        counter_resets = 0
        for _, names, data, dates in signal_tables:
            point, time, cycle, current, voltage, capacity = data.T
            if np.any(~np.isfinite(cycle)) or np.any(cycle != np.floor(cycle)):
                raise ValueError(f'{path.name}:{names}: noninteger or missing Cycle_Index')
            boundary = ((np.diff(cycle) != 0) | (np.diff(point) <= 0) | (np.diff(time) < 0))
            for start, stop in ranges(boundary):
                selection = slice(start, stop)
                local = int(cycle[start])
                counts[local] += 1
                reference = {'file': relative(path, root), 'worksheets': names, 'cycle_index': local,
                             'first_data_point': int(point[start]), 'last_data_point': int(point[stop - 1]),
                             'timestamp': time_text(dates[start])}
                segment_current = current[selection]
                capacity_ah, counter = arbin_capacity(capacity[selection])
                reference.update(counter)
                counter_resets += counter.get('capacity_counter_resets', 0)
                trace.add(time[selection], segment_current, voltage[selection], reference,
                          segment_current > ACTIVE_A, segment_current < -ACTIVE_A,
                          reported_capacity=[capacity_ah] if capacity_ah is not None else None)
        evidence_item['source_cycle_records'] = sum(counts.values())
        evidence_item['within_cycle_capacity_counter_resets'] = counter_resets
        evidence_item['repeated_local_cycle_ids'] = sorted(k for k, v in counts.items() if v > 1)
        evidence_item['first_data_point'] = int(frames[0][1][0, 0])
        evidence_item['last_data_point'] = int(frames[-1][1][-1, 0])
        total_cycles += sum(counts.values())
        all_export_cycles += sum(counts.values())
        verified_exports[signature] = evidence_item

    evidence.sort(key=lambda item: (item['first_datetime'], item['file']))
    previous = None
    overlap = []
    for item in evidence:
        if 'duplicate_of' in item:
            continue
        if previous and item['first_datetime'] < previous['last_datetime']:
            overlap.append([previous['file'], item['file']])
        if not previous or item['last_datetime'] > previous['last_datetime']:
            previous = item
    trace.discharge_records.sort(key=lambda record: record['reference']['timestamp'])
    return {'source_cycle_records': total_cycles, 'all_export_cycle_records': all_export_cycles,
            'files': evidence, 'duplicate_measurement_exports': duplicates, 'timestamp_overlaps': overlap,
            'temperature_headers': sorted(temperature_headers), **trace.finish(nominal)}


def read_cadex(path):
    raw_lines = path.read_text(encoding='utf-8-sig').splitlines()
    reader = csv.reader(raw_lines, delimiter='\t')
    indices = column_indices(next(reader), CADEX_FIELDS)
    if None in indices:
        raise ValueError(f'{path.name}: missing CADEX columns')
    rows = np.asarray([[float(row[i]) for i in indices] for row in reader if row and row[0].strip()])
    return rows, raw_lines


def cadex_file_date(path):
    token = re.search(r'_(\d{1,2}_\d{1,2}_\d{2})(?:second)?$', path.stem, re.I)
    if token is None:
        raise ValueError(f'{path.name}: cannot identify date in CADEX filename')
    return datetime.strptime(token[1], '%m_%d_%y').date().isoformat()


def audit_cadex(paths, root, nominal):
    if not paths:
        return None
    files = [(p, read_cadex(p), cadex_file_date(p)) for p in paths]
    kept = []
    duplicates = []
    raw_discharges = 0
    trace = Measurements()
    for path, (rows, raw_lines), date in sorted(files, key=lambda item: (-len(item[1][0]), item[2])):
        _, status, _, count, _, current, *_ = rows.T
        active = (status == 6) & (current < -ACTIVE_A * 1000)
        raw_discharges += len(np.unique(count[active]))
        match = next((p for p, (_, other), _ in kept if raw_lines == other[:len(raw_lines)]), None)
        if match is None:
            kept.append((path, (rows, raw_lines), date))
        else:
            duplicates.append({'prefix_of': relative(match, root), 'file': relative(path, root),
                               'matched_rows': len(rows)})

    temperatures, capacity_fields = [], []
    duration_unit_errors = []
    evidence = []
    for path, (rows, _), date in sorted(kept, key=lambda item: item[2]):
        minutes, status, _, count, step_duration, current_ma, voltage_mv, temp, raw_capacity = rows.T
        time = minutes * 60
        current = current_ma / 1000
        voltage = voltage_mv / 1000
        charge = (current > ACTIVE_A) & np.isin(status, (3, 4, 15))
        discharge = (current < -ACTIVE_A) & (status == 6)
        count_values = np.unique(count[discharge])
        trace.charging.append(current[charge])
        for local in count_values:
            mask = (count == local) & discharge
            active = np.flatnonzero(mask)
            span = slice(active[0], active[-1] + 1)
            reference = {'file': relative(path, root), 'discharge_count': int(local),
                         'date_in_filename': date, 'start_elapsed_min': float(minutes[active[0]])}
            trace.add(time[span], current[span], voltage[span], reference,
                      np.zeros(active[-1] - active[0] + 1, dtype=bool), mask[span],
                      integrated_capacity=True)
        dt = np.diff(step_duration)
        match = (dt > 0) & (status[1:] == status[:-1])
        duration_unit_errors.extend(np.abs(np.diff(time)[match] - dt[match]))
        temperatures.append(temp)
        capacity_fields.append(raw_capacity)
        evidence.append({'file': relative(path, root), 'date_in_filename': date, 'rows': len(rows),
                         'discharge_records': len(count_values), 'elapsed_minutes': float(minutes[-1])})

    return {'files': evidence, 'duplicate_prefix_exports': duplicates,
            'all_export_discharge_records': raw_discharges,
            'temperature_column': stats(np.concatenate(temperatures)),
            'raw_capacity_unknown_unit': stats(np.concatenate(capacity_fields)),
            'time_delta_check_abs_error_s': stats(duration_unit_errors),
            **trace.finish(nominal)}


def audit_calce(root, cell):
    series = cell.split('_')[0]
    nominal = NOMINAL_AH[series]
    directory = root / 'calce' / series.lower() / 'extracted' / cell
    paths = sorted(p for p in directory.rglob('*') if p.is_file())
    workbooks = [p for p in paths if p.suffix.lower() in ('.xlsx', '.xls')]
    if not workbooks:
        raise FileNotFoundError(f'{cell}: no original workbooks in {directory}')
    return {'cell': cell, 'source': 'CALCE', 'file_formats': format_counts(paths),
            'nominal_ah': nominal, 'arbin': audit_arbin(workbooks, root, nominal),
            'cadex': audit_cadex([p for p in paths if p.suffix.lower() == '.txt'], root, nominal)}


def markdown(results):
    lines = ['# 原始工况实测盘点', '',
             '电流使用原始设备测量值。按采样点计算绝对幅值的算术均值和中位数，方向通过电流符号与设备操作字段确认。'
             '为区分静置读数，充、放电幅值统计均用 0.01 A 活动判据。', '',
             '倍率为实测电流除以标称容量，NASA、CS2、CX2 的分母依次为 2.00、1.10、1.35 Ah。'
             '充电同时给出近恒流段参考值，即达到该来源充电 P90 的 90% 的样本中位数。', '',
             '放电终止电压取每条记录中持续时间最长的放电段的最后一个带载电压，并报告中位数和 P10–P90。'
             '该值受采样和设备控制影响，可用于核对实测终止行为。设定截止电压若未出现在原始字段中，留待试验配置或随附说明核验。', '',
             '首末容量是最早和最晚可取得的正值放电容量，末条记录可能因中断或短周期而容量很低。'
             'Arbin 使用循环内 `Discharge_Capacity(Ah)` 累积计数器的净增加并登记复位，避免把工作簿累计量当作单周期容量。'
             'NASA 使用原始 `Capacity`。两者分别保留各自的计量口径。', '',
             '## 逐电芯摘要', '',
             '| 电芯 / 来源 | 原始数据文件 | 源计数 / 有带载放电 | 充电均值 / 中位数 / 高电流参考 (A) |'
             ' 放电均值 / 中位数 (A) | 充电高电流 / 放电中位数 (C) | 带载终止中位数 [P10, P90] (V) | 环境温度 | 首 / 末 (Ah) |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    fmt = lambda v: f'{v:.4f}'
    for cell in results:
        is_nasa = cell['source'] == 'NASA PCoE'
        entries = [(cell['source'], cell)] if is_nasa else [('Arbin', cell['arbin'])]
        if cell.get('cadex'):
            entries.append(('CADEX', cell['cadex']))
        for name, result in entries:
            alternative = name == 'CADEX'
            charge, discharge = result['charge'], result['discharge']
            charge_text = ' / '.join(fmt(charge[k]) for k in ('mean', 'median', 'high_current_median_a'))
            discharge_text = ' / '.join(fmt(discharge[k]) for k in ('mean', 'median'))
            end_v = result['principal_discharge_end_voltage_v']
            voltage_text = f"{fmt(end_v['median'])} [{fmt(end_v['p10'])}, {fmt(end_v['p90'])}]"
            counts = cell['file_formats'] if is_nasa else {k: v for k, v in cell['file_formats'].items()
                                                          if (k == '.txt') == alternative}
            files = ' + '.join(f'{v} {k}' for k, v in counts.items())
            if is_nasa:
                source_count = result['total_logged_operations']
                temp = ', '.join(f'{v:g} °C' for v in result['ambient_temperature_c_counts'])
            elif alternative:
                source_count = f"{result['all_export_discharge_records']}（含重叠导出）"
                observed = result['temperature_column']
                temp = f"未标定。Temperature {observed['min']:g}–{observed['max']:g}"
            else:
                source_count = str(result['source_cycle_records'])
                if result['all_export_cycle_records'] != result['source_cycle_records']:
                    source_count += f"（原导出 {result['all_export_cycle_records']}）"
                temp = '，'.join(result['temperature_headers']) or '无温度字段'
            cap = result['capacity_endpoints'] or result['integrated_capacity_endpoints']
            caps = '缺少可核验 Ah' if cap is None else f"{fmt(cap['first']['value_ah'])} / {fmt(cap['last']['value_ah'])}"
            if alternative and cap:
                caps += '（积分估算）'
            rates = f"{fmt(charge['high_current_c_rate'])} / {fmt(discharge['median_c_rate'])}"
            lines.append(f"| {cell['cell']} / {name} | {files} | {source_count} / {result['discharge_records']} | "
                         f"{charge_text} | {discharge_text} | {rates} | {voltage_text} | {temp} | {caps} |")
    lines += ['', '## 循环编号与记录边界', '',
              '- NASA 源计数是 MATLAB `cycle` 内的全部操作条数，含充电、放电和阻抗。放电条数可用于与 CALCE 的有放电计数对照。',
              '- CALCE Arbin 从逐点测量工作表读取周期，以工作簿的实测时间排列。局部 `Cycle_Index` 会重置。阶段记录包含仅休息或未完成放电的周期。'
              '通道及七个盘点字段逐点完全一致的整份工作簿只计一次，原始文件仍保留。',
              '- CADEX 文本中的 `Pgm cycle` 是程序字段。放电次数按负电流状态下的 `Discharge count` 统计。'
              '完全匹配的累计导出前缀只计一次。`Temperature` 传感器位置未标明。'
              '`Capacity` 无明确 Ah 单位，表中 CADEX Ah 是用电流和已交叉核对的分钟时间轴做相邻带载采样梯形积分，遗漏切换边界。',
              '- 混合来源电芯分别列出 Arbin 和 CADEX。CADEX 无绝对时钟，文件名日期用作排序参考。合并得到的带载放电日志条数见下表。',
              '- 同目录 JSON 给出采样数、电流分布、每次主放电电流中位数的频数、首末容量定位、各文件时间范围与潜在交叠。', '']
    mixed = [cell for cell in results if cell.get('cadex')]
    if mixed:
        lines += ['| 电芯 | Arbin 有带载放电 | CADEX 去重后放电 | 两源日志条数合计 |',
                  '| --- | ---: | ---: | ---: |']
        for cell in mixed:
            arbin, cadex = (cell[name]['discharge_records'] for name in ('arbin', 'cadex'))
            lines.append(f"| {cell['cell']} | {arbin} | {cadex} | {arbin + cadex} |")
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data' / 'raw')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'reports')
    parser.add_argument('--cells', nargs='+', choices=NASA_CELLS + CALCE_CELLS,
                        default=NASA_CELLS + CALCE_CELLS)
    args = parser.parse_args()
    root, output = args.raw_dir.resolve(), args.report_dir.resolve()
    if output.is_relative_to(root):
        parser.error('report directory cannot be inside raw data')
    results = []
    for cell in args.cells:
        read = audit_nasa if cell in NASA_CELLS else audit_calce
        results.append(read(root, cell))
        print(f'Checked {cell} ({len(results)}/{len(args.cells)})', file=sys.stderr, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'raw-conditions.json').write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + '\n', encoding='utf-8')
    (output / 'raw-conditions.md').write_text(markdown(results), encoding='utf-8')


if __name__ == '__main__':
    main()
