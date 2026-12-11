"""Read CALCE Arbin cycle records without changing instrument values."""

from pathlib import Path
import re

import numpy as np

if __package__:
    from .audit_raw_conditions import arbin_frames, floats, ranges
else:
    from audit_raw_conditions import arbin_frames, floats, ranges


CALCE_DUPLICATE_WORKBOOKS = {
    cell: (f'{cell}_2_4_11.xlsx', f'{cell}_2_10_11.xlsx') for cell in ('CS2_35', 'CS2_38')
}
CALCE_DUPLICATE_CYCLES = {cell: 50 for cell in CALCE_DUPLICATE_WORKBOOKS}


def workbook_tables(path):
    frames = sorted(arbin_frames(path, set()), key=lambda item: item[1][0, 6])
    if not frames:
        raise ValueError(f'{path}: Arbin channel could not be found')
    tables = []
    for name, frame in frames:
        channel = re.sub(r'(_\d+|\s+\(\d+\))$', '', name)
        values = np.column_stack([floats(column) for column in frame[:, :6].T])
        # Excel Date_Time has coarser precision than instrument Test_Time(s).
        dates = np.asarray(frame[:, 6], dtype='datetime64[ns]').view(np.int64)
        if np.any(dates == np.iinfo(np.int64).min):
            raise ValueError(f'{path}:{name}: missing instrument Date_Time')
        if tables:
            old_channel, sheets, old_values, old_dates = tables[-1]
            if (old_channel == channel and values[0, 0] == old_values[-1, 0] + 1
                    and values[0, 1] > old_values[-1, 1]):
                tables[-1] = (channel, sheets + (name,), np.concatenate((old_values, values)),
                              np.concatenate((old_dates, dates)))
                continue
        tables.append((channel, (name,), values, dates))
    return tables


def cycle_ranges(values, path):
    point, elapsed, cycle = values[:, :3].T
    if np.any(~np.isfinite(cycle)) or np.any(~np.isfinite(point)) or np.any(cycle != np.floor(cycle)) or np.any(point != np.floor(point)):
        raise ValueError(f'{path}: integer Cycle_Index and Data_Point are required')
    boundary = (np.diff(cycle) != 0) | (np.diff(point) <= 0) | (np.diff(elapsed) < 0)
    return ranges(boundary)


def verify_duplicate(kept, removed, data, expected_count):
    other = workbook_tables(removed)
    duplicates_equal = len(data) == len(other) and all(
        keep_channel == alias_channel
        and np.array_equal(keep_values, alias_values, equal_nan=True)
        and np.array_equal(keep_dates, alias_dates)
        for (keep_channel, _, keep_values, keep_dates), (alias_channel, _, alias_values, alias_dates)
        in zip(data, other)
    )
    count = sum(sum(1 for _ in cycle_ranges(values, kept)) for _, _, values, _ in data)
    if not duplicates_equal or count != expected_count:
        raise ValueError(f'Previously verified duplicate changed: {removed} vs {kept} ({count} cycles).')


def iter_calce_cycles(raw_dir: Path, cell: str):
    """Yield acquisition-ordered Arbin cycles while preserving trace samples and raw IDs.

    ``source_cycle_index`` is one-based after verified workbook duplicates are removed.
    ``timestamp_ns`` and ``sample_timestamp_ns`` use naive instrument Date_Time as epoch
    arithmetic without imposing a time zone. Test_Time(s) retains higher resolution.
    Only Arbin Excel logs are read, even when the same cell has separate CADEX files.
    """
    directory = raw_dir / 'calce' / cell.split('_')[0].lower() / 'extracted' / cell
    workbooks = sorted(path for path in directory.rglob('*') if path.suffix.lower() in ('.xlsx', '.xls'))
    if not workbooks:
        raise FileNotFoundError(f'No CALCE Arbin workbooks in {directory}')

    duplicate = CALCE_DUPLICATE_WORKBOOKS.get(cell)
    by_name = {path.name: path for path in workbooks}
    if duplicate and not all(name in by_name for name in duplicate):
        raise ValueError(f'Missing workbook in the verified duplicate pair for {cell}: {duplicate}')

    records = []
    for path in workbooks:
        if duplicate and path.name == duplicate[0]:
            continue
        tables = workbook_tables(path)
        if duplicate and path.name == duplicate[1]:
            verify_duplicate(path, by_name[duplicate[0]], tables, CALCE_DUPLICATE_CYCLES[cell])
        source_file = path.relative_to(raw_dir).as_posix()
        for _, sheets, values, dates in tables:
            for start, stop in cycle_ranges(values, path):
                records.append((int(dates[start]), source_file, sheets, values[start:stop], dates[start:stop]))

    records.sort(key=lambda item: (item[0], item[1], item[2], item[3][0, 0]))
    previous = None
    for index, (timestamp, source_file, sheets, values, dates) in enumerate(records, 1):
        point, elapsed, cycle, current, voltage, capacity = values.T
        points = point.astype(np.int64)
        local_cycle = int(cycle[0])
        reference = f"{source_file}#{'+'.join(sheets)}:cycle={local_cycle}:points={points[0]}-{points[-1]}"
        if previous is not None and timestamp <= previous:
            raise ValueError(f'Non-increasing source cycle timestamp in {cell}: {reference}')
        previous = timestamp
        yield {
            'source_cycle_index': index,
            'timestamp_ns': timestamp,
            'sample_timestamp_ns': dates,
            'reference': reference,
            'source_file': source_file,
            'workbook_sheets': sheets,
            'workbook_cycle_index': local_cycle,
            'points': points,
            'time_s': elapsed,
            'current_a': current,
            'voltage_v': voltage,
            'capacity_counter_ah': capacity,
        }
