"""Generate observed EOL comparisons and a figure from retained capacity records."""

from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


THRESHOLD_RULES = {
    'CALCE': ('nominal_80pct', 'first5_median_80pct'),
    'NASA': ('nominal_70pct', 'nominal_75pct'),
}
RULE_LABELS = {
    'nominal_80pct': '额定 80%',
    'first5_median_80pct': '前 5 圈中位数 80%',
    'nominal_70pct': '额定 70%',
    'nominal_75pct': '额定 75%',
}


def _threshold(capacity: float, fraction: str) -> float:
    return float(Decimal(str(capacity)) * Decimal(fraction))


def eol_comparison(cycles: pd.DataFrame) -> pd.DataFrame:
    """Report first strictly below-threshold retained cycle and censoring evidence."""
    rows = []
    ordered = cycles.sort_values(['dataset', 'cell_id', 'cycle_index'])
    for cell_id, cell in ordered.groupby('cell_id', sort=False):
        first, last = cell.iloc[0], cell.iloc[-1]
        dataset = first['dataset']
        nominal = float(first['nominal_capacity_ah'])
        capacity = cell['capacity_ah']
        first5 = float(capacity.iloc[:5].median()) if len(cell) >= 5 else None
        if dataset == 'CALCE':
            thresholds = (_threshold(nominal, '0.80'),
                          _threshold(first5, '0.80') if first5 is not None else None)
        else:
            thresholds = (_threshold(nominal, '0.70'), _threshold(nominal, '0.75'))

        for rule, threshold in zip(THRESHOLD_RULES[dataset], thresholds):
            below = cell.loc[capacity < threshold] if threshold is not None else cell.iloc[:0]
            crossing = below.iloc[0] if not below.empty else None
            if threshold is None:
                status = 'insufficient_initial_cycles'
            else:
                status = 'observed' if crossing is not None else 'right_censored'
            recovered = False
            if crossing is not None:
                after_crossing = capacity.loc[cell['cycle_index'] > crossing['cycle_index']]
                recovered = bool(after_crossing.ge(threshold).any())
            rows.append({
                'cell_id': cell_id,
                'dataset': dataset,
                'protocol_group': first['protocol_group'],
                'retained_cycles': len(cell),
                'threshold_rule': rule,
                'threshold_ah': threshold,
                'nominal_capacity_ah': nominal,
                'first5_median_ah': first5,
                'first_capacity_ah': float(capacity.iloc[0]),
                'last_capacity_ah': float(capacity.iloc[-1]),
                'minimum_capacity_ah': float(capacity.min()),
                'status': status,
                'cleaned_eol_cycle': crossing['cycle_index'] if crossing is not None else None,
                'source_eol_cycle': crossing['source_cycle_index'] if crossing is not None else None,
                'eol_capacity_ah': crossing['capacity_ah'] if crossing is not None else None,
                'recovered_to_threshold_after_crossing': recovered,
                'last_cleaned_cycle': int(last['cycle_index']),
                'last_source_cycle': int(last['source_cycle_index']),
            })
    results = pd.DataFrame(rows)
    for column in ('cleaned_eol_cycle', 'source_eol_cycle'):
        results[column] = results[column].astype('Int64')
    return results


def _format_crossing(row: pd.Series) -> str:
    if row['status'] == 'insufficient_initial_cycles':
        return f"{RULE_LABELS[row['threshold_rule']]}：前 5 圈不足"
    label = f"{RULE_LABELS[row['threshold_rule']]} {row['threshold_ah']:.4f} Ah"
    if row['status'] == 'right_censored':
        return f"{label} · 未跌破（至 {row['last_cleaned_cycle']} / {row['last_source_cycle']}）"
    recovery = '†' if row['recovered_to_threshold_after_crossing'] else ''
    return (f"{label} · {row['cleaned_eol_cycle']} / {row['source_eol_cycle']}"
            f"（{row['eol_capacity_ah']:.4f} Ah）{recovery}")


def format_eol_table(eol: pd.DataFrame) -> str:
    """Compact Markdown comparing both requested EOL rules for each cell."""
    lines = [
        '| 电芯 | 前 5 圈中位数 (Ah) | 最低 / 末圈容量 (Ah) | 口径 A · 首次跌破（清洗圈 / 源圈） | 口径 B · 首次跌破（清洗圈 / 源圈） |',
        '| --- | ---: | ---: | --- | --- |',
    ]
    for cell_id, cell in eol.groupby('cell_id', sort=False):
        by_rule = cell.set_index('threshold_rule', drop=False)
        first, second = (by_rule.loc[rule] for rule in THRESHOLD_RULES[cell.iloc[0]['dataset']])
        initial = first['first5_median_ah']
        initial_text = '—' if pd.isna(initial) else f'{initial:.4f}'
        lines.append(f"| {cell_id} | {initial_text} | {first['minimum_capacity_ah']:.4f} / "
                     f"{first['last_capacity_ah']:.4f} | {_format_crossing(first)} | {_format_crossing(second)} |")
    if eol['recovered_to_threshold_after_crossing'].any():
        lines += ['', '† 此后有观测值回到阈值及以上，表中保留首次跌破时点。']
    return '\n'.join(lines)


PALETTE = ('#0072B2', '#D55E00', '#009E73', '#965899', '#BC8500', '#49566B')


def _capacity_panel(ax, cycles: pd.DataFrame, title: str, tags: tuple[str, ...], mixed_rates: bool) -> None:
    subset = cycles.loc[cycles['protocol_group'].isin(tags)].sort_values(['cell_id', 'cycle_index'])
    rebounds = []
    for color, (cell_id, cell) in zip(PALETTE, subset.groupby('cell_id', sort=False)):
        low_rate = cell.iloc[0]['protocol_group'].endswith('0.5C')
        label = f"{cell_id} · {'0.5 C' if low_rate else '1 C'}" if mixed_rates else cell_id
        style = '--' if mixed_rates and low_rate else '-'
        ax.plot(cell['cycle_index'], cell['capacity_ah'], color=color, linestyle=style,
                linewidth=1.38, label=label, alpha=0.95, zorder=2)
        change = cell['capacity_ah'].diff()
        marked = cell.assign(rebound_ah=change).loc[cell['is_regen'] & change.gt(0)]
        if not marked.empty:
            rebounds.append(marked[['cycle_index', 'capacity_ah', 'rebound_ah']].assign(color=color))
    if rebounds:
        top = pd.concat(rebounds).nlargest(2, 'rebound_ah')
        ax.scatter(top['cycle_index'], top['capacity_ah'], edgecolors=top['color'], facecolors='white',
                   s=34, marker='D', linewidths=1.18, zorder=4)
    ax.set_title(title, loc='left', fontsize=13, fontweight='bold', pad=9)
    ax.set_xlabel('Retained discharge cycle')
    ax.set_ylabel('Discharge capacity (Ah)')
    ax.grid(axis='y', color='#DDE4EC', linewidth=0.7)
    ax.margins(x=0.035, y=0.09)
    ax.tick_params(colors='#394759', length=3.5, width=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AEB9C6')
    if not subset.empty:
        ax.legend(loc='lower left', frameon=True, framealpha=0.96, facecolor='white',
                  edgecolor='#DDE4EC', ncols=2, fontsize=8, columnspacing=0.85,
                  handlelength=2.3, borderpad=0.58, borderaxespad=0.65)


def save_capacity_figure(cycles: pd.DataFrame, target: Path, *, split_cx2: bool = False) -> None:
    """Plot retained raw capacities. Diamonds mark the two largest increases per panel."""
    panels = [
        ('CALCE CS2 · 0.5 C', ('CALCE-CS2-0.5C',)),
        ('CALCE CS2 · 1 C', ('CALCE-CS2-1C',)),
    ]
    if split_cx2:
        panels += [('CALCE CX2 · 0.5 C', ('CALCE-CX2-0.5C',)),
                   ('CALCE CX2 · 1 C', ('CALCE-CX2-1C',))]
    else:
        panels += [('CALCE CX2 · measured rates', ('CALCE-CX2-0.5C', 'CALCE-CX2-1C'))]
    panels += [('NASA 18650 · 2 A, 24 °C', ('NASA-18650-2A',))]

    height = 10.8 if split_cx2 else 7.7
    count = len(panels)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.labelcolor': '#263648'}):
        fig, axes = plt.subplots((count + 1) // 2, 2, figsize=(11.9, height), facecolor='white')
        try:
            for index, (title, tags) in enumerate(panels):
                label = f'({chr(97 + index)})  {title}'
                _capacity_panel(axes.flat[index], cycles, label, tags, len(tags) > 1)
            for ax in list(axes.flat)[count:]:
                ax.set_axis_off()
            fig.suptitle('Discharge capacity by observed operating condition', x=0.08, y=0.987,
                         ha='left', fontsize=17, fontweight='bold', color='#172638')
            diamond = Line2D([], [], color='#394759', marker='D', markerfacecolor='white',
                             markeredgewidth=1.0, markersize=5, linestyle='None')
            fig.legend(handles=[diamond], labels=['Two largest flagged capacity increases per panel'],
                       loc='lower left', bbox_to_anchor=(0.067, 0.016), frameon=False,
                       fontsize=9, labelcolor='#394759', handlelength=1.0)
            fig.subplots_adjust(left=0.081, right=0.977, bottom=0.112 if not split_cx2 else 0.078,
                                top=0.900 if not split_cx2 else 0.930, hspace=0.48, wspace=0.27)
            fig.savefig(target, dpi=300, facecolor='white')
        finally:
            plt.close(fig)
