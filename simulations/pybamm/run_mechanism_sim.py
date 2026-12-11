"""Run SEI-only SPMe protocol contrasts and compare them with round-4 observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import pybamm
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from early_features import GRID, STEP, peak


PARAMETERS = 'OKane2022'
OPTIONS = {'SEI': 'solvent-diffusion limited', 'thermal': 'isothermal', 'SEI film resistance': 'distributed'}
SOLVER = {'rtol': 1e-6, 'atol': 1e-8}
PERIOD = '5 seconds'
IC_WINDOW = 21
IC_ORDER = 3
REQUESTED_CYCLES = 60
TIME_CAP_S = 60
SEI_Q = 'Loss of capacity to negative SEI [A.h]'
SEI_L = 'X-averaged negative SEI thickness [m]'
TOTAL_LLI = 'Loss of lithium inventory, including electrolyte [%]'
PARTICLE_LLI = 'Loss of lithium inventory [%]'
CONDITIONS = {
    'CALCE_0.5C': ('CALCE', .5, 2.7, 25, .5, .05/1.35, 50),
    'CALCE_1C': ('CALCE', 1., 2.7, 25, .5, .05/1.35, 50),
    'NASA_2.7V': ('NASA', 1., 2.7, 24, .75, .01, 30),
    'NASA_2.5V': ('NASA', 1., 2.5, 24, .75, .01, 30),
    'NASA_2.2V': ('NASA', 1., 2.2, 24, .75, .01, 30),
}
METRICS = {
    'capacity_slope_pct_nominal_per_100_cycles': '容量斜率 (%额定/100 圈)',
    'initial_average_voltage_v': '首圈平均电压 (V)',
    'average_voltage_decrease_mv': '平均电压降 (mV)',
    'ic_peak_height_change_per_nominal_per_v': 'IC 峰高变化 (1/V，按额定归一)',
    'ic_peak_shift_mv': 'IC 峰位变化 (mV)',
}


def overrides(condition):
    _, _, cutoff, temperature, *_ = CONDITIONS[condition]
    return {'Lower voltage cut-off [V]': cutoff, 'Upper voltage cut-off [V]': 4.2,
            'Ambient temperature [K]': temperature + 273.15,
            'Initial temperature [K]': temperature + 273.15}


def get_ic(v, q):
    order, inverse, count = np.unique(v, return_inverse=True, return_counts=True)
    if order[0] > GRID[0] + 1e-7 or order[-1] < GRID[-1] - 1e-7:
        raise ValueError(f'Simulation misses the round-4 grid ({order[0]:.6f} to {order[-1]:.6f} V)')
    q_grid = np.interp(GRID, order, np.bincount(inverse, weights=q)/count)
    return peak(-savgol_filter(q_grid, IC_WINDOW, IC_ORDER, deriv=1, delta=STEP, mode='interp'))


def capacity_at_27(v, q):
    crossing = np.flatnonzero(v <= 2.7 + 1e-7)
    if not len(crossing) or crossing[0] == 0:
        raise ValueError('Trace does not cross the 2.7 V reference')
    i = crossing[0]
    if abs(v[i] - 2.7) < 1e-7:
        return float(q[i])
    weight = (v[i-1] - 2.7)/(v[i-1] - v[i])
    return float(q[i-1] + weight*(q[i]-q[i-1]))


def run_condition(condition, n_cycles, output, state):
    dataset, rate, cutoff, temp, charge, tail, window = CONDITIONS[condition]
    model = pybamm.lithium_ion.SPMe(OPTIONS)
    p = pybamm.ParameterValues(PARAMETERS)
    p.update(overrides(condition))
    nominal = float(p['Nominal cell capacity [A.h]'])
    protocol = (f'Discharge at {rate:g}C until {cutoff:g} V',
                f'Charge at {charge:g}C until 4.2 V',
                f'Hold at 4.2 V until {tail*nominal:.12g} A')
    experiment = pybamm.Experiment([protocol] * n_cycles, period=PERIOD)
    variables = ['Voltage [V]', 'Current [A]', TOTAL_LLI, PARTICLE_LLI, SEI_Q, SEI_L]
    solver = pybamm.IDAKLUSolver(**SOLVER, output_variables=variables,
                                  options={'num_threads': 1, 'num_solvers': 1})
    sim = pybamm.Simulation(model, parameter_values=p, experiment=experiment, solver=solver)
    state.write_text('solving', encoding='ascii')
    start = time.perf_counter()
    solution = sim.solve(initial_soc=1, calc_esoh=False)
    elapsed = time.perf_counter() - start
    state.write_text('solved', encoding='ascii')
    if len(solution.cycles) != n_cycles:
        raise ValueError(f'{condition}: reached {len(solution.cycles)}/{n_cycles} cycles')
    records = []
    for i, cycle in enumerate(solution.cycles, 1):
        if len(cycle.steps) != 3 or any('event' not in s.termination for s in cycle.steps):
            raise ValueError(f'{condition}/{i}: unexpected charge/discharge termination {[s.termination for s in cycle.steps]}')
        step = cycle.steps[0]
        t, v, current = (step.t, step['Voltage [V]'].entries, step['Current [A]'].entries)
        if abs(v[-1] - cutoff) > .002 or np.any(np.diff(t) <= 0) or not np.allclose(current, rate*nominal, atol=1e-5):
            raise ValueError(f'{condition}/{i}: failed realized current, time or cutoff verification')
        q = np.r_[0., np.cumsum((current[1:] + current[:-1])*np.diff(t)/7200)]
        records.append({'cycle': i, 'capacity_ah': capacity_at_27(v, q) if dataset == 'NASA' else float(q[-1]),
                        'full_capacity_ah': float(q[-1]), 'average_voltage_v': float(np.trapezoid(v, q)/q[-1]),
                        'terminal_voltage_v': float(v[-1]), 'lli_pct': float(step[TOTAL_LLI].entries[-1]),
                        'particle_lli_pct': float(step[PARTICLE_LLI].entries[-1]),
                        'sei_loss_ah': float(step[SEI_Q].entries[-1]), 'sei_nm': float(step[SEI_L].entries[-1]*1e9),
                        'simulated_discharge_end_hours': float(t[-1]/3600),
                        **(get_ic(v, q) if i <= window else {})})
    frame = pd.DataFrame(records)
    a, b, end = records[0], records[window-1], records[-1]
    if np.any(np.diff(frame.sei_loss_ah) < -1e-7) or end['lli_pct'] <= a['lli_pct']:
        raise ValueError(f'{condition}: SEI/LLI accumulation check failed')
    slope = float(np.polyfit(frame.cycle[:window], frame.capacity_ah[:window], 1)[0])
    row = {'condition_id': condition, 'dataset': dataset, 'temperature_c': temp, 'discharge_c_rate': rate,
           'discharge_cutoff_v': cutoff, 'charge_c_rate': charge, 'charge_cv_cutoff_a': tail*nominal,
           'nominal_cell_capacity_ah': nominal, 'parameter_set': PARAMETERS, 'model': 'SPMe',
           'sei_mechanism': OPTIONS['SEI'], 'solver': 'IDAKLUSolver', 'simulated_cycles': n_cycles,
           'feature_window_cycles': window, 'solve_seconds': elapsed, 'ic_window_points': IC_WINDOW,
           'ic_grid_spacing_v': STEP, 'ic_sg_order': IC_ORDER,
           'capacity_scope': 'to_2.7V' if dataset == 'NASA' else 'full_discharge',
           'capacity_slope_ah_per_cycle': slope, 'capacity_slope_pct_nominal_per_100_cycles': slope*1e4/nominal,
           'capacity_slope_full_discharge_ah_per_cycle': float(np.polyfit(frame.cycle[:window], frame.full_capacity_ah[:window], 1)[0]),
           'initial_average_voltage_v': a['average_voltage_v'],
           'average_voltage_decrease_mv': 1000*(a['average_voltage_v']-b['average_voltage_v']),
           'ic_peak_height_change_per_nominal_per_v': (b['ic_peak_height_ah_per_v']-a['ic_peak_height_ah_per_v'])/nominal,
           'ic_peak_shift_mv': 1000*(b['ic_peak_voltage_v']-a['ic_peak_voltage_v']),
           'ic_peak_area_change_ah': b['ic_peak_area_ah']-a['ic_peak_area_ah'],
           'lli_increment_pct_points': b['lli_pct']-a['lli_pct'],
           'lli_slope_pct_points_per_cycle': float(np.polyfit(frame.cycle[:window], frame.lli_pct[:window], 1)[0]),
           'max_cutoff_error_mv': float((frame.terminal_voltage_v-cutoff).abs().max()*1e3)}
    for tag, metrics in [('initial', a), ('at_window', b), ('last', end)]:
        row.update({f'{field}_{tag}': metrics[field] for field in ('capacity_ah', 'full_capacity_ah', 'lli_pct',
                    'particle_lli_pct', 'sei_loss_ah', 'sei_nm', 'simulated_discharge_end_hours')})
    for tag, metrics in [('initial', a), ('at_window', b)]:
        row.update({f'{field}_{tag}': metrics[field] for field in ('ic_peak_height_ah_per_v',
                    'ic_peak_voltage_v', 'ic_peak_area_ah')})
    output.write_text(json.dumps(row, allow_nan=False), encoding='utf-8')


def run_trial(condition, cycles, stage):
    output, state, log = (stage / f'{condition}_{cycles}.{ext}' for ext in ('json', 'state', 'log'))
    args = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', condition, str(cycles), str(output), str(state)]
    with log.open('wb') as handle, subprocess.Popen(args, stdout=handle, stderr=handle) as worker:
        launched, solve_detected = time.monotonic(), None
        while worker.poll() is None:
            status = state.read_text(encoding='ascii') if state.exists() else ''
            now = time.monotonic()
            if status == 'solving':
                solve_detected = solve_detected or now
                if now-solve_detected > (TIME_CAP_S if cycles == REQUESTED_CYCLES else 180):
                    worker.kill()
                    worker.wait()
                    return None, now-solve_detected
            if now-launched > 250 or not status and now-launched > 30:
                worker.kill()
                raise TimeoutError(f'{condition}: worker start or postprocessing timed out')
            time.sleep(.10)
    if worker.returncode:
        raise RuntimeError(f'{condition}: worker failed\n{log.read_text(encoding="utf-8", errors="replace")[-2500:]}')
    return json.loads(output.read_text(encoding='utf-8')), None


def run_full(condition, stage):
    row, timeout = run_trial(condition, REQUESTED_CYCLES, stage)
    if row is not None and row['solve_seconds'] > TIME_CAP_S:
        timeout, row = row['solve_seconds'], None
    if row is None:
        row, fallback_timeout = run_trial(condition, 50, stage)
        if row is None:
            raise TimeoutError(f'{condition}: 50-cycle retry exceeded {fallback_timeout:.1f} s')
    return {**row, 'fallback_from_60': timeout is not None,
            'first_attempt_elapsed_s': float(timeout) if timeout is not None else np.nan}


def measured_metrics():
    features = pd.read_parquet(ROOT / 'data/processed/early_cell_features.parquet')
    f = features.loc[features.sg_window_points == IC_WINDOW].copy()
    lookup = pd.read_parquet(ROOT / 'data/processed/benchmark_cycles.parquet', columns=[
        'cell_id', 'nominal_capacity_ah', 'nominal_discharge_c_rate', 'program_discharge_cutoff_v'])
    f = f.merge(lookup.drop_duplicates(), on='cell_id', validate='one_to_one')
    f['capacity_slope_pct_nominal_per_100_cycles'] = f.capacity_slope_ah_per_cycle*1e4/f.nominal_capacity_ah
    f['initial_average_voltage_v'] = f.average_voltage_v-f.average_voltage_v_change
    f['average_voltage_decrease_mv'] = -1000*f.average_voltage_v_change
    f['ic_peak_height_change_per_nominal_per_v'] = f.ic_peak_height_ah_per_v_change/f.nominal_capacity_ah
    f['ic_peak_shift_mv'] = 1000*f.ic_peak_voltage_v_change
    f['condition_id'] = [f'CALCE_{rate:g}C' if data == 'CALCE' else f'NASA_{cutoff:.1f}V'
                         for data, rate, cutoff in zip(f.dataset, f.nominal_discharge_c_rate, f.program_discharge_cutoff_v)]
    return f


def compare(priors, measured):
    s = priors.set_index('condition_id')
    m = measured.groupby('condition_id')[list(METRICS)].median()
    rows = ['| 对照（后减前） | 指标 | 仿真差 | 实测电芯中位数差 | 方向 |',
            '| --- | --- | ---: | ---: | --- |']
    for a, b, name in [('CALCE_0.5C', 'CALCE_1C', 'CALCE 0.5C → 1C'),
                       ('NASA_2.7V', 'NASA_2.5V', 'NASA 2.7 → 2.5 V'),
                       ('NASA_2.5V', 'NASA_2.2V', 'NASA 2.5 → 2.2 V')]:
        for metric, text in METRICS.items():
            x, y = float(s.loc[b, metric]-s.loc[a, metric]), float(m.loc[b, metric]-m.loc[a, metric])
            signs = tuple(0 if abs(value) < 1e-8 else np.sign(value) for value in (x, y))
            relation = '一致' if signs[0] == signs[1] and signs[0] else (
                '一侧/两侧平坦' if 0 in signs else '相反')
            rows.append(f'| {name} | {text} | {x:+.5g} | {y:+.5g} | {relation} |')
    return '\n'.join(rows)


def plot(priors, measured, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.8), layout='constrained')
    s = priors.set_index('condition_id')
    measures = [('capacity_slope_pct_nominal_per_100_cycles', 'Capacity slope\n(% nominal / 100 cycles)'),
                ('average_voltage_decrease_mv', 'Average-voltage drop\n(mV, first − last)'),
                ('ic_peak_height_change_per_nominal_per_v', 'IC peak-height change\n(per nominal Ah / V)')]
    for row, keys, ticks in [(axes[0], list(CONDITIONS)[:2], ['0.5C', '1C']),
                             (axes[1], list(CONDITIONS)[2:], ['2.7 V', '2.5 V', '2.2 V'])]:
        for ax, (metric, label) in zip(row, measures):
            raw = [measured.loc[measured.condition_id == key, metric].to_numpy() for key in keys]
            ax.plot(range(len(keys)), [np.median(y) for y in raw], 'o-', color='#0072B2', label='Measured median')
            for i, values in enumerate(raw):
                ax.scatter(np.full(len(values), i), values, facecolors='none', edgecolors='#0072B2', alpha=.6, s=22)
            ax.plot(range(len(keys)), s.loc[keys, metric], 's--', color='#D55E00', label='SPMe + SEI')
            ax.axhline(0, color='#9aa0a8', linewidth=.7)
            ax.set_xticks(range(len(keys)), ticks)
            ax.set_ylabel(label)
            ax.grid(axis='y', alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].set_title('CALCE · rate contrast · first 50 discharges')
    axes[1, 1].set_title('NASA · cutoff contrast · first 30 discharges')
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def parameter_inventory():
    p = pybamm.ParameterValues(PARAMETERS)
    rows = []
    for key, value in sorted(p.items()):
        if callable(value):
            code = inspect.getsource(value)
            value = f'{value.__module__}.{value.__name__}; source sha256={hashlib.sha256(code.encode()).hexdigest()}'
        rows.append(f'{key} = {value}')
    return '\n'.join(rows)


def report(priors, measured, comparison):
    run = ['| 工况 | 温度 / 放电倍率 / 截止 | 周期 | 求解秒数 | 最大截止误差 (mV) | 观察窗口 LLI 增量 (百分点) | 末圈 LLI (%) |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in priors.itertuples():
        timing = f'{r.solve_seconds:.2f}'
        if r.fallback_from_60:
            timing += f'（60 圈尝试在 {r.first_attempt_elapsed_s:.1f} s 中止）'
        run.append(f'| {r.condition_id} | {r.temperature_c} °C / {r.discharge_c_rate:g}C / {r.discharge_cutoff_v:g} V | {r.simulated_cycles} | {timing} | {r.max_cutoff_error_mv:.4f} | {r.lli_increment_pct_points:.5f} | {r.lli_pct_last:.5f} |')
    calce = measured[measured.dataset == 'CALCE'].copy()
    calce['family'] = calce.cell_id.str.split('_').str[0]
    calce_check = []
    for family, frame in calce.groupby('family'):
        med = frame.groupby('nominal_discharge_c_rate')['capacity_slope_pct_nominal_per_100_cycles'].median()
        calce_check.append(f'{family} 从 {med.loc[.5]:.3f} 到 {med.loc[1.]:.3f} %额定/100 圈')
    model = pybamm.lithium_ion.SPMe(OPTIONS)
    a, b, c, d, e = [row for row in priors.set_index('condition_id').loc[list(CONDITIONS)].itertuples()]
    resolved = json.dumps(dict(model.options), indent=2, default=str)
    mesh = {getattr(k, 'name', str(k)): v for k, v in model.default_var_pts.items()}
    protocol = json.dumps({key:overrides(key) for key in CONDITIONS}, indent=2)
    return f"""# 第 5 轮 PyBaMM 机理先验与实测对照

## 模型、控制方程与用途

PyBaMM {pybamm.__version__}，SPMe，{PARAMETERS}，{OPTIONS['SEI']}，IDAKLUSolver。SPMe 包含两极代表性球形颗粒内的径向 Fick 固相扩散、电解液厚度方向的盐输运、小扰动下的电解液极化修正及对称 Butler–Volmer 反应动力学。负极 SEI 的溶剂扩散通量受膜厚限制，基础副反应电流密度为 `j_SEI = −F D_sol c_sol / L_SEI`，PyBaMM 施加温度因子。副反应消耗可循环锂并使 SEI 增厚；分布式膜电阻用膜厚与电阻率改变反应过电势。模型开启该退化途径，用于提供受控协议下的物理先验。

选用等温边界。模型关闭独立接触电阻、析锂、颗粒开裂、SEI on cracks、SEI 孔隙率反馈和 LAM。LLI 使用包含电解液的库存百分比，并另存颗粒口径与负极 SEI 耗锂对应容量。实验中未直接测得 LLI，IC 峰也只能作为诊断特征。

## 协议与收敛

统一采用 5 Ah 参考参数集，以 C 倍率对齐负载。CALCE 取 25 °C 作为受控场景，保留工作簿无环境温度字段的事实。放电为 0.5C / 1C 至 2.7 V，充电为 0.5C 到 4.2 V 后恒压，停止电流按 CX2 的 0.05 A/1.35 Ah 比例缩放至参考模型（0.185185 A）。CS2 的对应相对停止电流略高。NASA 取 24 °C，1C 对应实测 2 A/2 Ah；充电按实测 1.5 A/2 Ah 折为 0.75C，CV 按 0.02 A/2 Ah 折为 0.01C（参考模型 0.05 A）。从 SOC=1 开始，各圈按放电、CC、CV 排列；未复刻静置或 EIS，未将额定容量参数单独改成 1.1/1.35/2 Ah。

{chr(10).join(run)}

默认尝试 60 圈，求解超过 60 秒时重跑 50 圈。输出步距 {PERIOD}，初始 SOC=1，关闭 eSOH 后处理，IDAKLU 容差 `{SOLVER}`，单线程。五个工况逐圈核验恒流和真实电压终止事件。

## 同口径对照

使用第 4 轮同一 2.700–3.900 V 网格（5 mV），三阶 SG 21 点，按 `−dQ/dV` 用相同峰检索，11 点实验结果保留作后续稳健性对照。采用 CALCE 第 1–50 圈和 NASA 第 1–30 圈。斜率按额定容量归一为每 100 圈变化量；IC 峰高变化按额定容量归一。平均电压为主带载段能量/该段覆盖容量，平均电压降定义为首圈减末圈。负值表示平均电压回升，也会受初始状态和工作电压积分区间影响，不能单独等同于内阻变化。NASA 容量斜率使用 2.7 V 容量，与 MAT 的观测口径对齐；完整截止深度下的容量及斜率另外落盘。

实测基于电芯级中位数，CALCE 两倍率样本数为 4/8，NASA 三截止样本数为 1/2/1。方向由两条件的差计算，绝对差小于 1e−8 记为零。方向一致只表示本批观察的符号一致，峰位受 5 mV 分辨率约束。以下实测统计用于诊断，先验表不写入任何实测退化轨迹、寿命标签或跨折统计量。

{comparison}

CALCE 仿真的 0.5C、1C 从仿真开始到第 50 圈放电结束分别经历 {a.simulated_discharge_end_hours_at_window:.2f}、{b.simulated_discharge_end_hours_at_window:.2f} 小时，LLI 早期增量分别为 {a.lli_increment_pct_points:.5f}、{b.lli_increment_pct_points:.5f} 个百分点。1C 增大传输极化，能解释首圈电压更低；0.5C 每圈累计时间更长，在该溶剂扩散型 SEI 模型中造成更多锂库存损失，与模拟容量按圈衰减略快的方向相符。实测升至 1C 后容量下降反而更快，且 CS2、CX2 分开看也成立。

NASA 随截止由 2.7、2.5 降至 2.2 V，仿真窗口 LLI 增量依次为 {c.lli_increment_pct_points:.5f}、{d.lli_increment_pct_points:.5f}、{e.lli_increment_pct_points:.5f} 个百分点。模拟三组采用同一化学参数，观测到的差别较小；实测 2.5 V 组的早期容量衰减斜率比 2.7 V 与 2.2 V 两组都陡。现有每组 1/2/1 只电芯，无法将该非单调差别单独归因于截止电压。两步比较的模拟峰位变化在 5 mV 网格下无组间差别，实测则分别为 −15、+15 mV。

CALCE 按规格分开复核容量斜率，{'；'.join(calce_check)}。参考参数决定颗粒扩散、导电率、OCP 和 SEI 动力学，无法表示 CALCE 各电芯的 LiCoO₂、几何及倍率/规格交互。NASA 的截止组混入电芯个体差异。更深截止扩展低电压放电区并改变当圈充放电耗时，影响积分平均电压与逐圈 SEI 副反应累积；1C 增大的传输极化也可能伴随每圈较短的暴露时间。SEI-only 模型没有实测里可能存在的接触电阻演化、LAM、开裂或温升贡献，因此量值及部分趋势存在差异。未使用目标电芯拟合参数。可将表中量作为协议级特征，配合实测特征使用，不能直接当作电芯健康或寿命标注。

资料 [PyBaMM 参数集](https://docs.pybamm.org/en/stable/source/api/parameters/parameter_sets.html) · [SEI 反应方程](https://docs.pybamm.org/en/stable/_modules/pybamm/models/submodels/interface/sei/sei_growth.html) · [CALCE 充放电协议](https://calce.umd.edu/battery-data) · [NASA 数据字段](https://catalog.data.gov/dataset/li-ion-battery-aging-datasets)

## 完整设定与复现

使用 PyBaMM 安装包中的 OKane2022 官方函数。下列函数的 SHA-256 针对同版本安装包的 Python 源函数文本。每个工况仅覆盖显式列出的温度/电压参数。默认离散网格点 `{mesh}`。

```json
{resolved}
```

覆盖参数：

```json
{protocol}
```

基础参数全集：

```text
{parameter_inventory()}
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=4, metavar=('CONDITION', 'CYCLES', 'OUTPUT', 'STATE'))
    args = parser.parse_args()
    if args.worker:
        condition, cycles, output, state = args.worker
        run_condition(condition, int(cycles), Path(output), Path(state))
        return
    directory = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.round5-', dir=directory) as tmp:
        stage = Path(tmp)
        with ThreadPoolExecutor(max_workers=2) as pool:
            records = list(pool.map(lambda condition: run_full(condition, stage), CONDITIONS))
        priors = pd.DataFrame(records)
        measured = measured_metrics()
        compare_table = compare(priors, measured)
        artifacts = {
            'condition_physics_priors.parquet': directory,
            'pybamm_mechanism_validation.png': ROOT / 'paper' / 'figures',
            'pybamm-mechanism-round5.md': ROOT / 'reports',
        }
        priors.to_parquet(stage / 'condition_physics_priors.parquet', index=False, compression='zstd')
        plot(priors, measured, stage / 'pybamm_mechanism_validation.png')
        (stage / 'pybamm-mechanism-round5.md').write_text(report(priors, measured, compare_table), encoding='utf-8')
        for name, destination in artifacts.items():
            (stage / name).replace(destination / name)
    print(f'PyBaMM {pybamm.__version__} | SPMe | {PARAMETERS} | {OPTIONS["SEI"]} | IDAKLUSolver | SG21')
    print(priors[['condition_id', 'temperature_c', 'discharge_c_rate', 'discharge_cutoff_v', 'simulated_cycles',
                  'solve_seconds', 'lli_increment_pct_points']].round(5).to_string(index=False))
    print(compare_table)


if __name__ == '__main__':
    main()
