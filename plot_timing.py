"""Choose saved stage_timings.csv and plot processing time as coloured areas."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASELINE = Path(__file__).resolve().parent
STAGES = [
    ('detection_ms', 'Object detection', '#3b82f6'),
    ('segmentation_ms', 'Segmentation', '#14b8a6'),
    ('depth_ms', 'Depth model', '#a78bfa'),
    ('position_occlusion_ms', '3D + occlusion', '#fbbf24'),
    ('kalman_ms', 'Kalman filter', '#fb7185'),
]


try:   # the detector list lives in python-pipeline/object_pose_estimator/observation_models.py
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'python-pipeline'))
    from object_pose_estimator.observation_models import DETECTOR_MODELS
    from object_pose_estimator.offline_runner import detector_of as _detector_of
    DETECTOR_LABELS = {name: spec['label'] for name, spec in DETECTOR_MODELS.items()}
except Exception:   # plotting still works without the pipeline package
    DETECTOR_LABELS = {'gdino': 'Grounding DINO', 'yoloworld': 'YOLO-World', 'yoloe': 'YOLOE'}
    _detector_of = None


def detector_name(run):
    """Detector name of a saved run (folder name, run_info.json or saved files). Old runs -> gdino."""
    if _detector_of is not None:
        return _detector_of(run)
    # Fallback: <detector>_<test>[_<suffix>] or <timestamp>_<id>_<test>_<detector>[_<suffix>]
    match = (re.match(r'^([a-z0-9-]+)_(?:detection|full-pipeline|segmentation|3d-measurements|kalman-only)(?:_|$)',
                      run.name)
             or re.match(r'^\d{8}_\d{6}_[0-9a-f]{8}_[a-z0-9-]+_(gdino|yoloworld|yoloe)(?:_|$)', run.name))
    if match:
        return match.group(1)
    info = run / 'run_info.json'
    if info.is_file():
        detector = json.loads(info.read_text(encoding='utf-8')).get('detector')
        if detector:
            return detector
    path = run / 'timing' / 'timing_summary.json'
    if not path.is_file():
        path = run / 'timing_summary.json'
    if path.is_file():
        info = json.loads(path.read_text(encoding='utf-8'))
        if info.get('detector'):
            return info['detector']
        model = str(info.get('detection_model', '')).lower()
        if 'yoloe' in model:
            return 'yoloe'
        if 'world' in model:
            return 'yoloworld'
    return 'gdino'


def choose_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=root, title='Choose stage_timings.csv from a test run',
            initialdir=str(BASELINE / 'results'),
            filetypes=[('Timing data', 'stage_timings.csv')])
    finally:
        root.destroy()


def plot_timing(path, show=True, keep_open=False):
    with path.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError('This test has no saved timing rows.')
    steps = np.array([int(row['step']) for row in rows])
    values = np.array([[float(row[key]) / 1000 for row in rows] for key, _, _ in STAGES])
    total = values.sum(axis=0)
    labels = [name for _, name, _ in STAGES]
    colors = [color for _, _, color in STAGES]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, (ax, bars) = plt.subplots(2, 1, figsize=(12, 8),
            gridspec_kw={'height_ratios': [3, 1]}, layout='constrained')
        fig.set_facecolor('#f8fafc')
        fig.suptitle('Where does the processing time go?', fontsize=21, fontweight='bold', x=.06, ha='left')
        ax.set_title(f'{path.parent.name}  |  {len(rows)} saved processing steps',
                     loc='left', fontsize=11, color='#475569', pad=14)
        ax.stackplot(steps, *values, labels=labels, colors=colors, alpha=.92)
        ax.plot(steps, total, color='#0f172a', linewidth=1.4, label='Total of shown stages')
        ax.set(xlabel='Processing step', ylabel='Processing time per step (seconds)', ylim=(0, None))
        if len(steps) == 1:
            ax.set_xlim(steps[0]-.5, steps[0]+.5)
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
        means = values.mean(axis=1)
        left = 0
        for name, color, mean in zip(labels, colors, means):
            bars.barh([0], [mean], left=left, color=color, height=.45)
            if mean > means.sum()*.065:
                bars.text(left+mean/2, 0, f'{mean:.2f} s', ha='center', va='center', fontsize=10)
            left += mean
        bars.axvline(total.mean(), color='#0f172a', linewidth=1.2)
        bars.set(yticks=[], xlabel='Mean stage time per step (seconds)', ylim=(-.6, .6))
        bars.set_title(f'Mean stage total {total.mean():.2f} s  |  Median {np.median(total):.2f} s  |  95th percentile {np.percentile(total,95):.2f} s',
                       loc='left', fontsize=11)
        bars.grid(axis='x', alpha=.16)
        bars.set_axisbelow(True)
        fig.supxlabel('Five processing stages only; loading, saving and overhead excluded. All saved steps included. Skipped stages contribute zero.',
                      fontsize=9, color='#475569')
        run = path.parent.parent if path.parent.name == 'timing' else path.parent
        output = run / 'plots' / f'processing_time_{detector_name(run)}.png'
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
        print(f'Saved: {output}')
        if show:
            plt.show()
        if not keep_open:
            plt.close(fig)
    return output


# ---------------------------------------------------------------- runtime table
# VS Code: set RUNTIME_TABLE = True and choose Run Python File (or: python plot_timing.py --table).
RUNTIME_TABLE = False
# Column title -> run folder name in results/<bag>/<bag>_0/
RUNTIME_RUNS = {
    'Grounding DINO + SAM2': 'gdino_full-pipeline',
    'YOLOE-26l': 'yoloe26-l_full-pipeline',
}
RUNTIME_OUTPUT = BASELINE / 'results' / 'runtime_table.xlsx'


def _compute_seconds(path):
    """Compute time per step (the five stages, = compute_ms) in s; the first step (cold start) is left out."""
    with path.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    return [sum(float(row[key]) for key, _, _ in STAGES) / 1000 for row in rows[1:]]


def _runtime_text(seconds):
    if not seconds:
        return '-'
    mean = float(np.mean(seconds))
    return f'{mean:.2f}s ({1 / mean:.1f}Hz)'


def _difference_text(first, last):
    """last run minus first run: time per step (s) and rate (Hz)."""
    if not first or not last:
        return '-'
    a, b = float(np.mean(first)), float(np.mean(last))
    return f'{b - a:+.2f}s ({1 / b - 1 / a:+.1f}Hz)'


def runtime_table(runs=None, output=None):
    """Mean compute time per step for every bag (rows) and run (columns), a mean row and
    a difference column (last run minus first run). Same layout as the detection hit-rate table.

    Reads results/<bag>/<bag>_0/<run>/timing/stage_timings.csv and writes results/runtime_table.xlsx.
    Time = detection + segmentation + depth + 3D/occlusion + Kalman (compute_ms); loading and saving
    are excluded and the first step (cold start) is left out. Hz = 1 / mean time."""
    runs = runs or RUNTIME_RUNS
    output = Path(output or RUNTIME_OUTPUT)
    results = BASELINE / 'results'
    bags = sorted(folder for folder in results.glob('*/*_0')
                  if any((folder / run / 'timing' / 'stage_timings.csv').is_file() for run in runs.values()))
    if not bags:
        raise ValueError(f'No stage_timings.csv found for {list(runs.values())} in {results}')
    titles = list(runs)
    difference = len(titles) > 1
    header = ['Bags', *titles] + (['Difference'] if difference else [])
    body, pooled = [], {title: [] for title in titles}
    for bag in bags:
        per_run = []
        for title in titles:
            path = bag / runs[title] / 'timing' / 'stage_timings.csv'
            per_run.append(_compute_seconds(path) if path.is_file() else [])
            pooled[title] += per_run[-1]
        body.append([bag.parent.name, *map(_runtime_text, per_run)]
                    + ([_difference_text(per_run[0], per_run[-1])] if difference else []))
    mean = [pooled[title] for title in titles]
    body.append(['Mean', *map(_runtime_text, mean)] + ([_difference_text(mean[0], mean[-1])] if difference else []))

    widths = [max(len(str(row[i])) for row in [header, *body]) + 2 for i in range(len(header))]
    for row in [header, *body]:
        print(''.join(f'{value:<{widths[0]}}' if i == 0 else f'{value:>{widths[i]}}' for i, value in enumerate(row)))

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Runtime'
    thin, thick = Side(style='thin'), Side(style='thick')
    rows = [['Mean compute time per step per bag and detector'], header, *body]
    top, left = 2, 2   # start at B2, so the outer lines are visible all round (as the hit-rate table)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            sheet.cell(top + i, left + j, value)
    title, head, last = top, top + 1, top + len(rows) - 1
    first_col, last_col = left, left + len(header) - 1
    sheet.merge_cells(start_row=title, start_column=first_col, end_row=title, end_column=last_col)
    # thick: around the table, around the title, under the header, above the mean row; thin everywhere else
    thick_top, thick_bottom = {title, head, head + 1, last}, {title, head, last - 1, last}
    for r in range(title, last + 1):
        for c in range(first_col, last_col + 1):
            cell = sheet.cell(r, c)
            cell.border = Border(left=thick if c == first_col or r == title else thin,
                                 right=thick if c == last_col or r == title else thin,
                                 top=thick if r in thick_top else thin,
                                 bottom=thick if r in thick_bottom else thin)
            if r in (title, head, last):   # bold: title, column headings and the mean row
                cell.font = Font(name=cell.font.name, size=cell.font.sz, bold=True)   # standard font, only bold
    sheet.cell(title, first_col).alignment = Alignment(horizontal='center')
    sheet.column_dimensions['B'].width = 33
    for c in range(first_col + 1, last_col + 1):
        sheet.column_dimensions[sheet.cell(1, c).column_letter].width = max(16, len(header[c - left]) + 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        workbook.save(output)
    except PermissionError:
        raise PermissionError(f'Close {output.name} in Excel and run again.') from None
    print(f'Saved: {output}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timings', nargs='?', type=Path)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--table', action='store_true',
                        help='Write results/runtime_table.xlsx (all bags, runs in RUNTIME_RUNS)')
    args = parser.parse_args()
    if args.table or RUNTIME_TABLE:
        runtime_table()
        return
    selected = args.timings or choose_file()
    if selected:
        plot_timing(Path(selected), show=not args.no_show)


if __name__ == '__main__':
    main()
