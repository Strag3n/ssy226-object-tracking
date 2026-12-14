"""Hit rate of several detection models on all recordings, with the prompt in start.py.

For every model and recording the detector runs ONCE at the model's lowest threshold;
every threshold is then evaluated on those boxes. The table uses the pipeline threshold.
Set TEST_CANDIDATES = True to also test the prompts in PROMPT_CANDIDATES (they end up
in the All results sheet only).

A hit = object visible in the manual reference (true-data/) and the best box of
that prompt contains the reference point (± BOX_MARGIN_PX), as in detection_check.py.

Output: ONE file, results/prompt-search/table.xlsx, replaced on every run and opened when done.
  sheet Table        hit rate per recording (rows) and model (columns), total, ms/frame
  sheet All results  every model x recording x prompt x threshold
  sheet Settings     models, thresholds and prompts used
RUN_ONLY = ['name', ...] runs only those models; the other models in MODELS are copied from
the existing table.xlsx (e.g. to add one new detector without running everything again).
all_results.csv is written during the run (so nothing is lost if it crashes) and
removed once table.xlsx is saved.

Run from the project folder:
    python prompt_search.py

Add a model: add one line to MODELS with any detector name from DETECTOR_MODELS in
python-pipeline/object_pose_estimator/observation_models.py (add new detectors there).
"""
import sys
sys.dont_write_bytecode = True

import csv
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / 'python-pipeline'))
import start  # noqa: E402  (recordings, settings; start.main() is not run)
from object_pose_estimator.observation_models import CLASS_MAPS, COCO_FOR_PROMPT  # noqa: E402  (prompt -> fixed class)


# ==================== EDIT SETTINGS HERE ====================
MODELS = {   # table name: detector (a name in DETECTOR_MODELS, observation_models.py), thresholds, pipeline threshold
    #'YOLOE-11s':      dict(detector='yoloe',     thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    #'YOLOE-11m':      dict(detector='yoloe-m',   thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    #'YOLOE-11l':      dict(detector='yoloe-l',   thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    #'YOLOE-26m':      dict(detector='yoloe26-m', thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    'Grounding DINO': dict(detector='gdino',     thresholds=[0.15, 0.2, 0.25, 0.3], pipeline=0.25),
    'YOLO26l (COCO)': dict(detector='yolo26seg', weights='yolo26l-seg.pt', thresholds=[0.1, 0.2, 0.25, 0.3], pipeline=0.25),
    'YOLOv8l (OIV7)': dict(detector='yolov8-oiv7', thresholds=[0.1, 0.2, 0.25, 0.3], pipeline=0.25),
    'YOLO-World':     dict(detector='yoloworld', weights='yolov8l-worldv2.pt', thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),  # l size, as YOLOE-26l
    'YOLOE-26s':      dict(detector='yoloe26-s', thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    'YOLOE-26l':      dict(detector='yoloe26-l', thresholds=[0.03, 0.05, 0.1, 0.2], pipeline=0.1),
    'OmDet-Turbo':    dict(detector='omdet-turbo', thresholds=[0.1, 0.2, 0.3, 0.4], pipeline=0.3),   # open vocabulary, hybrid
    # closed vocabulary: COCO (80 classes, no 'box': apple, banana, mug -> cup; the box bags give 0 %)
    #                    OIV7 = Open Images V7 (601 classes, has 'Box'; boxes only, no mask)
    #'YOLO26s (COCO)': dict(detector='yolo26seg', weights='yolo26s-seg.pt', thresholds=[0.1, 0.2, 0.25, 0.3], pipeline=0.25),
    # 'OWLv2':        dict(detector='owlv2',     thresholds=[0.05, 0.1, 0.15, 0.2], pipeline=0.1),
}
APPLE = ['apple', 'green apple', 'red apple', 'fruit', 'round fruit']
BANANA = ['banana', 'yellow banana', 'fruit', 'yellow fruit']
MUG = ['mug', 'cup', 'coffee mug', 'white mug', 'green mug']
TEST_CANDIDATES = True    # False = only the prompt in start.py; True = also the prompts below (All results sheet)
PROMPT_CANDIDATES = {   # only used when TEST_CANDIDATES = True
    'apple-clutter': APPLE, 'apple-moving-robot': APPLE, 'apple-occlusion': APPLE,
    'banana-moving-robot': BANANA, 'banana-rotation': BANANA,
    'big-box-moving-arm': ['box', 'brown box', 'cardboard box', 'carton', 'brown cardboard box'],
    'box-moving-arm': ['box', 'red box', 'small box', 'package'],
    'box-rotation': ['box', 'small box', 'package', 'small cardboard box'],
    'mug-clutter': MUG, 'mug-occlusion': MUG, 'mug-rotation': MUG,
}
RECORDINGS = None          # None = all 11; or e.g. ['apple-occlusion', 'box-rotation']
FRAME_STEP = 1             # 1 = every annotated frame; 5 = every fifth (Grounding DINO is slow)
BOX_MARGIN_PX = 10         # reference point may lie this far outside the box
DEVICE = None              # None = automatic (CUDA if available)
OUTPUT_FILE = PROJECT / 'results' / 'prompt-search' / 'table.xlsx'   # one file, replaced on every run
RUN_ONLY = None            # None = run every model in MODELS; or e.g. ['OmDet-Turbo']: only those are run,
                           # the other models in MODELS are copied from the existing OUTPUT_FILE
OPEN_WHEN_DONE = True      # open table.xlsx automatically when the run is finished
ULTRALYTICS_CACHE = Path.home() / '.cache' / 'ultralytics'   # YOLO weights live here
# ============================================================


def make_detector(model, categories):
    """Any detector in DETECTOR_MODELS (observation_models.py), at the model's lowest threshold."""
    from object_pose_estimator.observation_models import make_detector as make_named_detector
    lowest = min(model['thresholds'] + [model['pipeline']])
    return make_named_detector(model['detector'], categories, lowest, DEVICE, weights=model.get('weights'))


def weights_of(model):
    from object_pose_estimator.observation_models import DETECTOR_MODELS
    return model.get('weights') or DETECTOR_MODELS[model['detector']]['weights']


def vocabulary(model):
    """'open' (text prompt) or the fixed class list: 'coco' (80 classes) or 'oiv7' (Open Images V7, 601)."""
    from object_pose_estimator.observation_models import DETECTOR_MODELS
    return DETECTOR_MODELS[model['detector']]['vocabulary']


def is_coco(model):
    return vocabulary(model) == 'coco'


def load_reference(recording):
    path = PROJECT / 'true-data' / recording.name / 'reference_points.csv'
    if not path.is_file():
        return None
    with path.open(encoding='utf-8', newline='') as handle:
        return {(int(r['message_id']), int(r['bag_timestamp_ns'])): r for r in csv.DictReader(handle)}


def is_hit(boxes, reference):
    """Visible in the reference and the best box contains the reference point."""
    if not boxes:
        return False
    x1, y1, x2, y2 = max(boxes, key=lambda b: b[0])[1]
    u, v = float(reference['u_px']), float(reference['v_px'])
    return (x1 - BOX_MARGIN_PX <= u <= x2 + BOX_MARGIN_PX) and (y1 - BOX_MARGIN_PX <= v <= y2 + BOX_MARGIN_PX)


def run_model(name, model, recordings, writer):
    print(f'\n=== {name} ({weights_of(model)}) ===', flush=True)
    first = start.CATEGORIES_BY_SCENARIO.get(recordings[0].name.split('/')[0], start.OBJECT_CATEGORIES)
    detector = make_detector(model, first)
    thresholds = sorted(set(model['thresholds'] + [model['pipeline']]))
    times_ms = []
    results = []
    for recording in recordings:
        scenario = recording.name.split('/')[0]
        references = load_reference(recording)
        if references is None:
            print(f'  {scenario}: no reference_points.csv, skipped', flush=True)
            continue
        rows = [r for r in recording.rows if r['topic'] == start.RGB_TOPIC
                and (int(r['message_id']), int(r['bag_timestamp_ns'])) in references][::FRAME_STEP]
        frames = [recording.load(row) for row in rows]
        current = start.CATEGORIES_BY_SCENARIO.get(scenario, start.OBJECT_CATEGORIES)[0]
        candidates = PROMPT_CANDIDATES.get(scenario, []) if TEST_CANDIDATES else []
        prompts = [current] + [p for p in candidates if p != current]
        for prompt in prompts:
            fixed = CLASS_MAPS.get(vocabulary(model))   # None = open vocabulary
            runs = fixed is None or prompt in fixed     # fixed classes + prompt without a class: no inference
            detector.categories = [prompt]
            detector(frames[0])                       # warm-up / sets the text prompt; not timed
            hits = {t: 0 for t in thresholds}
            false_alarms = {t: 0 for t in thresholds}
            visible = hidden = 0
            for measurement in frames:
                detector.synchronize()
                started = perf_counter()
                detected = detector(measurement)
                detector.synchronize()
                if runs:   # only time frames where the model really runs
                    times_ms.append((perf_counter() - started) * 1000)
                boxes = [(d['confidence'], d['bbox_xyxy']) for d in detected.detections if d['class_name'] == prompt]
                reference = references[(measurement.message_id, measurement.bag_timestamp_ns)]
                is_visible = reference['visibility'] == 'visible'
                visible += is_visible
                hidden += not is_visible
                for t in thresholds:
                    kept = [b for b in boxes if b[0] >= t]
                    if is_visible:
                        hits[t] += is_hit(kept, reference)
                    else:
                        false_alarms[t] += bool(kept)
            for t in thresholds:
                row = dict(model=name, recording=scenario, prompt=prompt, current_prompt=prompt == current,
                           threshold=t, pipeline_threshold=t == model['pipeline'], hits=hits[t],
                           visible_frames=visible, hit_rate=round(hits[t] / visible, 4) if visible else '',
                           false_alarms=false_alarms[t], hidden_frames=hidden)
                writer.writerow(row)
                results.append(row)
            best = max(thresholds, key=lambda t: hits[t])
            print(f"  {scenario:<20} {prompt!r:<24} hit {hits[model['pipeline']]:>3}/{visible:<4}"
                  f" (best {hits[best]}/{visible} @ {best:g})", flush=True)
    del detector
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return results, float(np.median(times_ms)) if times_ms else float('nan')


def build_table(results, models, ms):
    """Hit rate at each model's pipeline threshold, recordings x models + totals:
    'current' = prompt in start.py; 'best' = best candidate prompt per bag (only when candidates were tested)."""
    names = [m for m in models if any(r['model'] == m for r in results)]
    recordings = list(dict.fromkeys(r['recording'] for r in results))
    coco_bags = {r['recording'] for r in results if r['current_prompt'] and r['prompt'] in COCO_FOR_PROMPT}
    has_coco = any(is_coco(models[n]) for n in names)
    share = lambda rows: (sum(r['hits'] for r in rows) / sum(r['visible_frames'] for r in rows)
                          if sum(r['visible_frames'] for r in rows) else None)
    # false alarms: share of the frames where the object is hidden (manual reference) that still got a box
    false_share = lambda rows: (sum(r['false_alarms'] for r in rows) / sum(r['hidden_frames'] for r in rows)
                                if sum(r['hidden_frames'] for r in rows) else None)

    def one_table(pick):
        rate, prompt, total, total_coco, hidden, alarms = {}, {}, {}, {}, {}, {}
        for name in names:
            picked = []
            for rec in recordings:
                rows = [r for r in results if r['model'] == name and r['recording'] == rec
                        and r['threshold'] == models[name]['pipeline']]
                r = pick(rows) if rows else None
                if r is None:
                    continue
                picked.append(r)
                rate[(rec, name)] = r['hits'] / r['visible_frames'] if r['visible_frames'] else None
                prompt[(rec, name)] = r['prompt']
                alarms[(rec, name)] = (r['false_alarms'], r['hidden_frames'])
            total[name] = share(picked)
            total_coco[name] = share([r for r in picked if r['recording'] in coco_bags])
            hidden[name] = false_share(picked)
        totals = [('Total', total)]
        if has_coco:   # fair comparison: only the bags a COCO model can detect
            totals.append((f'Total ({len(coco_bags)} bags with COCO class)', total_coco))
        return dict(rate=rate, prompt=prompt, totals=totals, alarms=alarms, alarm_total=hidden)

    current = one_table(lambda rows: next((r for r in rows if r['current_prompt']), None))
    best = None
    if any(not r['current_prompt'] for r in results):   # candidate prompts were tested
        # most hits; on a tie keep the start.py prompt, then fewer false alarms
        best = one_table(lambda rows: max(rows, key=lambda r: (r['hits'], r['current_prompt'], -r['false_alarms'])))

    pct = lambda x: '-' if x is None else f'{100 * x:.1f} %'
    lines = []
    for heading, t in [('Prompt in start.py', current), ('Best prompt per bag', best)]:
        if t is None:
            continue
        lines += [f'\n{heading}', '| Recording | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 1) + '|']
        lines += [f'| {rec} | ' + ' | '.join(pct(t['rate'].get((rec, n))) for n in names) + ' |' for rec in recordings]
        lines += [f'| {label} | ' + ' | '.join(pct(x[n]) for n in names) + ' |' for label, x in t['totals']]
    lines.append('| Time per frame (ms) | ' + ' | '.join(f'{ms[n]:.1f}' for n in names) + ' |')
    hidden_bags = alarm_bags(current, names, recordings)
    if hidden_bags:   # false alarms: share of the hidden frames (start.py prompt) that still got a box
        lines += ['\nDetections while the object is hidden (false alarms, prompt in start.py)',
                  '| Recording (hidden frames) | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 1) + '|']
        lines += [f'| {rec} ({h}) | ' + ' | '.join(pct(current['alarms'][(rec, n)][0] / h)
                                                    if (rec, n) in current['alarms'] else '-' for n in names) + ' |'
                  for rec, h in hidden_bags]
        lines.append('| Total | ' + ' | '.join(pct(current['alarm_total'][n]) for n in names) + ' |')
    return '\n'.join(lines), dict(names=names, recordings=recordings, current=current, best=best, ms=ms)


def alarm_bags(t, names, recordings):
    """(recording, hidden frames) for the recordings where the reference marks the object as hidden."""
    hidden = {rec: max((t['alarms'][(rec, n)][1] for n in names if (rec, n) in t['alarms']), default=0)
              for rec in recordings}
    return [(rec, h) for rec, h in hidden.items() if h]


def write_excel(path, table, results, settings):
    """table.xlsx: sheet Table (one or two tables), Best prompts (if tested), All results, Settings."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    names, recordings = table['names'], table['recordings']
    pct = lambda x: '-' if x is None else f'{100 * x:.1f}%'   # text, so the decimal point is '.' on every PC
    thin, thick = Side(style='thin'), Side(style='thick')

    def draw(ws, top, left, rows, summary_rows):
        """rows[0] = title, rows[1] = header, the last summary_rows rows are bold with a thick line above."""
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                ws.cell(top + i, left + j, value)
        title, header, last = top, top + 1, top + len(rows) - 1
        total = last - summary_rows + 1   # first summary row
        first_col, last_col = left, left + len(names)
        ws.merge_cells(start_row=title, start_column=first_col, end_row=title, end_column=last_col)
        # thick: around the table, around the title, under the header, above the summary; thin everywhere else
        thick_top, thick_bottom = {title, header, header + 1, total}, {title, header, total - 1, last}
        for r in range(title, last + 1):
            for c in range(first_col, last_col + 1):
                cell = ws.cell(r, c)
                cell.border = Border(left=thick if c == first_col or r == title else thin,
                                     right=thick if c == last_col or r == title else thin,
                                     top=thick if r in thick_top else thin,
                                     bottom=thick if r in thick_bottom else thin)
                if r == title:
                    cell.alignment = Alignment(horizontal='center')
                elif c > first_col:
                    cell.alignment = Alignment(horizontal='right')
                if r in (title, header) or r >= total:
                    cell.font = Font(bold=True)
        return last

    def body(t):
        rows = [[rec] + [pct(t['rate'].get((rec, n))) for n in names] for rec in recordings]
        return rows + [[label] + [pct(x[n]) for n in names] for label, x in t['totals']]

    wb = Workbook()
    ws = wb.active
    ws.title = 'Table'
    current, best = table['current'], table['best']
    top, left = 2, 2   # start at B2, so the outer lines are visible all round
    rows = [['Detection hit rate per bag and detector'], ['Bags'] + names] + body(current)
    rows += [['Time per frame (ms)'] + [f"{table['ms'][n]:.1f}" for n in names]]
    last = draw(ws, top, left, rows, len(current['totals']) + 1)

    if best is not None:   # second table: best candidate prompt per bag, and the gain over the start.py prompt
        rows = [['Detection hit rate with the best prompt per bag'], ['Bags'] + names] + body(best)
        gain = lambda n: (best['totals'][0][1][n] - current['totals'][0][1][n]) * 100
        rows += [['Gain vs. start.py prompt (Total)'] + [f'{gain(n):+.1f} pp' for n in names]]
        last = draw(ws, last + 3, left, rows, len(best['totals']) + 1)

    hidden_bags = alarm_bags(current, names, recordings)
    if hidden_bags:   # third table: share of the hidden frames that still got a box (start.py prompt)
        rate = lambda rec, h, n: pct(current['alarms'][(rec, n)][0] / h) if (rec, n) in current['alarms'] else '-'
        rows = [['Detections while the object is hidden (false alarms)'], ['Bags (hidden frames)'] + names]
        rows += [[f'{rec} ({h})'] + [rate(rec, h, n) for n in names] for rec, h in hidden_bags]
        rows += [['Total'] + [pct(current['alarm_total'][n]) for n in names]]
        draw(ws, last + 3, left, rows, 1)

        bp = wb.create_sheet('Best prompts')   # which prompt gave each number in the second table
        bp.append(['Bags'] + names)
        for rec in recordings:
            bp.append([rec] + [best['prompt'].get((rec, n), '-') for n in names])
        bp.column_dimensions['A'].width = 22
        for c in range(2, len(names) + 2):
            bp.column_dimensions[get_column_letter(c)].width = 20

    ws.column_dimensions[get_column_letter(left)].width = 33   # fits 'Gain vs. start.py prompt (Total)'
    for c in range(left + 1, left + len(names) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12

    raw = wb.create_sheet('All results')
    fields = list(results[0])
    raw.append(fields)
    for r in results:
        raw.append(['yes' if v is True else '' if v is False else v for v in (r[f] for f in fields)])

    ss = wb.create_sheet('Settings')
    ss.append(['Frame step', settings['frame_step']])
    ss.append(['Box margin (px)', settings['box_margin_px']])
    ss.append([])
    ss.append(['Model', 'Detector', 'Weights', 'Pipeline threshold', 'Thresholds tested'])
    for m, s in settings['models'].items():
        ss.append([m, s['detector'], weights_of(s), s['pipeline'], ', '.join(f'{t:g}' for t in s['thresholds'])])
    ss.append([])
    ss.append(['Recording', 'Prompt (start.py)'])
    for rec in settings['recordings']:
        ss.append([rec.split('/')[0], ', '.join(settings['current_prompts'].get(rec) or [])])
    wb.save(path)


def load_existing(path, names):
    """Results and ms/frame of the given models from an earlier table.xlsx (used with RUN_ONLY)."""
    from openpyxl import load_workbook
    if not path.is_file():
        print(f'!! RUN_ONLY: {path} does not exist; {", ".join(names)} will be missing', flush=True)
        return [], {}
    wb = load_workbook(path, read_only=True)
    rows = list(wb['All results'].iter_rows(values_only=True))
    fields = list(rows[0])
    results = []
    for row in rows[1:]:
        r = dict(zip(fields, row))
        if r['model'] in names:
            r['current_prompt'] = r['current_prompt'] == 'yes'
            r['pipeline_threshold'] = r['pipeline_threshold'] == 'yes'
            r['hit_rate'] = '' if r['hit_rate'] is None else r['hit_rate']
            results.append(r)
    grid = list(wb['Table'].iter_rows(values_only=True))
    header = next(r for r in grid if 'Bags' in r)
    times = next(r for r in grid if 'Time per frame (ms)' in r)
    ms = {n: float(t) for n, t in zip(header, times) if n in names and t not in (None, '')}
    wb.close()
    missing = [n for n in names if n not in ms]
    if missing:
        print(f'!! RUN_ONLY: not in {path.name}, will be missing: {", ".join(missing)}', flush=True)
    return results, ms


def main():
    recordings = start.discover_recordings(start.DATA_FOLDER)
    if RECORDINGS is not None:
        recordings = [r for r in recordings if r.name.split('/')[0] in RECORDINGS]
    output = OUTPUT_FILE.parent
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(
        models=MODELS, prompt_candidates=PROMPT_CANDIDATES, frame_step=FRAME_STEP, box_margin_px=BOX_MARGIN_PX,
        current_prompts={r.name: start.CATEGORIES_BY_SCENARIO.get(r.name.split('/')[0]) for r in recordings},
        recordings=[r.name for r in recordings])
    to_run = {n: m for n, m in MODELS.items() if RUN_ONLY is None or n in RUN_ONLY}
    print(f'Output: {OUTPUT_FILE}\nRunning: {", ".join(to_run)}', flush=True)

    results, ms = [], {}
    if RUN_ONLY is not None:   # the other models come from the existing table.xlsx
        results, ms = load_existing(OUTPUT_FILE, [n for n in MODELS if n not in to_run])
    previous = os.getcwd()
    ULTRALYTICS_CACHE.mkdir(parents=True, exist_ok=True)
    os.chdir(ULTRALYTICS_CACHE)   # YOLO weights/CLIP files are read from (and downloaded to) the current folder
    fields = ['model', 'recording', 'prompt', 'current_prompt', 'threshold', 'pipeline_threshold', 'hits',
              'visible_frames', 'hit_rate', 'false_alarms', 'hidden_frames']
    backup = output / 'all_results.csv'   # written while running, so nothing is lost if it crashes; removed at the end
    try:
        with backup.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for name, model in to_run.items():
                try:
                    model_results, ms[name] = run_model(name, model, recordings, writer)
                    results += model_results
                except Exception as error:   # one broken model must not stop the others
                    print(f'!! {name} failed: {type(error).__name__}: {error}', flush=True)
                handle.flush()
    finally:
        os.chdir(previous)
    if not results:
        return
    text, table = build_table(results, MODELS, ms)
    print(text)
    target = OUTPUT_FILE
    try:
        write_excel(target, table, results, settings)
    except PermissionError:   # table.xlsx is open in Excel: save next to it instead of losing the run
        target = OUTPUT_FILE.with_name(f'{OUTPUT_FILE.stem}_{datetime.now():%Y%m%d_%H%M%S}.xlsx')
        print(f'!! {OUTPUT_FILE.name} is open in Excel; saved as {target.name} instead', flush=True)
        write_excel(target, table, results, settings)
    backup.unlink()
    print(f'Saved: {target}')
    if OPEN_WHEN_DONE:
        open_file(target)


def open_file(path):
    """Open the file in its default program (Excel on Windows)."""
    try:
        if sys.platform == 'win32':
            os.startfile(path)
        else:
            import subprocess
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)])
    except OSError as error:
        print(f'Could not open {path}: {error}')


if __name__ == '__main__':
    main()
