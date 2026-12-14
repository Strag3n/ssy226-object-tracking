"""Check which detectors find the object in every recording, at several confidence thresholds.

Runs ONLY object detection (no SAM2, depth or Kalman) for several detectors on
the extracted RGB frames and compares each frame with the manual reference in
true-data/<scenario>/<recording>/reference_points.csv.

Each detector runs ONCE, at its lowest threshold, and every threshold in
THRESHOLDS is then evaluated on those saved boxes. This gives exactly the same
result as one run per threshold (a box above a threshold never depends on boxes
below it), at a fifth of the time.

Per detector, threshold and recording it reports:
  hit rate      object visible and the best box contains the reference point
  missed        object visible but no box at all
  wrong place   object visible, a box was found, but not on the reference point
  false alarm   reference says not visible (absent/occluded) but a box was found
  multi box     more than one box in the frame
  error px      distance from the best box centre to the reference point
  verdict       YES / PARTLY / NO from the hit rate

Output (a new folder every run, nothing is overwritten):
  results/detection-check/<timestamp>/
      summary.csv               one row per detector x threshold x recording (+ ALL)
      per_frame.csv             one row per detector x threshold x frame
      detections.jsonl          every box found (lowest threshold), for re-evaluation
      hit_rate_by_recording.png heatmap at the pipeline thresholds
      threshold_sweep.png       hit / missed / false-alarm rate against threshold
      hit_rate_by_threshold.png heatmap per detector: recording x threshold
      problem-frames/           examples of missed / wrong place / false alarm
                                (at the pipeline threshold)

Run from the project folder:
    python detection_check.py                      # run the check
    python detection_check.py --plot <run folder>  # only (re)make the plots
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / 'python-pipeline'))
import start  # noqa: E402  (settings, Recording, prompts; main() is not run)
from object_pose_estimator import offline_runner  # noqa: E402


# ==================== EDIT SETTINGS HERE ====================
DETECTORS = ['gdino', 'yoloworld', 'yoloe']   # any names in DETECTOR_MODELS (observation_models.py), e.g.
                                              # 'yoloe-l', 'yoloe26-l', 'owlv2', 'omdet-turbo', 'rtdetr', 'yolo11seg', 'yolo26seg',
                                              # 'maskrcnn', 'fasterrcnn'
RECORDINGS = None          # None = all 11; or e.g. ['apple-occlusion', 'mug-clutter']
THRESHOLDS = {             # confidence thresholds per detector; detectors not listed use DEFAULT_THRESHOLDS
    'gdino':     [0.15, 0.20, 0.25, 0.30, 0.40],
    'yoloworld': [0.03, 0.05, 0.10, 0.20, 0.30],
    'yoloe':     [0.03, 0.05, 0.10, 0.20, 0.30],
}
DEFAULT_THRESHOLDS = {     # by vocabulary: open-vocabulary YOLO scores are low, COCO model scores are high
    'open': [0.03, 0.05, 0.10, 0.20, 0.30],
    'coco': [0.10, 0.25, 0.40, 0.50, 0.60],
    'oiv7': [0.10, 0.25, 0.40, 0.50, 0.60],
}
WEIGHTS = {'gdino': start.GDINO_MODEL}   # overrides; all others come from DETECTOR_MODELS
DEVICE = None              # None = automatic (CUDA if available)
FRAME_STEP = 1             # 1 = every annotated frame; 5 = every fifth (faster)
BOX_MARGIN_PX = 10         # reference point may lie this far outside the box
VERDICT_YES = 0.90         # hit rate >= this -> YES
VERDICT_PARTLY = 0.50      # hit rate >= this -> PARTLY, otherwise NO
SAVE_PROBLEM_IMAGES = 20   # per detector+recording, at the pipeline threshold (0 = none)
OUTPUT_ROOT = PROJECT / 'results' / 'detection-check'
ULTRALYTICS_CACHE = Path.home() / '.cache' / 'ultralytics'  # YOLO weights live here
# ============================================================

# The threshold the pipeline itself uses (start.py / offline_runner.py); always tested too.
MODELS = offline_runner.DETECTOR_MODELS
PIPELINE_THRESHOLD = {**{name: spec['confidence'] for name, spec in MODELS.items()},
                      'gdino': start.CONFIDENCE,
                      **getattr(offline_runner, 'YOLO_CONFIDENCE', {}),
                      **getattr(offline_runner, 'DETECTOR_CONFIDENCE', {})}
LABELS = {name: spec['label'] for name, spec in MODELS.items()}
for _name, _spec in MODELS.items():   # weights from DETECTOR_MODELS unless overridden above
    WEIGHTS.setdefault(_name, _spec['weights'])


def thresholds_for(name):
    default = DEFAULT_THRESHOLDS.get(MODELS.get(name, {}).get('vocabulary'), DEFAULT_THRESHOLDS['open'])
    values = set(THRESHOLDS.get(name, default))
    if name in PIPELINE_THRESHOLD:
        values.add(PIPELINE_THRESHOLD[name])
    return sorted(values)


def make_detector(name, categories, confidence):
    """Build any detector in DETECTOR_MODELS. YOLO weights are loaded from ULTRALYTICS_CACHE."""
    from object_pose_estimator.observation_models import make_detector as make_named_detector
    detector = make_named_detector(name, categories, confidence, DEVICE, weights=WEIGHTS.get(name))
    if name == 'gdino':
        detector.configure_cpu(start.MODEL_INPUT_SHORT_EDGE, start.CPU_THREADS)
    return detector


def in_ultralytics_cache(function, *args):
    """Ultralytics reads/downloads weights and CLIP files in the current folder."""
    ULTRALYTICS_CACHE.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(ULTRALYTICS_CACHE)
    try:
        return function(*args)
    finally:
        os.chdir(previous)


def load_reference(recording):
    path = PROJECT / 'true-data' / recording.name / 'reference_points.csv'
    if not path.is_file():
        return None
    with path.open(encoding='utf-8', newline='') as handle:
        return {(int(r['message_id']), int(r['bag_timestamp_ns'])): r for r in csv.DictReader(handle)}


def judge(detections, category, reference):
    """Classify one frame against its reference row."""
    boxes = [d for d in detections if d['class_name'] == category]
    visible = reference['visibility'] == 'visible'
    best = max(boxes, key=lambda d: d['confidence']) if boxes else None
    row = dict(visible=visible, boxes=len(boxes),
               best_confidence=round(best['confidence'], 4) if best else '',
               best_box=[round(v, 1) for v in best['bbox_xyxy']] if best else '',
               error_px='', outcome='')
    if visible:
        u, v = float(reference['u_px']), float(reference['v_px'])
        if best is None:
            row['outcome'] = 'missed'
        else:
            x1, y1, x2, y2 = best['bbox_xyxy']
            row['error_px'] = round(float(np.hypot((x1 + x2) / 2 - u, (y1 + y2) / 2 - v)), 2)
            inside = (x1 - BOX_MARGIN_PX <= u <= x2 + BOX_MARGIN_PX and
                      y1 - BOX_MARGIN_PX <= v <= y2 + BOX_MARGIN_PX)
            row['outcome'] = 'hit' if inside else 'wrong_place'
    else:
        row['outcome'] = 'false_alarm' if best is not None else 'correct_empty'
    return row


def summarize(detector_name, threshold, recording_name, category, frames, times_ms):
    visible = [f for f in frames if f['visible']]
    hidden = [f for f in frames if not f['visible']]
    count = lambda rows, outcome: sum(f['outcome'] == outcome for f in rows)
    hit_rate = count(visible, 'hit') / len(visible) if visible else float('nan')
    errors = [f['error_px'] for f in visible if f['outcome'] == 'hit']
    verdict = ('n/a' if not visible else 'YES' if hit_rate >= VERDICT_YES
               else 'PARTLY' if hit_rate >= VERDICT_PARTLY else 'NO')
    return dict(
        detector=detector_name, threshold=threshold,
        pipeline_threshold=threshold == PIPELINE_THRESHOLD.get(detector_name),
        recording=recording_name, category=category,
        frames=len(frames), visible_frames=len(visible), hidden_frames=len(hidden),
        hits=count(visible, 'hit'), missed=count(visible, 'missed'),
        wrong_place=count(visible, 'wrong_place'), false_alarms=count(hidden, 'false_alarm'),
        multi_box_frames=sum(f['boxes'] > 1 for f in frames),
        hit_rate=round(hit_rate, 4) if visible else '',
        false_alarm_rate=round(count(hidden, 'false_alarm') / len(hidden), 4) if hidden else '',
        mean_error_px=round(float(np.mean(errors)), 2) if errors else '',
        median_error_px=round(float(np.median(errors)), 2) if errors else '',
        mean_detection_ms=round(float(np.mean(times_ms)), 2) if times_ms else '',
        detection_hz=round(1000 / float(np.mean(times_ms)), 2) if times_ms else '',
        verdict=verdict)


def run_detector(name, recordings, output, frame_writer, raw_handle):
    thresholds = thresholds_for(name)
    lowest = thresholds[0]
    pipeline = PIPELINE_THRESHOLD.get(name)
    print(f'\n=== {name} ({WEIGHTS[name]}) | thresholds {thresholds} | run at {lowest} ===', flush=True)
    first_categories = start.CATEGORIES_BY_SCENARIO.get(
        recordings[0].name.split('/')[0], start.OBJECT_CATEGORIES)
    load_start = perf_counter()
    detector = (make_detector(name, first_categories, lowest) if name == 'gdino'
                else in_ultralytics_cache(make_detector, name, first_categories, lowest))
    print(f'Loaded on {detector.device} in {perf_counter() - load_start:.1f} s', flush=True)
    summaries = []
    for recording in recordings:
        scenario = recording.name.split('/')[0]
        categories = start.CATEGORIES_BY_SCENARIO.get(scenario, start.OBJECT_CATEGORIES)
        detector.categories = list(categories)
        category = categories[0]
        references = load_reference(recording)
        if references is None:
            print(f'{recording.name}: no reference_points.csv, skipped', flush=True)
            continue
        rows = [r for r in recording.rows if r['topic'] == start.RGB_TOPIC
                and (int(r['message_id']), int(r['bag_timestamp_ns'])) in references][::FRAME_STEP]
        if not rows:
            print(f'{recording.name}: no annotated RGB frames, skipped', flush=True)
            continue
        # Warm-up (also sets the text prompt / downloads CLIP once); not timed.
        warm = recording.load(rows[0])
        if name == 'gdino':
            detector(warm)
        else:
            in_ultralytics_cache(detector, warm)
        frames = {t: [] for t in thresholds}
        times_ms, saved = [], 0
        problem_folder = output / 'problem-frames' / name / scenario
        for row in rows:
            measurement = recording.load(row)
            detector.synchronize()
            start_time = perf_counter()
            detected = detector(measurement)
            detector.synchronize()
            times_ms.append((perf_counter() - start_time) * 1000)
            key = (measurement.message_id, measurement.bag_timestamp_ns)
            raw_handle.write(json.dumps(dict(
                detector=name, recording=recording.name, message_id=key[0], bag_timestamp_ns=key[1],
                detection_ms=round(times_ms[-1], 2),
                boxes=[[d['class_name'], round(d['confidence'], 4), [round(v, 1) for v in d['bbox_xyxy']]]
                       for d in detected.detections])) + '\n')
            for threshold in thresholds:
                kept = [d for d in detected.detections if d['confidence'] >= threshold]
                frame = judge(kept, category, references[key])
                frames[threshold].append(frame)
                frame_writer.writerow(dict(detector=name, threshold=threshold, recording=recording.name,
                                           message_id=key[0], bag_timestamp_ns=key[1],
                                           detection_ms=round(times_ms[-1], 2), **frame))
                if (threshold == pipeline and saved < SAVE_PROBLEM_IMAGES
                        and frame['outcome'] in ('missed', 'wrong_place', 'false_alarm')):
                    problem_folder.mkdir(parents=True, exist_ok=True)
                    image = detector.annotate(replace(detected, detections=tuple(kept)))
                    if frame['visible']:
                        from PIL import ImageDraw
                        u, v = float(references[key]['u_px']), float(references[key]['v_px'])
                        ImageDraw.Draw(image).ellipse((u - 6, v - 6, u + 6, v + 6), outline='red', width=3)
                    image.save(problem_folder / f"{frame['outcome']}_{measurement.message_id}.png")
                    saved += 1
        line = f'{recording.name:<42}'
        for threshold in thresholds:
            summary = summarize(name, threshold, recording.name, category, frames[threshold], times_ms)
            summaries.append(summary)
            line += f"  {threshold:g}:{summary['hits']}/{summary['visible_frames']}"
        print(f"{line}  ({np.mean(times_ms):.1f} ms/frame)", flush=True)
    del detector
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return summaries


def add_totals(summaries):
    """Add one 'ALL' row per detector x threshold, summed over the recordings."""
    totals = []
    keys = sorted({(s['detector'], s['threshold']) for s in summaries if s['recording'] != 'ALL'},
                  key=lambda k: (DETECTORS.index(k[0]) if k[0] in DETECTORS else 99, k[1]))
    for name, threshold in keys:
        rows = [s for s in summaries if s['detector'] == name and s['threshold'] == threshold
                and s['recording'] != 'ALL']
        total = lambda field: sum(int(r[field]) for r in rows)
        visible, hidden = total('visible_frames'), total('hidden_frames')
        hit_rate = total('hits') / visible if visible else float('nan')
        totals.append(dict(
            detector=name, threshold=threshold, pipeline_threshold=rows[0]['pipeline_threshold'],
            recording='ALL', category='', frames=total('frames'), visible_frames=visible,
            hidden_frames=hidden, hits=total('hits'), missed=total('missed'),
            wrong_place=total('wrong_place'), false_alarms=total('false_alarms'),
            multi_box_frames=total('multi_box_frames'),
            hit_rate=round(hit_rate, 4) if visible else '',
            false_alarm_rate=round(total('false_alarms') / hidden, 4) if hidden else '',
            mean_error_px='', median_error_px='',
            mean_detection_ms=round(float(np.average(
                [float(r['mean_detection_ms']) for r in rows], weights=[int(r['frames']) for r in rows])), 2),
            detection_hz='',
            verdict=('YES' if hit_rate >= VERDICT_YES else 'PARTLY' if hit_rate >= VERDICT_PARTLY else 'NO')))
    return summaries + totals


# ---------------------------------------------------------------- plots

COLORS = {'gdino': '#257de0', 'yoloworld': '#f47230', 'yoloe': '#00b894'}   # fixed per detector
MARKERS = {'gdino': 'o', 'yoloworld': 's', 'yoloe': '^'}
TEXT, TEXT_2, GRID, EMPTY = '#191919', '#666666', '#e5e5e5', '#efefef'
SEQUENTIAL = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced',
              '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']


def load_summary(folder):
    """Rows of summary.csv as numbers; also reads runs made before thresholds were swept."""
    folder = Path(folder)
    with (folder / 'summary.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    settings = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
    for row in rows:
        if not row.get('threshold'):                     # older run: one threshold per detector
            row['threshold'] = settings.get('confidence', {}).get(row['detector'], '')
            row['pipeline_threshold'] = 'True'
        row['threshold'] = float(row['threshold'])
        row['pipeline_threshold'] = str(row['pipeline_threshold']) == 'True'
    if not any(r['recording'] == 'ALL' for r in rows):
        rows = add_totals(rows)
    for row in rows:
        for field in ('hit_rate', 'false_alarm_rate', 'mean_detection_ms'):
            row[field] = float(row[field]) if row[field] not in ('', None) else float('nan')
        for field in ('visible_frames', 'hidden_frames', 'hits', 'missed', 'wrong_place', 'false_alarms'):
            row[field] = int(row[field])
    return rows, settings


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _heatmap(ax, values, row_labels, col_labels, cmap):
    """Cells with 2px white gaps and the percentage written in each cell."""
    masked = np.ma.masked_invalid(values)
    ax.pcolormesh(masked, cmap=cmap, vmin=0, vmax=1, edgecolors='white', linewidth=2)
    ax.set_facecolor(EMPTY)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            text = '–' if np.isnan(v) else f'{v * 100:.0f}%'
            ax.text(j + 0.5, i + 0.5, text, ha='center', va='center', fontsize=10,
                    color='white' if (not np.isnan(v) and v >= 0.6) else TEXT)
    ax.set_xticks(np.arange(values.shape[1]) + 0.5, col_labels)
    ax.set_yticks(np.arange(values.shape[0]) + 0.5, row_labels)
    ax.invert_yaxis()
    ax.tick_params(length=0, labelcolor=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_plots(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    folder = Path(folder)
    rows, settings = load_summary(folder)
    cmap = LinearSegmentedColormap.from_list('hit_rate', SEQUENTIAL)
    detectors = [d for d in DETECTORS if any(r['detector'] == d for r in rows)]
    detectors += sorted({r['detector'] for r in rows} - set(detectors))
    recordings = sorted({r['recording'] for r in rows if r['recording'] != 'ALL'})
    row_labels = [r.split('/')[0] for r in recordings] + ['ALL recordings']
    saved = []

    # 1. Heatmap at the pipeline threshold of every detector.
    def pick(detector, recording, threshold=None):
        for r in rows:
            if r['detector'] == detector and r['recording'] == recording and (
                    r['threshold'] == threshold if threshold is not None else r['pipeline_threshold']):
                return r
        return None

    values = np.array([[(pick(d, rec) or {}).get('hit_rate', np.nan) for d in detectors]
                       for rec in recordings + ['ALL']], dtype=float)
    columns = []
    for d in detectors:
        total = pick(d, 'ALL')
        columns.append(f"{LABELS.get(d, d)}\nthreshold {total['threshold']:g}\n"
                       f"{total['mean_detection_ms']:.0f} ms/frame" if total else d)
    fig, ax = plt.subplots(figsize=(2.4 * len(detectors) + 3, 7.5), layout='constrained')
    _heatmap(ax, values, row_labels, columns, cmap)
    ax.xaxis.tick_top()
    ax.axhline(len(recordings), color=TEXT, linewidth=1.5)
    fig.suptitle('Hit rate per recording at the pipeline threshold', x=0.02, ha='left',
                 fontsize=15, fontweight='bold', color=TEXT)
    fig.text(0.02, -0.01, 'Hit = object visible in the manual reference and the best box contains the '
             f'reference point (±{settings.get("box_margin_px", BOX_MARGIN_PX)} px). '
             'Time per frame: detection only, on the device used for this run.',
             fontsize=8.5, color=TEXT_2)
    path = folder / 'hit_rate_by_recording.png'
    fig.savefig(path, dpi=160, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    saved.append(path)

    swept = [d for d in detectors if len({r['threshold'] for r in rows if r['detector'] == d}) > 1]
    if not swept:
        return saved

    # 2. Threshold sweep: one measure per panel (no shared second axis).
    #    Only three line colours can be told apart reliably; with more detectors the
    #    per-threshold heatmap (plot 3) shows the same information.
    if len(swept) > 3:
        print('  threshold_sweep.png skipped (more than 3 detectors); see hit_rate_by_threshold.png', flush=True)
    panels = [] if len(swept) > 3 else [('Hit rate', 'hits', 'visible_frames', 'of frames where the object is visible'),
              ('Missed', 'missed', 'visible_frames', 'no box although the object is visible'),
              ('Wrong place', 'wrong_place', 'visible_frames', 'best box not on the reference point'),
              ('False alarms', 'false_alarms', 'hidden_frames', 'box although marked not visible')]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(17, 4.8), layout='constrained')
        for panel, (ax, (title, numerator, denominator, subtitle)) in enumerate(zip(axes, panels)):
            line_ends = []
            for d in swept:
                points = sorted((r['threshold'], r[numerator] / r[denominator] if r[denominator] else np.nan,
                                 r['pipeline_threshold'])
                                for r in rows if r['detector'] == d and r['recording'] == 'ALL')
                x = [p[0] for p in points]
                y = [p[1] * 100 for p in points]
                ax.plot(x, y, color=COLORS.get(d, TEXT_2), linewidth=2, marker=MARKERS.get(d, 'o'),
                        markersize=7, markeredgecolor='white', markeredgewidth=1.2, zorder=3)
                for px, py, is_pipeline in zip(x, y, [p[2] for p in points]):
                    if is_pipeline:
                        ax.plot(px, py, marker='o', markersize=15, markerfacecolor='none',
                                markeredgecolor=COLORS.get(d, TEXT_2), markeredgewidth=1.5, zorder=2)
                if y and not np.isnan(y[-1]):
                    line_ends.append([x[-1], y[-1], LABELS.get(d, d)])
            if panel == 0:   # direct labels in the first panel only; the legend covers the rest
                line_ends.sort(key=lambda end: end[1])
                for previous, current in zip(line_ends, line_ends[1:]):   # keep labels >= 6 points apart
                    if abs(current[0] - previous[0]) < 0.08 and current[1] - previous[1] < 6:
                        current[1] = previous[1] + 6
                for lx, ly, label in line_ends:
                    ax.annotate(label, (lx, ly), xytext=(8, 0), textcoords='offset points',
                                va='center', fontsize=8.5, color=TEXT)
            ax.set_title(f'{title}\n', loc='left', fontsize=12, fontweight='bold', color=TEXT)
            ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
            ax.set_ylim(0, 100)
            ax.set_xlabel('Confidence threshold', color=TEXT)
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
            ax.margins(x=0.18)
            _style(ax)
        handles = [Line2D([], [], color=COLORS.get(d, TEXT_2), marker=MARKERS.get(d, 'o'), linewidth=2,
                          markersize=7, label=LABELS.get(d, d)) for d in swept]
        handles.append(Line2D([], [], color=TEXT_2, marker='o', markersize=12, markerfacecolor='none',
                              linestyle='none', label='threshold used by the pipeline'))
        fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False)
        fig.suptitle('All recordings: effect of the confidence threshold', x=0.01, ha='left',
                     fontsize=15, fontweight='bold', color=TEXT)
        path = folder / 'threshold_sweep.png'
        fig.savefig(path, dpi=160, facecolor='white')
        plt.close(fig)
        saved.append(path)

    # 3. Heatmap per detector: recording x threshold.
    fig, axes = plt.subplots(1, len(swept), figsize=(4.2 * len(swept) + 1.5, 7.5),
                             layout='constrained', squeeze=False)
    for index, (ax, d) in enumerate(zip(axes[0], swept)):
        thresholds = sorted({r['threshold'] for r in rows if r['detector'] == d})
        values = np.array([[(pick(d, rec, t) or {}).get('hit_rate', np.nan) for t in thresholds]
                           for rec in recordings + ['ALL']], dtype=float)
        pipeline = PIPELINE_THRESHOLD.get(d) if settings.get('pipeline_threshold') is None \
            else settings['pipeline_threshold'].get(d)
        labels = [f'{t:g}*' if t == pipeline else f'{t:g}' for t in thresholds]
        _heatmap(ax, values, row_labels if index == 0 else [''] * len(row_labels), labels, cmap)
        ax.xaxis.tick_top()
        ax.axhline(len(recordings), color=TEXT, linewidth=1.5)
        ax.set_title(LABELS.get(d, d), fontsize=12, fontweight='bold', color=TEXT, pad=26)
    fig.suptitle('Hit rate per recording and threshold', x=0.01, ha='left',
                 fontsize=15, fontweight='bold', color=TEXT)
    fig.text(0.01, -0.01, '* = threshold used by the pipeline. Columns are confidence thresholds.',
             fontsize=8.5, color=TEXT_2)
    path = folder / 'hit_rate_by_threshold.png'
    fig.savefig(path, dpi=160, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    saved.append(path)
    return saved


def print_matrix(summaries, detectors, recordings):
    """Recording x detector table with hit rate at the pipeline threshold, plus the best threshold."""
    cell = {(s['detector'], s['recording']): s for s in summaries if s['pipeline_threshold']}
    width = max(len(r.name.split('/')[0]) for r in recordings) + 2
    print('\nHit rate at the pipeline threshold | verdict')
    print(' ' * width + ''.join(f'{d:>18}' for d in detectors))
    for name in [r.name for r in recordings] + ['ALL']:
        line = f"{name.split('/')[0]:<{width}}"
        for d in detectors:
            s = cell.get((d, name))
            line += f"{'-':>18}" if s is None or s['hit_rate'] == '' else \
                f"{s['hit_rate'] * 100:>9.1f}% {s['verdict']:>6}"
        print(line)
    print('\nBest threshold over ALL recordings (highest hit rate):')
    for d in detectors:
        totals = [s for s in summaries if s['detector'] == d and s['recording'] == 'ALL' and s['hit_rate'] != '']
        if totals:
            best = max(totals, key=lambda s: s['hit_rate'])
            print(f"  {d:<10} threshold {best['threshold']:g}: hit {best['hit_rate'] * 100:.1f}%, "
                  f"false alarms {best['false_alarms']}/{best['hidden_frames']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plot', type=Path, metavar='RUN_FOLDER',
                        help='only (re)make the plots of an existing detection-check run')
    args = parser.parse_args()
    if args.plot:
        for path in make_plots(args.plot):
            print(f'Saved: {path}')
        return

    recordings = start.discover_recordings(start.DATA_FOLDER)
    if RECORDINGS is not None:
        recordings = [r for r in recordings if r.name.split('/')[0] in RECORDINGS]
    if not recordings:
        raise SystemExit('No matching recordings in extracted-data/')
    output = OUTPUT_ROOT / datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'settings.json').write_text(json.dumps(dict(
        detectors=DETECTORS, thresholds={d: thresholds_for(d) for d in DETECTORS},
        pipeline_threshold={d: PIPELINE_THRESHOLD.get(d) for d in DETECTORS},
        weights=WEIGHTS, device=DEVICE, frame_step=FRAME_STEP, box_margin_px=BOX_MARGIN_PX,
        verdict_yes=VERDICT_YES, verdict_partly=VERDICT_PARTLY, recordings=[r.name for r in recordings],
        prompts={r.name: start.CATEGORIES_BY_SCENARIO.get(r.name.split('/')[0], start.OBJECT_CATEGORIES)
                 for r in recordings}), indent=2), encoding='utf-8')
    print(f'Output: {output}\n{len(recordings)} recordings, detectors: {DETECTORS}', flush=True)

    frame_fields = ['detector', 'threshold', 'recording', 'message_id', 'bag_timestamp_ns', 'visible',
                    'outcome', 'boxes', 'best_confidence', 'best_box', 'error_px', 'detection_ms']
    summaries = []
    with (output / 'per_frame.csv').open('w', newline='', encoding='utf-8') as handle, \
            (output / 'detections.jsonl').open('w', encoding='utf-8') as raw_handle:
        frame_writer = csv.DictWriter(handle, fieldnames=frame_fields)
        frame_writer.writeheader()
        for name in DETECTORS:
            try:
                summaries += run_detector(name, recordings, output, frame_writer, raw_handle)
            except Exception as error:  # one broken detector must not stop the others
                print(f'!! {name} failed: {type(error).__name__}: {error}', flush=True)
            handle.flush()
            raw_handle.flush()
            if summaries:   # save after every detector to keep progress
                with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as out:
                    rows = add_totals(summaries)
                    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    if not summaries:
        return
    summaries = add_totals(summaries)
    print_matrix(summaries, DETECTORS, recordings)
    print('\nPlots:')
    for path in make_plots(output):
        print(f'  {path}')
    print(f'\nSaved: {output / "summary.csv"}\n       {output / "per_frame.csv"}'
          f'\n       {output / "problem-frames"} (missed / wrong place / false alarm examples)')


if __name__ == '__main__':
    main()
