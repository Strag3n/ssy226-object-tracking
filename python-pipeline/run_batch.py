"""Run one test on one or several recordings, with one or several detectors.

    python python-pipeline/run_batch.py

1. Choose recordings: "3", "1,3,5", "2-4", "all".
2. Choose the test (1-5, same tests as start.py).
3. Tests 1-2: choose detector(s): Enter = DETECTOR in offline_runner.py,
   or "1", "1,3", "all".
   Tests 3-5: choose the saved input; the run inherits that input's detector.
   Tests 3-4 are refused for YOLOE input (YOLOE makes its own masks; use test 2).
4. If the run folder already exists choose:
       [r] Replace - run again; the old run is deleted when the new one succeeds
       [k] Keep    - keep the old run, save the new one with a name suffix
       [s] Skip    - do not run this recording
5. Tests 1, 2 and 5: "Make plots after each run? [Y/n]" - all plots are
   saved in <run>/plots/ right after each run (see make_plots).
6. All questions are asked first; then everything runs without interruption.

Run folders: results/<recording>/<detector>_<test>[_<suffix>],
e.g. yoloe_full-pipeline, gdino_kalman-only, yoloe_full-pipeline_thresh010

Other settings come from start.py and offline_runner.py, exactly as when
running start.py.
"""
import sys
sys.dont_write_bytecode = True

import csv
import json
import os
import re
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from time import perf_counter

PIPELINE = Path(__file__).resolve().parent
PROJECT = PIPELINE.parent
sys.path.insert(0, str(PIPELINE))
import start  # noqa: E402  (settings, recordings; start.main() is not run)
from object_pose_estimator import offline_runner  # noqa: E402

# YOLO weights and CLIP text encoders are read from / downloaded to the current
# folder by ultralytics; run there so nothing is downloaded into the project.
ULTRALYTICS_CACHE = Path.home() / '.cache' / 'ultralytics'

# All detectors from observation_models.DETECTOR_MODELS (add new ones there).
DETECTORS = {
    name: (f"{spec['label']} " + ('(own mask)' if spec['builtin_mask'] else '+ SAM2')
           + {'coco': ' [COCO classes only]', 'oiv7': ' [Open Images classes only]'}.get(spec['vocabulary'], '')
           + (' (original)' if name == 'gdino' else ''))
    for name, spec in offline_runner.DETECTOR_MODELS.items()
}
TESTS = {
    '1': ('detection', 'Object detection only'),
    '2': ('full-pipeline', 'Full pipeline (detection, mask, depth, Kalman, video)'),
    '3': ('segmentation', 'Segmentation only (from sav3ed detections)'),
    '4': ('3d-measurements', 'Estimate 3D positions (from saved masks)'),
    '5': ('kalman-only', 'Kalman only (from saved 3D measurements)'),
}
USES_DETECTOR = {'1', '2'}   # tests 3-5 reuse saved results and run no detector
PLOTTED_TESTS = {'1', '2', '5'}   # tests 3-4 have nothing to compare with the reference


# ---------------------------------------------------------------- helpers

def parse_selection(answer, count):
    answer = answer.strip().lower()
    if answer in ('all', 'a', '*'):
        return list(range(count))
    chosen = []
    for part in answer.replace(' ', '').split(','):
        if not part:
            continue
        if re.fullmatch(r'\d+-\d+', part):
            first, last = map(int, part.split('-'))
            numbers = range(first, last + 1)
        elif part.isdigit():
            numbers = [int(part)]
        else:
            raise ValueError(part)
        for number in numbers:
            if not 1 <= number <= count:
                raise ValueError(part)
            if number - 1 not in chosen:
                chosen.append(number - 1)
    if not chosen:
        raise ValueError(answer)
    return chosen


def free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------- menus

def choose_recordings(recordings):
    print('\nRecordings:')
    for number, recording in enumerate(recordings, 1):
        print(f'  {number:>2}. {recording.name.split("/")[0]}')
    while True:
        answer = input('Choose recordings ("3", "1,3,5", "2-4", "all", q = quit): ')
        if answer.strip().lower() == 'q':
            return None
        try:
            return [recordings[i] for i in parse_selection(answer, len(recordings))]
        except ValueError:
            print(f'  Not understood. Use numbers 1-{len(recordings)}, e.g. "1,3,5", "2-4" or "all".')


def choose_test():
    print('\nTests:')
    for key, (_, label) in TESTS.items():
        print(f'  {key}. {label}')
    while True:
        answer = input('Choose test (1-5, q = quit): ').strip().lower()
        if answer == 'q':
            return None
        if answer in TESTS:
            return answer


def choose_detectors():
    names = list(DETECTORS)
    default = offline_runner.DETECTOR
    print('\nDetectors:')
    for number, name in enumerate(names, 1):
        mark = '   <- default (DETECTOR in offline_runner.py)' if name == default else ''
        print(f'  {number}. {name:<10} {DETECTORS[name]}{mark}')
    while True:
        answer = input('Choose detector(s) (Enter = default, "1", "1,3", "all", q = quit): ').strip().lower()
        if answer == 'q':
            return None
        if answer == '':
            return [default]
        try:
            return [names[i] for i in parse_selection(answer, len(names))]
        except ValueError:
            print(f'  Not understood. Use numbers 1-{len(names)}, e.g. "1,3" or "all".')


def plan_runs(recordings, test, detectors):
    """Ask every question before running anything. One item per (detector, recording).

    Tests 3-5 use no detector of their own: the saved input is chosen first and
    the run inherits that input's detector."""
    stage = TESTS[test][0]
    plan = []
    for chosen_detector in detectors:
        for recording in recordings:
            scenario = recording.name.split('/')[0]
            detector = chosen_detector
            item = dict(recording=recording, detector=detector, action='new', suffix=None, source=None)
            if test in ('3', '4', '5'):
                print(f'\n{scenario}: choose the saved input to use')
                item['source'] = offline_runner.select_stage_input(recording, test)
                if item['source'] is None:
                    print(f'  No input chosen; {scenario} will be skipped.')
                    item['action'] = 'skip'
                    plan.append(item)
                    continue
                item['detector'] = detector = offline_runner.detector_of(item['source'])
                print(f'  Input detector: {detector}')
                if test in ('3', '4') and offline_runner.uses_builtin_mask(detector):
                    print(f'  {offline_runner.YOLOE_SAM2_MESSAGE}\n  {scenario} will be skipped.')
                    item['action'] = 'skip'
                    plan.append(item)
                    continue
            item['action'], item['suffix'] = offline_runner.ask_existing(
                start.OUTPUT_FOLDER, recording.name, detector, stage, label=f'{scenario} [{detector}]')
            plan.append(item)
    return plan


# ---------------------------------------------------------------- running

def run_detection_only(item, detector_cache):
    """Test 1 for one recording; same output as start.py test 1."""
    recording = item['recording']
    categories = start.CATEGORIES_BY_SCENARIO.get(recording.name.split('/')[0], start.OBJECT_CATEGORIES)
    if detector_cache.get('name') != item['detector']:   # load once per detector
        detector_cache.clear()
        free_gpu()
        load_start = perf_counter()
        detector_cache.update(name=item['detector'],
                              detector=offline_runner.make_detector(start, categories),
                              load_seconds=perf_counter() - load_start)
    detector = detector_cache['detector']
    run_folder = offline_runner.new_run(start.OUTPUT_FOLDER, 'detection', recording.name,
                                        item['detector'], item['suffix'])
    summary = start.run_recording(recording, detector, run_folder)
    (run_folder / 'summary.json').write_text(json.dumps(
        dict(model_load_seconds=detector_cache['load_seconds'], recordings=[summary]), indent=2), encoding='utf-8')
    columns = ['recording', 'frames', 'source_fps', 'detection_hz', 'end_to_end_hz',
               'mean_detection_ms', 'median_detection_ms', 'frame_detection_fraction', 'video']
    with (run_folder / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerow(summary)
    return detector.confidence


def run_one(item, test, detector_cache):
    recording = item['recording']
    stage = TESTS[test][0]
    target = offline_runner.run_folder(start.OUTPUT_FOLDER, recording.name, item['detector'], stage)
    original_detector = offline_runner.DETECTOR
    offline_runner.DETECTOR = item['detector']   # read by make_detector/full_pipeline_test
    confidence = None
    try:
        # Replace: the old run is moved aside, deleted on success, put back on failure.
        with offline_runner.replacing(target) if item['action'] == 'replace' else nullcontext():
            if test == '1':
                confidence = run_detection_only(item, detector_cache)
            elif test == '2':
                offline_runner.full_pipeline_test(recording, start, suffix=item['suffix'])
            elif test == '3':
                offline_runner.segment_saved(recording, item['source'], suffix=item['suffix'])
            elif test == '4':
                offline_runner.prepare_cache(recording=recording, segments_folder=item['source'],
                                             suffix=item['suffix'])
            else:
                offline_runner.replay_filter(item['source'], recording=recording, suffix=item['suffix'])
    finally:
        offline_runner.DETECTOR = original_detector
    run = offline_runner.run_folder(start.OUTPUT_FOLDER, recording.name, item['detector'], stage, item['suffix'])
    if test == '2':
        summary_path = run / 'timing' / 'timing_summary.json'
        if summary_path.is_file():
            confidence = json.loads(summary_path.read_text(encoding='utf-8')).get('confidence')
    (run / 'run_info.json').write_text(json.dumps(dict(
        test=stage, detector=item['detector'], confidence=confidence, suffix=item['suffix'],
        source=str(item['source']) if item['source'] else None,
        replaced_old_run=item['action'] == 'replace',
        created=datetime.now().isoformat(timespec='seconds')), indent=2), encoding='utf-8')
    return run


def make_plots(item, test, run):
    """Make every plot for a finished run into <run>/plots/ (same scripts as by hand, no windows).

    Test 1: position_comparison (box centre vs. reference)
    Test 2: position_comparison + processing_time + timing_plots + position_plots
    Test 5: position_comparison of the replayed Kalman filter
    Returns the list of plot files; problems are printed as warnings.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    import plot_test_results
    import plot_timing

    recording = item['recording']
    scenario = recording.name.split('/')[0]
    category = start.CATEGORIES_BY_SCENARIO.get(scenario, start.OBJECT_CATEGORIES)[0]
    detector = offline_runner.detector_of(run)
    reference = PROJECT / 'true-data' / recording.name / 'reference_points.csv'

    def run_plot_script(arguments, skip_timing=False):
        saved_argv, saved_plot_timing = sys.argv, plot_timing.plot_timing
        sys.argv = ['plot_test_results.py', *map(str, arguments)]
        if skip_timing:   # its timing file belongs to the source run, not to this run
            plot_timing.plot_timing = lambda *args, **kwargs: None
        try:
            plot_test_results.main()
        finally:
            sys.argv, plot_timing.plot_timing = saved_argv, saved_plot_timing

    try:
        if not reference.is_file():
            print(f'  Plot warning: no reference {reference}; position_comparison skipped.')
        elif test == '1':
            run_plot_script([reference, run / 'object-detection', '--category', category])
        elif test == '2':
            run_plot_script([reference, run / 'object-detection', '--kalman',
                             run / 'kalman' / 'measurements.jsonl', '--category', category])
        elif test == '5':
            source = item['source']
            if source.name == 'kalman':                       # from a full-pipeline run
                detections = source.parent / 'object-detection'
            else:                                             # from a 3d-measurements run
                manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
                detections = Path(manifest['source_detection_folder'])
            run_plot_script([reference, detections, run / 'plots' / f'position_comparison_{detector}.png',
                             '--kalman', source / 'measurements.jsonl',
                             '--kalman-csv', run / 'kalman-only' / 'kalman.csv', '--category', category],
                            skip_timing=True)
    except Exception as error:
        print(f'  Plot warning (position_comparison): {type(error).__name__}: {error}')
    if test == '2':
        try:
            from video import create_timing_plots
            create_timing_plots(run / 'timing')
        except Exception as error:
            print(f'  Plot warning (timing_plots/position_plots): {type(error).__name__}: {error}')
    plt.close('all')
    return sorted((run / 'plots').glob('*.png')) if (run / 'plots').is_dir() else []


def main():
    recordings = start.discover_recordings(start.DATA_FOLDER)
    chosen = choose_recordings(recordings)
    if not chosen:
        return
    test = choose_test()
    if test is None:
        return
    detectors = [None]
    if test in USES_DETECTOR:
        detectors = choose_detectors()
        if detectors is None:
            return
    plan = plan_runs(chosen, test, detectors)
    todo = [item for item in plan if item['action'] != 'skip']
    stage = TESTS[test][0]
    print(f'\nTest: {TESTS[test][1]}')
    for item in plan:
        scenario = item['recording'].name.split('/')[0]
        if item['action'] == 'skip':
            text = 'skip'
        else:
            name = offline_runner.run_name(item['detector'], stage, item['suffix'])
            text = f'-> {name}' + ('  (replaces the old run)' if item['action'] == 'replace' else '')
        print(f'  {scenario:<22} {text}')
    if not todo:
        print('Nothing to run.')
        return
    plots = False
    if test in PLOTTED_TESTS:
        plots = input('\nMake plots after each run? [Y/n]: ').strip().lower() in ('', 'y', 'yes')
    if input(f'\nStart {len(todo)} run(s)? [y/n]: ').strip().lower() not in ('y', 'yes'):
        print('Cancelled.')
        return

    results = []
    detector_cache = {}
    previous = os.getcwd()
    if test in USES_DETECTOR:
        ULTRALYTICS_CACHE.mkdir(parents=True, exist_ok=True)
        os.chdir(ULTRALYTICS_CACHE)
    try:
        for number, item in enumerate(todo, 1):
            scenario = item['recording'].name.split('/')[0]
            print(f'\n========== {number}/{len(todo)}: {scenario} [{item["detector"]}] ==========', flush=True)
            start_time = perf_counter()
            try:
                run = run_one(item, test, detector_cache)
                detail = run.name
                if plots:
                    print('Making plots...', flush=True)
                    made = make_plots(item, test, run)
                    detail += f'  ({len(made)} plots)'
                results.append((scenario, 'OK', f'{perf_counter() - start_time:.0f} s', detail))
            except KeyboardInterrupt:
                results.append((scenario, 'STOPPED', '', ''))
                print('\nStopped by user.')
                break
            except Exception as error:   # one failing recording must not stop the rest
                detail = f'{type(error).__name__}: {error}'
                if item['action'] == 'replace':
                    detail += ' (old run kept)'
                results.append((scenario, 'FAILED', '', detail))
                print(f'!! {scenario} [{item["detector"]}] failed: {detail}', flush=True)
    finally:
        os.chdir(previous)
        detector_cache.clear()
        free_gpu()

    print('\n================ Summary ================')
    for scenario, status, seconds, detail in results:
        print(f'  {scenario:<22} {status:<8} {seconds:>6}  {detail}')
    for item in plan:
        if item['action'] == 'skip':
            print(f'  {item["recording"].name.split("/")[0]:<22} SKIPPED')
    print(f'Results: {start.OUTPUT_FOLDER}')


if __name__ == '__main__':
    main()
