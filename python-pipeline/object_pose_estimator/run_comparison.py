"""Compare saved pipeline runs on matching frames without loading models."""

import csv
import json
from hashlib import sha256
from pathlib import Path, PureWindowsPath

import numpy as np


def compare_saved_runs(results_folder, recording_name):
    from .offline_runner import choose

    candidates = []
    for path in sorted(results_folder.rglob("timing_summary.json")):
        if path.parent.name == "timing" and (path.parent / "stage_timings.csv").is_file():
            run = path.parent.parent
            add_candidate(candidates, run, path, recording_name, "full pipeline")
            if (run / "kalman" / "measurements.jsonl").is_file():
                add_candidate(candidates, run / "kalman", path, recording_name, "Kalman")
    for path in sorted(results_folder.rglob("segments.jsonl")):
        add_candidate(candidates, path.parent, path.parent / "manifest.json", recording_name, "segmentation")
    for path in sorted(results_folder.rglob("measurements.jsonl")):
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            add_candidate(candidates, path.parent, manifest, recording_name, "3D preparation")
    for path in sorted(results_folder.rglob("metrics.json")):
        if path.parent.name == "object-detection" or (path.parent / "frame_metrics.csv").is_file():
            add_candidate(candidates, path.parent, path, recording_name, "detection")
    for path in sorted(results_folder.rglob("kalman.csv")):
        add_candidate(candidates, path.parent, path.parent / "metrics.json", recording_name, "Kalman")
    groups = {stage: [(label, folder) for label, folder, kind in candidates
                      if kind == stage or (stage == "segmentation" and kind == "full pipeline")]
              for stage in ("detection", "segmentation", "3D preparation", "Kalman", "full pipeline")}
    available = [(f"{stage} ({len(runs)} runs)", stage)
                 for stage, runs in groups.items() if len(runs) >= 2]
    if not available:
        print(f"No comparable saved pair for {recording_name}. "
              "Run the same option twice, or pair a full-pipeline run with a segmentation run.")
        return
    stage = choose(available, "stage to compare")
    if stage is None:
        return
    group = groups[stage]
    old_run = choose(group, "reference run")
    if old_run is None:
        return
    new_run = choose([(label, folder) for label, folder in group if folder != old_run],
                     "run to compare")
    if new_run is not None:
        try:
            compare(old_run, new_run, plot_folder=results_folder / "comparisons" / recording_name,
                    stage=stage)
        except (OSError, ValueError, KeyError) as error:
            print(f"Comparison failed: {error}")


def comparison_group(stage):
    return "segmentation" if stage == "full pipeline" else stage


def add_candidate(candidates, folder, path, recording_name, stage):
    try:
        info = read_summary(folder, path, stage)
    except (OSError, ValueError):
        return
    if info.get("recording") != recording_name or info.get("status", "complete") != "complete":
        return
    if stage == "Kalman" and (folder / "kalman.csv").is_file():
        cache = info.get("cache")
        if not cache or not (Path(cache) / "measurements.jsonl").is_file():
            print(f"Skipping Kalman replay {folder.name}: its original measurement file is missing.")
            return
    stage_folders = {"object-detection", "segmentation", "3d-measurements", "kalman-only", "kalman"}
    run_name = folder.parent.name if folder.name in stage_folders else folder.name
    if info.get("label"):
        run_name = f"{info['label']} ({run_name})"
    label = f"{run_name} | {stage}"
    if stage == "Kalman" and folder.name == "kalman":
        label += " from full pipeline"
    if info.get("full_occlusion_threshold") is not None:
        label += f" | full occlusion threshold {info['full_occlusion_threshold']:g}"
    detector = run_detector(info)
    if detector:
        label += f" | detector {detector}"
    if info.get("sam_model"):
        label += f" | segmenter {info['sam_model']}"
    if info.get("depth_model"):
        label += f" | depth {info['depth_model']}"
    candidates.append((label, folder, stage))


def read_summary(folder, path, stage):
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["stage"] = stage
    if stage == "detection":
        summary["detection_model"] = summary.get("model")
    metadata_file = (path.parent.parent if path.parent.name == "timing" else folder) / "run.json"
    if stage == "detection" and folder.name == "object-detection" and not metadata_file.is_file():
        metadata_file = folder.parent / "run.json"
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete":
            summary["status"] = "incomplete"
        summary["label"] = metadata.get("label")
        summary["full_occlusion_threshold"] = metadata.get("settings", {}).get("full_occlusion_threshold")
        for field, role in (("detection_model", "detector"), ("sam_model", "segmenter"), ("depth_model", "depth")):
            if not summary.get(field):
                summary[field] = metadata.get("models", {}).get(role)
        if not summary.get("device"):
            summary["device"] = metadata.get("settings", {}).get("device")
    return summary


def load_run(folder):
    segments_path = folder / "segments.jsonl"
    if segments_path.is_file():
        summary = read_summary(folder, folder / "manifest.json", "segmentation")
        return summary, load_stage_rows(folder, segments_path, "message_id")

    measures_path = folder / "measurements.jsonl"
    if measures_path.is_file() and (folder / "manifest.json").is_file():
        summary = read_summary(folder, folder / "manifest.json", "3D preparation")
        return summary, load_stage_rows(folder, measures_path, "source_message_id")

    frame_metrics = folder / "frame_metrics.csv"
    if frame_metrics.is_file():
        summary = read_summary(folder, folder / "metrics.json", "detection")
        return summary, load_csv_rows(frame_metrics, "bag_timestamp_ns", "message_id")
    if folder.name == "object-detection":
        summary = read_summary(folder, folder / "metrics.json", "detection")
        rows = {}
        for path in folder.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if "source_image" in record and "detections" in record:
                key = (record["bag_timestamp_ns"], record["message_id"])
                rows[key] = {"detections": len(record["detections"])}
        return summary, rows

    filter_path = folder / "kalman.csv"
    if filter_path.is_file():
        summary = read_summary(folder, folder / "metrics.json", "Kalman")
        return summary, load_csv_rows(filter_path, "timestamp_ns")

    if folder.name == "kalman" and measures_path.is_file():
        timing = folder.parent / "timing"
        summary = read_summary(folder, timing / "timing_summary.json", "Kalman")
        summary["cache"] = str(folder)
        summary["dt"] = summary["kalman_dt"]
        rows = load_csv_rows(timing / "stage_timings.csv", "timestamp_ns")
        with measures_path.open(encoding="utf-8") as handle:
            for measurement in map(json.loads, handle):
                row = rows.setdefault((measurement["timestamp_ns"],), {})
                row.update(state=measurement["state"], filter_ms=row.get("kalman_ms"))
                for field in ("innovation_distance_m", "nis", "kalman_mode"):
                    row[field] = measurement.get(field)
                position = measurement.get("filtered_position")
                if position is not None:
                    row.update(zip(("filtered_x", "filtered_y", "filtered_z"), position))
        return summary, rows

    timing = folder / "timing"
    summary = read_summary(folder, timing / "timing_summary.json", "full pipeline")
    rows = load_csv_rows(timing / "stage_timings.csv", "timestamp_ns", "source_message_id")
    for (tick, message_id), row in rows.items():
        row["mask"] = folder / "segmentation" / f"{tick}_{message_id}.npy"
    return summary, rows


def load_csv_rows(path, *key_fields):
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            tuple(int(row[field]) for field in key_fields): row
            for row in csv.DictReader(handle)
        }


def load_stage_rows(folder, path, message_id_field):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (int(row["timestamp_ns"]), int(row[message_id_field]))
            row["mask"] = folder / row["mask"] if row.get("mask") else None
            rows[key] = row
    return rows


def add_full_pipeline_depth(folder, rows):
    path = folder / "kalman" / "measurements.jsonl"
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        depths = {int(row["timestamp_ns"]): row.get("z_selected")
                  for row in map(json.loads, handle)}
    for (tick, _), row in rows.items():
        row["z_selected"] = depths.get(tick)


def first_row_per_source(rows):
    """Keep the first scheduled step if a run processed the same RGB image twice."""
    by_message = {}
    for key in sorted(rows):
        by_message.setdefault(key[1], rows[key])
    return by_message


def run_detector(meta):
    if meta.get("detection_model"):
        return meta["detection_model"]
    # Older segmentation manifests recorded the source path only.
    source = meta.get("source_detection_folder")
    if source:
        for path in Path(source).glob("*.json"):
            try:
                detection = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if "detections" in detection and detection.get("model"):
                return detection["model"]
    return None


def show_configuration(label, meta, folder):
    settings = [meta["stage"]]
    detector = run_detector(meta)
    if detector:
        settings.append(f"detector {detector}")
    if meta.get("sam_model"):
        settings.append(f"segmenter {meta['sam_model']}")
    if meta.get("depth_model"):
        settings.append(f"depth {meta['depth_model']}")
    if meta.get("device"):
        settings.append(f"device {meta['device']}")
    print(f"{label}: {' | '.join(settings)}")
    print(f"  {folder}")
    if meta.get("source_detection_folder"):
        print(f"  Saved detections: {meta['source_detection_folder']}")


def compare(old_folder, new_folder, *, plot_folder=None, stage=None):
    old_meta, old = load_run(old_folder)
    new_meta, new = load_run(new_folder)
    if old_meta["recording"] != new_meta["recording"]:
        raise ValueError("Choose two runs from the same recording.")
    if any(meta.get("status", "complete") != "complete" for meta in (old_meta, new_meta)):
        raise ValueError("Choose two completed runs.")
    group = comparison_group(old_meta["stage"])
    if group != comparison_group(new_meta["stage"]):
        raise ValueError("Choose compatible run types.")
    full_runs = old_meta["stage"] == new_meta["stage"] == "full pipeline"
    if stage == "full pipeline" or (stage is None and full_runs):
        group = "full pipeline"
    depth_runs = group == "3D preparation"
    if full_runs:
        add_full_pipeline_depth(old_folder, old)
        add_full_pipeline_depth(new_folder, new)
    shared = sorted(old.keys() & new.keys())
    matching = "timestamp and source image ID"
    if group == "Kalman":
        matching = "Kalman timestamp"
    elif (depth_runs or group == "segmentation") and (
        not shared or (not full_runs and len(shared) < min(len(old), len(new)))
    ):
        old, new = first_row_per_source(old), first_row_per_source(new)
        shared = sorted(old.keys() & new.keys())
        matching = "source image ID, first step per image"
    if not shared:
        raise ValueError("The runs have no matching frames.")
    print(f"Recording: {old_meta['recording']}")
    show_configuration("Reference", old_meta, old_folder)
    show_configuration("Comparison", new_meta, new_folder)
    print(f"Matching by {matching}.")
    print(f"Matched frames: {len(shared)} | old only: {len(old) - len(shared)} | new only: {len(new) - len(shared)}")
    depth_pairs = [
        key for key in shared
        if all(str(rows[key].get("depth_executed", "")).lower() in {"true", "1"} for rows in (old, new))
    ]
    if group == "detection":
        timing_pairs = {"detection_ms": shared}
    elif group == "Kalman":
        timing_pairs = {"filter_ms": shared}
    elif depth_runs:
        timing_pairs = {"depth_ms": depth_pairs, "frame_before_write_ms": shared}
    elif full_runs:
        timing_pairs = {"detection_ms": shared, "segmentation_ms": shared,
                        "depth_ms": depth_pairs, "kalman_ms": shared, "end_to_end_ms": shared}
    else:
        timing_pairs = {"segmentation_ms": shared}
    print("\nTiming (ms)               Old median    New median       Old p95       New p95")
    for field, keys in timing_pairs.items():
        keys = [key for key in keys if all(rows[key].get(field) not in (None, "") for rows in (old, new))]
        if keys:
            old_values = [float(old[key][field]) for key in keys]
            new_values = [float(new[key][field]) for key in keys]
            precision = 3 if field == "filter_ms" else 1
            print(f"{field:24} {np.median(old_values):12.{precision}f} {np.median(new_values):13.{precision}f}"
                  f" {np.percentile(old_values, 95):13.{precision}f} {np.percentile(new_values, 95):13.{precision}f}")
    if group == "full pipeline" or depth_runs:
        print(f"Depth timing uses frames with inference in both runs ({len(depth_pairs)}).")
        compare_depth(old, new, shared)
    if group == "segmentation":
        overlaps = compare_masks(old, new, shared)
        if plot_folder is not None:
            save_segmentation_plot(plot_folder, old_folder, new_folder, old_meta, new_meta,
                                   old, new, shared, overlaps)
    elif group == "detection":
        with_detections = [sum(int(rows[key]["detections"]) > 0 for key in shared) for rows in (old, new)]
        print(f"Frames with detections: old {with_detections[0]}/{len(shared)}, "
              f"new {with_detections[1]}/{len(shared)}")
    elif group == "Kalman":
        compare_filtered_positions(old, new, shared)
        if plot_folder is not None:
            save_kalman_plot(plot_folder, old_folder, new_folder, old_meta, new_meta, old, new)
    if plot_folder is not None and group in ("detection", "3D preparation", "full pipeline"):
        save_stage_plot(plot_folder, old_folder, new_folder, old, new, shared, group, timing_pairs)


def compare_filtered_positions(old, new, keys):
    positions = []
    for rows in (old, new):
        points = {}
        for key in keys:
            values = [rows[key].get(f"filtered_{axis}") for axis in "xyz"]
            if all(value not in (None, "") for value in values):
                point = np.asarray(values, dtype=float)
                if np.isfinite(point).all():
                    points[key] = point
        positions.append(points)
    reference, experiment = positions
    print(f"Valid filtered positions: old {len(reference)}/{len(keys)}, new {len(experiment)}/{len(keys)}")
    timestamps = sorted(reference.keys() & experiment.keys())
    if not timestamps:
        return None
    old_xyz = np.array([reference[timestamp] for timestamp in timestamps])
    new_xyz = np.array([experiment[timestamp] for timestamp in timestamps])
    difference_cm = np.linalg.norm(old_xyz - new_xyz, axis=1) * 100
    print(f"Filtered position: median 3D difference {np.median(difference_cm):.2f} cm "
          f"({len(timestamps)} paired estimates, no ground truth).")


def project_replay(summary, rows):
    cache = summary.get("cache")
    if not cache:
        raise ValueError("This Kalman run has no saved measurement cache path.")
    measurements = Path(cache) / "measurements.jsonl"
    if not measurements.is_file():
        raise ValueError(f"Original measurements with camera calibration are missing: {measurements}")
    pixels = {}
    raw_pixels = {}
    states = {}
    steps = {}
    with measurements.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            measurement = json.loads(line)
            row = rows.get((int(measurement["timestamp_ns"]),))
            if row is None:
                continue
            timestamp, message_id = PureWindowsPath(measurement["image"]).stem.rsplit("_", 1)
            source = int(timestamp), int(message_id)
            states[int(measurement["timestamp_ns"])] = row.get("state")
            steps.setdefault(source, dict(row, detections=measurement.get("detections"),
                                          sam_score=measurement.get("sam_score")))
            values = [row.get(f"filtered_{axis}") for axis in "xyz"]
            calibration = np.asarray(measurement["K"], dtype=float).reshape(3, 3)
            for points, position in ((pixels, values), (raw_pixels, measurement.get("position"))):
                if source in points or position is None or any(value in (None, "") for value in position):
                    continue
                xyz = np.asarray(position, dtype=float)
                if np.isfinite(xyz).all() and xyz[2] > 0:
                    uv = calibration @ xyz
                    if np.isfinite(uv).all() and uv[2] != 0:
                        points[source] = uv[:2] / uv[2]
    return pixels, raw_pixels, states, steps


def shade_occlusion(axes, states, origin_ns, dt):
    from matplotlib.patches import Patch

    styles = {
        "PARTIALLY_OCCLUDED": ("Partially occluded", "#f7ca63"),
        "FULLY_OCCLUDED": ("Fully occluded", "#a994d2"),
    }
    samples = sorted(states)
    if not samples:
        return
    step_ns = round(dt * 1e9)
    ends = samples[1:] + [samples[-1] + step_ns]
    handles = {}
    for start, end in zip(samples, ends):
        state = states[start]
        if state in styles:
            label, color = styles[state]
            left = (start - origin_ns) / 1e9
            right = (min(end, start + step_ns) - origin_ns) / 1e9
            for axis in axes:
                axis.axvspan(left, right, color=color, alpha=0.28, linewidth=0, zorder=0)
            handles.setdefault(state, Patch(facecolor=color, alpha=0.28, label=label))
    if handles:
        axes[1].legend(handles=handles.values(), title="Reference run state", loc="best")


def save_kalman_plot(folder, old_folder, new_folder, old_meta, new_meta, old, new):
    import matplotlib.pyplot as plt

    recording = old_meta["recording"]
    reference_path = Path(__file__).resolve().parents[2] / "true-data" / recording / "reference_points.csv"
    reference = {}
    if reference_path.is_file():
        with reference_path.open(encoding="utf-8", newline="") as handle:
            reference = {(int(row["bag_timestamp_ns"]), int(row["message_id"])):
                         (float(row["u_px"]), float(row["v_px"]))
                         for row in csv.DictReader(handle)
                         if row["visibility"] == "visible" and row["u_px"] and row["v_px"]}
    old_pixels, old_raw, old_states, old_steps = project_replay(old_meta, old)
    new_pixels, new_raw, new_states, new_steps = project_replay(new_meta, new)
    shared_ticks = old_states.keys() & new_states.keys()
    full_counts = [sum(states[tick] == "FULLY_OCCLUDED" for tick in shared_ticks)
                   for states in (old_states, new_states)]
    print(f"Fully occluded on matched steps: reference {full_counts[0]}/{len(shared_ticks)}, "
          f"comparison {full_counts[1]}/{len(shared_ticks)}")
    keys = sorted(reference.keys() | old_pixels.keys() | new_pixels.keys()
                  | old_raw.keys() | new_raw.keys())
    shared = np.array([key in reference and key in old_pixels and key in new_pixels
                       for key in keys], dtype=bool)
    origin_ns = min([key[0] for key in keys] + list(old_states) + list(new_states))
    elapsed = np.array([(timestamp - origin_ns) / 1e9 for timestamp, _ in keys])
    missing = (np.nan, np.nan)
    truth = np.array([reference.get(key, missing) for key in keys]).reshape(-1, 2)
    estimates = [np.array([pixels.get(key, missing) for key in keys]).reshape(-1, 2)
                 for pixels in (old_pixels, new_pixels)]
    raw_positions = [np.array([pixels.get(key, missing) for key in keys]).reshape(-1, 2)
                     for pixels in (old_raw, new_raw)]
    if np.array_equal(*raw_positions, equal_nan=True):
        inputs = [(raw_positions[0], "Raw input (both runs)", "#626a76", "+")]
    else:
        inputs = [(raw_positions[0], "Raw input (reference)", "#007764", "+"),
                  (raw_positions[1], "Raw input (comparison)", "#b74918", "1")]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    try:
        shade_occlusion(axes, old_states, origin_ns, float(old_meta.get("dt", 0.2)))
        for i, axis in enumerate(axes[:2]):
            axis.plot(elapsed, truth[:, i], ".", color="#243452", label="Manual reference")
            axis.set_ylabel(f"{'uv'[i]} [px]")
        for points, label, color, marker in inputs:
            valid = np.isfinite(points).all(axis=1)
            if not valid.any():
                continue
            for i, axis in enumerate(axes[:2]):
                axis.plot(elapsed[valid], points[valid, i], marker=marker, linestyle="none",
                          color=color, alpha=0.75, markersize=6, label=label)
            valid &= shared
            error = np.linalg.norm(points[valid] - truth[valid], axis=1)
            axes[2].plot(elapsed[valid], error, marker=marker, linestyle="none",
                         color=color, alpha=0.75, markersize=6)
        for points, run, marker, color in zip(estimates, (old_folder, new_folder),
                                              ("o", "x"), ("#007764", "#b74918")):
            role = "Reference" if run == old_folder else "Comparison"
            run_name = run.parent.name if run.name == "kalman" else run.name
            label = f"{role} · {run_name}"
            for i, axis in enumerate(axes[:2]):
                axis.plot(elapsed, points[:, i], marker=marker, linestyle="none",
                          color=color, markersize=4, label=label)
            if shared.any():
                error = np.linalg.norm(points[shared] - truth[shared], axis=1)
                axes[2].plot(elapsed[shared], error, marker=marker, markersize=4,
                             color=color, label=label)
                print(f"{label}: median pixel error {np.median(error):.2f} px ({len(error)} shared annotations)")
        if not shared.any():
            axes[2].text(0.5, 0.5, "No shared frames with a visible manual reference",
                         ha="center", va="center", transform=axes[2].transAxes)
        axes[0].legend(loc="best")
        axes[2].set_ylabel("Error to manual reference [px]")
        axes[2].set_xlabel("Elapsed time [s]")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.suptitle(f"{recording} | Kalman comparison in the RGB image")
        write_comparison_plot(fig, folder, "kalman", old_folder, new_folder, show=False)
        if fig.canvas.required_interactive_framework is not None:
            buttons = add_kalman_inspector(fig, axes, origin_ns, old_steps, new_steps)
            plt.show()
    finally:
        plt.close(fig)


def add_kalman_inspector(fig, axes, origin_ns, old_steps, new_steps):
    from textwrap import fill

    from matplotlib.widgets import Button

    frames = sorted(old_steps.keys() | new_steps.keys())
    if not frames:
        return ()
    elapsed = np.array([(timestamp - origin_ns) / 1e9 for timestamp, _ in frames])
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.10, right=0.64, top=0.91, bottom=0.09, hspace=0.15)
    lines = [axis.axvline(elapsed[0], color="#475569", linestyle="--", linewidth=1)
             for axis in axes]
    details = fig.text(0.67, 0.82, "", va="top", fontsize=9)
    previous = Button(fig.add_axes([0.67, 0.86, 0.13, 0.045]), "Previous")
    following = Button(fig.add_axes([0.82, 0.86, 0.13, 0.045]), "Next")
    index = 0

    def select(requested):
        nonlocal index
        index = max(0, min(requested, len(frames) - 1))
        frame = frames[index]
        for line in lines:
            line.set_xdata([elapsed[index], elapsed[index]])
        text = [f"Step {index + 1}/{len(frames)} · RGB message {frame[1]} · {elapsed[index]:.2f} s"]
        for role, steps in (("Reference", old_steps), ("Comparison", new_steps)):
            row = steps.get(frame)
            if row is None:
                text.append(f"{role}: no saved step for this image")
                continue
            mode = row.get("mode") or row.get("kalman_mode") or "unknown mode"
            distance, nis = row.get("innovation_distance_m"), row.get("nis")
            if distance not in (None, "") and nis not in (None, ""):
                values = f"Innovation {float(distance):.4f} m · NIS {float(nis):.6g}"
            elif mode == "update":
                values = "Innovation and NIS were not saved"
            else:
                values = "No innovation at this step"
            text.append(f"{role}: {row.get('state', 'unknown')} · {mode} · {values}")
            detections, sam_score = row.get("detections"), row.get("sam_score")
            detection_labels = []
            for number, detection in enumerate(detections or (), 1):
                name = detection.get("class_name", "unknown class")
                confidence = detection.get("confidence")
                score = "unavailable" if confidence is None else f"{confidence:.3f}"
                detection_labels.append(f"#{number} {name} {score}")
            detection_text = ", ".join(detection_labels)
            if not detection_text:
                detection_text = "not saved" if detections is None else "none"
            mask = "unavailable" if sam_score is None else f"{sam_score:.3f}"
            text.append(f"  Detections: {detection_text} · SAM mask score: {mask}")
        details.set_text("\n".join(fill(line, width=48) for line in text))
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes in axes and event.xdata is not None and not fig.canvas.widgetlock.locked():
            select(int(np.argmin(np.abs(elapsed - event.xdata))))

    def keypress(event):
        if event.key in ("left", "right"):
            select(index + (1 if event.key == "right" else -1))

    previous.on_clicked(lambda event: select(index - 1))
    following.on_clicked(lambda event: select(index + 1))
    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", keypress)
    select(0)
    return previous, following


def save_stage_plot(folder, old_folder, new_folder, old, new, keys, group, timing_pairs):
    import matplotlib.pyplot as plt

    labels = {
        "detection_ms": "Detection [ms]",
        "segmentation_ms": "Segmentation [ms]",
        "depth_ms": "Depth inference [ms]",
        "kalman_ms": "Kalman [ms]",
        "frame_before_write_ms": "3D preparation [ms]",
        "end_to_end_ms": "End-to-end [ms]",
        "detections": "Detected objects",
        "z_selected": "Selected depth [m]",
    }
    plots = {"detections" if group == "detection" else "z_selected": keys, **timing_pairs}
    plots = {field: samples for field, samples in plots.items() if any(
        rows[key].get(field) not in (None, "") for key in samples for rows in (old, new))}
    if not plots:
        print("No values to plot for this pair.")
        return
    frames = {key: index for index, key in enumerate(keys, 1)}
    fig, grid = plt.subplots(len(plots), 1, sharex=True, squeeze=False,
                             figsize=(10, 2.4 * len(plots) + 1), layout="constrained")
    axes = grid[:, 0]
    try:
        for axis, (field, samples) in zip(axes, plots.items()):
            for rows, run, marker, style in ((old, old_folder, "o", "-"),
                                             (new, new_folder, "x", "--")):
                values = [float(rows[key][field]) if rows[key].get(field) not in (None, "")
                          else np.nan for key in samples]
                name = run.parent.name if run.name == "object-detection" else run.name
                axis.plot([frames[key] for key in samples], values, marker=marker,
                          linestyle=style, markersize=3, label=name)
            axis.set_ylabel(labels[field])
            axis.grid(alpha=0.25)
        axes[0].legend()
        axes[-1].set_xlabel("Matched frame (in recording order)")
        fig.suptitle(f"{group.capitalize()} comparison")
        write_comparison_plot(fig, folder, group.lower().replace(" ", "-"), old_folder, new_folder)
    finally:
        plt.close(fig)


def write_comparison_plot(fig, folder, stage, old_folder, new_folder, *, show=True):
    import matplotlib.pyplot as plt

    pair_id = sha256(f"{old_folder.resolve()}\n{new_folder.resolve()}".encode()).hexdigest()[:10]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stage}-{pair_id}.png"
    fig.savefig(path, dpi=150)
    print(f"Comparison plot: {path.resolve()}")
    if show and fig.canvas.required_interactive_framework is not None:
        plt.show()


def compare_depth(old, new, keys):
    paired = []
    for key in keys:
        old_z, new_z = old[key].get("z_selected"), new[key].get("z_selected")
        if old_z is not None and new_z is not None and np.isfinite([old_z, new_z]).all():
            paired.append(abs(old_z - new_z) * 100)
    if paired:
        print(f"Selected depth: median absolute difference {np.median(paired):.2f} cm "
              f"({len(paired)} paired estimates, no ground truth).")
    else:
        print("No paired selected-depth estimates.")


def compare_masks(old, new, shared):
    overlaps = {}
    old_count = new_count = 0
    for key in shared:
        old_path, new_path = old[key]["mask"], new[key]["mask"]
        has_old = old_path is not None and old_path.is_file()
        has_new = new_path is not None and new_path.is_file()
        old_count += has_old
        new_count += has_new
        if has_old and has_new:
            old_mask = np.load(old_path, allow_pickle=False) > 0
            new_mask = np.load(new_path, allow_pickle=False) > 0
            if old_mask.shape != new_mask.shape:
                raise ValueError(f"Different mask dimensions for {old_path.name} and {new_path.name}.")
            union = np.count_nonzero(old_mask | new_mask)
            if union:
                overlaps[key] = np.count_nonzero(old_mask & new_mask) / union
    print(f"Masks on matched frames: old {old_count}/{len(shared)}, new {new_count}/{len(shared)}")
    if overlaps:
        print(f"Mean old/new mask IoU: {np.mean(list(overlaps.values())):.3f} ({len(overlaps)} paired masks)")
    return overlaps


def save_segmentation_plot(folder, old_folder, new_folder, old_meta, new_meta, old, new, keys, overlaps):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 6), layout="constrained")
    timing, masks = fig.subplots(2, 1, sharex=True)
    frames = range(1, len(keys) + 1)
    for role, meta, rows in (("Reference", old_meta, old), ("Comparison", new_meta, new)):
        values = [float(rows[key]["segmentation_ms"]) if rows[key].get("segmentation_ms") not in
                  (None, "") else np.nan for key in keys]
        model = (meta.get("sam_model") or "unknown segmenter").rsplit("/", 1)[-1]
        timing.plot(frames, values, label=f"{role} · {model}", marker=".", linewidth=1)
    timing.set_ylabel("Segmentation time (ms)")
    timing.legend()
    masks.scatter(frames, [overlaps.get(key, np.nan) for key in keys], s=12)
    masks.set(xlabel="Matched image (in recording order)", ylabel="Mask overlap (IoU)", ylim=(-0.03, 1.03))
    for axis in (timing, masks):
        axis.grid(alpha=0.25)
    fig.suptitle(f"{old_meta['recording']} · segmentation comparison")
    try:
        write_comparison_plot(fig, folder, "segmentation", old_folder, new_folder)
    finally:
        plt.close(fig)
