"""Compare saved pipeline runs on matching frames without loading models."""

import csv
import json
from hashlib import sha256
from itertools import groupby
from pathlib import Path, PureWindowsPath

import numpy as np


def compare_saved_runs(results_folder, recording_name):
    from .offline_runner import choose

    candidates = []
    for path in sorted(results_folder.rglob("timing_summary.json")):
        if path.parent.name == "timing" and (path.parent / "stage_timings.csv").is_file():
            add_candidate(candidates, path.parent.parent, path, recording_name, "full pipeline")
    for path in sorted(results_folder.rglob("segments.jsonl")):
        add_candidate(candidates, path.parent, path.parent / "manifest.json", recording_name, "segmentation")
    for path in sorted(results_folder.rglob("measurements.jsonl")):
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            add_candidate(candidates, path.parent, manifest, recording_name, "3D preparation")
    for path in sorted(results_folder.rglob("frame_metrics.csv")):
        metrics = path.parent / "metrics.json"
        if metrics.is_file():
            add_candidate(candidates, path.parent, metrics, recording_name, "detection")
    for path in sorted(results_folder.rglob("kalman.csv")):
        add_candidate(candidates, path.parent, path.parent / "metrics.json", recording_name, "Kalman")
    groups = {}
    for item in candidates:
        groups.setdefault(comparison_group(item[2]), []).append(item)
    available = []
    for group in groups.values():
        if len(group) >= 2:
            available.extend((label, (folder, group)) for label, folder, _ in group)
    if not available:
        print(f"No comparable saved pair for {recording_name}. "
              "Run the same option twice, or pair a full-pipeline run with a segmentation run.")
        return
    reference = choose(available, "reference run")
    if reference is None:
        return
    old_run, group = reference
    new_run = choose([(label, folder) for label, folder, _ in group if folder != old_run],
                     "run to compare")
    if new_run is not None:
        try:
            compare(old_run, new_run, plot_folder=results_folder / "comparisons" / recording_name)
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
    stage_folders = {"object-detection", "segmentation", "3d-measurements", "kalman-only"}
    run_name = folder.parent.name if folder.name in stage_folders else folder.name
    if info.get("label"):
        run_name = f"{info['label']} ({run_name})"
    label = f"{run_name} | {stage}"
    detector = run_detector(info)
    if detector:
        label += f" | detector {detector}"
    if info.get("sam_model"):
        label += f" | SAM {info['sam_model']}"
    if info.get("depth_model"):
        label += f" | depth {info['depth_model']}"
    candidates.append((label, folder, stage))


def read_summary(folder, path, stage):
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["stage"] = stage
    if stage == "detection":
        summary["detection_model"] = summary.get("model")
    metadata_file = folder / "run.json"
    if stage == "detection" and folder.name == "object-detection" and not metadata_file.is_file():
        metadata_file = folder.parent / "run.json"
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete":
            summary["status"] = "incomplete"
        summary["label"] = metadata.get("label")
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

    filter_path = folder / "kalman.csv"
    if filter_path.is_file():
        summary = read_summary(folder, folder / "metrics.json", "Kalman")
        return summary, load_csv_rows(filter_path, "timestamp_ns")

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
        settings.append(f"SAM {meta['sam_model']}")
    if meta.get("depth_model"):
        settings.append(f"depth {meta['depth_model']}")
    if meta.get("device"):
        settings.append(f"device {meta['device']}")
    print(f"{label}: {' | '.join(settings)}")
    print(f"  {folder}")
    if meta.get("source_detection_folder"):
        print(f"  Saved detections: {meta['source_detection_folder']}")


def compare(old_folder, new_folder, *, plot_folder=None):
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
                        "depth_ms": depth_pairs, "end_to_end_ms": shared}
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
    if full_runs or depth_runs:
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
    states = {}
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
            states.setdefault(source, row.get("state"))
            values = [row.get(f"filtered_{axis}") for axis in "xyz"]
            if source in pixels or any(value in (None, "") for value in values):
                continue
            xyz = np.asarray(values, dtype=float)
            if np.isfinite(xyz).all() and xyz[2] > 0:
                uv = np.asarray(measurement["K"], dtype=float).reshape(3, 3) @ xyz
                if np.isfinite(uv).all() and uv[2] != 0:
                    pixels[source] = uv[:2] / uv[2]
    return pixels, states


def shade_kalman_occlusion(axes, states, origin_ns, sample_period):
    styles = {
        "PARTIALLY_OCCLUDED": ("Partially occluded", "#f7ca63"),
        "FULLY_OCCLUDED": ("Fully occluded", "#a994d2"),
    }
    samples = sorted(states)
    if not samples:
        return
    time = np.array([(timestamp - origin_ns) / 1e9 for timestamp, _ in samples])
    edges = np.r_[max(0, time[0] - sample_period / 2),
                  (time[:-1] + time[1:]) / 2, time[-1] + sample_period / 2]
    handles = {}
    for state, group in groupby(range(len(samples)), key=lambda index: states[samples[index]]):
        indices = list(group)
        if state in styles:
            label, color = styles[state]
            for axis in axes:
                span = axis.axvspan(edges[indices[0]], edges[indices[-1] + 1],
                                    color=color, alpha=0.28, linewidth=0, zorder=0)
            handles.setdefault(state, (span, label))
    if handles:
        patches, labels = zip(*handles.values())
        axes[1].legend(patches, labels, title="Reference run state", loc="best")


def save_kalman_plot(folder, old_folder, new_folder, old_meta, new_meta, old, new):
    import matplotlib.pyplot as plt

    recording = old_meta["recording"]
    reference_path = Path(__file__).resolve().parents[2] / "true-data" / recording / "reference_points.csv"
    if not reference_path.is_file():
        raise ValueError(f"No manual reference annotations found: {reference_path}")
    with reference_path.open(encoding="utf-8", newline="") as handle:
        reference = {(int(row["bag_timestamp_ns"]), int(row["message_id"])):
                     (float(row["u_px"]), float(row["v_px"]))
                     for row in csv.DictReader(handle)
                     if row["visibility"] == "visible" and row["u_px"] and row["v_px"]}
    old_pixels, old_states = project_replay(old_meta, old)
    new_pixels, _ = project_replay(new_meta, new)
    keys = sorted(reference.keys() | old_pixels.keys() | new_pixels.keys() | old_states.keys())
    shared = np.array([key in reference and key in old_pixels and key in new_pixels
                       for key in keys], dtype=bool)
    if not shared.any():
        raise ValueError("The two Kalman runs have no shared RGB frames with a visible manual annotation.")
    elapsed = np.array([(timestamp - keys[0][0]) / 1e9 for timestamp, _ in keys])
    missing = (np.nan, np.nan)
    truth = np.array([reference.get(key, missing) for key in keys])
    estimates = [np.array([pixels.get(key, missing) for key in keys])
                 for pixels in (old_pixels, new_pixels)]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    try:
        shade_kalman_occlusion(axes, old_states, keys[0][0], float(old_meta.get("dt", 0.2)))
        for i, axis in enumerate(axes[:2]):
            axis.plot(elapsed, truth[:, i], ".", color="#243452", label="Manual reference")
            axis.set_ylabel(f"{'uv'[i]} [px]")
        for points, run, marker, color in zip(estimates, (old_folder, new_folder),
                                              ("o", "x"), ("#007764", "#b74918")):
            label = f"Kalman · {run.name}"
            for i, axis in enumerate(axes[:2]):
                axis.plot(elapsed, points[:, i], marker=marker, linestyle="none",
                          color=color, markersize=4, label=label)
            error = np.linalg.norm(points[shared] - truth[shared], axis=1)
            axes[2].plot(elapsed[shared], error, marker=marker, markersize=4,
                         color=color, label=label)
            print(f"{label}: median pixel error {np.median(error):.2f} px ({len(error)} shared annotations)")
        axes[0].legend(loc="best")
        axes[2].set_ylabel("Error to manual reference [px]")
        axes[2].set_xlabel("Time from first RGB frame [s]")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.suptitle(f"{recording} | Kalman comparison in the RGB image")
        pair_id = sha256(f"{old_folder.resolve()}\n{new_folder.resolve()}".encode()).hexdigest()[:10]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"kalman-{pair_id}.png"
        fig.savefig(path, dpi=150)
        print(f"Comparison plot: {path.resolve()}")
        plt.show()
    finally:
        plt.close(fig)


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
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), layout="constrained")
    timing, masks = fig.subplots(2, 1, sharex=True)
    frames = range(1, len(keys) + 1)
    for role, meta, rows in (("Reference", old_meta, old), ("Comparison", new_meta, new)):
        values = [float(rows[key]["segmentation_ms"]) if rows[key].get("segmentation_ms") not in
                  (None, "") else np.nan for key in keys]
        model = (meta.get("sam_model") or "unknown SAM").rsplit("/", 1)[-1]
        timing.plot(frames, values, label=f"{role} · {model}", marker=".", linewidth=1)
    timing.set_ylabel("Segmentation time (ms)")
    timing.legend()
    masks.scatter(frames, [overlaps.get(key, np.nan) for key in keys], s=12)
    masks.set(xlabel="Matched image (in recording order)", ylabel="Mask overlap (IoU)", ylim=(-0.03, 1.03))
    for axis in (timing, masks):
        axis.grid(alpha=0.25)
    fig.suptitle(f"{old_meta['recording']} · segmentation comparison")
    pair_id = sha256(f"{old_folder.resolve()}\n{new_folder.resolve()}".encode()).hexdigest()[:10]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"segmentation-{pair_id}.png"
    fig.savefig(path, dpi=150)
    print(f"Comparison plot: {path.resolve()}")
