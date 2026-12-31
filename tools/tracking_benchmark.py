"""Application-level tracking benchmark IO/report helpers; no inference code."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from benchmark_common import REPO, collect_environment, count, execute, prepare_run, stats
from tracking_data import (class_table, integer, read_jsonl, read_yaml,
                           recording_frames, resolve_path, select_prefix, validate_continuous,
                           validate_object, write_jsonl)


from cli_common import ArgumentParser, add_config, add_output
from algorithm_config import load_config, save_snapshot, set_score


def add_tracking_arguments(parser, algorithm):
    parser.add_argument("--nus-root", type=Path, help="Local ns Recording export with measured ego_pose.json")
    parser.add_argument("--pose-mode", choices=("planar", "full"), default="planar",
                        help="Keep translation/yaw (default: planar); full is not implemented")
    parser.add_argument("--warmup", type=count, default=0, help="Must be 0 for Recording replay")
    parser.add_argument("--iterations", "-n", type=count, help="First N frames; default: all, never cycles")
    parser.add_argument("--profile", action="store_true", help="Capture public SDK CPU/GPU profiles")
    parser.add_argument("--demo", type=Path, default=REPO / "build/release" / (algorithm + "_demo"))
    add_output(parser, help=f"New exact run directory; default: unique directory under test_outputs/{algorithm}/benchmark")
    parser.add_argument("--keep-library-env", action="store_true", help="Keep LD_LIBRARY_PATH/LD_PRELOAD")


def require_planar(args, parser):
    if args.pose_mode != "planar":
        parser.error("--pose-mode full is not implemented")


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def tracker_model(config, kind="grae_3dmot"):
    if (not isinstance(config, dict) or "model_config" in config
            or config.get("schema_version") != 2 or config.get("kind") != kind
            or not isinstance(config.get("model"), dict)):
        raise ValueError(f"Expected single-file YAML with schema_version: 2, kind: {kind} and inline model; model_config is unsupported")
    return config["model"]


def tracker_assets(deployment, config, demo, kind="grae_3dmot"):
    model = tracker_model(config, kind)
    return {"deployment": fingerprint(deployment),
            "spatial_engine": fingerprint(resolve_path(deployment.parent, model["spatial_engine"])),
            "temporal_engine": fingerprint(resolve_path(deployment.parent, model["temporal_engine"])),
            "demo": fingerprint(demo)}


def copy_tracker_config(deployment, config, output, kind="grae_3dmot"):
    tracker_model(config, kind)
    return save_snapshot(output, config)


def write_report(output, args, command, metadata, rows):
    if (metadata.get("execution") != "shared_sdk" or metadata.get("mode") != "benchmark"
            or metadata.get("profile") is not args.profile or len(rows) != args.iterations
            or metadata.get("iterations") != args.iterations
            or metadata.get("warmup") != getattr(args, "executed_warmup", args.warmup)):
        raise ValueError("Incomplete/mismatched shared SDK tracking benchmark")
    replay = read_jsonl(output / "replay.jsonl")
    replay = [row for row in replay if row.get("record_type") == "frame"]
    prefix = metadata["warmup"]
    expected = replay[prefix:prefix + args.iterations]
    classes = class_table(metadata["detector_classes"])
    supported = set(metadata["supported_class_ids"])
    if not supported <= classes.keys() or len(supported) != len(metadata["supported_class_ids"]):
        raise ValueError("Invalid supported input classes")
    joint = metadata["algorithm"] not in ("GRAE3DMOT", "GRAEKFTracker")
    prediction = metadata["algorithm"] in ("CenterPointGRAECVPredictor", "BEVFusionDetGRAECVPredictor",
                                            "CenterPointGRAEKFCVPredictor", "BEVFusionDetGRAEKFCVPredictor")
    components = ("detector", "tracker", "predictor") if prediction else (("detector", "tracker") if joint else ("tracker",))
    if joint:
        api = {"CenterPointGRAE": "ICenterPointGRAETracker",
               "BEVFusionDetGRAE": "IBEVFusionDetGRAETracker",
               "CenterPointGRAECVPredictor": "ICenterPointGRAETrackerCVPredictor",
               "BEVFusionDetGRAECVPredictor": "IBEVFusionDetGRAETrackerCVPredictor",
               "CenterPointGRAEKF": "ICenterPointGRAEKFTracker",
               "BEVFusionDetGRAEKF": "IBEVFusionDetGRAEKFTracker",
               "CenterPointGRAEKFCVPredictor": "ICenterPointGRAEKFTrackerCVPredictor",
               "BEVFusionDetGRAEKFCVPredictor": "IBEVFusionDetGRAEKFTrackerCVPredictor"}.get(metadata["algorithm"])
        if (api is None or metadata.get("composite_api") != api
                or metadata.get("schema_version") != 3):
            raise ValueError("Joint benchmark requires a demo using the composite SDK API (schema 3)")
    samples = defaultdict(list)
    for index, row in enumerate(rows):
        if (row.get("record_type") != "measurement" or row.get("iteration") != index
                or index >= len(expected) or row["frame"] != expected[index]["id"]
                or row["timestamp_ns"] != expected[index]["timestamp_ns"]
                or row["sequence_id"] != expected[index]["sequence_id"]
                or row["sequence"] != expected[index]["sequence"]
                or row["frame_id"] != expected[index]["frame_id"]
                or row["ego_pose"] != expected[index]["ego_pose"]):
            raise ValueError("Measurements do not match the ordered replay headers/poses")
        if (row["track_count"] != len(row["tracks"])
                or row["detection_count"] != len(row["detections"])
                or row["input_detections"] != len(row["detections"])):
            raise ValueError("Tracking result count mismatch")
        ids = set()
        for item in row["detections"] + row["tracks"]:
            validate_object(item)
            if item["class_id"] not in classes:
                raise ValueError("Undeclared result class")
        for item in row["tracks"]:
            track_id = integer(item["track_id"], 1, 2**64 - 1, "track ID")
            if track_id in ids or item["class_id"] not in supported:
                raise ValueError("Duplicate track ID or unsupported output class")
            ids.add(track_id)
        timing_keys = (("pipeline_ms",) + (("infer_ms", "update_ms") if args.profile else ())
                       if joint else ("update_ms", "pipeline_ms"))
        for key in timing_keys:
            stats([row[key]])
        if joint and not args.profile and any(key in row for key in ("infer_ms", "update_ms")):
            raise ValueError("Composite child call timings require profiling")
        pairs = set()
        for stage in row["stages"]:
            component = stage["component"]
            pair = (component, stage["timer"], stage["name"])
            if (component not in components
                    or stage["timer"] not in ("cpu", "gpu") or not stage["name"] or pair in pairs):
                raise ValueError("Invalid/duplicate component profiling stage")
            pairs.add(pair)
            stats([stage["elapsed_ms"]])
            samples[".".join(pair)].append(stage["elapsed_ms"])
        if prediction:
            predictions = row.get("predictions")
            if not isinstance(predictions, list) or [item["track_id"] for item in predictions] != [item["track_id"] for item in row["tracks"]]:
                raise ValueError("Prediction IDs differ from current tracking IDs")
            for item in predictions:
                previous = row["timestamp_ns"]
                for point in item["points"]:
                    stamp = integer(point["timestamp_ns"], -(2**63), 2**63-1, "prediction timestamp")
                    if stamp <= previous or len(point["position"]) != 3 or not all(math.isfinite(x) for x in point["position"]):
                        raise ValueError("Invalid future trajectory")
                    previous = stamp
        if args.profile:
            if prediction:
                if not any(pair[0] == "predictor" for pair in pairs):
                    raise ValueError("Missing predictor profile")
                stats([row["predictor_profile_wall_ms"]])
                stats([row["predict_ms"]])
            if not any(pair[0] == "tracker" for pair in pairs):
                raise ValueError("Missing tracker profile")
            stats([row["tracker_profile_wall_ms"]])
            if joint:
                if not any(pair[0] == "detector" for pair in pairs):
                    raise ValueError("Missing detector profile")
                stats([row["detector_profile_wall_ms"]])
        elif pairs or any(key.endswith("profile_wall_ms") for key in row):
            raise ValueError("Unexpected profiling output")
    if joint:
        timings = {"initialization_wall": stats([metadata["initialization_ms"]]),
                   "pipeline_wall": stats([row["pipeline_ms"] for row in rows])}
        if args.profile:
            timings.update({"infer_wall": stats([row["infer_ms"] for row in rows]),
                            "update_wall": stats([row["update_ms"] for row in rows])})
            if prediction:
                timings["predict_wall"] = stats([row["predict_ms"] for row in rows])
    else:
        timings = {"tracker_initialization_wall": stats([metadata["tracker_initialization_ms"]]),
                   "update_wall": stats([row["update_ms"] for row in rows])}
    if args.profile:
        for component in components:
            timings[component + ".profile_wall"] = stats([row[component + "_profile_wall_ms"] for row in rows])
    timings.update({key: stats(values) for key, values in sorted(samples.items())})
    principal = "pipeline_ms" if joint else "update_ms"
    total = sum(row[principal] for row in rows)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid total execution time")
    assets = getattr(args, "assets", {})
    timing_note = ("Pipeline wall measures one composite Infer call. Child call times are available only with profiling; "
                   "the public profile snapshot is copied after the call."
                   if joint else "Update wall measures the public Update call and excludes the subsequent profile snapshot copy.")
    report = {"schema_version": 3 if joint else 2, "metadata": metadata, "command": command,
              "options": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items() if key not in ("assets",)},
              "assets": assets, "environment": collect_environment(), "complete": True,
              "timings_ms": timings, "fps": 1000 * len(rows) / total,
              "workload": {key: stats([row[key] for row in rows])
                           for key in ("input_detections", "track_count")},
              "notes": ["Calls execute through the shared SDK public API; internal N/M are not exposed.",
                        "One continuous tracker lifetime; input timestamps/gaps are preserved. Synthetic inputs explicitly use constructed time/pose.",
                        "Input reads, initialization, result serialization and report writing are excluded from calls.",
                        timing_note,
                        "CPU/GPU intervals overlap. Missing stages are not zero-filled. Use profiling OFF for primary performance comparisons."]}
    fields = ["iteration", "sequence", "frame", "timestamp_ns", "sequence_id", "input_detections",
              "track_count"] + ((["pipeline_ms"] + (["infer_ms", "update_ms"] if args.profile else []))
                                 if joint else ["update_ms"])
    if prediction and args.profile:
        fields.append("predict_ms")
    fields += [key + "_ms" for key in sorted(samples)]
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fields if key in row}
            flat.update({".".join((s["component"], s["timer"], s["name"])) + "_ms": s["elapsed_ms"]
                         for s in row["stages"]})
            writer.writerow(flat)
    # Publish the completion marker only after all validated report artifacts
    # have been written; failed runs retain their raw files and logs.
    pending = output / "report.partial.json"
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.rename(output / "report.json")
    print(f"{metadata['algorithm']} | {len(rows)} calls | {report['fps']:.2f} FPS")
    print(f"{'Timer / stage (ms)':48} {'Count':>7} {'Mean':>10} {'P50':>10} {'P95':>10} {'P99':>10}")
    for key, metric in timings.items():
        print(f"{key:48} {metric['count']:7d}" + "".join(f" {metric[k]:10.4f}" for k in ("mean", "p50", "p95", "p99")))
    print(f"Report: {output / 'report.json'}\nCSV: {output / 'measurements.csv'}")
    return report


def joint_main(backend, argv=None, prediction=False, kf=False):
    algorithm = ("centerpoint" if backend == "centerpoint" else "bevfusion_det") + "_grae"
    if kf:
        algorithm += "_kf"
    if prediction:
        algorithm += "_cv_predictor"
    parser = ArgumentParser(description=f"Benchmark the real {algorithm} composite SDK Infer API.")
    add_config(parser, required=True, help="Complete single-file composite config")
    parser.add_argument("--score-threshold", type=float, help="Override detector final score threshold")
    add_tracking_arguments(parser, algorithm)
    args = parser.parse_args(argv)
    require_planar(args, parser)
    if args.nus_root is None or args.warmup:
        parser.error("Recording tracking requires --nus-root and --warmup 0")
    if args.score_threshold is not None and (not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1):
        parser.error("--score-threshold must be finite and in [0,1]")
    args.nus_root = args.nus_root.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    config = load_config(args.config, algorithm)
    detector, tracker = config["detector"], config["tracker"]
    tracker_kind = "grae_kf" if kf else "grae_3dmot"
    tracker_model(tracker, tracker_kind)
    ego = detector["runtime"].get("ego_frame_id", "ego")
    frames = recording_frames(args.nus_root, ego)
    if backend != "centerpoint":
        from bevfusion_det.recording import recording_inputs
        _, sensors = recording_inputs(args.nus_root, detector, config.get("tools", {}))
        index = {row["sample_token"]: row for row in sensors}
        merged = []
        for frame in frames:
            row = index[frame["sample_token"]]
            if row["timestamp_ns"] != frame["timestamp_ns"] or row["lidar_timestamp_ns"] != frame["timestamp_ns"]:
                parser.error("Tracking requires matching Context, LiDAR and EgoPose timestamps")
            merged.append({**frame, **{key: row[key] for key in (
                "images", "lidar_timestamp_ns", "point_cloud_frame_id", "T_ego_from_point_cloud")}})
        frames = merged
    frames = select_prefix(frames, args.iterations)
    validate_continuous(frames, ego)
    args.iterations = len(frames)
    args.demo = args.demo.expanduser().resolve()
    args.assets = tracker_assets(args.config, tracker, args.demo, tracker_kind)
    if args.score_threshold is not None:
        set_score(config, args.score_threshold)
    output = prepare_run(args, parser, algorithm)
    saved_config = save_snapshot(output, config)
    manifest_frames = []
    for row in frames:
        item = {"id": row["id"], "timestamp_ns": row["timestamp_ns"], "sequence_id": row["sequence_id"],
                "ego_pose": {key: row["ego_pose"][key] for key in ("translation", "rotation")}}
        if backend == "centerpoint":
            item["pcd"] = row["points"]
        manifest_frames.append(item)
    sequence = {"id": frames[0]["sequence"], "reference_frame_id": frames[0]["ego_pose"]["reference_frame_id"],
                "frames": manifest_frames}
    from recording_data import write_inputs
    write_inputs(output, frames)
    if backend != "centerpoint":
        from bevfusion_det.recording import write_jobs
        sequence["jobs"] = str(write_jobs(output, frames))
    manifest = output / "sequences.yaml"
    manifest.write_text(yaml.safe_dump({"sequences": [sequence]}, sort_keys=False), encoding="utf-8")
    write_jsonl(output / "replay.jsonl", frames)
    command = [str(args.demo), "--benchmark", str(saved_config), str(manifest),
               str(output / "measurements.jsonl"), "--iterations", str(args.iterations)]
    if backend == "centerpoint":
        command.append("--assume-ego")
    if args.profile:
        command.append("--profile")
    return execute(args, output, command, report_writer=write_report)
