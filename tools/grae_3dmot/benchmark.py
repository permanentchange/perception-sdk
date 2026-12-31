#!/usr/bin/env python3
"""Benchmark continuous GRAE tracking through the shared SDK demo.

Saved detections: DEPLOYMENT --detections-dir DETECTOR_RUN --nus-root RECORDING.
Recording inputs default to all unique frames and warmup=0. Sequence/synthetic
inputs retain prefix warmup support, consuming distinct real/synthetic times.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import count, execute, prepare_run
from tracking_benchmark import (add_tracking_arguments, copy_tracker_config, fingerprint,
                                require_planar, tracker_assets, write_report)
from tracking_data import (class_table, detection_frames, planar_pose, resolve_path,
                           recording_frames, select_prefix, validate_continuous,
                           validate_object, unique_keys, reject_constant, write_jsonl)


from cli_common import ArgumentParser, add_config
from algorithm_config import load_config


def object_count(value):
    value = count(value)
    if value > 128:
        raise argparse.ArgumentTypeError("GRAE fixed input capacity is 128")
    return value


def integer(value, low, high, name):
    # Replay is an explicit public-result format, unlike export metadata whose
    # decimal ns strings are parsed by tracking_data.recording_frames.
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}")
    return value


def read_sequence(source, sequence_id, required, config):
    """Select one contiguous sequence; never retime, sort, cycle or reset frames."""
    metadata = None
    sequences = defaultdict(list)
    last_sequence = None
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=unique_keys, parse_constant=reject_constant)
            kind = row.get("record_type")
            if kind == "metadata" and metadata is None and not sequences:
                metadata = row
            elif kind == "frame":
                key = row["sequence"]
                if not isinstance(key, str) or not key:
                    raise ValueError("Expected nonempty sequence ID")
                if key != last_sequence and key in sequences:
                    raise ValueError("Replay sequence appears in disjoint blocks")
                sequences[key].append(row)
                last_sequence = key
            else:
                raise ValueError("Expected metadata/frame records; failed or unexpected record in replay")
    if sequence_id is None:
        if len(sequences) != 1:
            raise ValueError("Replay must select exactly one sequence (--sequence-id)")
        sequence_id = next(iter(sequences))
    if sequence_id not in sequences:
        raise ValueError(f"Unknown replay sequence: {sequence_id}")
    frames = sequences[sequence_id]
    if len(frames) < required:
        raise ValueError(f"Need {required} consecutive frames, only {len(frames)} available")
    expected = class_table(config["object_classes"])
    if metadata is not None:
        for name in ("object_classes", "detector_classes"):
            if name in metadata and class_table(metadata[name]) != expected:
                raise ValueError("Replay input class table differs from tracker configuration")
    previous = -1
    reference = None
    ids = set()
    for row in frames:
        frame_id = row["id"]
        stamp = integer(row["timestamp_ns"], 0, 2**63 - 1, "timestamp_ns")
        integer(row["sequence_id"], 0, 2**64 - 1, "sequence_id")
        if (not isinstance(frame_id, str) or not frame_id or frame_id in ids or stamp <= previous
                or row["frame_id"] != config["runtime"]["ego_frame_id"]):
            raise ValueError("Invalid/duplicate frame or non-increasing time/Ego frame mismatch")
        pose = row["ego_pose"]
        ref = pose["reference_frame_id"]
        if (not isinstance(ref, str) or not ref or ref == config["runtime"]["ego_frame_id"]
                or integer(pose["timestamp_ns"], 0, 2**63 - 1, "pose timestamp") != stamp
                or (reference is not None and ref != reference)):
            raise ValueError("Missing/mismatched reference EgoPose")
        if not isinstance(row["detections"], list):
            raise ValueError("Expected detections array")
        for detection in row["detections"]:
            cid = integer(detection["class_id"], -(2**31), 2**31 - 1, "detection class ID")
            if cid not in expected:
                raise ValueError(f"Undeclared detection class: {cid}")
        ids.add(frame_id)
        previous, reference = stamp, ref
    selected = frames[:required]
    provenance = {
        "sequence": sequence_id, "available_frames": len(frames), "selected_frames": required,
        "first_timestamp_ns": selected[0]["timestamp_ns"], "last_timestamp_ns": selected[-1]["timestamp_ns"],
        "reference_frame_id": reference,
        "pose_sources": sorted({str(row.get("pose_source", (metadata or {}).get("pose_source", "unspecified")))
                                for row in selected}),
        "class_table_checked": metadata is not None and any(k in metadata for k in ("object_classes", "detector_classes")),
    }
    return selected, provenance


def synthetic_frames(args, config):
    classes = class_table(config["object_classes"])
    supported_names = {"car", "pedestrian", "bicycle", "bus", "motorcycle", "trailer", "truck"}
    mapping = config.get("class_mapping")
    supported = [key for key, name in classes.items()
                 if (mapping.get(name) if mapping is not None else name) in supported_names]
    if (args.objects or args.seed_objects) and not supported:
        raise ValueError("Synthetic nonempty frames require a supported configured input class")
    cid = supported[0] if supported else next(iter(classes))
    args.executed_warmup = args.warmup + int(args.seed_objects > 0)
    result = []
    for index in range(args.executed_warmup + args.iterations):
        stamp = 1700000000000000000 + index * 100000000
        objects = args.seed_objects if index == 0 and args.seed_objects else args.objects
        detections = [{"class_id": cid, "score": .9,
                       "box": [(j % 16) * 8., (j // 16) * 8., 1., 4., 2., 1.5, 0.],
                       "velocity": None} for j in range(objects)]
        result.append({"record_type": "frame", "sequence": "synthetic", "id": str(index),
                       "timestamp_ns": stamp, "sequence_id": index, "frame_id": config["runtime"]["ego_frame_id"],
                       "pose_source": "explicit_synthetic_fixture",
                       "ego_pose": {"timestamp_ns": stamp, "reference_frame_id": "synthetic_reference",
                                    "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
                       "detections": detections})
    return result


def main(argv=None, tracker_kind="grae_3dmot"):
    parser = ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config(parser, required=True, help="GRAE deployment with explicit object_classes/class_mapping")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--detections-dir", type=Path, help="Existing detector benchmark directory")
    sources.add_argument("--sequence", type=Path, help="DetectionResult/EgoPose frame JSONL")
    sources.add_argument("--objects", type=object_count, help="Synthetic detections per frame (real SDK execution)")
    parser.add_argument("--sequence-id", help="Select one sequence from --sequence")
    parser.add_argument("--seed-objects", type=object_count, default=0, help="Synthetic-only history seed")
    add_tracking_arguments(parser, tracker_kind)
    parser.set_defaults(warmup=None)
    args = parser.parse_args(argv)
    require_planar(args, parser)
    if args.seed_objects and args.objects is None:
        parser.error("--seed-objects is synthetic-only")
    if args.sequence_id is not None and args.sequence is None:
        parser.error("--sequence-id requires --sequence")
    if args.nus_root is not None and args.detections_dir is None:
        parser.error("--nus-root is used with --detections-dir")
    args.warmup = args.warmup if args.warmup is not None else (0 if args.detections_dir else 10)
    args.config = args.config.expanduser().resolve()
    config = load_config(args.config, tracker_kind)
    class_table(config["object_classes"])
    if args.detections_dir is not None:
        if args.nus_root is None or args.warmup:
            parser.error("--detections-dir requires --nus-root and --warmup 0")
        args.nus_root = args.nus_root.expanduser().resolve()
        args.detections_dir = args.detections_dir.expanduser().resolve()
        frames = detection_frames(args.detections_dir,
                                  recording_frames(args.nus_root, config["runtime"]["ego_frame_id"]), config)
        frames = select_prefix(frames, args.iterations)
        args.iterations = len(frames)
    else:
        args.iterations = 100 if args.iterations is None else args.iterations
        if not args.iterations:
            parser.error("--iterations must be positive")
        if args.objects is not None:
            frames = synthetic_frames(args, config)
        else:
            args.sequence = args.sequence.expanduser().resolve()
            frames, _ = read_sequence(args.sequence, args.sequence_id, args.warmup + args.iterations, config)
            for row in frames:
                row["original_ego_pose"] = dict(row["ego_pose"])
                row["ego_pose"] = planar_pose(row["ego_pose"], row["timestamp_ns"], row["ego_pose"]["reference_frame_id"])
                row.setdefault("pose_source", "sequence:unspecified")
                row["pose_processing"] = "planar"
                if row.get("points"):
                    row["points"] = str(resolve_path(args.sequence.parent, row["points"]))
                for item in row["detections"]:
                    validate_object(item)
    validate_continuous(frames, config["runtime"]["ego_frame_id"])
    args.demo = args.demo.expanduser().resolve()
    args.assets = tracker_assets(args.config, config, args.demo, tracker_kind)
    if args.detections_dir is not None:
        args.assets["detections"] = fingerprint(args.detections_dir / "measurements.jsonl")
        for name in ("sample", "sample_data", "ego_pose"):
            args.assets[name] = fingerprint(args.nus_root / (name + ".json"))
    if args.sequence is not None:
        args.assets["sequence"] = fingerprint(args.sequence)
    output = prepare_run(args, parser, tracker_kind)
    tracker = copy_tracker_config(args.config, config, output, tracker_kind)
    replay = output / "replay.jsonl"
    write_jsonl(replay, frames)
    command = [str(args.demo), "--benchmark", str(tracker), str(replay), str(output / "measurements.jsonl"),
               "--warmup", str(getattr(args, "executed_warmup", args.warmup)),
               "--iterations", str(args.iterations)]
    if args.profile:
        command.append("--profile")
    return execute(args, output, command, report_writer=write_report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
