#!/usr/bin/env python3
"""Measure independent GRAE Update calls on ordered frames, not detector inference."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import REPO, collect_environment, count, execute, prepare_run, stats


def object_count(value):
    n = count(value)
    if n > 128:
        raise argparse.ArgumentTypeError("GRAE fixed N capacity is 128 (actual profile may be smaller)")
    return n


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}")
    return value


def class_table(entries):
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty input class table")
    table = {}
    names = set()
    for entry in entries:
        key = integer(entry["id"], -(2**31), 2**31 - 1, "class ID")
        name = entry["name"]
        if not isinstance(name, str) or not name or name in names or key in table:
            raise ValueError("Invalid/duplicate class declaration")
        table[key] = name
        names.add(name)
    return table


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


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
                or row["frame_id"] != config["ego_frame_id"]):
            raise ValueError("Invalid/duplicate frame or non-increasing time/Ego frame mismatch")
        pose = row["ego_pose"]
        ref = pose["reference_frame_id"]
        if (not isinstance(ref, str) or not ref or ref == config["ego_frame_id"]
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


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def relative_to_file(owner, value):
    # Match the SDK's lexical relative-path resolution; do not move the base to
    # a symlink target before resolving its relative assets.
    return Path(os.path.abspath(owner.parent / value))


def provenance(args, config):
    model = relative_to_file(args.deployment, config["model_config"])
    manifest = yaml.safe_load(model.read_text(encoding="utf-8"))
    assets = {"deployment": fingerprint(args.deployment), "model": fingerprint(model),
              "spatial_engine": fingerprint(relative_to_file(model, manifest["spatial_engine"])),
              "temporal_engine": fingerprint(relative_to_file(model, manifest["temporal_engine"])),
              "benchmark": fingerprint(args.demo)}
    if args.sequence is not None:
        assets["sequence"] = fingerprint(args.sequence)
    return assets


CPU_REQUIRED = {"geometry", "prediction", "features", "runtime_validation", "association", "track_update", "output_geometry"}


def validate_measurements(args, metadata, rows):
    expected_mode = "synthetic" if args.objects is not None else "sequence"
    if (metadata.get("algorithm") != "GRAE3DMOT" or metadata.get("execution") != "real_tracker_object_code"
            or metadata.get("mode") != expected_mode or metadata.get("warmup") != args.warmup
            or metadata.get("iterations") != args.iterations or metadata.get("profile") is not args.profile
            or metadata.get("seed_objects") != args.seed_objects or len(rows) != args.iterations):
        raise ValueError("Incomplete/mismatched GRAE benchmark metadata")
    previous = -1
    seen = set()
    sequence = None
    for index, row in enumerate(rows):
        if row.get("record_type") != "measurement" or row.get("iteration") != index:
            raise ValueError("Incomplete measurement order")
        timestamp = integer(row["timestamp_ns"], 0, 2**63 - 1, "measurement timestamp")
        if timestamp <= previous or row["frame"] in seen or (sequence is not None and sequence != row["sequence"]):
            raise ValueError("Measurement sequence was repeated or retimed")
        previous, sequence = timestamp, row["sequence"]
        seen.add(row["frame"])
        raw = integer(row["input_detections"], 0, 2**63 - 1, "input detection count")
        n = integer(row["n"], 0, min(128, raw), "actual N")
        m = integer(row["m"], 0, 256, "actual M")
        if integer(row["track_count"], 0, 256, "track count") != len(row["tracks"]):
            raise ValueError("Track output count mismatch")
        if args.objects is not None and raw != args.objects:
            raise ValueError("Unexpected measured synthetic object count")
        if args.profile:
            pairs = set()
            for stage in row["stages"]:
                pair = (stage["timer"], stage["name"])
                if pair[0] not in ("cpu", "gpu") or not pair[1] or pair in pairs:
                    raise ValueError("Invalid/duplicate profiling stage")
                pairs.add(pair)
                stats([stage["elapsed_ms"]])
            required = {("cpu", name) for name in CPU_REQUIRED}
            for name, executed in (("spatial", n > 0), ("temporal", n > 0 and m > 0)):
                if executed:
                    required |= {("gpu", name), ("cpu", name + "_runtime")}
                elif ("gpu", name) in pairs or ("cpu", name + "_runtime") in pairs:
                    raise ValueError("Skipped network was reported as executed")
            if not required <= pairs:
                raise ValueError("Missing required GRAE profiling stage")
            stats([row["profile_wall_ms"]])
        elif row["stages"] or "profile_wall_ms" in row:
            raise ValueError("Unexpected profiling output")


def write_report(output, args, command, metadata, rows):
    validate_measurements(args, metadata, rows)
    stage_samples = defaultdict(list)
    workloads = defaultdict(list)
    for row in rows:
        for stage in row["stages"]:
            stage_samples[stage["timer"] + "." + stage["name"]].append(stage["elapsed_ms"])
        workloads[(row["n"], row["m"])].append(row["update_ms"])
    timings = {"initialization_wall": stats([metadata["initialization_ms"]]),
               "update_wall": stats([r["update_ms"] for r in rows])}
    if args.profile:
        timings["profile_wall"] = stats([r["profile_wall_ms"] for r in rows])
    timings.update({key: stats(stage_samples[key]) for key in sorted(stage_samples)})
    total = sum(row["update_ms"] for row in rows)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("Invalid total Update time")
    fields = ["iteration", "sequence", "frame", "timestamp_ns", "sequence_id", "input_detections",
              "n", "m", "track_count", "update_ms"]
    if args.profile:
        fields.append("profile_wall_ms")
    fields += [key + "_ms" for key in sorted(stage_samples)]
    report = {
        "schema_version": 1, "metadata": metadata, "command": command,
        "options": json.loads(json.dumps({k: v for k, v in vars(args).items()
                                         if k not in ("assets", "replay")}, default=str)),
        "environment": collect_environment(), "assets": args.assets, "replay": args.replay,
        "timings_ms": timings, "fps": 1000 * len(rows) / total,
        "workload": {key: stats([row[key] for row in rows])
                     for key in ("input_detections", "n", "m", "track_count")},
        "by_nm": [{"n": n, "m": m, "update_wall_ms": stats(samples)}
                  for (n, m), samples in sorted(workloads.items())],
        "notes": [
            "One continuous tracker lifetime; seed and warmup advance history but are excluded from measured calls.",
            "N/M are actual feature axes after class/first-frame filtering and before association; M includes retained history, not previous output count.",
            "Update excludes input reads, construction, initialization, post-call profile snapshots and report writing.",
            "Host stage intervals and CUDA Event intervals overlap; GPU network times exclude explicit H2D/D2H and are not kernel-only times.",
            "Absent stages are not zero-filled; FPS is serial 1000/mean Update ms, not end-to-end detector FPS.",
            "Private executable links the same production Tracker object code; this is not an installed-package benchmark.",
        ],
    }
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {k: row[k] for k in fields if k in row}
            flat.update({s["timer"] + "." + s["name"] + "_ms": s["elapsed_ms"] for s in row["stages"]})
            writer.writerow(flat)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"GRAE3DMOT | {len(rows)} calls | {report['fps']:.2f} FPS | {metadata['gpu'].get('name', 'unknown GPU')}")
    print(f"{'Timer / stage (ms)':32} {'Count':>7} {'Mean':>10} {'P50':>10} {'P95':>10} {'P99':>10} {'Max':>10}")
    for key, metric in timings.items():
        print(f"{key:32} {metric['count']:7d}" + "".join(f" {metric[k]:10.4f}" for k in ("mean", "p50", "p95", "p99", "max")))
    for key in ("n", "m"):
        size = report["workload"][key]
        print(f"{key.upper()}: {int(size['min'])}..{int(size['max'])}")
    print(f"Report: {output / 'report.json'}\nCSV:    {output / 'measurements.csv'}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--objects", type=object_count, help="Synthetic detections per frame (0..128)")
    modes.add_argument("--sequence", type=Path, help="DetectionResult/EgoPose frame JSONL")
    parser.add_argument("--seed-objects", type=object_count, default=0, help="One synthetic history seed before warmup")
    parser.add_argument("--sequence-id", help="Select one sequence from a multi-sequence JSONL")
    parser.add_argument("--warmup", type=count, default=10)
    parser.add_argument("--iterations", type=count, default=100)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--benchmark", dest="demo", type=Path, default=REPO / "build/release/grae_3dmot_benchmark")
    parser.add_argument("--output-dir", type=Path, default=Path("test_outputs/grae_3dmot/benchmark"))
    parser.add_argument("--keep-library-env", action="store_true")
    args = parser.parse_args(argv)
    if not args.iterations:
        parser.error("--iterations must be positive")
    if args.sequence is not None and args.seed_objects:
        parser.error("--seed-objects is synthetic-only")
    if args.objects is not None and args.sequence_id is not None:
        parser.error("--sequence-id is replay-only")
    args.deployment = args.deployment.resolve()
    args.demo = args.demo.resolve()
    config = yaml.safe_load(args.deployment.read_text(encoding="utf-8"))
    frames = None
    args.replay = None
    if args.sequence is not None:
        args.sequence = args.sequence.resolve()
        frames, args.replay = read_sequence(args.sequence, args.sequence_id, args.warmup + args.iterations, config)
    output = prepare_run(args, parser)
    args.assets = provenance(args, config)
    command = [str(args.demo), str(args.deployment), str(output / "measurements.jsonl"),
               str(args.warmup), str(args.iterations)]
    if frames is None:
        command += ["--synthetic", str(args.objects), "--seed-objects", str(args.seed_objects)]
    else:
        replay = output / "replay.jsonl"
        with replay.open("w", encoding="utf-8") as stream:
            for frame in frames:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
        command += ["--sequence", str(replay)]
    if args.profile:
        command.append("--profile")
    return execute(args, output, command, report_writer=write_report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
