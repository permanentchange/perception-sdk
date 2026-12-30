#!/usr/bin/env python3
"""Benchmark BEVFusionDet directly from original Recording PCD/JPEG/PNG files."""
import argparse
import math
from pathlib import Path
import sys
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import add_arguments, execute, prepare_run
from recording_data import select_detection_frames, write_inputs
from bevfusion_det.recording import add_arguments as add_recording_arguments, recording_inputs, write_jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_recording_arguments(parser)
    parser.add_argument("--nus-root", type=Path, required=True, help="Local ns Recording export")
    parser.add_argument("--score-threshold", type=float, help="Override runtime final score threshold")
    parser.add_argument("--frame", action="append", help="Select capture timestamp ID; repeatable")
    add_arguments(parser, "bevfusion_det")
    args = parser.parse_args(argv)
    if args.score_threshold is not None and (not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1):
        parser.error("--score-threshold must be finite and in [0,1]")
    args.nus_root = args.nus_root.expanduser().resolve()
    args.runtime = args.runtime.expanduser().resolve()
    config, frames = recording_inputs(args.nus_root, args.runtime, args.model_config, args.slot_map, args.sensor_map)
    if args.frame:
        if set(args.frame) - {row["id"] for row in frames}:
            parser.error("--frame contains an unknown capture ID")
        frames = [row for row in frames if row["id"] in args.frame]
    frames = select_detection_frames(args, frames)
    if args.score_threshold is not None:
        config["score_threshold"] = args.score_threshold
    output = prepare_run(args, parser)
    runtime = output / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_inputs(output, frames)
    manifest = write_jobs(output, frames)
    command = [str(args.demo), "--benchmark", str(runtime), str(manifest), str(output / "measurements.jsonl"),
               str(args.warmup), str(args.iterations)]
    if args.profile:
        command.append("--profile")
    return execute(args, output, command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
