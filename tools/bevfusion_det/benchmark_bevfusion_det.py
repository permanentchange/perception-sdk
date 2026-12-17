#!/usr/bin/env python3
"""Benchmark BEVFusionDet using existing prepared Xtreme1 runtime.yaml/jobs.yaml."""
import argparse
import math
from pathlib import Path
import sys
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import add_arguments, execute, prepare_run
from bevfusion_det.bevfusion_det_contract import read_yaml, validate_runtime_frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=Path("test_outputs/bevfusion_det/prepared"))
    parser.add_argument("--score-threshold", type=float, default=.3)
    parser.add_argument("--model-config", type=Path, help="Override prepared model config")
    parser.add_argument("--frame", action="append", help="Select prepared frame ID; repeat to select multiple IDs")
    add_arguments(parser, "bevfusion_det")
    args = parser.parse_args(argv)
    if not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be finite and in [0,1]")
    prepared = args.prepared_dir.resolve()
    config = read_yaml(prepared / "runtime.yaml")
    validate_runtime_frames(config)
    jobs = yaml.safe_load((prepared / "jobs.yaml").read_text())
    if not isinstance(jobs, list) or not jobs:
        parser.error("Expected nonempty prepared jobs sequence")
    ids = [str(j["id"]) for j in jobs]
    if len(ids) != len(set(ids)):
        parser.error("Duplicate prepared frame IDs")
    if args.frame:
        if set(args.frame) - set(ids):
            parser.error("--frame contains an unknown prepared frame ID")
        jobs = [j for j in jobs if str(j["id"]) in args.frame]
    if args.mode == "single":
        jobs = jobs[:1]
    jobs = [{"id": str(j["id"]), "frame": str((prepared / j["frame"]).resolve())} for j in jobs]
    config["model_config"] = str(args.model_config.resolve() if args.model_config else (prepared / config["model_config"]).resolve())
    config["score_threshold"] = args.score_threshold
    config.pop("diagnostic_directory", None)
    output = prepare_run(args, parser)
    runtime, manifest = output / "runtime.yaml", output / "jobs.yaml"
    runtime.write_text(yaml.safe_dump(config, sort_keys=False))
    manifest.write_text(yaml.safe_dump(jobs, sort_keys=False))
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
