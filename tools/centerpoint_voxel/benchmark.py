#!/usr/bin/env python3
"""Benchmark CenterPointVoxel with Ego PCD files, a directory or a Recording export."""
import math
import yaml
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import add_arguments, execute, prepare_run
from recording_data import lidar_frames, select_detection_frames, write_inputs


from cli_common import ArgumentParser, add_config
from algorithm_config import load_config, save_snapshot, set_score


def load_nus_inputs(root):
    return [(row["timestamp_ns"], Path(row["points"])) for row in lidar_frames(root)]


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_config(parser, required=True, help="Existing CenterPoint deployment YAML")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pcd-file", type=Path, help="One Ego .pcd file")
    inputs.add_argument("--pcd-dir", type=Path, help="Directory of Ego .pcd files (filename order, nonrecursive)")
    inputs.add_argument("--nus-root", type=Path,
                        help="Local Recording export root; read sample_data.json in timestamp_ns order")
    parser.add_argument("--device-input", action="store_true", help="Upload before warmup and use existing CudaDevice input API")
    parser.add_argument("--score-threshold", type=float, help="Override final public detection threshold")
    parser.add_argument("--frame", action="append", help="Select frame ID, PCD filename or unique stem; repeatable")
    add_arguments(parser, "centerpoint_voxel")
    args = parser.parse_args(argv)
    if args.score_threshold is not None and (not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1):
        parser.error("--score-threshold must be finite and in [0,1]")
    args.config = args.config.resolve()
    stamps = None
    if args.nus_root is not None:
        args.nus_root = args.nus_root.expanduser().resolve()
        if not args.nus_root.is_dir():
            parser.error(f"Expected Recording export directory: {args.nus_root}")
        indexed = lidar_frames(args.nus_root)
        stamps = [row["timestamp_ns"] for row in indexed]
        paths = [Path(row["points"]) for row in indexed]
    elif args.pcd_dir is not None:
        args.pcd_dir = args.pcd_dir.expanduser().resolve()
        if not args.pcd_dir.is_dir():
            parser.error(f"Expected PCD directory: {args.pcd_dir}")
        paths = [p.resolve() for p in sorted(args.pcd_dir.iterdir())
                 if p.suffix.lower() == ".pcd" and p.is_file()]
    else:
        args.pcd_file = args.pcd_file.expanduser().resolve()
        paths = [args.pcd_file]
    if not paths:
        parser.error("No input PCD frames found")
    seen = set()
    for path in paths:
        if path.suffix.lower() != ".pcd" or not path.is_file():
            parser.error(f"Expected existing .pcd file: {path}")
        if path in seen:
            parser.error(f"Duplicate input PCD path: {path}")
        seen.add(path)
    if not args.config.is_file():
        parser.error(f"Missing deployment config: {args.config}")
    config = load_config(args.config, "centerpoint_voxel")
    if args.score_threshold is not None:
        set_score(config, args.score_threshold)
    ego = config["runtime"].get("ego_frame_id", "ego")
    indexed = ([{**row, "id": row["points"], "frame_id": ego,
                 "T_ego_from_point_cloud": [0, 0, 0, 1, 0, 0, 0]} for row in indexed]
               if args.nus_root is not None else
               [{"id": str(path), "points": str(path), "timestamp_ns": 0,
                 "sequence_id": index, "frame_id": ego, "point_format": "pcd",
                 "T_ego_from_point_cloud": [0, 0, 0, 1, 0, 0, 0]}
                for index, path in enumerate(paths)])
    indexed = select_detection_frames(args, indexed)
    paths = [Path(row["points"]) for row in indexed]
    if stamps is not None:
        stamps = [row["timestamp_ns"] for row in indexed]
    print(f"Selected {len(paths)} PCD frame(s); mode={args.mode}", flush=True)
    if stamps is not None:
        print(f"Timestamp range (ns): {stamps[0]} .. {stamps[-1]}", flush=True)
    output = prepare_run(args, parser, "centerpoint_voxel")
    write_inputs(output, indexed)
    saved_config = save_snapshot(output, config)
    # The C++ benchmark requires a BIN-layout argument, but reads PCD layouts
    # from each file's header. This placeholder does not change the PCD fields.
    command = [str(args.demo), "--benchmark", str(saved_config), "x,y,z,intensity,has_intensity",
               str(output / "measurements.jsonl"), str(args.warmup), str(args.iterations), "--inputs", str(output / "inputs.yaml")]
    if args.profile:
        command.append("--profile")
    if args.device_input:
        command.append("--device-input")
    command += [str(p) for p in paths]
    return execute(args, output, command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
