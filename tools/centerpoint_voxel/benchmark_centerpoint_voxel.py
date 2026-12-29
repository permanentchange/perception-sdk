#!/usr/bin/env python3
"""Benchmark CenterPointVoxel with Ego PCD files, a directory or a Recording export."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import add_arguments, execute, prepare_run


def load_nus_inputs(root):
    """Read local Recording metadata; return (timestamp_ns, PCD path) in time order."""
    metadata = root / "sample_data.json"
    rows = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON array: {metadata}")
    frames = []
    for index, row in enumerate(rows):
        label = f"{metadata}: record {index + 1}"
        if not isinstance(row, dict):
            raise ValueError(f"{label}: expected object")
        if row.get("valid") is False:
            continue
        filename = row.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{label}: expected nonempty filename")
        if Path(filename).suffix != ".pcd":
            continue
        stamp = row.get("timestamp_ns")
        if isinstance(stamp, str) and stamp.isascii() and stamp.isdecimal():
            stamp = int(stamp)
        if type(stamp) is not int or not 0 <= stamp <= 2**63 - 1:
            raise ValueError(f"{label}: expected nonnegative int64 timestamp_ns")
        frames.append((stamp, (root / filename).resolve()))
    # Python's stable sort preserves metadata order for equal timestamps.
    frames.sort(key=lambda frame: frame[0])
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path, help="Existing deployment.yaml")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pcd-file", type=Path, help="One Ego .pcd file")
    inputs.add_argument("--pcd-dir", type=Path, help="Directory of Ego .pcd files (filename order, nonrecursive)")
    inputs.add_argument("--nus-root", type=Path,
                        help="Local Recording export root; read sample_data.json in timestamp_ns order")
    parser.add_argument("--device-input", action="store_true", help="Upload before warmup and use existing CudaDevice input API")
    add_arguments(parser, "centerpoint_voxel")
    args = parser.parse_args(argv)
    stamps = None
    if args.nus_root is not None:
        args.nus_root = args.nus_root.expanduser().resolve()
        if not args.nus_root.is_dir():
            parser.error(f"Expected Recording export directory: {args.nus_root}")
        frames = load_nus_inputs(args.nus_root)
        stamps = [stamp for stamp, _ in frames]
        paths = [path for _, path in frames]
    elif args.pcd_dir is not None:
        args.pcd_dir = args.pcd_dir.expanduser().resolve()
        if not args.pcd_dir.is_dir():
            parser.error(f"Expected PCD directory: {args.pcd_dir}")
        paths = [p.resolve() for p in sorted(args.pcd_dir.iterdir())
                 if p.suffix == ".pcd" and p.is_file()]
    else:
        args.pcd_file = args.pcd_file.expanduser().resolve()
        paths = [args.pcd_file]
    if not paths:
        parser.error("No input PCD frames found")
    seen = set()
    for path in paths:
        if path.suffix != ".pcd" or not path.is_file():
            parser.error(f"Expected existing .pcd file: {path}")
        if path in seen:
            parser.error(f"Duplicate input PCD path: {path}")
        seen.add(path)
    if not args.deployment.is_file():
        parser.error(f"Missing deployment config: {args.deployment}")
    if args.mode == "single":
        paths = paths[:1]
        if stamps is not None:
            stamps = stamps[:1]
    print(f"Selected {len(paths)} PCD frame(s); mode={args.mode}", flush=True)
    if stamps is not None:
        print(f"Timestamp range (ns): {stamps[0]} .. {stamps[-1]}", flush=True)
    output = prepare_run(args, parser)
    # The C++ benchmark requires a BIN-layout argument, but reads PCD layouts
    # from each file's header. This placeholder does not change the PCD fields.
    command = [str(args.demo), "--benchmark", str(args.deployment.resolve()), "x,y,z,intensity,has_intensity",
               str(output / "measurements.jsonl"), str(args.warmup), str(args.iterations)]
    if args.profile:
        command.append("--profile")
    if args.device_input:
        command.append("--device-input")
    command += [str(p) for p in paths]
    return execute(args, output, command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}")
