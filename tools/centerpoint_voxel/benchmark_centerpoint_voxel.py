#!/usr/bin/env python3
"""Benchmark CenterPointVoxel with preloaded Ego PCD or explicit Float32 BIN inputs."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_common import add_arguments, execute, prepare_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path, help="Existing deployment.yaml")
    parser.add_argument("inputs", nargs="+", type=Path, help="Ego .pcd/.bin files or directories (sorted, nonrecursive)")
    parser.add_argument("--fields", default="x,y,z,intensity,has_intensity", help="Explicit interleaved Float32 BIN layout; PCD uses its header")
    parser.add_argument("--device-input", action="store_true", help="Upload before warmup and use existing CudaDevice input API")
    add_arguments(parser, "centerpoint_voxel")
    args = parser.parse_args(argv)
    paths = []
    for source in args.inputs:
        source = source.resolve()
        if source.is_dir():
            paths.extend(sorted(p for p in source.iterdir() if p.suffix in (".pcd", ".bin") and p.is_file()))
        elif source.is_file() and source.suffix in (".pcd", ".bin"):
            paths.append(source)
        else:
            parser.error(f"Expected .pcd/.bin file or directory: {source}")
    if not paths:
        parser.error("No input frames found")
    if not args.deployment.is_file():
        parser.error(f"Missing deployment config: {args.deployment}")
    if args.mode == "single":
        paths = paths[:1]
    output = prepare_run(args, parser)
    command = [str(args.demo), "--benchmark", str(args.deployment.resolve()), args.fields,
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
