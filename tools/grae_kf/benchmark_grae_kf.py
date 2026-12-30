#!/usr/bin/env python3
"""Benchmark GRAEKFTracker through its public SDK demo."""
from pathlib import Path
import sys
import yaml
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grae_3dmot.benchmark_grae_3dmot import main as benchmark

def main(argv=None):
    return benchmark(argv,tracker_kind="grae_kf")

if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
