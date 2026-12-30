#!/usr/bin/env python3
"""Benchmark the BEVFusionDetGRAEKFTracker SDK with Recording sensors and poses."""
from pathlib import Path
import sys
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking_benchmark import joint_main


def main(argv=None):
    return joint_main("bevfusion_det", argv, prediction=False, kf=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
