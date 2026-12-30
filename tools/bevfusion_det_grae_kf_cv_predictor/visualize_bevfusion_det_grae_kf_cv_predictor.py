#!/usr/bin/env python3
"""Visualize saved tracking results, including capture-timed MP4; no inference."""
from pathlib import Path
import sys
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking_visualization import main as visualize


def main(argv=None):
    return visualize("bevfusion_det_grae_kf_cv_predictor", argv)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
