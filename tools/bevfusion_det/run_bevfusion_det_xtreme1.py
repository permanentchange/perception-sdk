#!/usr/bin/env python3
"""Rerun prepared Xtreme1 inputs at a new score threshold and save BEV PNGs."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import read_yaml, validate_runtime_frames

SIZE = 1200
REPO = Path(__file__).resolve().parents[2]


def draw_bev(points_path, detections, classes, pose, range_m, title, output):
    points = np.fromfile(points_path, dtype="<f4").reshape(-1, 5)[:, :3].astype(float)
    # Input points use point_cloud_frame_id; output boxes are already in Ego.
    t = np.asarray(pose[:3], dtype=float)
    q = np.asarray(pose[3:], dtype=float)
    q /= np.linalg.norm(q)
    cross = np.cross(q[1:], points)
    points += 2 * (q[0] * cross + np.cross(q[1:], cross)) + t
    scale = SIZE / (2 * range_m)

    def pixel(x, y):
        return SIZE / 2 - y * scale, SIZE / 2 - x * scale

    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    u, v = pixel(points[:, 0], points[:, 1])
    keep = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    canvas[v[keep].astype(int), u[keep].astype(int)] = (150, 150, 150)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    u, v = pixel(t[0], t[1])
    draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill="red")
    for detection in detections:
        x, y, z, length, width, height, yaw = detection["box"]
        c, s = math.cos(yaw), math.sin(yaw)
        corners = np.array([[length/2, width/2], [length/2, -width/2],
                            [-length/2, -width/2], [-length/2, width/2]])
        corners = corners @ np.array([[c, s], [-s, c]]) + [x, y]
        polygon = [pixel(a, b) for a, b in corners]
        name = classes[detection["class_id"]]
        color = "orange" if "vehicle" in name else "lime" if "pedestrian" in name else "cyan"
        draw.line(polygon + [polygon[0]], fill=color, width=3)
        draw.line([pixel(x, y), pixel(x + c * length/2, y + s * length/2)], fill=color, width=2)
        u, v = pixel(x, y)
        if 0 <= u < SIZE and 0 <= v < SIZE:
            draw.text((max(0, min(u, SIZE - 150)), max(0, min(v - 12, SIZE - 12))),
                      f"{name} {detection['score']:.2f}", fill=color)
    result = Image.new("RGB", (SIZE, SIZE + 44), (22, 22, 22))
    result.paste(image, (0, 44))
    header = ImageDraw.Draw(result)
    header.text((10, 5), title, fill="white")
    header.text((10, 22), f"+/-{range_m:g} m | +X up, +Y left | vehicle: orange | pedestrian: green | other: cyan | LiDAR: red", fill="white")
    result.save(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=Path("test_outputs/bevfusion_det/prepared"),
                        help="Prepared input directory (default: ./test_outputs/bevfusion_det/prepared)")
    parser.add_argument("--score-threshold", type=float, default=0.3, help="Final detection threshold (default: 0.3)")
    parser.add_argument("--model-config", type=Path, help="Optional model config override; otherwise use the prepared config")
    parser.add_argument("--output-dir", type=Path, help="New directory; default: unique directory under ./test_outputs/bevfusion_det/runs")
    parser.add_argument("--demo", type=Path, default=REPO / "build/release/bevfusion_det_demo")
    parser.add_argument("--range-m", type=float, default=60.0, help="BEV half-range in metres (default: 60)")
    parser.add_argument("--keep-library-env", action="store_true", help="Do not unset LD_LIBRARY_PATH/LD_PRELOAD")
    args = parser.parse_args(argv)
    if not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be finite and in [0,1]")
    if not math.isfinite(args.range_m) or args.range_m <= 0:
        parser.error("--range-m must be finite and positive")
    prepared = args.prepared_dir.resolve()
    demo = args.demo.resolve()
    if not demo.is_file() or not os.access(demo, os.X_OK):
        parser.error(f"Demo executable not found: {demo}")
    jobs_path = prepared / "jobs.yaml"
    config = read_yaml(prepared / "runtime.yaml")
    validate_runtime_frames(config)
    jobs = yaml.safe_load(jobs_path.read_text())
    frames = {}
    for job in jobs:
        stamp = str(job["id"])
        if not stamp.isdecimal() or stamp in frames or job.get("warmup", 0) or job.get("repeat", 1) != 1:
            parser.error("Expected prepared Xtreme1 jobs with unique timestamp IDs and one inference per job")
        frame_path = prepared / job["frame"]
        frame = yaml.safe_load(frame_path.read_text())
        frames[stamp] = (frame_path.parent / frame["points"]).resolve()
    if not frames:
        parser.error("No prepared frames")
    if args.output_dir is not None:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        runs = Path("test_outputs/bevfusion_det/runs").resolve()
        runs.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"score-{args.score_threshold:g}-", dir=runs))
    config["model_config"] = str(args.model_config.resolve() if args.model_config else
                                 (prepared / config["model_config"]).resolve())
    config["score_threshold"] = args.score_threshold
    if config.get("diagnostic_directory"):
        config["diagnostic_directory"] = str(output / "diagnostics")
    runtime = output / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(config, sort_keys=False))
    detections_path = output / "detections.jsonl"
    env = os.environ.copy()
    if not args.keep_library_env:
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
    print(f"Output: {output}", flush=True)
    subprocess.run([str(demo), "--batch", str(runtime), str(jobs_path), str(detections_path)], env=env, check=True)
    rows = [json.loads(line) for line in detections_path.read_text().splitlines()]
    if not rows or rows[0].get("record_type") != "metadata":
        raise ValueError("Missing detection metadata")
    classes = {c["id"]: c["name"] for c in rows[0]["classes"]}
    results = rows[1:]
    if (len(results) != len(frames) or {r["id"] for r in results} != set(frames)
            or any(r.get("record_type") != "inference" or not r.get("success") for r in results)):
        raise ValueError("Incomplete or failed batch output")
    for row in results:
        stamp, ds = row["id"], row["detections"]
        counts = dict(Counter(classes[d["class_id"]] for d in ds))
        title = f"{stamp} | threshold={args.score_threshold:g} | {len(ds)} detections | {row['elapsed_ms']:.2f} ms"
        target = output / f"{stamp}.bev.png"
        draw_bev(frames[stamp], ds, classes, config["T_ego_from_point_cloud"], args.range_m, title, target)
        print(f"{title} | {counts}")
        print(f"  {target}")
    print(f"Results: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
