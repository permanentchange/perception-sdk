#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BEVFusionDet inference and BEV visualization.

Supported input directories:
    1. Prepared dataset: runtime.yaml + jobs.yaml
    2. Benchmark result: runtime.yaml + jobs.yaml + measurements.jsonl
    3. Batch result: runtime.yaml + jobs.yaml + detections.jsonl

Existing detection results are reused by default.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path
from urllib.parse import quote

import numpy as np
import yaml

from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import read_yaml, validate_runtime_frames


REPO_ROOT = Path(__file__).resolve().parents[2]

EXECUTABLE_NAME = "bevfusion_det_demo"

DEFAULT_RANGE_M = 20.0
DEFAULT_IMAGE_SIZE = 1200


def write_yaml(path, data):
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def resolve_path(base, path):
    path = Path(path)
    return (base / path).resolve() if not path.is_absolute() else path


def find_executable(explicit=None):
    """Find the BEVFusionDet C++ inference executable."""

    if explicit is not None:
        candidates = [Path(explicit).expanduser()]

        executable = shutil.which(str(explicit))
        if executable:
            candidates.append(Path(executable))
    else:
        candidates = [
            REPO_ROOT / "build/release" / EXECUTABLE_NAME,
            REPO_ROOT / "build" / EXECUTABLE_NAME,
            REPO_ROOT / "build/orin" / EXECUTABLE_NAME,
            REPO_ROOT / "build/x86_64" / EXECUTABLE_NAME,
        ]

        executable = shutil.which(EXECUTABLE_NAME)
        if executable:
            candidates.append(Path(executable))

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()

    raise FileNotFoundError(
        f"Cannot find {EXECUTABLE_NAME}. "
        "Build the SDK or specify --executable."
    )


def load_jobs(input_dir):
    """Resolve frame and point-cloud paths."""

    jobs = read_yaml(input_dir / "jobs.yaml")

    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs.yaml must contain a nonempty sequence.")

    frames = {}

    for job in jobs:
        frame_id = str(job["id"])

        if frame_id in frames:
            raise ValueError(f"Duplicate frame ID: {frame_id}")

        frame_path = resolve_path(input_dir, job["frame"])
        frame = read_yaml(frame_path)
        points_path = resolve_path(frame_path.parent, frame["points"])

        if not points_path.is_file():
            raise FileNotFoundError(points_path)

        frames[frame_id] = {
            "frame": frame_path,
            "points": points_path,
        }

    return frames


def transform_points(points, pose):
    """Transform input point-cloud XYZ into Ego FLU coordinates."""

    pose = np.asarray(pose, dtype=np.float64)

    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Invalid T_ego_from_point_cloud.")

    translation = pose[:3]
    quaternion = pose[3:]

    norm = np.linalg.norm(quaternion)

    if norm < 1e-12:
        raise ValueError("Invalid quaternion.")

    quaternion /= norm

    qw = quaternion[0]
    qxyz = quaternion[1:]

    cross = np.cross(qxyz, points)

    return (
        points
        + 2.0 * (
            qw * cross
            + np.cross(qxyz, cross)
        )
        + translation
    )


def class_color(name):
    name = name.lower()

    if "pedestrian" in name or name == "ped":
        return "lime"

    if any(x in name for x in (
        "bicycle", "cyclist", "motorcycle", "tricycle"
    )) or name in ("bi", "tri"):
        return "deepskyblue"

    if "sight" in name:
        return "magenta"

    if any(x in name for x in (
        "car", "vehicle", "truck", "bus", "trailer"
    )):
        return "orange"

    return "cyan"


def draw_bev(
    points_path,
    detections,
    classes,
    pose,
    range_m,
    title,
    output,
    image_size=DEFAULT_IMAGE_SIZE,
):
    """Render a prepared XYZIH point cloud and Ego-frame boxes."""

    raw = np.fromfile(points_path, dtype="<f4")

    if raw.size % 5 != 0:
        raise ValueError(f"Invalid XYZIH file: {points_path}")

    points = raw.reshape(-1, 5)[:, :3].astype(np.float64)

    # Remove invalid XYZ before coordinate transformation.
    points = points[np.isfinite(points).all(axis=1)]

    points = transform_points(points, pose)

    size = image_size
    scale = size / (2.0 * range_m)
    center = size / 2.0

    # Ego FLU: +X points forward, +Y points left.
    def pixel(x, y):
        return center - y * scale, center - x * scale

    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    u, v = pixel(points[:, 0], points[:, 1])

    valid = (
        np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u < size)
        & (v >= 0)
        & (v < size)
    )

    canvas[
        v[valid].astype(np.int32),
        u[valid].astype(np.int32),
    ] = (150, 150, 150)

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)

    # Reference grid.
    grid_step = 5.0

    for distance in np.arange(
        -range_m, range_m + 1e-6, grid_step
    ):
        u, _ = pixel(0, distance)
        _, v = pixel(distance, 0)

        draw.line(
            [(u, 0), (u, size)],
            fill=(45, 45, 45),
        )

        draw.line(
            [(0, v), (size, v)],
            fill=(45, 45, 45),
        )

    # Ego origin.
    draw.ellipse(
        (center - 5, center - 5, center + 5, center + 5),
        fill="red",
    )

    # Ego forward direction.
    draw.line(
        [(center, center), (center, center - 25)],
        fill="red",
        width=3,
    )

    for detection in detections:
        box = np.asarray(detection["box"], dtype=np.float64)

        if box.shape != (7,) or not np.isfinite(box).all():
            continue

        x, y, z, length, width, height, yaw = box

        if length <= 0 or width <= 0 or height <= 0:
            continue

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        corners = np.array([
            [length / 2, width / 2],
            [length / 2, -width / 2],
            [-length / 2, -width / 2],
            [-length / 2, width / 2],
        ])

        rotation = np.array([
            [cos_yaw, sin_yaw],
            [-sin_yaw, cos_yaw],
        ])

        corners = corners @ rotation + [x, y]

        polygon = [pixel(px, py) for px, py in corners]

        class_id = int(detection["class_id"])
        class_name = classes.get(class_id, str(class_id))
        color = class_color(class_name)

        draw.line(
            polygon + [polygon[0]],
            fill=color,
            width=3,
        )

        # Bounding-box heading.
        draw.line(
            [
                pixel(x, y),
                pixel(
                    x + cos_yaw * length / 2,
                    y + sin_yaw * length / 2,
                ),
            ],
            fill=color,
            width=2,
        )

        u, v = pixel(x, y)

        if 0 <= u < size and 0 <= v < size:
            score = float(detection["score"])

            draw.text(
                (
                    max(0, min(u, size - 150)),
                    max(0, min(v, size - 15)),
                ),
                f"{class_name} {score:.2f}",
                fill=color,
            )

    # Image header.
    header_height = 48

    result = Image.new(
        "RGB",
        (size, size + header_height),
        (22, 22, 22),
    )

    result.paste(image, (0, header_height))

    header = ImageDraw.Draw(result)

    header.text(
        (10, 6),
        title,
        fill="white",
    )

    header.text(
        (10, 26),
        f"Range: +/-{range_m:g} m | +X forward | +Y left",
        fill=(180, 180, 180),
    )

    result.save(output)


def load_results(path):
    """Read either benchmark or batch JSONL output."""

    metadata = {}
    results = {}

    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            record_type = row.get("record_type")

            if record_type == "metadata":
                metadata = row
                continue

            if record_type == "measurement":
                frame_id = str(row["frame"])
                elapsed_ms = row["infer_ms"]

            elif record_type == "inference":
                if row.get("phase") == "warmup":
                    continue

                if not row.get("success", False):
                    raise RuntimeError(
                        f"Inference failed: {row.get('id')}"
                    )

                frame_id = str(row["id"])
                elapsed_ms = row["elapsed_ms"]

            else:
                continue

            # Repeated measurements of the same frame:
            # use the first recorded result.
            if frame_id not in results:
                results[frame_id] = {
                    "detections": row["detections"],
                    "elapsed_ms": elapsed_ms,
                }

    if not results:
        raise ValueError(f"No detection results in {path}")

    return metadata, results


def make_output_dir(input_dir, requested):
    if requested is not None:
        output = requested.resolve()
        output.mkdir(parents=True, exist_ok=False)
        return output

    return Path(
        tempfile.mkdtemp(
            prefix="bev-",
            dir=input_dir,
        )
    )


def run_inference(
    executable,
    config,
    frames,
    selected,
    output_dir,
):
    """Run one inference per selected frame."""

    config = dict(config)

    # Visualization does not need expensive tensor diagnostics.
    config.pop("diagnostic_directory", None)

    runtime_path = output_dir / "runtime.yaml"
    jobs_path = output_dir / "jobs.yaml"
    results_path = output_dir / "detections.jsonl"

    jobs = [
        {
            "id": frame_id,
            "phase": "visualization",
            "frame": str(frames[frame_id]["frame"]),
        }
        for frame_id in selected
    ]

    write_yaml(runtime_path, config)
    write_yaml(jobs_path, jobs)

    command = [
        str(executable),
        "--batch",
        str(runtime_path),
        str(jobs_path),
        str(results_path),
    ]

    print(f"Executable: {executable}", flush=True)
    print(f"Running inference on {len(jobs)} frames", flush=True)

    subprocess.run(command, check=True)

    return results_path


def main():
    parser = argparse.ArgumentParser(
        description="BEVFusionDet inference and BEV visualization."
    )

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Prepared dataset or existing benchmark/result directory.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to a new directory under input_dir.",
    )

    parser.add_argument(
        "--executable",
        type=Path,
        help="Optional C++ inference executable; normally auto-detected.",
    )

    parser.add_argument(
        "--model-config",
        type=Path,
        help="Override model configuration when running inference.",
    )

    parser.add_argument(
        "--score-threshold",
        type=float,
        help="Detection score threshold; default from runtime.yaml.",
    )

    parser.add_argument(
        "--range-m",
        type=float,
        default=DEFAULT_RANGE_M,
        help="BEV half-range in meters.",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="BEV image width and height in pixels.",
    )

    parser.add_argument(
        "--frame",
        action="append",
        help="Select a frame ID; repeat to select multiple frames.",
    )

    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Force inference instead of reusing existing results.",
    )

    args = parser.parse_args()

    if not math.isfinite(args.range_m) or args.range_m <= 0:
        parser.error("--range-m must be positive and finite.")

    if args.image_size <= 0:
        parser.error("--image-size must be positive.")

    input_dir = args.input_dir.resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    config = read_yaml(input_dir / "runtime.yaml")
    validate_runtime_frames(config)
    frames = load_jobs(input_dir)

    saved_threshold = float(
        config.get("score_threshold", 0.3)
    )

    threshold = (
        saved_threshold
        if args.score_threshold is None
        else args.score_threshold
    )

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        parser.error("--score-threshold must be in [0, 1].")

    selected = list(frames)

    if args.frame:
        unknown = set(args.frame) - set(frames)

        if unknown:
            raise ValueError(f"Unknown frame IDs: {unknown}")

        requested = set(args.frame)

        selected = [
            frame_id
            for frame_id in selected
            if frame_id in requested
        ]

    model_path = (
        args.model_config.resolve()
        if args.model_config is not None
        else resolve_path(input_dir, config["model_config"])
    )

    config["model_config"] = str(model_path)

    existing_results = None

    for name in ("measurements.jsonl", "detections.jsonl"):
        candidate = input_dir / name

        if candidate.is_file():
            existing_results = candidate
            break

    reuse_results = existing_results is not None and not args.rerun

    if reuse_results:
        if args.model_config is not None:
            parser.error(
                "--model-config requires --rerun when results already exist."
            )

        if threshold < saved_threshold:
            parser.error(
                "Cannot recover detections below the saved threshold. "
                "Use --rerun."
            )

    output_dir = make_output_dir(
        input_dir,
        args.output_dir,
    )

    print(f"Output: {output_dir}", flush=True)

    if reuse_results:
        print(f"Reusing results: {existing_results}")
        results_path = existing_results

    else:
        executable = find_executable(args.executable)

        config["score_threshold"] = threshold

        results_path = run_inference(
            executable,
            config,
            frames,
            selected,
            output_dir,
        )

    metadata, results = load_results(results_path)

    if metadata.get("classes"):
        class_table = metadata["classes"]
    else:
        model = read_yaml(model_path)
        class_table = model["classes"]

    classes = {
        int(item["id"]): item["name"]
        for item in class_table
    }

    rendered = 0
    skipped = 0

    for frame_id in selected:
        if frame_id not in results:
            if args.frame:
                raise ValueError(
                    f"No saved result for requested frame {frame_id}. "
                    "Use --rerun."
                )

            skipped += 1
            continue

        result = results[frame_id]

        detections = [
            detection
            for detection in result["detections"]
            if float(detection["score"]) >= threshold
        ]

        title = (
            f"{frame_id} | "
            f"{len(detections)} detections | "
            f"{result['elapsed_ms']:.2f} ms | "
            f"score >= {threshold:g}"
        )

        # Encode arbitrary IDs so they cannot create unintended paths.
        filename = quote(frame_id, safe="") + ".bev.png"
        target = output_dir / filename

        draw_bev(
            frames[frame_id]["points"],
            detections,
            classes,
            config["T_ego_from_point_cloud"],
            args.range_m,
            title,
            target,
            args.image_size,
        )

        rendered += 1

        print(f"[{rendered}] {target.name}")

    if rendered == 0:
        raise RuntimeError("No BEV images generated.")

    print()
    print(f"Generated: {rendered} BEV images")
    print(f"Skipped:   {skipped} frames without results")
    print(f"Output:    {output_dir}")


if __name__ == "__main__":
    try:
        main()

    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
        yaml.YAMLError,
    ) as exc:
        raise SystemExit(f"Error: {exc}")
