#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Render saved BEVFusionDet results as BEV PNG/HTML and capture-timed MP4.

Reads config.yaml plus inputs.yaml (or legacy runtime/jobs/frame descriptors), and saved
measurements.jsonl/detections.jsonl. Never runs inference. --rate defaults to 1.
"""

from html import escape
from fractions import Fraction
import json
import math
import re
import shutil
import statistics
import subprocess
import sys

from pathlib import Path
from urllib.parse import quote

import numpy as np
import yaml

from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import read_yaml, validate_runtime_frames
from point_cloud_io import read_pcd


REPO_ROOT = Path(__file__).resolve().parents[2]

EXECUTABLE_NAME = "bevfusion_det_demo"

DEFAULT_RANGE_M = 20.0
DEFAULT_IMAGE_SIZE = 1200


from cli_common import ArgumentParser, add_input, add_output, create_output_dir


def resolve_path(base, path):
    path = Path(path)
    return (base / path).resolve() if not path.is_absolute() else path


def load_jobs(input_dir):
    """Resolve frame and point-cloud paths."""

    if (input_dir / "inputs.yaml").is_file():
        rows = read_yaml(input_dir / "inputs.yaml")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected nonempty inputs.yaml")
        frames = {}
        for row in rows:
            key = str(row["id"])
            if key in frames:
                raise ValueError(f"Duplicate input ID: {key}")
            frames[key] = {"frame": input_dir / "inputs.yaml", "points": resolve_path(input_dir, row["points"]),
                           "timestamp_ns": row["timestamp_ns"]}
        return frames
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

        frames[frame_id] = {
            "frame": frame_path,
            "points": points_path,
            "timestamp_ns": frame.get("timestamp_ns"),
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

    if Path(points_path).suffix.lower() == ".pcd":
        points = read_pcd(Path(points_path), validate_attributes=True)[:, :3].astype(np.float64)
    else:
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
    return create_output_dir(requested, parent=input_dir, prefix="bev-")


def video_timeline(frames, selected, rate):
    """Use capture times, preserving gaps and quantizing relative times only."""
    timestamps = {}
    for frame_id, frame in frames.items():
        stamp = frame["timestamp_ns"]
        if isinstance(stamp, str) and re.fullmatch(r"[0-9]+", stamp):
            stamp = int(stamp)
        if type(stamp) is not int or not 0 <= stamp <= 2**63 - 1:
            raise ValueError(f"--mp4 requires integer timestamp_ns in frame YAML: {frame['frame']}")
        timestamps[frame_id] = stamp
    ordered = sorted(selected, key=lambda key: timestamps[key])
    stamps = [timestamps[key] for key in ordered]
    if not stamps:
        raise ValueError("No frames with results selected for --mp4")
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("--mp4 requires distinct capture timestamps for selected frames")
    # Estimate the final hold from the source sequence rather than a sparse
    # --frame selection. A single source frame is held for 0.1 seconds at 1x.
    source_stamps = sorted(set(timestamps.values()))
    intervals = [Fraction(b - a) for a, b in zip(source_stamps, source_stamps[1:])]
    last_hold_ns = statistics.median(intervals) if intervals else Fraction(100_000_000)
    speed = Fraction(str(rate))
    boundaries = [round(Fraction(stamp - stamps[0], 1000) / speed) for stamp in stamps]
    boundaries.append(round((Fraction(stamps[-1] - stamps[0]) + last_hold_ns) / (1000 * speed)))
    durations_us = [b - a for a, b in zip(boundaries, boundaries[1:])]
    if any(duration <= 0 for duration in durations_us):
        raise ValueError("--rate is too high to preserve all frames at microsecond video precision")
    if boundaries[-1] > 2**63 - 1:
        raise ValueError("--rate is too low: video duration exceeds the FFmpeg time range")
    return ordered, durations_us


def timestamp_expression(timestamps, begin=0, end=None):
    """Build a balanced FFmpeg expression for capture-derived timestamps."""
    if end is None:
        end = len(timestamps)
    if end - begin == 1:
        return str(timestamps[begin])
    middle = (begin + end) // 2
    return (f"if(lt(N,{middle}),{timestamp_expression(timestamps, begin, middle)},"
            f"{timestamp_expression(timestamps, middle, end)})")


def encode_mp4(ffmpeg, output, filenames, durations_us):
    """Encode existing PNGs with microsecond PTS, compatible with FFmpeg 4.4."""
    if not filenames or len(filenames) != len(durations_us):
        raise ValueError("Expected one video duration for each PNG")
    target = output / "bevfusion_det.mp4"
    partial = output / "bevfusion_det.partial.mp4"
    if target.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite video in {output}")

    # Feed images via concat without unsupported per-file `option` lines.
    # setpts supplies exact timing instead of the PNG demuxer's 25 Hz clock.
    entries = ["ffconcat version 1.0"]
    timestamps = [0]
    for filename, duration in zip(filenames, durations_us):
        if not re.fullmatch(r"[A-Za-z0-9_.%~-]+", filename):
            raise ValueError(f"Expected generated PNG filename: {filename}")
        if type(duration) is not int or duration <= 0:
            raise ValueError("Expected positive integer video duration in microseconds")
        entries.append(f"file '{filename}'")
        timestamps.append(timestamps[-1] + duration)
    # Repeat the final image to mark the end of its hold.
    entries.append(f"file '{filenames[-1]}'")
    manifest = output / "video.ffconcat"
    attempt = 0
    while manifest.exists() or manifest.with_suffix(".filter").exists():
        attempt += 1
        manifest = output / f"video-{attempt:04d}.ffconcat"
    with manifest.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(entries) + "\n")
    filter_path = manifest.with_suffix(".filter")
    with filter_path.open("x", encoding="utf-8") as stream:
        stream.write("settb=expr=1/1000000,setpts='" + timestamp_expression(timestamps)
                     + "',pad=ceil(iw/2)*2:ceil(ih/2)*2\n")
    log_path = output / "ffmpeg.log"
    attempt = 0
    while log_path.exists():
        attempt += 1
        log_path = output / f"ffmpeg-{attempt:04d}.log"
    command = [ffmpeg, "-hide_banner", "-nostdin", "-n", "-f", "concat", "-safe", "0",
               "-i", manifest.name, "-map", "0:v:0", "-an",
               "-filter_script:v", filter_path.name, "-c:v", "libx264",
               "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-r", "30", "-vsync", "vfr", "-enc_time_base", "1:1000000",
               "-video_track_timescale", "1000000", "-movflags", "+faststart", partial.name]
    print(f"FFmpeg log: {log_path}", flush=True)
    try:
        with log_path.open("x", encoding="utf-8") as log:
            log.write(json.dumps(command, ensure_ascii=True) + "\n")
            log.flush()
            completed = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
            raise RuntimeError(f"FFmpeg failed ({completed.returncode}); see {log_path}\n{tail}")
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg produced no video; see {log_path}")
        partial.rename(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return target


def main(argv=None):
    parser = ArgumentParser(description="Visualize saved BEVFusionDet detections; never runs inference.")
    add_input(parser, required=True, help="Saved result directory")
    add_output(parser, help="New exact directory; default: unique directory under the input")
    parser.add_argument("--score-threshold", type=float, help="Additional display filter; default from saved runtime")
    parser.add_argument("--range-m", type=float, default=DEFAULT_RANGE_M)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--frame", action="append", help="Select saved frame ID; repeatable")
    parser.add_argument("--mp4", action="store_true", help="Export capture-timed bevfusion_det.mp4")
    parser.add_argument("--rate", type=float, default=1., help="Playback speed: 1=original, 2=double, 0.5=half")
    parser.add_argument("--reuse-images", type=Path, help="Encode existing PNGs; requires --mp4")
    args = parser.parse_args(argv)
    if not math.isfinite(args.range_m) or args.range_m <= 0:
        parser.error("--range-m must be positive and finite")
    if not 128 <= args.image_size <= 8192:
        parser.error("--image-size must be in [128,8192]")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    if args.reuse_images is not None and (not args.mp4 or args.output is not None or args.score_threshold is not None):
        parser.error("--reuse-images requires --mp4 and uses existing rendering; omit --output/--score-threshold")
    input_dir = args.input.expanduser().resolve()
    saved_config = input_dir / "config.yaml"
    complete = read_yaml(saved_config) if saved_config.is_file() else None
    config = complete["runtime"] if complete is not None else read_yaml(input_dir / "runtime.yaml")
    validate_runtime_frames(config)
    frames = load_jobs(input_dir)
    saved_threshold = float(config.get("score_threshold", .3))
    threshold = saved_threshold if args.score_threshold is None else args.score_threshold
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        parser.error("--score-threshold must be finite and in [0,1]")
    if threshold < saved_threshold:
        parser.error("Saved results cannot recover detections below the inference threshold")
    results_path = next((input_dir / name for name in ("measurements.jsonl", "detections.jsonl")
                         if (input_dir / name).is_file()), None)
    if results_path is None:
        parser.error("No saved detection results; run benchmark.py first")
    metadata, results = load_results(results_path)
    selected = list(frames)
    if args.frame:
        if set(args.frame) - set(frames):
            parser.error("Unknown saved frame ID")
        selected = [key for key in selected if key in args.frame]
    missing = [key for key in selected if key not in results]
    if missing and args.frame:
        raise ValueError(f"No saved result for requested frame: {missing[0]}")
    selected = [key for key in selected if key in results]
    if not selected:
        raise ValueError("No selected saved detections")
    if args.mp4:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            parser.error("--mp4 requires FFmpeg with libx264")
        selected, durations_us = video_timeline(frames, selected, args.rate)
    if args.reuse_images is not None:
        output = args.reuse_images.expanduser().resolve(strict=True)
        filenames = [quote(key, safe="") + ".bev.png" for key in selected]
        for filename in filenames:
            if not (output / filename).is_file():
                raise FileNotFoundError(output / filename)
        print(f"Video: {encode_mp4(ffmpeg, output, filenames, durations_us)}")
        return
    classes = metadata.get("classes")
    if not classes:
        classes = (complete["model"]["classes"] if complete is not None else
                   read_yaml(resolve_path(input_dir, config["model_config"]))["classes"])
    classes = {int(row["id"]): row["name"] for row in classes}
    output = make_output_dir(input_dir, args.output)
    filenames = []
    for key in selected:
        row = results[key]
        detections = [item for item in row["detections"] if float(item["score"]) >= threshold]
        filename = quote(key, safe="") + ".bev.png"
        title = f"{key} | {len(detections)} detections | {row['elapsed_ms']:.2f} ms | score >= {threshold:g}"
        draw_bev(frames[key]["points"], detections, classes, config["T_ego_from_point_cloud"],
                 args.range_m, title, output / filename, args.image_size)
        filenames.append(filename)
        print(f"[{len(filenames)}/{len(selected)}] {filename}", flush=True)
    gallery = [f'<figure><a href="{name}"><img loading="lazy" src="{name}"></a>'
               f'<figcaption>{escape(key)}</figcaption></figure>' for key, name in zip(selected, filenames)]
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>BEVFusionDet BEV</title>'
            '<style>body{background:#161616;color:#eee;font-family:system-ui;margin:24px}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}'
            'img{width:100%}figcaption{overflow-wrap:anywhere}figure{margin:0}</style>'
            '<h1>BEVFusionDet BEV</h1><main>' + "\n".join(gallery) + '</main></html>')
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Generated {len(filenames)} BEV images. Gallery: {output / 'index.html'}")
    print(f"Skipped: {len(missing)} frames without saved results")
    if args.mp4:
        print("Encoding MP4...", flush=True)
        print(f"Video: {encode_mp4(ffmpeg, output, filenames, durations_us)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
