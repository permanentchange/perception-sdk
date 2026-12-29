#!/usr/bin/env python3
"""Render saved CenterPointVoxel benchmark detections over Ego-frame point clouds.

Usage:
    python3 tools/centerpoint_voxel/visualize_centerpoint_voxel.py RUN_DIRECTORY

Reads measurements.jsonl and, when available, report.json from the benchmark
directory. Supports ASCII/uncompressed little-endian binary PCD and explicitly
declared interleaved Float32 BIN. Writes BEV PNGs and an index.html gallery to a
new directory. --mp4 additionally exports capture-timed video; --rate controls
playback speed (default: 1). Video requires a benchmark report with nus_root and
FFmpeg with libx264. Does not run inference. Requires numpy, Pillow and PyYAML.
"""

import argparse
from fractions import Fraction
from html import escape
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import yaml


DEFAULT_FIELDS = "x,y,z,intensity,has_intensity"
POINT_LIMIT = 2_000_000
COLORS = ("orange", "lime", "deepskyblue", "magenta", "yellow", "cyan")


def resolve_path(base, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def read_pcd(path):
    """Read XYZ using the scalar layouts accepted by centerpoint_voxel_demo."""
    with path.open("rb") as stream:
        header = {}
        for _ in range(64):
            raw = stream.readline(4098)
            if not raw or len(raw) > 4096:
                raise ValueError(f"Invalid or incomplete PCD header: {path}")
            tokens = raw.decode("ascii").split()
            if not tokens or tokens[0].startswith("#"):
                continue
            key, *values = tokens
            if key in header:
                raise ValueError(f"Duplicate PCD header {key}: {path}")
            header[key] = values
            if key == "DATA":
                break

        def one(key):
            values = header.get(key, [])
            if len(values) != 1:
                raise ValueError(f"Invalid PCD {key}: {path}")
            return values[0]

        count = int(one("POINTS"))
        width, height = int(one("WIDTH")), int(one("HEIGHT"))
        if not (0 <= count <= POINT_LIMIT and width >= 0 and height > 0
                and width * height == count):
            raise ValueError(f"Invalid PCD dimensions or point count: {path}")
        names = header.get("FIELDS", [])
        sizes, types = header.get("SIZE", []), header.get("TYPE", [])
        counts = header.get("COUNT", ["1"] * len(names))
        if (not 3 <= len(names) <= 5 or len(set(names)) != len(names)
                or len(sizes) != len(names) or len(types) != len(names)
                or len(counts) != len(names) or any(n != "1" for n in counts)
                or not {"x", "y", "z"}.issubset(names)
                or not set(names).issubset(DEFAULT_FIELDS.split(","))
                or ("has_intensity" in names and "intensity" not in names)):
            raise ValueError(f"Unsupported PCD field layout: {path}")
        layout = []
        for name, size, kind in zip(names, sizes, types):
            if kind == "F" and size == "4":
                scalar = "<f4"
            elif name in ("intensity", "has_intensity") and kind == "U" and size == "1":
                scalar = "u1"
            else:
                raise ValueError(f"Unsupported PCD scalar for {name}: {path}")
            layout.append((name, scalar))

        encoding = one("DATA")
        if encoding == "binary":
            dtype = np.dtype(layout)
            expected = count * dtype.itemsize
            data = stream.read(expected + 1)
            if len(data) != expected:
                raise ValueError(f"PCD binary payload length disagrees with header: {path}")
            records = np.frombuffer(data, dtype=dtype, count=count)
            return np.column_stack([records[name] for name in ("x", "y", "z")])
        if encoding == "ascii":
            # Bound the tool's input allocation independently of the declared count.
            payload = stream.read(200_000_001)
            if len(payload) > 200_000_000:
                raise ValueError(f"PCD ASCII payload exceeds tool limit: {path}")
            tokens = payload.split()
            if len(tokens) != count * len(names):
                raise ValueError(f"PCD ASCII payload length disagrees with header: {path}")
            values = np.asarray(tokens, dtype=np.float32).reshape(count, len(names))
            return values[:, [names.index(name) for name in ("x", "y", "z")]]
        raise ValueError(f"Unsupported PCD DATA {encoding!r}; expected ascii or binary: {path}")


def read_points(path, fields):
    if path.suffix == ".pcd":
        points = read_pcd(path)
    elif path.suffix == ".bin":
        size = path.stat().st_size
        stride = len(fields) * 4
        if size > 200_000_000 or size % stride:
            raise ValueError(f"Invalid BIN size for fields {','.join(fields)}: {path}")
        data = np.fromfile(path, dtype="<f4").reshape(-1, len(fields))
        points = data[:, [fields.index(name) for name in ("x", "y", "z")]]
    else:
        raise ValueError(f"Expected .pcd or .bin point cloud: {path}")
    # CenterPoint inputs and public detections are already in Ego coordinates.
    # model_to_ego is handled inside Infer and must not be applied here again.
    return points[np.isfinite(points).all(axis=1)]


def load_results(path):
    frames = {}
    algorithm = None
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "metadata":
                algorithm = row.get("algorithm")
            elif row.get("record_type") == "measurement":
                if not isinstance(row.get("detections"), list):
                    raise ValueError(f"Expected detection list: {path}:{line_number}")
                # Preserve the first successful measurement of each input frame.
                frames.setdefault(str(row["frame"]), row)
    if algorithm != "CenterPointVoxel":
        raise ValueError(f"Expected CenterPointVoxel benchmark metadata: {path}")
    if not frames:
        raise ValueError(f"No measured detections found: {path}")
    return frames


def load_classes(deployment):
    with deployment.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    model_path = resolve_path(deployment.parent, config["model_config_path"])
    with model_path.open(encoding="utf-8") as stream:
        model = yaml.safe_load(stream)
    if model.get("kind") != "centerpoint_voxel":
        raise ValueError(f"Expected CenterPointVoxel model manifest: {model_path}")
    return {int(item["id"]): str(item["name"])
            for item in model["model"]["public_classes"]}


def video_timeline(root, options, frame_ids, rate):
    """Match recorded inputs to capture times and quantize only relative times."""
    if __package__:
        from .benchmark_centerpoint_voxel import load_nus_inputs
    else:
        from benchmark_centerpoint_voxel import load_nus_inputs

    source = options.get("nus_root")
    if not isinstance(source, str) or not source:
        raise ValueError("--mp4 requires report.json with nus_root from a --nus-root benchmark")
    source_frames = load_nus_inputs(resolve_path(root, source))
    timestamps = {}
    for stamp, path in source_frames:
        if path in timestamps:
            raise ValueError(f"Duplicate PCD path in capture metadata: {path}")
        timestamps[path] = stamp
    selected = {}
    for frame_id in frame_ids:
        path = resolve_path(root, frame_id).resolve()
        if path not in timestamps:
            raise ValueError(f"No capture timestamp for measured frame: {frame_id}")
        selected[frame_id] = timestamps[path]
    ordered = sorted(frame_ids, key=lambda key: selected[key])
    stamps = [selected[key] for key in ordered]
    if not stamps:
        raise ValueError("No measured frames selected for --mp4")
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("--mp4 requires distinct capture timestamps for selected frames")

    # Estimate the last frame's hold from the entire source sequence, so frame
    # selection and gaps between Recordings do not lengthen the final hold.
    intervals = [Fraction(b[0] - a[0]) for a, b in zip(source_frames, source_frames[1:])
                 if b[0] > a[0]]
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


def seconds_text(microseconds):
    return f"{microseconds // 1_000_000}.{microseconds % 1_000_000:06d}"


def timestamp_expression(timestamps, begin=0, end=None):
    """Build a balanced lookup expression instead of deeply nested frame tests."""
    if end is None:
        end = len(timestamps)
    if end - begin == 1:
        return str(timestamps[begin])
    middle = (begin + end) // 2
    return (f"if(lt(N,{middle}),{timestamp_expression(timestamps, begin, middle)},"
            f"{timestamp_expression(timestamps, middle, end)})")


def encode_mp4(ffmpeg, output, filenames, durations_us):
    """Encode PNGs with capture-derived PTS using FFmpeg 4.4-compatible options."""
    if not filenames or len(filenames) != len(durations_us):
        raise ValueError("Expected one video duration for each PNG")
    target = output / "centerpoint_voxel.mp4"
    partial = output / "centerpoint_voxel.partial.mp4"
    if target.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite video in {output}")

    # FFmpeg 4.4's concat demuxer does not understand per-file `option` lines.
    # Use concat only to feed images in order, then set exact capture-derived
    # PTS in the filter. This also avoids the PNG demuxer's 25 Hz quantization.
    entries = ["ffconcat version 1.0"]
    timestamps = [0]
    for filename, duration in zip(filenames, durations_us):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
            raise ValueError(f"Expected generated PNG filename: {filename}")
        if type(duration) is not int or duration <= 0:
            raise ValueError("Expected positive integer video duration in microseconds")
        entries.append(f"file '{filename}'")
        timestamps.append(timestamps[-1] + duration)
    # A final timestamp marker makes the preceding image's hold explicit.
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
               # The nominal encoder rate is separate from the microsecond
               # timestamp clock. VFR preserves the actual per-frame PTS.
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


def frame_image_name(index, frame_id):
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(frame_id).stem)[:80]
    return f"{index:06d}_{stem}.bev.png"


def add_gallery_video(output, video, rate):
    gallery = output / "index.html"
    if gallery.is_file():
        page = gallery.read_text(encoding="utf-8")
        player = (f'<p>Capture-timed playback at {rate:g}x speed.</p>'
                  f'<video controls preload="metadata" style="max-width:100%;max-height:85vh" '
                  f'src="{video.name}"></video>')
        gallery.write_text(page.replace("<main>", player + "<main>", 1), encoding="utf-8")


def draw_bev(points, detections, classes, range_m, size, title, target):
    scale = size / (2 * range_m)
    center = size / 2

    def pixel(x, y):
        return center - y * scale, center - x * scale

    # +X forward is up; +Y left is left. One pixel per visible point.
    points = points[(np.abs(points[:, 0]) <= range_m)
                    & (np.abs(points[:, 1]) <= range_m)]
    u, v = pixel(points[:, 0], points[:, 1])
    visible = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[v[visible].astype(int), u[visible].astype(int)] = (150, 150, 150)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    step = max(1.0, 10 ** math.floor(math.log10(range_m)))
    for distance in np.arange(-math.floor(range_m / step) * step, range_m + step / 2, step):
        u, v = pixel(distance, distance)
        draw.line([(u, 0), (u, size)], fill=(40, 40, 40))
        draw.line([(0, v), (size, v)], fill=(40, 40, 40))
    draw.ellipse((center - 4, center - 4, center + 4, center + 4), fill="red")
    draw.line([(center, center), (center, center - 25)], fill="red", width=3)
    for item in detections:
        box = np.asarray(item["box"], dtype=float)
        if box.shape != (7,) or not np.isfinite(box).all() or np.any(box[3:6] <= 0):
            raise ValueError(f"Invalid saved detection box: {item}")
        x, y, _, length, width, _, yaw = box
        radius = math.hypot(length, width) / 2
        if abs(x) - radius > range_m or abs(y) - radius > range_m:
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                          [-length / 2, -width / 2], [-length / 2, width / 2]])
        corners = local @ np.array([[c, s], [-s, c]]) + [x, y]
        polygon = [pixel(px, py) for px, py in corners]
        class_id = int(item["class_id"])
        color = COLORS[class_id % len(COLORS)]
        draw.line(polygon + [polygon[0]], fill=color, width=3)
        draw.line([pixel(x, y), pixel(x + c * length / 2, y + s * length / 2)],
                  fill=color, width=2)
        u, v = pixel(x, y)
        if 0 <= u < size and 0 <= v < size:
            label = f"{classes.get(class_id, str(class_id))} {float(item['score']):.2f}"
            draw.text((min(u, max(0, size - 170)), min(v, size - 15)), label, fill=color)
    result = Image.new("RGB", (size, size + 48), (22, 22, 22))
    result.paste(image, (0, 48))
    caption = ImageDraw.Draw(result)
    caption.text((10, 6), title, fill="white")
    caption.text((10, 26), f"Ego FLU | +X forward/up | +Y left | range +/-{range_m:g} m",
                 fill=(180, 180, 180))
    result.save(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", type=Path, help="CenterPointVoxel benchmark run directory")
    parser.add_argument("--output-dir", type=Path, help="New output directory; default: input_dir/bev-...")
    parser.add_argument("--deployment", type=Path, help="Deployment YAML for class names; default from report.json")
    parser.add_argument("--fields", help="Float32 BIN layout; default from report.json, otherwise " + DEFAULT_FIELDS)
    parser.add_argument("--frame", action="append", help="Select input path, filename or unique stem; repeatable")
    parser.add_argument("--score-threshold", type=float, default=0.0,
                        help="Additional display filter; cannot recover discarded detections (default: 0)")
    parser.add_argument("--range-m", type=float, default=20.0, help="BEV half-range in meters (default: 20)")
    parser.add_argument("--image-size", type=int, default=1200, help="BEV image side in pixels (default: 1200)")
    parser.add_argument("--mp4", action="store_true",
                        help="Also export capture-timed centerpoint_voxel.mp4; requires nus_root metadata and FFmpeg")
    parser.add_argument("--rate", type=float, default=1.0,
                        help="MP4 playback speed: 1=original, 2=double, 0.5=half (default: 1)")
    parser.add_argument("--reuse-images", type=Path,
                        help="Encode existing PNGs from this BEV output directory without rendering; requires --mp4")
    args = parser.parse_args(argv)
    if not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be finite and in [0, 1]")
    if not math.isfinite(args.range_m) or args.range_m <= 0:
        parser.error("--range-m must be positive and finite")
    if not 128 <= args.image_size <= 8192:
        parser.error("--image-size must be in [128, 8192]")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    if args.reuse_images is not None and (not args.mp4 or args.output_dir is not None):
        parser.error("--reuse-images requires --mp4 and cannot be combined with --output-dir")
    root = args.input_dir.expanduser().resolve()
    frames = load_results(root / "measurements.jsonl")
    report_path = root / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    options = report.get("options", {})
    fields = (args.fields if args.fields is not None else options.get("fields", DEFAULT_FIELDS)).split(",")
    if (not 3 <= len(fields) <= 32 or len(set(fields)) != len(fields)
            or not {"x", "y", "z"}.issubset(fields)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in fields)):
        parser.error("--fields requires 3..32 unique field names including x,y,z")

    deployment = args.deployment
    if deployment is None:
        # The recorded demo command stores the resolved deployment path, even
        # when options.deployment originally contained a path relative to CWD.
        command = report.get("command", [])
        if len(command) > 2 and command[1] == "--benchmark":
            deployment = Path(command[2])
        elif options.get("deployment"):
            deployment = Path(options["deployment"])
    classes = {}
    if deployment is not None:
        deployment = deployment.expanduser().resolve()
        if deployment.is_file():
            classes = load_classes(deployment)
        elif args.deployment is not None:
            raise FileNotFoundError(deployment)
        else:
            print(f"Class configuration unavailable: {deployment}; using numeric class IDs.")
    else:
        print("No deployment configuration recorded; using numeric class IDs (--deployment supplies names).")

    selected = set(frames)
    if args.frame:
        selected = set()
        for query in args.frame:
            matches = [query] if query in frames else [
                key for key in frames if query in (Path(key).name, Path(key).stem)]
            if len(matches) != 1:
                raise ValueError(f"Frame selection must match exactly one measured frame: {query} ({len(matches)} matches)")
            selected.add(matches[0])
    ordered = [frame_id for frame_id in frames if frame_id in selected]
    if args.mp4:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            parser.error("--mp4 requires ffmpeg with the libx264 encoder on PATH")
        ordered, durations_us = video_timeline(root, options, ordered, args.rate)
        print(f"Video: {len(ordered)} frames | rate {args.rate:g}x | "
              f"capture-timed duration {seconds_text(sum(durations_us))} s", flush=True)
    if args.reuse_images is not None:
        output = args.reuse_images.expanduser().resolve()
        if not output.is_dir():
            parser.error(f"Expected existing BEV output directory: {output}")
        filenames = [frame_image_name(index, frame_id) for index, frame_id in enumerate(ordered)]
        for filename in filenames:
            if not (output / filename).is_file():
                raise FileNotFoundError(f"Missing saved PNG: {output / filename}; use the original --frame selection")
        print(f"Reusing {len(filenames)} existing PNGs. Encoding MP4...", flush=True)
        video = encode_mp4(ffmpeg, output, filenames, durations_us)
        add_gallery_video(output, video, args.rate)
        print(f"Video: {video}")
        return
    if args.output_dir is None:
        output = Path(tempfile.mkdtemp(prefix="bev-", dir=root))
    else:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    gallery = []
    filenames = []
    for frame_id in ordered:
        row = frames[frame_id]
        points_path = resolve_path(root, frame_id)
        detections = []
        for item in row["detections"]:
            score = float(item["score"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid saved score for frame {frame_id}: {score}")
            if score >= args.score_threshold:
                detections.append(item)
        filename = frame_image_name(len(gallery), frame_id)
        elapsed = float(row["infer_ms"])
        title = (f"{points_path.name} | {len(detections)} detections | "
                 f"{elapsed:.2f} ms | score >= {args.score_threshold:g}")
        draw_bev(read_points(points_path, fields), detections, classes,
                 args.range_m, args.image_size, title, output / filename)
        filenames.append(filename)
        gallery.append(f'<figure><a href="{filename}"><img loading="lazy" src="{filename}" '
                       f'alt="{escape(title, quote=True)}"></a><figcaption>'
                       f'{escape(frame_id)}<br>{escape(title)}</figcaption></figure>')
        print(f"[{len(gallery)}/{len(selected)}] {filename}", flush=True)
    order_label = "capture time" if args.mp4 else "benchmark order"
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>CenterPointVoxel BEV</title><style>'
            'body{background:#161616;color:#eee;font-family:system-ui;margin:24px}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}'
            'figure{margin:0;min-width:0}img{width:100%;height:auto}video{max-width:100%;max-height:85vh}'
            'figcaption{overflow-wrap:anywhere;font-size:13px;padding:8px 0}'
            '</style><h1>CenterPointVoxel BEV</h1><p>'
            f'Saved measurements; first result per frame. Images follow {order_label}.</p>'
            '<main>' + "\n".join(gallery) + '</main></html>')
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Generated {len(gallery)} BEV images. Gallery: {output / 'index.html'}")
    if args.mp4:
        print("Encoding MP4...", flush=True)
        video = encode_mp4(ffmpeg, output, filenames, durations_us)
        add_gallery_video(output, video, args.rate)
        print(f"Video: {video}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}")
