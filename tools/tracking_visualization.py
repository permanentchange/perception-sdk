"""Saved tracking-result rendering and capture-timed video, without inference.

PCD and FFmpeg IO use the same established formats as detector visualization.
Only public boxes, velocities and track IDs are used; no tracker internals.
"""
import argparse
from collections import deque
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

from tracking_data import class_table, integer, read_json, read_jsonl, validate_object, vector

DEFAULT_FIELDS = "x,y,z,intensity,has_intensity"
POINT_LIMIT = 2_000_000
COLORS = ("orange", "lime", "deepskyblue", "magenta", "yellow", "cyan", "salmon", "violet")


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
    # Coordinate adaptation is explicit in the saved replay context.
    return points[np.isfinite(points).all(axis=1)]



def timestamp_expression(timestamps, begin=0, end=None):
    """Build a balanced lookup expression instead of deeply nested frame tests."""
    if end is None:
        end = len(timestamps)
    if end - begin == 1:
        return str(timestamps[begin])
    middle = (begin + end) // 2
    return (f"if(lt(N,{middle}),{timestamp_expression(timestamps, begin, middle)},"
            f"{timestamp_expression(timestamps, middle, end)})")


def encode_mp4(ffmpeg, output, filenames, durations_us, algorithm):
    """Encode PNGs with capture-derived PTS using FFmpeg 4.4-compatible options."""
    if not filenames or len(filenames) != len(durations_us):
        raise ValueError("Expected one video duration for each PNG")
    target = output / f"{algorithm}.mp4"
    partial = output / f"{algorithm}.partial.mp4"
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



def transform(points, pose, inverse=False):
    """Transform row-vector XYZ with a unit wxyz pose."""
    w, x, y, z = pose["rotation"]
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                         [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                         [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    translation = np.asarray(pose["translation"], dtype=float)
    return (points - translation) @ rotation if inverse else points @ rotation.T + translation


def video_timeline(rows, source_rows, rate):
    stamps = [integer(row["timestamp_ns"]) for row in rows]
    source = [integer(row["timestamp_ns"]) for row in source_rows]
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("MP4 requires a distinct increasing capture timeline")
    intervals = [Fraction(b-a) for a, b in zip(source, source[1:]) if b > a]
    last_hold = statistics.median(intervals) if intervals else Fraction(100_000_000)
    speed = Fraction(str(rate))
    boundaries = [round(Fraction(stamp-stamps[0], 1000) / speed) for stamp in stamps]
    boundaries.append(round((Fraction(stamps[-1]-stamps[0]) + last_hold) / (1000 * speed)))
    durations = [b-a for a, b in zip(boundaries, boundaries[1:])]
    if any(duration <= 0 for duration in durations) or boundaries[-1] > 2**63-1:
        raise ValueError("--rate exceeds the microsecond video timestamp range")
    return durations


def draw_frame(points, row, classes, histories, range_m, size, show_detections, threshold, target):
    scale, center = size / (2 * range_m), size / 2

    def pixel(x, y):
        return center - y * scale, center - x * scale

    u, v = pixel(points[:, 0], points[:, 1])
    visible = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[v[visible].astype(int), u[visible].astype(int)] = (150, 150, 150)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    step = max(1., 10 ** math.floor(math.log10(range_m)))
    for distance in np.arange(-math.floor(range_m / step)*step, range_m+step/2, step):
        u, v = pixel(distance, distance)
        draw.line([(u, 0), (u, size)], fill=(40, 40, 40))
        draw.line([(0, v), (size, v)], fill=(40, 40, 40))
    draw.ellipse((center-4, center-4, center+4, center+4), fill="red")
    draw.line([(center, center), (center, center-25)], fill="red", width=3)

    def box(item, color, width, label):
        validate_object(item)
        x, y, _, length, breadth, _, yaw = item["box"]
        radius = math.hypot(length, breadth)/2
        if abs(x)-radius > range_m or abs(y)-radius > range_m:
            return
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[length/2, breadth/2], [length/2, -breadth/2],
                          [-length/2, -breadth/2], [-length/2, breadth/2]])
        corners = local @ np.array([[c, s], [-s, c]]) + [x, y]
        polygon = [pixel(px, py) for px, py in corners]
        draw.line(polygon+[polygon[0]], fill=color, width=width)
        draw.line([pixel(x, y), pixel(x+c*length/2, y+s*length/2)], fill=color, width=width)
        u, v = pixel(x, y)
        if label and 0 <= u < size and 0 <= v < size:
            draw.text((min(u, max(0, size-220)), min(v, size-15)), label, fill=color)

    if show_detections:
        for item in row["detections"]:
            box(item, (115, 115, 115), 1, "")
    displayed = 0
    for item in row["tracks"]:
        if item["score"] < threshold:
            continue
        displayed += 1
        tid = item["track_id"]
        color = COLORS[(tid-1) % len(COLORS)]
        history = histories.get(tid, ())
        if len(history) >= 2:
            ego_points = transform(np.array([point for _, point in history]), row["ego_pose"], inverse=True)
            draw.line([pixel(point[0], point[1]) for point in ego_points], fill=color, width=2)
        label = f"ID {tid} {classes.get(item['class_id'], str(item['class_id']))} {item['score']:.2f}"
        if item.get("velocity") is not None:
            vx, vy = item["velocity"]
            label += f" {math.hypot(vx, vy):.2f} m/s"
            x, y = item["box"][:2]
            draw.line([pixel(x, y), pixel(x+vx, y+vy)], fill=color, width=2)
        box(item, color, 3, label)
    result = Image.new("RGB", (size, size+48), (22, 22, 22))
    result.paste(image, (0, 48))
    caption = ImageDraw.Draw(result)
    caption.text((10, 6), f"{row['frame']} | {displayed} tracks | Update {row['update_ms']:.2f} ms", fill="white")
    caption.text((10, 26), f"Ego FLU | +X forward/up | +Y left | range +/-{range_m:g} m | trails in fixed reference",
                 fill=(180, 180, 180))
    result.save(target)


def main(algorithm, argv=None):
    parser = argparse.ArgumentParser(description="Visualize saved tracking benchmark results; never runs inference.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New directory; default: input_dir/bev-...")
    parser.add_argument("--frame", action="append", help="Select an exact saved frame ID; repeatable")
    parser.add_argument("--range-m", type=float, default=20.)
    parser.add_argument("--image-size", type=int, default=1200)
    parser.add_argument("--trail-seconds", type=float, default=2., help="History duration in seconds; 0 disables")
    parser.add_argument("--score-threshold", type=float, default=0., help="Display filter only; default: 0")
    parser.add_argument("--show-detections", action="store_true", help="Overlay original detections in gray")
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--rate", type=float, default=1., help="Playback speed: 1=original, 2=double, 0.5=half")
    parser.add_argument("--reuse-images", type=Path, help="Encode existing PNGs without rendering; requires --mp4")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.range_m) or args.range_m <= 0 or not 128 <= args.image_size <= 8192
            or not math.isfinite(args.trail_seconds) or args.trail_seconds < 0
            or not math.isfinite(args.rate) or args.rate <= 0
            or not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1):
        parser.error("Invalid range, size, trail duration, rate or score threshold")
    if args.reuse_images is not None and (not args.mp4 or args.output_dir is not None):
        parser.error("--reuse-images requires --mp4 and cannot be combined with --output-dir")
    root = args.input_dir.expanduser().resolve()
    report = read_json(root / "report.json")
    if report.get("complete") is not True:
        raise ValueError("Expected a complete tracking benchmark report")
    records = read_jsonl(root / "measurements.jsonl")
    if not records or records[0].get("execution") != "shared_sdk":
        raise ValueError("Expected shared-SDK tracking benchmark metadata")
    expected_algorithm = {"grae_3dmot": "GRAE3DMOT", "centerpoint_grae": "CenterPointGRAE",
                          "bevfusion_det_grae": "BEVFusionDetGRAE"}[algorithm]
    if records[0].get("algorithm") != expected_algorithm:
        raise ValueError(f"Expected {expected_algorithm} benchmark")
    classes = class_table(records[0]["detector_classes"])
    rows = records[1:]
    if not rows or any(row.get("record_type") != "measurement" for row in rows):
        raise ValueError("Expected successful tracking measurements")
    if len({row["frame"] for row in rows}) != len(rows):
        raise ValueError("Duplicate measured frame IDs")
    replay = {row["id"]: row for row in read_jsonl(root / "replay.jsonl") if row.get("record_type") == "frame"}
    selected = set(row["frame"] for row in rows)
    if args.frame:
        if set(args.frame) - selected:
            raise ValueError("--frame contains an unknown measured frame ID")
        selected = set(args.frame)
    ordered = [row for row in rows if row["frame"] in selected]
    if args.mp4:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            parser.error("--mp4 requires FFmpeg with libx264 on PATH")
        durations = video_timeline(ordered, rows, args.rate)
    if args.reuse_images is not None:
        output = args.reuse_images.expanduser().resolve()
        if not output.is_dir():
            raise FileNotFoundError(output)
        filenames = [frame_image_name(i, row["frame"]) for i, row in enumerate(ordered)]
        for filename in filenames:
            if not (output / filename).is_file():
                raise FileNotFoundError(f"Missing PNG {output / filename}; use the original --frame selection")
        video = encode_mp4(ffmpeg, output, filenames, durations, algorithm)
        add_gallery_video(output, video, args.rate)
        print(f"Video: {video}")
        return
    if args.output_dir is None:
        output = Path(tempfile.mkdtemp(prefix="bev-", dir=root))
    else:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    histories, gallery, filenames = {}, [], []
    trail_ns = round(Fraction(str(args.trail_seconds)) * 1_000_000_000)
    previous = -1
    reference = None
    for row in rows:
        stamp = integer(row["timestamp_ns"])
        ref = row["ego_pose"]["reference_frame_id"]
        if stamp <= previous or (reference is not None and ref != reference):
            raise ValueError("Tracking visualization requires one increasing reference sequence")
        previous, reference = stamp, ref
        for item in row["tracks"]:
            validate_object(item)
            tid = integer(item["track_id"], 1, 2**64-1, "track ID")
            center = transform(np.asarray([item["box"][:3]], dtype=float), row["ego_pose"])[0]
            histories.setdefault(tid, deque()).append((stamp, center))
        for tid in list(histories):
            while histories[tid] and stamp - histories[tid][0][0] > trail_ns:
                histories[tid].popleft()
            if not histories[tid]:
                del histories[tid]
        if row["frame"] not in selected:
            continue
        context = replay[row["frame"]]
        points = np.empty((0, 3))
        if context.get("points"):
            fields = context.get("point_fields", DEFAULT_FIELDS.split(","))
            path = resolve_path(root, context["points"])
            if path.suffix == ".bin" and "point_fields" not in context:
                raise ValueError("Replay BIN visualization requires explicit point_fields")
            if (not isinstance(fields, list) or not {"x", "y", "z"}.issubset(fields)
                    or len(set(fields)) != len(fields)):
                raise ValueError("Invalid explicit point_fields")
            points = read_points(path, fields)
            pose = vector(context.get("T_ego_from_point_cloud", [0, 0, 0, 1, 0, 0, 0]), 7,
                          "T_ego_from_point_cloud")
            if abs(math.hypot(*pose[3:]) - 1) > 1e-6:
                raise ValueError("Point-cloud transform requires a unit quaternion")
            points = transform(points, {"translation": pose[:3], "rotation": pose[3:]})
        filename = frame_image_name(len(filenames), row["frame"])
        draw_frame(points, row, classes, histories, args.range_m, args.image_size,
                   args.show_detections, args.score_threshold, output / filename)
        filenames.append(filename)
        title = f"{row['frame']} | {row['track_count']} tracks"
        gallery.append(f'<figure><a href="{filename}"><img loading="lazy" src="{filename}" '
                       f'alt="{escape(title, quote=True)}"></a><figcaption>{escape(title)}</figcaption></figure>')
        print(f"[{len(filenames)}/{len(ordered)}] {filename}", flush=True)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{algorithm} tracking</title><style>'
            'body{background:#161616;color:#eee;font-family:system-ui;margin:24px}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}'
            'figure{margin:0;min-width:0}img{width:100%;height:auto}figcaption{overflow-wrap:anywhere}'
            f'</style><h1>{algorithm} tracking</h1><p>Saved results; capture order; history {args.trail_seconds:g} s.</p>'
            '<main>' + "\n".join(gallery) + '</main></html>')
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Generated {len(filenames)} BEV images. Gallery: {output / 'index.html'}")
    if args.mp4:
        print("Encoding MP4...", flush=True)
        video = encode_mp4(ffmpeg, output, filenames, durations, algorithm)
        add_gallery_video(output, video, args.rate)
        print(f"Video: {video}")
