#!/usr/bin/env python3
"""Convert Xtreme1 multi-sensor samples into BEVFusionDet demo inputs.

Requires numpy, PyYAML and Pillow. Supports PCD ascii and uncompressed binary.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import read_yaml, validate_contract
from bevfusion_det.migrate_bevfusion_det_runtime import native_camera, choose_preprocessing

SLOTS = tuple(f"camera_image_{i}" for i in range(5))


def read_pcd(path):
    """Read PCD as Float32 interleaved x,y,z,intensity,has_intensity."""
    header = {}
    with path.open("rb") as stream:
        for _ in range(64):
            raw = stream.readline(4097)
            if not raw or len(raw) > 4096:
                raise ValueError(f"Invalid/truncated PCD header: {path}")
            line = raw.decode("ascii").strip().split()
            if not line or line[0].startswith("#"):
                continue
            key, values = line[0], line[1:]
            if key in header:
                raise ValueError(f"Duplicate PCD header field {key}: {path}")
            header[key] = values
            if key == "DATA":
                break
        else:
            raise ValueError(f"Missing PCD DATA line: {path}")
        payload = stream.read()

    def item(key):
        value = header.get(key, [])
        if len(value) != 1:
            raise ValueError(f"Invalid PCD {key}: {path}")
        return value[0]

    mode = item("DATA")
    if mode not in ("ascii", "binary"):
        raise ValueError(f"Unsupported PCD DATA {mode!r}; need ascii/binary: {path}")
    count = int(item("POINTS"))
    if not 0 < count <= 2_000_000 or int(item("WIDTH")) * int(item("HEIGHT")) != count:
        raise ValueError(f"Invalid PCD point count/dimensions: {path}")
    names = header.get("FIELDS", [])
    sizes = header.get("SIZE", [])
    kinds = header.get("TYPE", [])
    counts = header.get("COUNT", ["1"] * len(names))
    if not names or not (len(names) == len(sizes) == len(kinds) == len(counts)):
        raise ValueError(f"Invalid PCD field declaration: {path}")
    if len(set(names)) != len(names) or any(int(c) != 1 for c in counts):
        raise ValueError(f"Duplicate/non-scalar PCD fields: {path}")

    kind_map = {("F", "4"): "<f4", ("F", "8"): "<f8",
                ("U", "1"): "u1", ("U", "2"): "<u2", ("U", "4"): "<u4",
                ("I", "1"): "i1", ("I", "2"): "<i2", ("I", "4"): "<i4"}
    try:
        fields = np.dtype([(name, kind_map[(kind, size)])
                           for name, kind, size in zip(names, kinds, sizes)])
    except KeyError as exc:
        raise ValueError(f"Unsupported PCD scalar {exc}: {path}") from exc
    for axis in ("x", "y", "z"):
        if axis not in names or fields[axis] != np.dtype("<f4"):
            raise ValueError(f"PCD {axis} must be Float32: {path}")
    for name in ("intensity", "has_intensity"):
        if name in names and fields[name] not in (np.dtype("<f4"), np.dtype("u1")):
            raise ValueError(f"Unsupported PCD {name} type: {path}")
    if "has_intensity" in names and "intensity" not in names:
        raise ValueError(f"PCD has_intensity without intensity: {path}")

    if mode == "binary":
        if len(payload) != count * fields.itemsize:
            raise ValueError(f"PCD binary length mismatch: {path}")
        records = np.frombuffer(payload, dtype=fields, count=count)
        get = lambda name: records[name].astype(np.float32)
    else:
        values = np.fromstring(payload.decode("ascii"), sep=" ", dtype=np.float64)
        if values.size != count * len(names):
            raise ValueError(f"PCD ascii length mismatch: {path}")
        values = values.reshape(count, len(names))
        get = lambda name: values[:, names.index(name)].astype(np.float32)

    out = np.zeros((count, 5), dtype="<f4")
    for axis, name in enumerate(("x", "y", "z")):
        out[:, axis] = get(name)
    if "intensity" in names:
        out[:, 3] = get("intensity")
        out[:, 4] = get("has_intensity") if "has_intensity" in names else 1.0
    # Xtreme1 organized clouds may contain NaN XYZ placeholders for missing returns.
    # The SDK requires finite input points. Remove only these invalid records, keeping
    # every remaining point's original order, coordinates, intensity and flag.
    finite_xyz = np.isfinite(out[:, :3]).all(axis=1)
    dropped = int(np.count_nonzero(~finite_xyz))
    if dropped:
        print(f"PCD {path.name}: skipped {dropped}/{count} non-finite XYZ points")
        out = out[finite_xyz].copy()
    if not len(out):
        raise ValueError(f"PCD has no finite XYZ points: {path}")
    if not np.isfinite(out[:, 3]).all():
        raise ValueError(f"PCD has non-finite intensity at valid XYZ points: {path}")
    if not np.logical_or(out[:, 4] == 0, out[:, 4] == 1).all():
        raise ValueError(f"PCD has non-binary has_intensity at valid XYZ points: {path}")
    return out


def calibrations(path, data_root, stamp, slot_map=None):
    cfg = json.loads(path.read_text())
    # Local training exports use a bare list; Xtreme1 exports wrap it in items.
    items = cfg if isinstance(cfg, list) else cfg.get("items", []) if isinstance(cfg, dict) else []
    if len(items) != len(SLOTS):
        raise ValueError(f"Expected five Xtreme1 camera calibration entries: {path}")
    slot_map = slot_map or {name:name for name in SLOTS}
    converted, images = [], []
    by_slot=dict(zip(SLOTS,items))
    for name,dataset_slot in slot_map.items():
        item=by_slot[dataset_slot]
        image = data_root / dataset_slot / f"{stamp}.jpg"
        if not image.is_file():
            raise FileNotFoundError(image)
        with Image.open(image) as picture:
            actual = picture.size
        width, height = int(item["width"]), int(item["height"])
        if actual != (width, height):
            raise ValueError(f"Image/calibration size mismatch for {image}: {actual} vs {(width, height)}")
        intrinsic = item["camera_internal"]
        k = np.eye(4, dtype=np.float32)
        k[0, 0], k[1, 1] = intrinsic["fx"], intrinsic["fy"]
        k[0, 2], k[1, 2] = intrinsic["cx"], intrinsic["cy"]
        external = np.asarray(item["camera_external"], dtype=np.float64)
        if external.size != 16:
            raise ValueError(f"Expected 16 extrinsic values for {name}")
        # Xtreme1 external converts LiDAR to camera optical coordinates.
        lidar2cam = external.reshape(4, 4, order="C" if item.get("rowMajor", False) else "F")
        rotation = lidar2cam[:3, :3]
        if (not np.isfinite(lidar2cam).all() or
                not np.allclose(lidar2cam[3], [0, 0, 0, 1], atol=1e-5) or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or
                abs(np.linalg.det(rotation) - 1) > 1e-3):
            raise ValueError(f"Invalid LiDAR-to-camera transform for {name}")
        lidar2cam = lidar2cam.astype(np.float32)
        cam2lidar = np.linalg.inv(lidar2cam.astype(np.float64)).astype(np.float32)
        lidar2img = (k @ lidar2cam).astype(np.float32)
        converted.append({"id": name, "width": width, "height": height,
                          "cam2img": k.ravel().tolist(),
                          "cam2lidar": cam2lidar.ravel().tolist(),
                          "lidar2img": lidar2img.ravel().tolist()})
        images.append({"id": name, "file": str(image.resolve())})
    return converted, images


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "tests/data/bevfusion",
                        help="Xtreme1 source data (default: repository tests/data/bevfusion)")
    parser.add_argument("--model-config", type=Path, default=Path("test_outputs/bevfusion_det/model.yaml"),
                        help="Model config (default: ./test_outputs/bevfusion_det/model.yaml)")
    parser.add_argument("--preprocess-config", type=Path, help="Runtime camera preprocessing template for new models")
    parser.add_argument("--output-dir", type=Path, default=Path("test_outputs/bevfusion_det/prepared"),
                        help="New directory (default: ./test_outputs/bevfusion_det/prepared)")
    parser.add_argument("--score-threshold", type=float, default=0.3, help="Final detection threshold (default: 0.3)")
    parser.add_argument("--slot-map", type=Path, help="YAML mapping: model slot -> Xtreme1 camera slot")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be finite and in [0,1]")
    if args.device < 0:
        parser.error("--device must be nonnegative")
    root, model, output = args.data_dir.resolve(), args.model_config.resolve(), args.output_dir.resolve()
    if not model.is_file():
        parser.error(f"Model manifest missing: {model}")
    manifest=validate_contract(read_yaml(model), deployment=True)
    template=read_yaml(args.preprocess_config) if args.preprocess_config else None
    model_slots=manifest['model_spec']['camera_slots']
    slot_map=read_yaml(args.slot_map) if args.slot_map else {name:name for name in model_slots}
    if (not isinstance(slot_map,dict) or set(slot_map)!=set(model_slots) or
            len(set(slot_map.values()))!=len(slot_map) or any(name not in SLOTS for name in slot_map.values())):
        parser.error('Model slots require an explicit one-to-one --slot-map to Xtreme1 slots')
    slot_map={name:slot_map[name] for name in model_slots}
    if output.exists():
        parser.error(f"Output directory exists; choose a new one: {output}")
    stamps = sorted(p.stem for p in (root / "lidar_point_cloud_0").glob("*.pcd"))
    if not stamps or any(not s.isdecimal() for s in stamps):
        parser.error("Expected timestamp-named PCD files")
    prepared = []
    shared_calib = None
    for stamp in stamps:
        cloud = read_pcd(root / "lidar_point_cloud_0" / f"{stamp}.pcd")
        camera, images = calibrations(root / "camera_config" / f"{stamp}.json", root, stamp, slot_map)
        if shared_calib is not None and camera != shared_calib:
            raise ValueError("Camera calibration differs across frames; a single runtime instance requires fixed calibration")
        shared_calib = camera
        prepared.append((stamp, cloud, images))
    output.mkdir(parents=True, exist_ok=False)
    (output / "points").mkdir()
    runtime = {"model_config": str(model), "device_id": args.device,
               "point_cloud_frame_id": "lidar", "ego_frame_id": "ego",
               "T_ego_from_point_cloud": [0, 0, 0, 1, 0, 0, 0],
               "max_time_delta_ns": 0, "disabled_camera_ids": [],
               "score_threshold": args.score_threshold,
               "cameras": [native_camera(c,choose_preprocessing(template,c["id"],c["width"],c["height"],manifest["model_spec"])) for c in shared_calib]}
    (output / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False))
    jobs = []
    for stamp, cloud, images in prepared:
        target = output / "points" / f"{stamp}.bin"
        target.write_bytes(cloud.tobytes(order="C"))
        frame_path = output / f"{stamp}.frame.yaml"
        frame_path.write_text(yaml.safe_dump({"timestamp_ns": int(stamp),
                                               "points": f"points/{stamp}.bin",
                                               "images": images}, sort_keys=False))
        jobs.append({"id": stamp, "phase": "xtreme1", "frame": frame_path.name})
        print(f"Prepared {stamp}: {len(cloud)} points, {len(images)} cameras")
    (output / "jobs.yaml").write_text(yaml.safe_dump(jobs, sort_keys=False))
    print(f"Prepared {len(jobs)} frames at {output}; final score threshold {args.score_threshold}")


if __name__ == "__main__":
    main()
