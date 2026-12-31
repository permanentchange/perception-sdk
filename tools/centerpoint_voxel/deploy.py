#!/usr/bin/env python3
"""Convert a v8.0 CenterPoint model directory into an independent SDK package."""
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

try:
    import yaml
except ImportError:
    sys.exit("Model conversion requires PyYAML (Ubuntu: sudo apt install python3-yaml)")


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cli_common import ArgumentParser, add_input, add_output, add_config
from algorithm_config import load_config, check


class UniqueLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"invalid or duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def keys(value, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError("expected YAML mapping")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"missing keys: {sorted(missing)}; unsupported keys: {sorted(unknown)}")


def integer(value, minimum=1, maximum=2**31-1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid integer: {value!r}")
    return value


def scalar(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.4028234e38:
        raise ValueError(f"invalid finite float32 value: {value!r}")
    return value


def array(value, size, check):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"expected a list of {size} values")
    return [check(x) for x in value]


def probability(value):
    value = scalar(value)
    if not 0 <= value <= 1:
        raise ValueError(f"invalid threshold: {value!r}")
    return value


def names(value):
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value) or len(set(value)) != len(value):
        raise ValueError("expected nonempty unique class names")
    return value


def partition(groups, count):
    if not isinstance(groups, list) or not groups or any(not isinstance(g, list) or not g for g in groups):
        raise ValueError("expected nonempty class groups")
    ids = [integer(x, 0, count-1) for g in groups for x in g]
    if sorted(ids) != list(range(count)):
        raise ValueError("class groups must partition all model labels exactly once")


def convert(source, transform):
    keys(source, ("version", "model", "runtime", "postprocess"), ("file_list",))
    if source["version"] != "v8.0":
        raise ValueError("only the verified v8.0 CenterPoint export contract is supported")
    m, r, p = (source[k] for k in ("model", "runtime", "postprocess"))
    fixed = {"runtime_backend": "centerpoint_voxel", "scn_onnx_path": "centerpoint.scn.onnx",
             "head_engine_path": "rpn_centerhead.engine", "decode_mode": "centerpoint_mmdeploy",
             "yaw_encoding": "sin_cos", "num_point_features": 5, "bbox_code_size": 9,
             "has_velocity": True}
    keys(m, tuple(fixed) + ("point_cloud_range", "post_center_range", "voxel_size", "sparse_shape",
                            "out_size_factor", "norm_bbox", "label_names", "task_num_classes", "task_label_ids"))
    for key, expected in fixed.items():
        if type(m[key]) is not type(expected) or m[key] != expected:
            raise ValueError(f"unsupported model.{key}: {m[key]!r}")
    if type(m["norm_bbox"]) is not bool:
        raise ValueError("model.norm_bbox must be boolean")
    keys(r, ("max_points", "max_voxels", "max_points_per_voxel", "bbox_max_num", "score_threshold", "frame_num"), ("min_voxels",))
    if integer(r["frame_num"]) != 1:
        raise ValueError("only single-frame input is supported")
    keys(p, ("nms_type", "nms_label_groups", "self_car_box", "self_car_nms_thresh", "final_score_threshold",
             "label_score_thresh", "label_mapping", "mapped_label_names"), ("nms_thresh", "nms_pre_maxsize", "nms_post_maxsize"))
    if p["nms_type"] not in ("iou_bev", "iou_min_bev"):
        raise ValueError("unsupported NMS metric")
    bounds = array(m["point_cloud_range"], 6, scalar)
    post_bounds = array(m["post_center_range"], 6, scalar)
    voxel = array(m["voxel_size"], 3, scalar)
    shape = array(m["sparse_shape"], 3, integer)
    grid = []
    for axis in range(3):
        if bounds[axis] >= bounds[axis+3] or post_bounds[axis] > post_bounds[axis+3] or voxel[axis] <= 0:
            raise ValueError("invalid range or voxel size")
        n = (bounds[axis+3]-bounds[axis])/voxel[axis]
        if not 1 <= n <= shape[2-axis] + 1e-3 or abs(n-round(n)) > 1e-3:
            raise ValueError("range/voxel_size/sparse_shape disagree")
        grid.append(round(n))
    if math.prod(grid) >= 2**32-1:
        raise ValueError("voxel grid exceeds hash capacity")
    labels, public = names(m["label_names"]), names(p["mapped_label_names"])
    count = len(labels)
    task_ids = m["task_label_ids"]
    partition(task_ids, count)
    if array(m["task_num_classes"], len(task_ids), integer) != [len(g) for g in task_ids]:
        raise ValueError("task_num_classes does not match task_label_ids")
    groups = []
    if not isinstance(p["nms_label_groups"], list):
        raise ValueError("nms_label_groups must be a list")
    for g in p["nms_label_groups"]:
        keys(g, ("labels", "nms_thresh", "nms_pre_maxsize", "nms_post_maxsize"))
        groups.append({"labels": g["labels"], "threshold": probability(g["nms_thresh"]),
                       "pre_max": integer(g["nms_pre_maxsize"]), "post_max": integer(g["nms_post_maxsize"])})
    partition([g["labels"] for g in groups], count)
    max_points = integer(r["max_points"], 1, (2**31-1)//4)
    self_box = array(p["self_car_box"], 7, scalar)
    if min(self_box[3:6]) <= 0:
        raise ValueError("self_car_box dimensions must be positive")
    roles = ("reg", "height", "dim", "rot", "vel", "hm")
    return {
        "schema_version": 1, "kind": "centerpoint_voxel",
        "model": {"sparse_onnx": "assets/centerpoint.scn.onnx", "head_engine": "assets/rpn_centerhead.engine",
                  "head_input": "input", "features": [{"name": x} for x in ("x", "y", "z", "intensity", "has_intensity")],
                  "range": bounds, "post_range": post_bounds, "voxel_size": voxel, "sparse_shape": shape,
                  "model_to_ego": array(transform, 4, scalar), "stride": integer(m["out_size_factor"]),
                  "log_dimensions": m["norm_bbox"], "has_velocity": True, "velocity_semantics": "unavailable",
                  "model_labels": labels, "public_classes": [{"id": i, "name": name} for i, name in enumerate(public)],
                  "label_mapping": array(p["label_mapping"], count, lambda x: integer(x, 0, len(public)-1)),
                  "tasks": [{"labels": ids, "tensors": [f"{role}_{i}" for role in roles]} for i, ids in enumerate(task_ids)]},
        "runtime": {"max_points": max_points, "max_voxels": integer(r["max_voxels"], 1, max_points),
                    "max_points_per_voxel": integer(r["max_points_per_voxel"]), "topk": integer(r["bbox_max_num"]),
                    "topk_policy": "filter_then_topk", "decode_threshold": probability(r["score_threshold"])},
        "postprocess": {"nms": p["nms_type"], "groups": groups,
                        "class_thresholds": array(p["label_score_thresh"], count, probability),
                        "final_threshold": probability(p["final_score_threshold"]), "self_box": self_box,
                        "self_threshold": probability(p["self_car_nms_thresh"])}}


def find_trtexec(explicit):
    candidate = explicit or "trtexec"
    executable = shutil.which(candidate)
    if not executable:
        raise ValueError("trtexec not found; specify --trtexec /path/to/trtexec")
    return str(Path(executable).resolve())


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_package(source, output, transform, config, device=None, trtexec=None):
    source = source.resolve(strict=True)
    if output.exists() or output.is_symlink():
        raise ValueError("output must not exist; choose a fresh model directory")
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("output must be outside the source model directory")
    manifest = convert(yaml.load((source/"model.yaml").read_text(encoding="utf-8"), Loader=UniqueLoader), transform)
    check(config, "centerpoint_voxel", template=True)
    manifest["schema_version"] = 2
    for key, value in config.get("model", {}).items():
        if key not in ("sparse_onnx", "head_engine", "model_to_ego") and manifest["model"].get(key) != value:
            raise ValueError(f"Template conflicts with source model contract: {key}")
    manifest["runtime"].update(config["runtime"])
    manifest["postprocess"].update(config.get("postprocess", {}))
    if "tools" in config:
        manifest["tools"] = config["tools"]
    device = config["runtime"].get("device_id", 0) if device is None else device
    manifest["runtime"]["device_id"] = device
    manifest["runtime"].setdefault("ego_frame_id", "ego")
    check(manifest, "centerpoint_voxel")
    inputs = [source/name for name in ("centerpoint.scn.onnx", "rpn_centerhead.onnx")]
    for path in inputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty ONNX: {path}")
    executable = find_trtexec(trtexec)
    device = integer(device, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".centerpoint-convert-", dir=output.parent) as temp:
        stage = Path(temp)/"package"
        assets = stage/"assets"
        assets.mkdir(parents=True)
        for path in inputs:
            shutil.copyfile(path, assets/path.name)
        engine = assets/"rpn_centerhead.engine"
        print("Building local TensorRT Engine (FP16 input / FP32 outputs)...", flush=True)
        cmd = [executable, f"--onnx={assets/'rpn_centerhead.onnx'}", f"--saveEngine={engine}",
               "--fp16", "--inputIOFormats=fp16:chw", "--outputIOFormats=fp32:chw",
               "--profilingVerbosity=detailed", "--skipInference", f"--device={device}"]
        with (stage/"engine-build.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                if process.wait() != 0:
                    raise ValueError("trtexec failed; no output package published")
        if not engine.is_file() or engine.stat().st_size == 0:
            raise ValueError("trtexec did not produce a nonempty Engine")
        write_yaml(stage/"config.yaml", manifest)
        paths = sorted(assets.iterdir()) + [stage/"config.yaml"]
        (stage/"SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(stage)}\n" for p in paths), encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError("output appeared during conversion; refusing to overwrite")
        stage.rename(output)
    return output


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_input(parser, required=True, help="Existing v8.0 model directory (read-only)")
    add_output(parser, required=True, help="New, nonexistent SDK model package directory")
    add_config(parser, required=True, help="Schema-2 target config template; source model fields are generated")
    coordinates = parser.add_mutually_exclusive_group(required=True)
    coordinates.add_argument("--assume-ego", action="store_true", help="confirm the model frame is already Ego")
    coordinates.add_argument("--model-to-ego", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"), help="explicit model-to-Ego translation (m) and yaw (rad)")
    parser.add_argument("--device", type=int, help="logical CUDA device for Engine build and deployment")
    parser.add_argument("--trtexec", default="trtexec", help="target-device TensorRT trtexec executable")
    args = parser.parse_args(argv)
    try:
        result = build_package(args.input, args.output, [0, 0, 0, 0] if args.assume_ego else args.model_to_ego, load_config(args.config, "centerpoint_voxel", template=True), args.device, args.trtexec)
    except (OSError, ValueError, TypeError, OverflowError, yaml.YAMLError) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1
    print("Package:", result)
    print("SDK deployment:", result/"config.yaml")
    print("Velocity unavailable; grouped score-priority NMS and capacity rules follow the SDK. Run a real inference smoke test before deployment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
