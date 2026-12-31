"""Single-file algorithm configuration IO for offline applications, without SDK inference."""
import copy
import math
from pathlib import Path

import yaml

from recording_data import read_yaml, resolve_path

DETECTORS = ("centerpoint_voxel", "bevfusion_det")
TRACKERS = ("grae_3dmot", "grae_kf")
COMPOSITIONS = {
    detector + "_grae" + ("_kf" if kf else "") + ("_cv_predictor" if cv else ""):
        ("centerpoint_voxel" if detector == "centerpoint" else detector,
         "grae_kf" if kf else "grae_3dmot", cv)
    for detector in ("centerpoint", "bevfusion_det") for kf in (False, True) for cv in (False, True)
}
KINDS = (*DETECTORS, *TRACKERS, "cv_predictor", *COMPOSITIONS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(config, kind=None, template=False, nested=False):
    require(isinstance(config, dict) and type(config.get("schema_version")) is int
            and config["schema_version"] == 2,
            "Expected single-file schema_version 2; migrate explicitly with tools/migrate_config.py")
    actual = config.get("kind")
    require(actual in KINDS and (kind is None or actual == kind), f"Expected {kind or 'known algorithm'} config, got {actual}")
    require(not {"model_config", "model_config_path"} & config.keys(), "External model config references are unsupported")
    if actual in COMPOSITIONS:
        detector, tracker, cv = COMPOSITIONS[actual]
        require(set(config) <= {"schema_version", "kind", "detector", "tracker", "predictor", "tools"}, "Unknown composite config key")
        check(config.get("detector"), detector, template, True)
        check(config.get("tracker"), tracker, template, True)
        require(cv == ("predictor" in config), "Predictor module is required only by predictor compositions")
        if cv:
            check(config["predictor"], "cv_predictor", template, True)
        left, right = config["detector"]["runtime"], config["tracker"]["runtime"]
        require(all(left.get(key, default) == right.get(key, default)
                    for key, default in (("device_id", 0), ("ego_frame_id", "ego"))),
                "Detector/tracker device_id and ego_frame_id must match")
    elif actual == "cv_predictor":
        require(set(config) <= {"schema_version", "kind", "prediction", "tools"}, "Unknown predictor config key")
        require(isinstance(config.get("prediction"), dict), "Expected prediction module")
        require(set(config["prediction"]) <= {"horizon_sec", "rate_hz"}, "Unknown prediction parameter")
    else:
        allowed = {"schema_version", "kind", "model", "runtime", "tools"}
        if actual == "centerpoint_voxel":
            allowed.add("postprocess")
        if actual in TRACKERS:
            allowed.update(("object_classes", "class_mapping", "history", "association", "lifecycle"))
            if actual == "grae_kf":
                allowed.add("kalman")
        require(set(config) <= allowed, f"Unknown {actual} config key")
        require(isinstance(config.get("runtime"), dict), "Expected runtime module")
        runtime = config["runtime"]
        common = {"device_id", "ego_frame_id"}
        allowed_runtime = (common | {"max_points", "max_voxels", "max_points_per_voxel", "topk", "topk_policy", "decode_threshold"}
            if actual == "centerpoint_voxel" else common | {"point_cloud_frame_id", "T_ego_from_point_cloud", "cameras",
                "disabled_camera_ids", "max_time_delta_ns", "score_threshold", "diagnostic_directory"}
            if actual == "bevfusion_det" else common)
        require(set(runtime) <= allowed_runtime, f"Unknown {actual} runtime key")
        require(type(runtime.get("device_id", 0)) is int and runtime.get("device_id", 0) >= 0,
                "runtime.device_id must be a nonnegative integer")
        require(isinstance(runtime.get("ego_frame_id", "ego"), str) and runtime.get("ego_frame_id", "ego"),
                "runtime.ego_frame_id must be nonempty")
        if actual in TRACKERS:
            require(common <= runtime.keys(), "Tracker runtime requires device_id and ego_frame_id")
        if actual == "centerpoint_voxel" and "postprocess" in config:
            require(isinstance(config["postprocess"], dict) and set(config["postprocess"]) <=
                    {"nms", "groups", "class_thresholds", "final_threshold", "self_box", "self_threshold"},
                    "Unknown/invalid CenterPoint postprocess module")
        threshold = (config.get("postprocess", {}).get("final_threshold") if actual == "centerpoint_voxel"
                     else runtime.get("score_threshold") if actual == "bevfusion_det" else None)
        if threshold is not None:
            require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 <= threshold <= 1,
                    "Final score threshold must be finite in [0,1]")
        if not template:
            require(isinstance(config.get("model"), dict) and config["model"], "Expected inline model module")
            if actual == "centerpoint_voxel":
                require(isinstance(config.get("postprocess"), dict), "Expected postprocess module")
            if actual in TRACKERS and not nested:
                require(isinstance(config.get("object_classes"), list) and config["object_classes"], "Standalone tracker requires object_classes")
    tools = config.get("tools", {})
    require(isinstance(tools, dict) and set(tools) <= {"recording"}, "Unknown tools config key")
    recording = tools.get("recording", {})
    require(isinstance(recording, dict) and set(recording) <= {"slot_map", "sensor_map"}, "Unknown tools.recording key")
    require(all(isinstance(value, dict) for value in recording.values()), "Recording mappings must be inline maps")
    return config


def resolve_assets(config, base):
    """Resolve only declared asset paths, never arbitrary strings or calibration values."""
    kind = config["kind"]
    if kind in COMPOSITIONS:
        for module in ("detector", "tracker", "predictor"):
            if module in config:
                resolve_assets(config[module], base)
    elif kind == "centerpoint_voxel":
        for key in ("sparse_onnx", "head_engine"):
            if key in config.get("model", {}):
                config["model"][key] = str(resolve_path(base, config["model"][key]))
    elif kind == "bevfusion_det":
        for graph in config.get("model", {}).get("graphs", {}).values():
            graph["file"] = str(resolve_path(base, graph["file"]))
        diagnostic = config["runtime"].get("diagnostic_directory")
        if diagnostic:
            config["runtime"]["diagnostic_directory"] = str(resolve_path(base, diagnostic))
    elif kind in TRACKERS:
        for key in ("spatial_engine", "temporal_engine"):
            if key in config.get("model", {}):
                config["model"][key] = str(resolve_path(base, config["model"][key]))
    return config


def load_config(path, kind=None, template=False):
    path = Path(path).expanduser().resolve()
    return resolve_assets(check(read_yaml(path), kind, template), path.parent)


def set_score(config, threshold):
    detector = config.get("detector", config)
    if detector["kind"] == "centerpoint_voxel":
        detector["postprocess"]["final_threshold"] = threshold
    elif detector["kind"] == "bevfusion_det":
        detector["runtime"]["score_threshold"] = threshold
    else:
        raise ValueError("Score override requires a detector")


def save_snapshot(output, config):
    snapshot = copy.deepcopy(config)
    detector = snapshot.get("detector", snapshot)
    if detector["kind"] == "bevfusion_det":
        detector["runtime"].pop("diagnostic_directory", None)
    target = Path(output) / "config.yaml"
    with target.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(snapshot, stream, sort_keys=False, allow_unicode=True)
    return target


def bevfusion_model(config):
    """Adapt the inline model to the existing private V2 contract validator."""
    require(config["kind"] == "bevfusion_det", "Expected BEVFusionDet config")
    return dict(config["model"], kind="bevfusion_det")
