#!/usr/bin/env python3
"""Explicitly migrate/assemble one algorithm config; never modify source assets.

-c supplies a current legacy config or a schema-2 leaf config. Composite targets
also take --tracker and optionally --predictor during migration only. All asset
paths are resolved against their original owners and written as absolute paths.
"""
import copy
from pathlib import Path

import yaml

from algorithm_config import (COMPOSITIONS, KINDS, check, load_config, resolve_assets)
from cli_common import ArgumentParser, add_config, add_output
from recording_data import read_yaml, resolve_path


def migrate_leaf(path, kind):
    path = Path(path).expanduser().resolve()
    source = read_yaml(path)
    if not isinstance(source, dict):
        raise ValueError("Expected a configuration mapping")
    if source.get("schema_version") == 2:
        return load_config(path, kind)
    if kind == "centerpoint_voxel":
        model_path = resolve_path(path.parent, source["model_config_path"]) if "model_config_path" in source else path
        model = copy.deepcopy(read_yaml(model_path))
        if model.get("schema_version") != 1 or model.get("kind") != kind:
            raise ValueError("Expected an SDK CenterPoint schema-1 model; training exports must use deploy.py")
        result = dict(model, schema_version=2)
        result["runtime"].update(device_id=source.get("device_id", 0), ego_frame_id=source.get("ego_frame_id", "ego"))
        if "score_threshold" in source:
            result["postprocess"]["final_threshold"] = source["score_threshold"]
        resolve_assets(result, model_path.parent)
    elif kind == "bevfusion_det":
        from bevfusion_det.migrate import migrate
        from bevfusion_det.bevfusion_det_contract import validate_contract, query_connections
        model_path = resolve_path(path.parent, source["model_config"])
        model = copy.deepcopy(validate_contract(read_yaml(model_path), deployment=True))
        runtime = migrate(copy.deepcopy(source), model["model_spec"])
        runtime.pop("model_config", None)
        if runtime.get("diagnostic_directory"):
            runtime["diagnostic_directory"] = str(resolve_path(path.parent, runtime["diagnostic_directory"]))
        graphs = {}
        for name, graph in model["graphs"].items():
            graphs[name] = {key: graph[key] for key in ("file", "format")}
            if name != "lidar_sparse":
                for role in ("inputs", "outputs"):
                    graphs[name][role] = {name: {key: port[key] for key in ("dtype", "shape")}
                                          for name, port in graph[role].items()}
        contract = {key: model[key] for key in ("deployment_format_version", "model_spec", "classes", "cameras")}
        contract.update(graphs=graphs, query_inputs=query_connections(model))
        if "source_provenance" in model:
            contract["source_provenance"] = model["source_provenance"]
        result = dict(schema_version=2, kind=kind, model=contract, runtime=runtime)
        resolve_assets(result, model_path.parent)
    elif kind in ("grae_3dmot", "grae_kf"):
        result = copy.deepcopy(source)
        if result.get("kind") != kind or result.get("schema_version") != 1:
            raise ValueError(f"Expected {kind} schema-1 config")
        model_path = path
        if "model_config" in result:
            model_path = resolve_path(path.parent, result.pop("model_config"))
            model = copy.deepcopy(read_yaml(model_path))
            model.pop("schema_version", None)
            model.pop("kind", None)
            result["model"] = model
        result["schema_version"] = 2
        result["runtime"] = {key: result.pop(key) for key in ("device_id", "ego_frame_id")}
        resolve_assets(result, model_path.parent)
    elif kind == "cv_predictor":
        if source.get("kind") != kind or source.get("schema_version") != 1:
            raise ValueError("Expected cv_predictor schema-1 config")
        result = dict(schema_version=2, kind=kind, prediction={
            "horizon_sec": source.get("horizon_sec", 6.0), "rate_hz": source.get("rate_hz", 10.0)})
    else:
        raise ValueError(f"Not a leaf algorithm: {kind}")
    return check(result, kind)


def migrate_config(kind, source, tracker=None, predictor=None, slot_map=None, sensor_map=None):
    if kind in COMPOSITIONS:
        # An existing complete config needs no component file arguments.
        current = read_yaml(source)
        if not isinstance(current, dict):
            raise ValueError("Expected a configuration mapping")
        if current.get("schema_version") == 2 and current.get("kind") == kind:
            if tracker or predictor:
                raise ValueError("Do not combine complete composite config and component arguments")
            result = load_config(source, kind)
        else:
            detector_kind, tracker_kind, cv = COMPOSITIONS[kind]
            if not tracker or (predictor and not cv):
                raise ValueError("Composite migration requires --tracker; --predictor is only valid for CV compositions")
            detector = migrate_leaf(source, detector_kind)
            tracking = migrate_leaf(tracker, tracker_kind)
            tracking.pop("object_classes", None)
            result = dict(schema_version=2, kind=kind, detector=detector, tracker=tracking)
            if "tools" in detector:
                result["tools"] = detector.pop("tools")
            if cv:
                result["predictor"] = (migrate_leaf(predictor, "cv_predictor") if predictor else
                    dict(schema_version=2, kind="cv_predictor", prediction=dict(horizon_sec=6.0, rate_hz=10.0)))
    else:
        if tracker or predictor:
            raise ValueError("Component arguments require a composite target kind")
        result = migrate_leaf(source, kind)
    if slot_map or sensor_map:
        detector = result.get("detector", result)
        if detector["kind"] != "bevfusion_det":
            raise ValueError("Recording maps apply only to BEVFusionDet")
        maps = result.setdefault("tools", {}).setdefault("recording", {})
        for key, value in (("slot_map", slot_map), ("sensor_map", sensor_map)):
            if value:
                maps[key] = read_yaml(Path(value).expanduser())
    return check(result, kind)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=KINDS)
    add_config(parser, required=True, help="Old primary config, or a schema-2 config to assemble")
    add_output(parser, required=True, help="New single YAML file")
    parser.add_argument("--tracker", type=Path, help="Migration-only tracker config input")
    parser.add_argument("--predictor", type=Path, help="Migration-only predictor config input; omitted CV uses 6 s / 10 Hz")
    parser.add_argument("--slot-map", type=Path, help="Migration-only mapping file to inline")
    parser.add_argument("--sensor-map", type=Path, help="Migration-only mapping file to inline")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Output must not exist: {args.output}")
        result = migrate_config(args.kind, args.config, args.tracker, args.predictor, args.slot_map, args.sensor_map)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(result, stream, sort_keys=False, allow_unicode=True)
        print(args.output)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
