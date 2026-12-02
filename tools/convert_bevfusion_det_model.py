#!/usr/bin/env python3
"""Write a lightweight BEVFusionDet model config for existing inference assets."""
import argparse
import os
from pathlib import Path

import yaml


def convert(source, output):
    source, output = source.resolve(), output.resolve()
    model = yaml.safe_load(source.read_text())
    if model["kind"] != "bevfusion_det" or model["deployment_format_version"] != 1:
        raise ValueError("Expected BEVFusionDet deployment format 1")
    result = dict(kind="bevfusion_det", deployment_format_version=1, graphs={})
    for name in ("camera", "bev_features", "query_decoder", "lidar_sparse"):
        old = model["graphs"][name]
        asset = (source.parent / old["file"]).resolve()
        graph = dict(file=os.path.relpath(asset, output.parent), format=old["format"])
        if name != "lidar_sparse":
            for direction in ("inputs", "outputs"):
                graph[direction] = {key: dict(dtype=spec["dtype"], shape=spec["shape"])
                                    for key, spec in old[direction].items()}
        result["graphs"][name] = graph
    if "query_inputs" in model:
        result["query_inputs"] = model["query_inputs"]
    else:
        decoder = next(stage for stage in model["execution_plan"] if stage["id"] == "query_decoder")
        connections = {}
        for target, value in decoder["inputs"].items():
            if target == "query_ids":
                continue
            if not value.startswith("bev_features."):
                raise ValueError(f"Unsupported query connection: {target}")
            connections[target] = value[len("bev_features."):]
        result["query_inputs"] = connections
    result["cameras"] = {"slots": model["cameras"]["slots"]}
    result["classes"] = [{"id": item["id"], "name": item["name"]} for item in model["classes"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        yaml.safe_dump(result, stream, sort_keys=False, allow_unicode=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True, help="Existing model.yaml")
    parser.add_argument("--output", type=Path, default=Path("test_outputs/bevfusion_det/model.yaml"))
    args = parser.parse_args()
    try:
        print(convert(args.model_config, args.output))
    except (OSError, ValueError, KeyError, StopIteration, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
