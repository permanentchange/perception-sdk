#!/usr/bin/env python3
"""Write a lightweight BEVFusionDet model config for existing inference assets."""
import argparse
import os
from pathlib import Path

import yaml
from bevfusion_det_contract import read_yaml, validate_contract, query_connections


def convert(source, output):
    source, output = source.resolve(), output.resolve()
    model = validate_contract(read_yaml(source), deployment=True)
    result = dict(kind="bevfusion_det", deployment_format_version=2, graphs={},
                  model_spec=model['model_spec'], source_provenance=model.get('source_provenance', {}))
    for name in ("camera", "bev_features", "query_decoder", "lidar_sparse"):
        old = model["graphs"][name]
        asset = (source.parent / old["file"]).resolve()
        graph = dict(file=os.path.relpath(asset, output.parent), format=old["format"])
        if name != "lidar_sparse":
            for direction in ("inputs", "outputs"):
                graph[direction] = {key: dict(dtype=spec["dtype"], shape=spec["shape"])
                                    for key, spec in old[direction].items()}
        result["graphs"][name] = graph
    result['query_inputs'] = query_connections(model)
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
