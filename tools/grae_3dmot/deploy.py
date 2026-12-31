#!/usr/bin/env python3
"""Build GRAE Spatial/Temporal TensorRT Engines with target-device trtexec.

Input: --input containing grae_spatial.onnx and grae_temporal.onnx.
Output: a new --output with both .engine files, per-model build logs and
build.json. FP32 or mixed FP16 computation always retains FP32/LINEAR IO.
Requires Python ONNX and a compatible TensorRT 10.3+ trtexec (major 10).
This tool writes both Engines and the complete config.yaml; it does not run inference.
"""
import argparse
import hashlib
import json
import copy
import yaml
from pathlib import Path
import shutil
import subprocess
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cli_common import ArgumentParser, add_input, add_output, add_config, output_path
from algorithm_config import load_config


BOUNDS = ("min", "opt", "max")
GRAPHS = {
    "spatial": {
        "inputs": {"coordinate_info": ["N", 18], "spatial_info": ["N", "N", 19],
                   "spatial_dist": ["N", "N"]},
        "outputs": {"instance_feature": ["N", 128]},
    },
    "temporal": {
        "inputs": {"instance_feature": ["N", 128], "temporal_info": ["N", "M", 12],
                   "temporal_dist": ["M", "N"], "tracked_feature": ["M", 128]},
        "outputs": {"motion_feature": ["N", 128], "affinity_logits": ["N", "M"]},
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_onnx(path, spec):
    # Keep --help independent of optional deployment dependencies.
    import onnx
    try:
        onnx.checker.check_model(str(path))
        model = onnx.load(str(path), load_external_data=False)
    except Exception as exc:
        raise ValueError(f"Cannot check ONNX {path}: {exc}") from exc
    symbols = {}
    for role, tensors in (("inputs", model.graph.input), ("outputs", model.graph.output)):
        names = [tensor.name for tensor in tensors]
        if len(names) != len(spec[role]) or set(names) != set(spec[role]):
            raise ValueError(f"{path.name}: expected {role} {list(spec[role])}, got {names}")
        for tensor in tensors:
            if not tensor.type.HasField("tensor_type") or tensor.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise ValueError(f"{path.name}/{tensor.name}: expected FP32 tensor")
            shape = tensor.type.tensor_type.shape.dim
            expected = spec[role][tensor.name]
            if len(shape) != len(expected):
                raise ValueError(f"{path.name}/{tensor.name}: expected rank {len(expected)}")
            for actual, dimension in zip(shape, expected):
                known = actual.HasField("dim_value") and actual.dim_value >= 0
                if isinstance(dimension, int):
                    # Exporters can leave output widths unresolved. TensorRT and
                    # SDK loading resolve/check them; fixed input widths must be known.
                    if (known and actual.dim_value != dimension) or (not known and role == "inputs"):
                        raise ValueError(f"{path.name}/{tensor.name}: expected fixed dimension {dimension}")
                else:
                    if known:
                        raise ValueError(f"{path.name}/{tensor.name}: expected dynamic {dimension} axis")
                    if actual.dim_param:
                        previous = symbols.setdefault(actual.dim_param, dimension)
                        if previous != dimension:
                            raise ValueError(f"{path.name}/{tensor.name}: N/M axes share conflicting symbol {actual.dim_param}")


def shapes(inputs, profiles, bound):
    return ",".join(name + ":" + "x".join(str(profiles[d][bound] if isinstance(d, str) else d)
                                          for d in shape)
                    for name, shape in inputs.items())


def build(args):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f"Output must not exist: {args.output}")
    if not args.input.is_dir():
        raise ValueError(f"ONNX directory not found: {args.input}")
    config = load_config(args.config)
    if config["kind"] not in ("grae_3dmot", "grae_kf"):
        raise ValueError("GRAE deploy requires a grae_3dmot or grae_kf config")
    model = config["model"]
    if (model.get("feature_dimension") != 128 or model.get("classes") !=
            ["car", "pedestrian", "bicycle", "bus", "motorcycle", "trailer", "truck"]):
        raise ValueError("GRAE config must declare the fixed feature dimension and seven-class order")
    profiles = model["profiles"]
    device = config["runtime"].get("device_id", 0) if args.device is None else args.device
    config["runtime"]["device_id"] = device
    for name, values, limit in (("N", [profiles["N"][key] for key in BOUNDS], 128),
                                ("M", [profiles["M"][key] for key in BOUNDS], 256)):
        if not (values[0] == 1 and values[0] <= values[1] <= values[2] <= limit):
            raise ValueError(f"Invalid {name} profile: require min=1 and 1 <= opt <= max <= {limit}")
    if args.workspace_mib < 1 or not 0 <= args.optimization_level <= 5 or device < 0:
        raise ValueError("Require workspace-mib >= 1, optimization-level in [0,5], device >= 0")
    executable = shutil.which(str(Path(args.trtexec).expanduser()))
    if executable is None:
        raise ValueError(f"trtexec not executable: {args.trtexec}; use --trtexec /path/to/trtexec")
    executable = str(Path(executable).resolve())
    sources = {}
    # Check both graphs before starting either build or creating the output.
    for name, spec in GRAPHS.items():
        path = args.input / f"grae_{name}.onnx"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty ONNX: {path}")
        check_onnx(path, spec)
        sources[name] = {"path": str(path), "sha256": sha256(path)}
    args.output.mkdir(parents=True, exist_ok=False)
    graphs = {}
    for name, spec in GRAPHS.items():
        engine = args.output / f"grae_{name}.engine"
        log = args.output / f"{name}.build.log"
        command = [executable, f"--onnx={sources[name]['path']}", f"--saveEngine={engine}",
                   "--noTF32", "--skipInference", f"--device={device}",
                   f"--memPoolSize=workspace:{args.workspace_mib}",
                   f"--builderOptimizationLevel={args.optimization_level}",
                   "--inputIOFormats=" + ",".join("fp32:chw" for _ in spec["inputs"]),
                   "--outputIOFormats=" + ",".join("fp32:chw" for _ in spec["outputs"])]
        for bound in BOUNDS:
            command.append(f"--{bound}Shapes=" + shapes(spec["inputs"], profiles, bound))
        if args.precision == "fp16":
            command.append("--fp16")
        print(f"Building {name} ({args.precision}); log: {log}", flush=True)
        with log.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(command) + "\n")
            stream.flush()
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not engine.is_file() or engine.stat().st_size == 0:
            raise RuntimeError(f"{name} Engine build failed (exit {result.returncode}); see {log}")
        graphs[name] = {"source": sources[name], "engine": engine.name, "sha256": sha256(engine),
                        "bytes": engine.stat().st_size, "log": log.name, "command": command,
                        "returncode": result.returncode,
                        **{role: {key: {"dtype": "float32", "format": "linear", "shape": shape}
                                  for key, shape in spec[role].items()}
                           for role in ("inputs", "outputs")}}
    report = {"schema_version": 1, "kind": "grae_tensorrt_build", "status": "BUILT",
              "numerical_validation": "NOT RUN", "trtexec": executable, "device": device,
              "precision": args.precision, "tf32": False, "profiles": profiles,
              "workspace_mib": args.workspace_mib, "optimization_level": args.optimization_level,
              "graphs": graphs}
    deployed = copy.deepcopy(config)
    for name in GRAPHS:
        deployed["model"][name + "_engine"] = f"grae_{name}.engine"
    with (args.output / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(deployed, stream, sort_keys=False)
    pending = args.output / "build.json.partial"
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pending.rename(args.output / "build.json")
    print(f"Built both Engines: {args.output / 'build.json'}", flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input(parser, required=True, help="Directory with grae_spatial.onnx and grae_temporal.onnx")
    add_output(parser, required=True, help="New Engine directory; existing paths are refused")
    add_config(parser, required=True, help="Complete GRAE/GRAEKF config; N/M profiles come from model.profiles")
    parser.add_argument("--trtexec", default="trtexec", help="Target TensorRT trtexec executable (default: find on PATH)")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32", help="Internal computation; IO remains FP32/LINEAR")
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--optimization-level", type=int, default=3)
    parser.add_argument("--device", type=int)
    args = parser.parse_args(argv)
    try:
        args.input = args.input.expanduser().resolve()
        args.output = output_path(args.output)
        build(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
