#!/usr/bin/env python3
"""Build GRAE Spatial/Temporal TensorRT Engines with target-device trtexec.

Input: --onnx-dir containing grae_spatial.onnx and grae_temporal.onnx.
Output: a new --output-dir with both .engine files, per-model build logs and
build.json. FP32 or mixed FP16 computation always retains FP32/LINEAR IO.
Requires Python ONNX and a compatible TensorRT 10.3+ trtexec (major 10).
This tool builds assets only; it does not run inference or create tracker YAML.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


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
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise ValueError(f"Output must not exist: {args.output_dir}")
    if not args.onnx_dir.is_dir():
        raise ValueError(f"ONNX directory not found: {args.onnx_dir}")
    for name, values, limit in (("N", args.n_profile, 128), ("M", args.m_profile, 256)):
        if not (values[0] == 1 and values[0] <= values[1] <= values[2] <= limit):
            raise ValueError(f"Invalid {name} profile: require min=1 and 1 <= opt <= max <= {limit}")
    if args.workspace_mib < 1 or not 0 <= args.optimization_level <= 5 or args.device < 0:
        raise ValueError("Require workspace-mib >= 1, optimization-level in [0,5], device >= 0")
    executable = shutil.which(str(Path(args.trtexec).expanduser()))
    if executable is None:
        raise ValueError(f"trtexec not executable: {args.trtexec}; use --trtexec /path/to/trtexec")
    executable = str(Path(executable).resolve())
    profiles = {"N": dict(zip(BOUNDS, args.n_profile)), "M": dict(zip(BOUNDS, args.m_profile))}
    sources = {}
    # Check both graphs before starting either build or creating the output.
    for name, spec in GRAPHS.items():
        path = args.onnx_dir / f"grae_{name}.onnx"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty ONNX: {path}")
        check_onnx(path, spec)
        sources[name] = {"path": str(path), "sha256": sha256(path)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    graphs = {}
    for name, spec in GRAPHS.items():
        engine = args.output_dir / f"grae_{name}.engine"
        log = args.output_dir / f"{name}.build.log"
        command = [executable, f"--onnx={sources[name]['path']}", f"--saveEngine={engine}",
                   "--noTF32", "--skipInference", f"--device={args.device}",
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
              "numerical_validation": "NOT RUN", "trtexec": executable, "device": args.device,
              "precision": args.precision, "tf32": False, "profiles": profiles,
              "workspace_mib": args.workspace_mib, "optimization_level": args.optimization_level,
              "graphs": graphs}
    pending = args.output_dir / "build.json.partial"
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pending.rename(args.output_dir / "build.json")
    print(f"Built both Engines: {args.output_dir / 'build.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx-dir", type=Path, required=True, help="Directory with grae_spatial.onnx and grae_temporal.onnx")
    parser.add_argument("--output-dir", type=Path, required=True, help="New Engine directory; existing paths are refused")
    parser.add_argument("--trtexec", default="trtexec", help="Target TensorRT trtexec executable (default: find on PATH)")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32", help="Internal computation; IO remains FP32/LINEAR")
    parser.add_argument("--n-profile", type=int, nargs=3, default=(1, 64, 128), metavar=("MIN", "OPT", "MAX"))
    parser.add_argument("--m-profile", type=int, nargs=3, default=(1, 48, 256), metavar=("MIN", "OPT", "MAX"))
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--optimization-level", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        args.onnx_dir = args.onnx_dir.expanduser().resolve()
        # Resolve the parent while retaining the final component for symlink rejection.
        output = args.output_dir.expanduser().absolute()
        args.output_dir = output.parent.resolve() / output.name
        build(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
