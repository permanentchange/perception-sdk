#!/usr/bin/env python3
"""Build, inspect and numerically validate generic TensorRT 10 Engine assets."""

import argparse
import json
from pathlib import Path
import sys

from trt_toolkit.common import check_inventory, publication, read_yaml, write_json
from trt_toolkit.environment import actual_environment, launch


from cli_common import ArgumentParser, add_input, add_output


def environment_arguments(parser):
    parser.add_argument('--tensorrt-root',required=True,type=Path)
    parser.add_argument('--cuda-root',required=True,type=Path)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--runtime-cache',default='~/.cache/perception-sdk/tensorrt-bindings')


def arguments(argv=None):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    subs=parser.add_subparsers(dest='command',required=True)
    environment=subs.add_parser('environment')
    environment_arguments(environment)
    build=subs.add_parser('build')
    environment_arguments(build)
    add_input(build, required=True, help="ONNX model file")
    add_output(build, required=True, help="New asset directory containing model.engine and reports")
    build.add_argument('--precision',choices=['fp32','fp16'],default='fp32')
    build.add_argument('--profiles',type=Path,help='YAML/JSON list: [{input: {min: [...], opt: [...], max: [...]}}]')
    build.add_argument('--io-types',type=Path,help='YAML/JSON {inputs:{name:dtype},outputs:{name:dtype}}; explicit IO type overrides')
    build.add_argument('--constraints',type=Path,help='YAML/JSON [{pattern: regex, precision: float32|float16}]')
    build.add_argument('--workspace-mib',type=int,default=4096)
    build.add_argument('--optimization-level',type=int,default=3)
    build.add_argument('--timing-cache',type=Path)
    inspect=subs.add_parser('inspect')
    environment_arguments(inspect)
    add_input(inspect, required=True, help="Engine file")
    add_output(inspect, help="New JSON report file; also prints to stdout")
    validate=subs.add_parser('validate')
    environment_arguments(validate)
    add_input(validate, required=True, help="Engine file")
    validate.add_argument('--onnx',type=Path)
    validate.add_argument('--cases',required=True,type=Path,help='YAML/JSON {cases:[{id,inputs:{name:{file,key?}},outputs?:...}],threshold?:...,output_thresholds?:...}')
    add_output(validate, required=True, help="New JSON report file")
    validate.add_argument('--warmup',type=int,default=2)
    validate.add_argument('--iterations','-n',type=int,default=10)
    inventory=subs.add_parser('check-package')
    add_input(inventory, required=True, help="Package directory")
    return parser.parse_args(argv)


def main(argv=None):
    args=arguments(argv)
    if args.command=='check-package':
        print(json.dumps(check_inventory(args.input),indent=2))
        return 0
    if not args._worker:
        return launch(Path(__file__).resolve(),args)
    gpu,env=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
    if args.command=='environment':
        print(json.dumps(env,indent=2))
        return 0
    if args.command=='build':
        from trt_toolkit.engine import build
        with publication(args.output) as stage:
            io=read_yaml(args.io_types) if args.io_types else {}
            report=build(args.input,stage,gpu,env,args.precision,
                read_yaml(args.profiles) if args.profiles else None,io.get('inputs'),io.get('outputs'),
                read_yaml(args.constraints) if args.constraints else None,args.workspace_mib,args.optimization_level,args.timing_cache)
            # Capture libraries loaded lazily by the actual builder as well.
            _,report['environment']=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
            write_json(stage/'build.json',report)
    elif args.command=='inspect':
        from trt_toolkit.engine import Runtime
        report=dict(environment=env,inspection=Runtime(args.input,gpu).metadata)
        if args.output:
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(args.output)
            write_json(args.output,report)
        print(json.dumps(report,indent=2))
    else:
        from trt_toolkit.validation import validate_engine
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        spec=read_yaml(args.cases)
        report=validate_engine(args.input,spec['cases'],gpu,args.onnx,spec.get('threshold'),
                               spec.get('output_thresholds'),args.cases.parent,warmup=args.warmup,iterations=args.iterations)
        report['environment']=env
        write_json(args.output,report)
        print(json.dumps(report,indent=2))
        return 0 if report['status']['numerically_validated'] else 1
    return 0


if __name__=='__main__':
    sys.exit(main())
