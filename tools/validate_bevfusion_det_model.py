#!/usr/bin/env python3
"""Optionally compare BEVFusionDet engines with available export references."""

import argparse
import json
from pathlib import Path
import sys

from tensorrt_model import environment_arguments
from trt_toolkit.common import inside, read_yaml, write_json
from trt_toolkit.environment import actual_environment, launch
from bevfusion_det_contract import validate_contract


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    environment_arguments(parser)
    parser.add_argument('--package',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path,help='New report OUTSIDE deployment directory')
    parser.add_argument('--all-variants',action='store_true',help='Require every FP32/FP16 variant to pass, including variants not selected for deployment')
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=10)
    args=parser.parse_args()
    validate_contract(read_yaml(args.package/'model.yaml'),deployment=True)
    if not args._worker:
        return launch(Path(__file__).resolve(),args)
    package=args.package.resolve(strict=True)
    if args.report.exists() or package in args.report.resolve().parents:
        raise ValueError('Report must be new and outside deployment directory')
    gpu,environment=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
    from trt_toolkit.bevfusion_det import cases_for, source_check, verify_engine_contract
    from trt_toolkit.engine import Runtime
    from trt_toolkit.validation import validate_engine
    manifest=validate_contract(read_yaml(package/'model.yaml'),deployment=True)
    source=inside(package,manifest['source_contract']).parent
    contract,order,sparse,structure=source_check(source)
    results={}
    for name in order:
        choices=manifest['engine_variants'][name] if args.all_variants else {
            manifest['graphs'][name]['precision']:dict(
                file=manifest['graphs'][name]['file'],
                validation=manifest['engine_variants'][name][manifest['graphs'][name]['precision']]['validation'])}
        results[name]={}
        for precision,variant in choices.items():
            path=inside(package,variant['file'])
            metadata=Runtime(path,gpu).metadata
            verify_engine_contract(dict(contract=metadata),contract['graphs'][name])
            recorded=json.loads(inside(package,variant['validation']).read_text())
            policies=recorded['cases'][0]['comparisons']['onnxruntime']
            overrides={key:value['threshold'] for key,value in policies.items()}
            result=validate_engine(path,cases_for(source,contract['graphs'][name]),gpu,
                source/contract['graphs'][name]['file'],output_thresholds=overrides,
                warmup=args.warmup,iterations=args.iterations)
            results[name][precision]=result
    passed=all(value['status']['numerically_validated'] for values in results.values() for value in values.values())
    report=dict(environment=environment,requested_all_variants=args.all_variants,passed=passed,
                modules=results,sparse_structure=structure[sparse],
                original_repeatability=json.loads((source/'validation/reports/original_repeatability.json').read_text()),
                scope='Reloaded Engine modules on fixed packaged inputs; no whole-model external CUDA execution')
    write_json(args.report,report)
    print('Numerical validation passed:',passed,'report:',args.report)
    return 0 if passed else 1


if __name__=='__main__': sys.exit(main())
