#!/usr/bin/env python3
"""Build BEVFusionDet TensorRT modules from an ONNX export with reference inputs."""

import argparse
from pathlib import Path
import sys

from tensorrt_model import environment_arguments
from trt_toolkit.environment import actual_environment, launch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    environment_arguments(parser)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--deploy-precision',choices=['fp32','fp16'],default='fp32',
                        help='Both variants are built/tested; selected variant must pass before publication')
    parser.add_argument('--workspace-mib',type=int,default=4096)
    parser.add_argument('--optimization-level',type=int,default=3)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=10)
    parser.add_argument('--tolerances',type=Path,help='Explicit per-module/per-precision thresholds, recorded in validation reports')
    parser.add_argument('--build-policy',type=Path,help='Per-module/per-precision layer constraints; no ONNX edits')
    parser.add_argument('--spconv-probe',type=Path,help='Optional separately built SDK libspconv loading probe')
    args=parser.parse_args()
    from bevfusion_det_contract import source_check
    source_check(args.source)
    if not args._worker:
        return launch(Path(__file__).resolve(),args)
    gpu,environment=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
    from trt_toolkit.bevfusion_det import build_bundle
    build_bundle(args,gpu,environment)
    return 0


if __name__=='__main__':
    sys.exit(main())
