"""Real GPU build/deserialize/run tests; must be launched with explicit TRT/CUDA."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from tensorrt_model import environment_arguments
from trt_toolkit.common import publication, write_json
from trt_toolkit.environment import actual_environment, launch
from trt_toolkit.engine import Runtime, build
from trt_toolkit.validation import validate_engine


def save_model(path,nodes,inputs,outputs,initializers=()):
    model=H.make_model(H.make_graph(nodes,'generic_gpu_test',inputs,outputs,initializer=initializers),
                       opset_imports=[H.make_opsetid('',13)],ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model,str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    environment_arguments(parser)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    if not args._worker:
        return launch(Path(__file__).resolve(),args)
    gpu,env=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
    with publication(args.output_dir) as stage:
        static=stage/'single.onnx'
        weights=(np.arange(12,dtype=np.float32).reshape(3,4)-4)/8
        save_model(static,[H.make_node('MatMul',['x','w'],['y'])],
            [H.make_tensor_value_info('x',T.FLOAT,[2,3])],[H.make_tensor_value_info('y',T.FLOAT,[2,4])],
            [N.from_array(weights,'w')])
        x=np.arange(6,dtype=np.float32).reshape(2,3)/8
        np.savez(stage/'single.npz',x=x,y=x@weights)
        cases=[dict(id='single',inputs=dict(x=dict(file='single.npz',key='x')),
                    outputs=dict(y=dict(file='single.npz',key='y')))]
        reports={}
        for precision in ('fp32','fp16'):
            path=stage/('single_'+precision)
            build(static,path,gpu,env,precision,optimization_level=1)
            reports['single_'+precision]=validate_engine(path/'model.engine',cases,gpu,static,
                base=stage,warmup=1,iterations=3)
        external=stage/'external.onnx'
        onnx.save_model(onnx.load(str(static)),str(external),save_as_external_data=True,
                        all_tensors_to_one_file=True,location='weights.bin',size_threshold=0)
        external_report=build(external,stage/'external_engine',gpu,env,'fp32',optimization_level=1)
        if 'weights.bin' not in external_report['onnx']['external_data_sha256']:
            raise AssertionError('External weights missing from provenance')
        reports['external_weights']=validate_engine(stage/'external_engine/model.engine',cases,gpu,external,
                                                     base=stage,warmup=1,iterations=3)
        # Explicit IO constraint adaptation, tested independently with exactly
        # representable half inputs rather than feeding wrong types into ORT.
        path=stage/'constrained_io'
        built=build(static,path,gpu,env,'fp16',input_types={'x':'float16'},
                    output_types={'y':'float32'},optimization_level=1)
        runtime=Runtime(path/'model.engine',gpu)
        output,_=runtime.run(dict(x=x.astype(np.float16)),warmup=1,iterations=3)
        np.testing.assert_array_equal(output['y'],x@weights)
        reports['explicit_io_types']=dict(passed=True,contract=built['contract'])
        dynamic=stage/'multi_dynamic.onnx'
        save_model(dynamic,[H.make_node('Add',['x','y'],['sum']),
                            H.make_node('Greater',['x','y'],['greater']),
                            H.make_node('GatherElements',['x','ids'],['gather'],axis=1)],
            [H.make_tensor_value_info('x',T.FLOAT,['B',3]),H.make_tensor_value_info('y',T.FLOAT,['B',3]),
             H.make_tensor_value_info('ids',T.INT64,['B',2])],
            [H.make_tensor_value_info('sum',T.FLOAT,['B',3]),H.make_tensor_value_info('greater',T.BOOL,['B',3]),
             H.make_tensor_value_info('gather',T.FLOAT,['B',2])])
        profiles=[{name:dict(min=[lo,n],opt=[opt,n],max=[hi,n]) for name,n in [('x',3),('y',3),('ids',2)]}
                  for lo,opt,hi in [(1,2,4),(5,6,8)]]
        dynamic_cases=[]
        for profile,batch in [(0,1),(0,2),(0,4),(1,5),(1,6),(1,8)]:
            values=np.arange(batch*3,dtype=np.float32).reshape(batch,3)/8
            other=np.flip(values,axis=1).copy()
            ids=np.tile(np.array([2,0],np.int64),(batch,1))
            file='dynamic_%d.npz' % batch
            np.savez(stage/file,x=values,y=other,ids=ids,sum=values+other,greater=values>other,
                     gather=np.take_along_axis(values,ids,axis=1))
            dynamic_cases.append(dict(id='batch_%d'%batch,profile=profile,
                inputs={n:dict(file=file,key=n) for n in ('x','y','ids')},
                outputs={n:dict(file=file,key=n) for n in ('sum','greater','gather')}))
        for precision in ('fp32','fp16'):
            path=stage/('dynamic_'+precision)
            build(dynamic,path,gpu,env,precision,profiles,optimization_level=1)
            reports['multi_dynamic_'+precision]=validate_engine(path/'model.engine',dynamic_cases,gpu,dynamic,
                base=stage,warmup=1,iterations=3)
        invalid=stage/'invalid.onnx'
        invalid.write_bytes(b'invalid ONNX bytes')
        unsupported=stage/'unsupported.onnx'
        save_model(unsupported,[H.make_node('LpPool',['x'],['y'],kernel_shape=[2,2],p=3)],
            [H.make_tensor_value_info('x',T.FLOAT,[1,1,4,4])],
            [H.make_tensor_value_info('y',T.FLOAT,[1,1,3,3])])
        for name,model,kwargs in [('invalid_onnx',invalid,{}),('unsupported_operator',unsupported,{}),
                                  ('invalid_profile',dynamic,dict(profiles=[dict(x=dict(min=[4,3],opt=[2,3],max=[1,3]))]))]:
            try:
                build(model,stage/name,gpu,env,optimization_level=0,**kwargs)
            except Exception as error:
                reports[name]=dict(rejected=True,reason=str(error))
            else:
                raise AssertionError('Expected rejection: ' + name)
        for name,result in reports.items():
            if 'status' in result and not result['status']['numerically_validated']:
                raise AssertionError('GPU numerical failure: ' + name)
        write_json(stage/'results.json',dict(environment=env,tests=reports,
            status='passed_real_GPU_build_deserialize_execute_validate'))
    return 0


if __name__=='__main__': sys.exit(main())
