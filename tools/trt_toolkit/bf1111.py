"""Consume the immutable BF1111 export execution plan; retain all external ops."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from . import VERSION
from .common import check_inventory, publication, read_yaml, sha256, write_json
from .engine import build
from .validation import validate_engine


def source_check(source):
    check_inventory(source)
    # The explicitly supplied first-stage bundle is trusted input. Reuse its
    # portable, hashed format-specific checker without modifying any file.
    name='_perception_bf1111_source_semantics'
    spec=importlib.util.spec_from_file_location(name,source/'semantics/__init__.py',
                                              submodule_search_locations=[str(source/'semantics')])
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    from importlib import import_module
    checker=import_module(name+'.verify')
    structure=checker.check_bundle(source)
    contract=read_yaml(source/'export.yaml')
    if contract['architecture']!='bf1111_det' or contract['format_version']!=1:
        raise ValueError('Only first-stage BF1111 detection format 1 is supported')
    ordered=[]
    for stage in contract['execution_plan']:
        if stage['backend']=='onnx':
            graph=stage['graph']
            if contract['graphs'][graph]['format']!='onnx' or graph in ordered:
                raise ValueError('Invalid or duplicated ONNX execution stage')
            ordered.append(graph)
    expected={name for name,g in contract['graphs'].items() if g['format']=='onnx'}
    if set(ordered)!=expected or len(ordered)!=3:
        raise ValueError('Expected the three standard ONNX stages from execution_plan')
    sparse=[name for name,g in contract['graphs'].items() if g['format']=='libspconv']
    if len(sparse)!=1:
        raise ValueError('Expected exactly one libspconv asset')
    return contract,ordered,sparse[0],structure


def verify_engine_contract(report,graph):
    for mode,role in (('input','inputs'),('output','outputs')):
        actual={v['name']:v for v in report['contract']['tensors'] if v['mode']==mode}
        if set(actual)!=set(graph[role]):
            raise ValueError('Engine ' + role + ' names disagree with export contract')
        for name,value in actual.items():
            expected=graph[role][name]
            if value['dtype']!=expected['dtype'] or value['shape']!=expected['shape']:
                raise ValueError('Engine changed shape/dtype of ' + name)
            if value['format']!='TensorFormat.LINEAR' or value['location']!='TensorLocation.DEVICE':
                raise ValueError('Unexpected Engine IO format/location: ' + name)


def thresholds(precision,graph):
    if precision=='fp32':
        return dict(mode='allclose',atol=1e-4,rtol=1e-4),{}
    base=dict(mode='norm',relative_l2=.02,max_abs_over_reference_peak=.05)
    outputs={}
    for name in graph['outputs']:
        if name in ('depth_probabilities','local_scores','score'):
            outputs[name]=dict(base,max_abs=.02 if name!='score' else .01)
    return base,outputs


def cases_for(source,graph):
    result=[]
    for case in json.loads((source/'validation/cases.json').read_text()):
        result.append(dict(id=case['id'],**{
            role:{name:dict(file=str(source/case['tensors']),key=value['reference'])
                  for name,value in graph[role].items()} for role in ('inputs','outputs')}))
    return result


def build_bundle(args,gpu,environment):
    source=args.source.resolve(strict=True)
    destination=args.output_dir.resolve()
    if source==destination or source in destination.parents:
        raise ValueError('Deployment output must be outside immutable export input')
    contract,order,sparse,structure=source_check(source)
    initial_inventory=sha256(source/'SHA256SUMS')
    root=Path(__file__).resolve().parents[2]
    policy=read_yaml(args.build_policy) if args.build_policy else {}
    with publication(args.output_dir) as stage:
        (stage/'assets').mkdir()
        # Preserve original ONNX, semantics, references, repeatability and
        # provenance together; all execution paths remain relative after copy.
        shutil.copytree(source,stage/'source')
        deployment=copy.deepcopy(contract)
        deployment['deployment_format_version']=1
        deployment['kind']='bevfusion_det'
        deployment['build_tool_version']=VERSION
        deployment['source_contract']='source/export.yaml'
        deployment['target_environment']=environment
        deployment['engine_variants']={}
        build_reports,validation_reports={},{}
        for name in order:
            graph=contract['graphs'][name]
            source_onnx=source/graph['file']
            build_reports[name],validation_reports[name]={},{}
            for precision in ('fp32','fp16'):
                folder=stage/'reports/modules'/name/precision
                print('BF1111:',name,precision,flush=True)
                report=build(source_onnx,folder,gpu,environment,precision,
                             constraints=policy.get('precision_constraints',{}).get(name,{}).get(precision,[]),
                             workspace_mib=args.workspace_mib,optimization_level=args.optimization_level)
                verify_engine_contract(report,graph)
                tolerance,overrides=thresholds(precision,graph)
                if args.tolerances:
                    custom=read_yaml(args.tolerances).get(name,{}).get(precision,{})
                    tolerance=custom.get('threshold',tolerance)
                    overrides.update(custom.get('outputs',{}))
                result=validate_engine(folder/'model.engine',cases_for(source,graph),gpu,source_onnx,
                    tolerance,overrides,output_dir=folder/'outputs',warmup=args.warmup,iterations=args.iterations)
                write_json(folder/'validation.json',result)
                report['status']=result['status']
                write_json(folder/'build.json',report)
                build_reports[name][precision]=report
                validation_reports[name][precision]=result
                deployment['engine_variants'].setdefault(name,{})[precision]=dict(
                    file=str((folder/'model.engine').relative_to(stage)),sha256=report['engine']['sha256'],
                    status=result['status'],validation=str((folder/'validation.json').relative_to(stage)))
                if precision==args.deploy_precision and not result['status']['numerically_validated']:
                    raise ValueError('Selected deployment precision failed numerical acceptance: ' + name + ' ' + precision)
            selected=stage/'reports/modules'/name/args.deploy_precision/'model.engine'
            asset=stage/'assets'/(name+'.engine')
            shutil.copyfile(selected,asset)
            deployment['graphs'][name].update(file=str(asset.relative_to(stage)),format='tensorrt',
                source_onnx='source/'+graph['file'],source_onnx_sha256=sha256(source_onnx),
                precision=args.deploy_precision,tf32=False,engine_sha256=sha256(asset),
                engine_contract=build_reports[name][args.deploy_precision]['contract'],
                status=validation_reports[name][args.deploy_precision]['status'])
        for entry in deployment['execution_plan']:
            if entry['backend']=='onnx':
                entry['backend']='tensorrt'
        sparse_file=source/contract['graphs'][sparse]['file']
        target=stage/'assets'/sparse_file.name
        shutil.copyfile(sparse_file,target)
        deployment['graphs'][sparse]['file']=str(target.relative_to(stage))
        deployment['graphs'][sparse]['sha256']=sha256(target)
        sparse_report=dict(structure=structure[sparse],
            parser_source='third_party/libspconv/parser/onnx-parser.cpp',
            parser_source_sha256=sha256(root/'third_party/libspconv/parser/onnx-parser.cpp'),
            libspconv_source_commit=(root/'third_party/libspconv/SOURCE_COMMIT').read_text().strip(),
            status=dict(built=False,loaded=False,executed=False,numerically_validated=False),
            note='Preserved original libspconv ONNX; never passed to TensorRT ONNX Parser')
        if args.spconv_probe:
            report_path=stage/'reports/spconv-load.json'
            command=[str(args.spconv_probe.resolve()),str(target),str(report_path),str(args.device)]
            with (stage/'reports/spconv-load.log').open('w') as log:
                process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            sparse_report['probe_command']=command
            sparse_report['probe_exit_code']=process.returncode
            if report_path.is_file():
                sparse_report['probe']=json.loads(report_path.read_text())
                sparse_report['probe']['library_sha256']={p:sha256(p) for p in sparse_report['probe'].get('loaded_libraries',[])}
            sparse_report['status']['loaded']=process.returncode==0
        write_json(stage/'reports/libspconv.json',sparse_report)
        deployment['graphs'][sparse]['status']=sparse_report['status']
        from .environment import actual_environment
        _,environment=actual_environment(args.tensorrt_root,args.cuda_root,args.device)
        deployment['target_environment']=environment
        deployment['validation']=dict(
            report='reports/validation-report.json',
            selected_precision=args.deploy_precision,selected_engines_passed=True,
            all_precision_variants_passed=all(v['status']['numerically_validated'] for module in validation_reports.values() for v in module.values()),
            original_repeatability='source/validation/reports/original_repeatability.json',
            scope='Fixed primary module inputs; isolated TensorRT modules, not full C++ deployment',
            unresolved=['libspconv numerical execution','external CUDA geometry/pooling/depth',
                        'original duplicate-write variability','velocity units','end-to-end mAP'])
        deployment['build_policy']=policy
        (stage/'README.md').write_text(
            '# BF1111 TensorRT deployment assets\n\n'
            'Selected engines and complete external-operation semantics: model.yaml.\n'
            'Selected engines are numerically validated on fixed original primary module inputs.\n'
            'FP32/FP16 variant status is explicit in model.yaml and reports/validation-report.json.\n'
            'A built FP16 variant that fails acceptance is NOT selected for deployment.\n'
            'source/ preserves the immutable first-stage contract, ONNX and original references.\n'
            'libspconv load status is reports/libspconv.json; no sparse numerical forward is claimed.\n'
            'No full C++/CUDA inference, end-to-end mAP or cross-platform Engine compatibility has been established.\n')
        (stage/'model.yaml').write_text(yaml.safe_dump(deployment,sort_keys=False,allow_unicode=True))
        write_json(stage/'reports/build-report.json',build_reports)
        write_json(stage/'reports/validation-report.json',validation_reports)
        # Every referenced source asset was checked before copy and the source
        # is checked again to detect changes concurrent with this build.
        check_inventory(source)
        if sha256(source/'SHA256SUMS')!=initial_inventory:
            raise ValueError('Export source changed during build')
        git=lambda *options:subprocess.check_output(['git','-C',str(root),*options],text=True).strip()
        write_json(stage/'provenance.json',dict(tool_version=VERSION,
            sdk_commit=git('rev-parse','HEAD'),sdk_worktree=git('status','--short'),
            source_export_sha256=sha256(source/'export.yaml'),source_inventory_sha256=initial_inventory,
            source_provenance='source/provenance.json',environment=environment,command=sys.argv,
            tool_sources={str(p.relative_to(root)):sha256(p) for p in list((root/'tools/trt_toolkit').glob('*.py'))+
                [root/'tools/tensorrt_model.py',root/'tools/build_bf1111_model.py',root/'tools/validate_bf1111_model.py']},
            build_policy=policy,
            build_policy_sha256=sha256(args.build_policy) if args.build_policy else None,
            compatibility='Built for the recorded GPU/platform and TensorRT/CUDA libraries; no portability guarantee'))
        print('Selected deployment precision:',args.deploy_precision,flush=True)
