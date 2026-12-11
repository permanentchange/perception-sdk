"""Rich builder publication contract with simulated engines, no GPU dependency."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import yaml
from bevfusion_det_fixture import manifest
from bevfusion_det_contract import validate_contract
from trt_toolkit.bevfusion_det import build_bundle,source_check

class RichBuilderTest(unittest.TestCase):
    def test_v2_spec_survives_all_variants_and_selected_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.mkdir();contract=manifest()
            for graph in contract['graphs'].values():(source/graph['file']).write_bytes(b'onnx')
            (source/'export.yaml').write_text(yaml.safe_dump(contract))
            args=SimpleNamespace(source=source,output_dir=root/'out',build_policy=None,workspace_mib=1,
                optimization_level=0,deploy_precision='fp32',tolerances=None,warmup=0,iterations=1,
                spconv_probe=None,tensorrt_root=root,cuda_root=root,device=0)
            def fake_build(onnx,folder,*a,**kw):
                folder.mkdir(parents=True);(folder/'model.engine').write_bytes(b'engine')
                g=contract['graphs'][onnx.stem]
                tensors=[dict(name=n,mode='input' if role=='inputs' else 'output',dtype=p['dtype'],
                    shape=p['shape'],format='TensorFormat.LINEAR',location='TensorLocation.DEVICE')
                    for role in ['inputs','outputs'] for n,p in g[role].items()]
                return dict(engine=dict(sha256=hashlib.sha256(b'engine').hexdigest()),contract=dict(tensors=tensors))
            passed=dict(status=dict(built=True,loaded=True,executed=True,numerically_validated=True))
            with patch('trt_toolkit.bevfusion_det.build',side_effect=fake_build) as builds, \
                 patch('trt_toolkit.bevfusion_det.cases_for',return_value=[]), \
                 patch('trt_toolkit.bevfusion_det.validate_engine',return_value=passed), \
                 patch('trt_toolkit.environment.actual_environment',return_value=(None,{})):
                build_bundle(args,None,{})
            self.assertEqual(builds.call_count,6)
            model=yaml.safe_load((root/'out/model.yaml').read_text());validate_contract(model,True)
            self.assertEqual(model['deployment_format_version'],2)
            self.assertEqual(model['model_spec'],contract['model_spec'])
            self.assertEqual(model['source_provenance']['format_version'],2)
            self.assertTrue((root/'out/source/export.yaml').is_file())
            self.assertFalse(model['graphs']['lidar_sparse']['status']['executed'])
            self.assertEqual(source_check(root/'out/source')[0],contract)

if __name__=='__main__':unittest.main()
