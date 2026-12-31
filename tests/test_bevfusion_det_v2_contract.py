import copy
import unittest
import tempfile
import json
import subprocess
import sys
from pathlib import Path
import yaml
from PIL import Image
import numpy as np
from bevfusion_det_fixture import manifest,model_spec
from bevfusion_det.bevfusion_det_contract import validate_contract,validate_spec,source_check,read_yaml


class V2ContractTest(unittest.TestCase):
    def test_v2_and_nondefault_parameters(self):
        for deploy in (False,True):validate_contract(manifest(deploy),deploy)
        s=model_spec()
        s.update(norm_mean=[7,8,9],norm_std=[10,11,12],crop_keep=.7,score_threshold=.4)
        validate_spec(s)  # same shapes, different numerical semantics remain explicit

    def test_rejections(self):
        mutations=[lambda m:m.update(format_version=1),lambda m:m.update(architecture='bf1111_det'),
          lambda m:m.pop('model_spec'),lambda m:m['model_spec'].pop('frustum_axes'),
          lambda m:m['model_spec'].update(num_queries=181),
          lambda m:m['model_spec'].update(num_views=2**31),lambda m:m['model_spec'].update(sparse_dense_shape=[1,1,1,6,10]),
          lambda m:m['model_spec'].update(pc_range=[0,0]),lambda m:m['model_spec']['frustum_axes']['x'].append(12),
          lambda m:m['classes'].reverse(),lambda m:m['cameras']['slots'].reverse(),
          lambda m:m['graphs']['camera']['inputs']['images'].update(shape=[2,3,12,8]),
          lambda m:m['query_inputs'].update(features='local_scores')]
        for change in mutations:
            with self.subTest(change=change):
                m=copy.deepcopy(manifest());change(m)
                with self.assertRaises((ValueError,KeyError)):validate_contract(m)
        m=manifest(True);m['deployment_format_version']=1
        with self.assertRaisesRegex(ValueError,'V1'):validate_contract(m,True)

    def test_duplicate_and_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'export.yaml';p.write_text('format_version: 2\nformat_version: 1\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'):read_yaml(p)
            m=manifest();(root/'source').mkdir();source=root/'source'
            for graph in m['graphs'].values():(source/graph['file']).write_bytes(b'onnx')
            (root/'escape.onnx').write_bytes(b'bad');m['graphs']['camera']['file']='../escape.onnx'
            (source/'export.yaml').write_text(yaml.safe_dump(m))
            with self.assertRaisesRegex(ValueError,'Unsafe'):source_check(source)

    def test_prepare_png_disabled_and_safe_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package=root/'package';source=package/'source';case=source/'case';case.mkdir(parents=True)
            m=manifest(True)
            cfg=dict(schema_version=2,kind='bevfusion_det',model={k:v for k,v in m.items() if k!='kind'},runtime=dict(cameras=[dict(id='left',preprocessing=dict(resize=dict(width=12,height=8,interpolation='bilinear'),normalize=dict(mean=[1,2,3],std=[2,4,8])))]))
            (package/'config.yaml').write_text(yaml.safe_dump(cfg))
            cases=[dict(id='test',metadata='case/case.json',tensors='case/tensors.npz',camera_valid_mask=[True,False])]
            (source/'validation').mkdir();(source/'validation/cases.json').write_text(json.dumps(cases))
            Image.new('RGB',(16,9),(12,23,34)).save(case/'original.png');(case/'points.bin').write_bytes(b'points')
            metadata=dict(camera_names=['left','right'],original_sources=[dict(role='points',file='points.bin'),dict(role='camera_0',file='original.png')])
            (case/'case.json').write_text(json.dumps(metadata))
            matrices=np.broadcast_to(np.eye(4),(1,2,4,4));np.savez(case/'tensors.npz',cam2img=matrices,cam2lidar=matrices,lidar2img=matrices)
            tool=Path(__file__).resolve().parents[1]/'tools/bevfusion_det/prepare_cases.py'
            cmd=[sys.executable,str(tool),'--input',str(package),'--config',str(package/'config.yaml'),'--output',str(root/'out')]
            subprocess.run(cmd,check=True,capture_output=True)
            config=yaml.safe_load((root/'out/test.config.yaml').read_text())['runtime'];self.assertEqual(config['disabled_camera_ids'],['right'])
            self.assertEqual(config['point_cloud_frame_id'], 'lidar')
            self.assertEqual(config['T_ego_from_point_cloud'], [0, 0, 0, 1, 0, 0, 0])
            frame=yaml.safe_load((root/'out/test.frame.yaml').read_text());self.assertTrue(frame['images'][0]['file'].endswith('original.png'))
            metadata['original_sources'][1]['file']='../../../escape.png';(root/'escape.png').write_bytes(b'x')
            (case/'case.json').write_text(json.dumps(metadata));cmd[-1]=str(root/'bad')
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)

if __name__=='__main__':unittest.main()
