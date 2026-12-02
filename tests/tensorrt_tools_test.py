"""CPU tests of offline contracts; these never claim GPU build success."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from trt_toolkit.common import check_inventory, inside, publication, read_yaml, seal
from trt_toolkit.engine import validate_profiles
from trt_toolkit.environment import distribution
from trt_toolkit.validation import metrics


class OfflineContracts(unittest.TestCase):
    def test_static_and_dynamic_profiles(self):
        validate_profiles({'x':[1,3]},[])
        profiles=[dict(x=dict(min=[1,3],opt=[2,3],max=[8,3]))]
        validate_profiles({'x':[-1,3]},profiles)
        for bad in ([],[{}],[dict(x=dict(min=[1],opt=[2],max=[8]))],
                    [dict(x=dict(min=[3,3],opt=[2,3],max=[8,3]))],
                    [dict(x=dict(min=[1,2],opt=[2,3],max=[8,3]))]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                validate_profiles({'x':[-1,3]},bad)

    def test_manifest_and_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'model.yaml').write_text('version: 1\nversion: 2\n')
            with self.assertRaises(ValueError): read_yaml(root/'model.yaml')
            (root/'model.yaml').write_text('version: 1\n')
            seal(root)
            check_inventory(root)
            (root/'extra').write_text('unrecorded')
            with self.assertRaises(ValueError): check_inventory(root)
            seal(root)
            (root/'extra').write_text('tampered')
            with self.assertRaises(ValueError): check_inventory(root)
            with self.assertRaises(ValueError): inside(root,'../outside')

    def test_failure_recovery_and_output_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'asset'
            with self.assertRaises(RuntimeError):
                with publication(output) as stage:
                    (stage/'partial.engine').write_bytes(b'not a model')
                    raise RuntimeError('simulated failure, no GPU claim')
            self.assertFalse(output.exists())
            failed=list(Path(temp).glob('.asset.partial-*'))
            self.assertEqual(len(failed),1)
            self.assertEqual(json.loads((failed[0]/'FAILURE.json').read_text())['status'],'failed_not_published')
            with publication(output) as stage:
                (stage/'complete.txt').write_text('packaging fixture')
            check_inventory(output)
            with self.assertRaises(FileExistsError):
                with publication(output): pass

    def test_wrong_distribution(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'include').mkdir()
            (root/'include/NvInferVersion.h').write_text('\n'.join(
                '#define NV_TENSORRT_%s %d' % item for item in [('MAJOR',8),('MINOR',6),('PATCH',1),('BUILD',6)]))
            with self.assertRaises(ValueError): distribution(root,root)

    def test_numerical_policies(self):
        ref=np.array([1.,2.],np.float32)
        self.assertTrue(metrics(ref,ref,dict(atol=0,rtol=0))['passed'])
        self.assertFalse(metrics(ref+.1,ref,dict(atol=.001,rtol=.001))['passed'])
        self.assertTrue(metrics(ref+.001,ref,dict(mode='norm',relative_l2=.01,max_abs_over_reference_peak=.01))['passed'])
        self.assertFalse(metrics(np.array([1,3],np.int64),np.array([1,2],np.int64),{})['passed'])
        with self.assertRaises(ValueError): metrics(ref.astype('float16'),ref,{})
        failure=metrics(np.array([np.nan,2],np.float32),ref,dict(atol=1e-4,rtol=1e-4))
        self.assertFalse(failure['passed'])
        json.dumps(failure,allow_nan=False)


if __name__=='__main__': unittest.main()
