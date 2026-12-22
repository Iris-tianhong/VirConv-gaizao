"""Validate driver symbol selection without initializing a real CUDA driver."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .run_numba_cuda_compat import main, patch_driver


class CudaCompatTests(unittest.TestCase):
    def fixture(self, initialized=False):
        class Driver:
            def __init__(self):
                self.is_initialized = initialized
                self.lib = SimpleNamespace(cuCtxGetDevice=object(), cuCtxGetDevice_v2=object(),
                    cuCtxSynchronize=object(), cuCtxSynchronize_v2=object())
                self.requests = []
            def _find_api(self, name):
                self.requests.append(name)
                return 'original:'+name
        return SimpleNamespace(Driver=Driver, driver=Driver(), USE_NV_BINDING=False)

    def test_only_two_symbols_use_unversioned_abi_and_patch_is_idempotent(self):
        module = self.fixture()
        patch_driver(module)
        instance = module.driver
        for name in ('cuCtxGetDevice', 'cuCtxSynchronize'):
            self.assertIs(instance._find_api(name), getattr(instance.lib, name))
            self.assertIsNot(instance._find_api(name), getattr(instance.lib, name+'_v2'))
        self.assertEqual(instance._find_api('cuMemAlloc'), 'original:cuMemAlloc')
        self.assertEqual(instance.requests, ['cuMemAlloc'])
        self.assertIn('already', patch_driver(module))

    def test_refuses_late_patch_and_skips_nvidia_bindings(self):
        module = self.fixture(initialized=True)
        with self.assertRaisesRegex(RuntimeError, 'before CUDA'):
            patch_driver(module)
        module.USE_NV_BINDING = True
        self.assertIn('not needed', patch_driver(module))

    def test_launcher_patches_before_target_and_forwards_resume_arguments(self):
        module = self.fixture()
        target = 'tools.experiments.v10.train_s0_screening_bs2'
        argv = ['launcher', target, '--variant', 'B', '--resume']
        def launch(name, **kwargs):
            self.assertEqual(name, target)
            self.assertEqual(sys.argv, [target, '--variant', 'B', '--resume'])
            self.assertIs(module.driver._find_api('cuCtxGetDevice'), module.driver.lib.cuCtxGetDevice)
            self.assertEqual(kwargs, dict(run_name='__main__', alter_sys=True))
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'numba': SimpleNamespace(__version__='test')}), \
                patch('tools.experiments.v10.run_numba_cuda_compat.importlib.import_module', return_value=module), \
                patch('tools.experiments.v10.run_numba_cuda_compat.runpy.run_module', side_effect=launch) as run:
            main()
            self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
