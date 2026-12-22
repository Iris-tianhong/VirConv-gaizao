"""Launch a module with the upstream Numba CUDA driver API compatibility fix.

Backport of NVIDIA/numba-cuda#185 and numba/numba#10237. Only the current
process is patched; installed packages and S0 training sources are unchanged.
https://github.com/NVIDIA/numba-cuda/commit/6e08c9d08e9de59c7af28b720289debbbd384764
"""

import argparse
import faulthandler
import importlib
import os
import runpy
import sys


def patch_driver(module):
    if getattr(module, 'USE_NV_BINDING', False):
        return 'NVIDIA bindings active; ctypes workaround not needed'
    driver_class = module.Driver
    original = driver_class._find_api
    if getattr(original, '_s0_cuda_compat', False):
        return 'compatibility fix already installed'
    instance = module.driver
    if instance.is_initialized:
        raise RuntimeError('install compatibility fix before CUDA driver initialization; use this launcher directly')

    def find_api(self, name):
        # Match the upstream fix: these unversioned entry points have the ABI
        # expected by Numba's existing ctypes prototypes. Do not auto-select _v2.
        if name in ('cuCtxGetDevice', 'cuCtxSynchronize'):
            return getattr(self.lib, name)
        return original(self, name)

    find_api._s0_cuda_compat = True
    driver_class._find_api = find_api
    return 'use unversioned cuCtxGetDevice / cuCtxSynchronize (upstream fix)'


def main():
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', help='Python module to launch, e.g. tools.experiments.v10.evaluate_s0_epoch')
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='arguments forwarded to the target module')
    args = parser.parse_args()
    import numba
    driver = importlib.import_module('numba.cuda.cudadrv.driver')
    result = patch_driver(driver)
    print('[numba-compat] numba={} CUDA_VISIBLE_DEVICES={} {}'.format(
        numba.__version__, os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)'), result), flush=True)
    sys.argv = [args.module]+args.arguments
    runpy.run_module(args.module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
