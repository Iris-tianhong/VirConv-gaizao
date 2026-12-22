"""Verify persistent patch/backup/restore using isolated driver source fixtures."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .patch_numba_cuda_driver import patched_bytes, patch_file


SOURCE = b'''class Driver:
    def _find_api(self, fname):
        variants = ('_v2', '')
        for variant in variants:
            try:
                return getattr(self.lib, fname + variant)
            except AttributeError:
                pass
        raise AttributeError(fname)
'''


class PersistentCudaPatchTests(unittest.TestCase):
    def test_upstream_symbol_selection_and_unrelated_api_preserved(self):
        updated = patched_bytes(SOURCE)
        namespace = {}
        exec(compile(updated, '<fixture>', 'exec'), namespace)
        driver = namespace['Driver']()
        driver.lib = SimpleNamespace(cuCtxGetDevice='device', cuCtxGetDevice_v2='wrong ABI',
            cuCtxSynchronize='sync', cuCtxSynchronize_v2='wrong ABI', cuMemAlloc_v2='alloc-v2')
        self.assertEqual(driver._find_api('cuCtxGetDevice'), 'device')
        self.assertEqual(driver._find_api('cuCtxSynchronize'), 'sync')
        self.assertEqual(driver._find_api('cuMemAlloc'), 'alloc-v2')
        self.assertEqual(patched_bytes(updated), updated)

    def test_atomic_apply_backup_repeat_restore_and_crlf(self):
        for source in (SOURCE, SOURCE.replace(b'\n', b'\r\n')):
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/'driver.py'
                path.write_bytes(source)
                self.assertEqual(patch_file(path), 'PATCHED')
                self.assertEqual(path.with_name('driver.py.v10_cuda_api.bak').read_bytes(), source)
                self.assertEqual(path.read_bytes(), patched_bytes(source))
                self.assertEqual(patch_file(path), 'ALREADY_FIXED')
                self.assertEqual(patch_file(path, restore=True), 'RESTORED')
                self.assertEqual(path.read_bytes(), source)
                self.assertEqual(patch_file(path, restore=True), 'ALREADY_RESTORED')
                self.assertEqual(patch_file(path), 'PATCHED')

    def test_unknown_code_or_upgrade_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'driver.py'
            path.write_bytes(SOURCE)
            patch_file(path)
            upgraded = SOURCE+b'\n# updated by package manager\n'
            path.write_bytes(upgraded)
            with self.assertRaisesRegex(ValueError, 'driver changed'):
                patch_file(path, restore=True)
            with self.assertRaisesRegex(ValueError, 'backup belongs'):
                patch_file(path)
            self.assertEqual(path.read_bytes(), upgraded)
        with self.assertRaisesRegex(ValueError, 'unrecognized'):
            patched_bytes(b'class Other: pass\n')


if __name__ == '__main__':
    unittest.main()
