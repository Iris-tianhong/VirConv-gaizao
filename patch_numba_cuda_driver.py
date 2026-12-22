"""Persist the upstream CUDA API ABI fix in the active Python environment.

Backport of NVIDIA/numba-cuda#185 / numba/numba#10237:
https://github.com/NVIDIA/numba-cuda/commit/6e08c9d08e9de59c7af28b720289debbbd384764
Run once in the target environment. --restore restores the verified backup.
This module does not initialize CUDA or import numba.cuda.
"""

import argparse
import ast
import importlib.util
import os
import stat
import sys
import tempfile
from pathlib import Path


SYMBOLS = {'cuCtxGetDevice', 'cuCtxSynchronize'}


def patched_bytes(original):
    source = original.decode('utf-8')
    tree = ast.parse(source)
    methods = [node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'Driver'
               for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_find_api']
    if len(methods) != 1 or [a.arg for a in methods[0].args.args] != ['self', 'fname']:
        raise ValueError('unrecognized Driver._find_api implementation; no changes made')
    method = methods[0]
    for node in ast.walk(method):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == 'fname'
                and len(test.ops) == 1 and isinstance(test.ops[0], ast.In)):
            try:
                symbols = set(ast.literal_eval(test.comparators[0]))
            except (ValueError, TypeError):
                continue
            if symbols == SYMBOLS and node.body and isinstance(node.body[0], ast.Return):
                expected = ast.parse('getattr(self.lib, fname)', mode='eval').body
                if ast.dump(node.body[0].value) == ast.dump(expected):
                    return original  # Already fixed upstream or by an earlier run.
    if not any(isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == 'variants'
               for n in ast.walk(method)):
        raise ValueError('unrecognized CUDA symbol lookup; no changes made')
    lines = source.splitlines(keepends=True)
    offset = method.body[0].lineno-1
    line = lines[offset]
    indent = line[:len(line)-len(line.lstrip())]
    newline = '\r\n' if '\r\n' in source else '\n'
    addition = newline.join([
        indent+'# v10 backport of upstream CUDA driver ABI compatibility fix.',
        indent+'if fname in ("cuCtxGetDevice", "cuCtxSynchronize"):',
        indent+'    return getattr(self.lib, fname)', ''])
    lines.insert(offset, addition)
    result = ''.join(lines)
    compile(result, '<patched numba driver>', 'exec')
    return result.encode('utf-8')


def atomic_write(path, contents):
    mode = stat.S_IMODE(path.stat().st_mode)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(path.parent), prefix=path.name+'.v10_', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(str(temporary), mode)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def patch_file(path, restore=False):
    current = path.read_bytes()
    backup = path.with_name(path.name+'.v10_cuda_api.bak')
    if restore:
        original = backup.read_bytes()
        if current == original:
            return 'ALREADY_RESTORED'
        if current != patched_bytes(original):
            raise ValueError('driver changed after backup (possibly upgraded); refusing to overwrite it')
        atomic_write(path, original)
        if path.read_bytes() != original:
            raise IOError('restored file verification failed')
        return 'RESTORED'
    updated = patched_bytes(current)
    if updated == current:
        return 'ALREADY_FIXED'
    if backup.exists():
        if backup.read_bytes() != current:
            raise ValueError('backup belongs to different driver contents; refusing to overwrite it')
    else:
        with backup.open('xb') as stream:
            stream.write(current)
    atomic_write(path, updated)
    if path.read_bytes() != updated:
        raise IOError('patched file verification failed')
    return 'PATCHED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore', action='store_true', help='restore this script\'s verified original backup')
    args = parser.parse_args()
    spec = importlib.util.find_spec('numba')
    if spec is None or spec.origin is None:
        raise RuntimeError('Numba is not installed in this Python environment')
    path = Path(spec.origin).parent/'cuda/cudadrv/driver.py'
    print('Python: '+sys.executable, flush=True)
    print('Numba driver: '+str(path), flush=True)
    print(patch_file(path, args.restore), flush=True)
    print('Applies to newly started Python processes. Backup: '+str(path)+'.v10_cuda_api.bak')


if __name__ == '__main__':
    main()
