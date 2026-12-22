import ast
import math
import os
from pathlib import Path
from functools import partial
import unittest
import numpy as np

from .lr_schedule import schedule_settings, cosine_learning_rate, LROnlyCosine


ROOT = Path(os.path.abspath(__file__)).parents[3]


def native_onecycle():
    """Load actual scheduler arithmetic without requiring CUDA/PyTorch."""
    path = ROOT/'tools/train_utils/optimization/learning_schedules_fastai.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    module = ast.parse('')
    module.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name in ('LRSchedulerStep', 'annealing_cos', 'OneCycle')]
    ns = {'np': np, 'partial': partial, 'OptimWrapper': object}
    exec(compile(module, str(path), 'exec'), ns)
    return ns['OneCycle']


class LRScheduleTests(unittest.TestCase):
    def test_matches_v10_shape_with_updated_bounds_every_step(self):
        path = ROOT/'tools/experiments/v10/train_s0_screening_bs4.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        module = ast.parse('')
        module.body = [node for node in tree.body
                       if (isinstance(node, ast.FunctionDef) and node.name == 'learning_rate')
                       or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'OPTIMIZATION'
                                                               for t in node.targets))]
        ns = {'math': math}
        exec(compile(module, str(path), 'exec'), ns)
        ns['OPTIMIZATION'].update(LR=.01, MIN_LR=1e-7)
        for epoch_steps in [300, 600]:
            for step in range(60 * epoch_steps):
                self.assertEqual(cosine_learning_rate(step, epoch_steps, 60, schedule_settings('v10_cosine')),
                                 ns['learning_rate'](step, epoch_steps))

    def test_actual_native_momentum_preserved_and_original_curve(self):
        class Optim:
            lr = 0.
            mom = 0.
        original, changed = Optim(), Optim()
        native = native_onecycle()
        total = 600 * 60
        a = native(original, total, .01, [.95, .85], 10., .4)
        b = native(changed, total, .01, [.95, .85], 10., .4)
        s = schedule_settings('v10_cosine')
        wrapper = LROnlyCosine(b, changed, 600, 60, s)
        self.assertAlmostEqual(original.lr, .001)
        self.assertAlmostEqual(changed.lr, .0003)
        for step in [0, 1799, 1800, 14400, total - 1]:
            a.step(step); wrapper.step(step)
            self.assertEqual(original.mom, changed.mom)
            self.assertEqual(changed.lr, cosine_learning_rate(step, 600, 60, s))
            if step == 14400:
                self.assertAlmostEqual(original.lr, .01)
        self.assertEqual(changed.lr, 1e-7)
        with self.assertRaises(ValueError):
            wrapper.step(total)

    def test_endpoints_and_invalid_settings(self):
        s = schedule_settings('v10_cosine')
        self.assertEqual(cosine_learning_rate(0, 600, 60, s), .0003)
        self.assertAlmostEqual(cosine_learning_rate(1799, 600, 60, s), .01)
        self.assertEqual(cosine_learning_rate(35999, 600, 60, s), 1e-7)
        for step, steps, epochs in [(-1, 600, 60), (36000, 600, 60), (0, 0, 60), (0, 600, 3)]:
            with self.assertRaises(ValueError):
                cosine_learning_rate(step, steps, epochs, s)


if __name__ == '__main__':
    unittest.main()
