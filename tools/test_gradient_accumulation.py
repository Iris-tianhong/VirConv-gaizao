"""CPU-only control-flow checks; does not import CUDA training dependencies."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

class Value:
    def __init__(self, value, optimizer):
        self.value, self.optimizer = value, optimizer
    def __truediv__(self, divisor):
        return Value(self.value / divisor, self.optimizer)
    def backward(self):
        self.optimizer.gradient += self.value
    def item(self):
        return self.value

class Optimizer:
    lr = 0.01
    def __init__(self):
        self.gradient = 0
        self.updates = []
    def zero_grad(self):
        self.gradient = 0
    def step(self):
        self.updates.append(self.gradient)

class AccumulationTests(unittest.TestCase):
    def run_loop(self, values, steps):
        source = Path(__file__).absolute().parent / 'train_utils/train_utils.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'train_one_epoch')
        namespace = {'clip_grad_norm_': lambda *args: None}
        exec(compile(ast.Module(body=[node]), str(source), 'exec'), namespace)
        optimizer = Optimizer()
        schedule = []
        model = SimpleNamespace(train=lambda: None, parameters=lambda: [])
        count = namespace['train_one_epoch'](
            model, optimizer, values,
            lambda model, batch: (Value(batch, optimizer), {}, {}),
            SimpleNamespace(step=schedule.append), 0,
            SimpleNamespace(GRAD_NORM_CLIP=10), 1, None, len(values), None,
            accumulation_steps=steps)
        return optimizer.updates, schedule, count, optimizer.gradient

    def test_four_and_partial_window(self):
        self.assertEqual(self.run_loop([1, 2, 3, 4, 5, 6], 4),
                         ([2.5, 5.5], [0, 1], 2, 0))

    def test_no_accumulation(self):
        self.assertEqual(self.run_loop([1, 2, 3], 1),
                         ([1, 2, 3], [0, 1, 2], 3, 0))

    def test_window_larger_than_epoch(self):
        self.assertEqual(self.run_loop([2, 4], 4), ([3.0], [0], 1, 0))

if __name__ == '__main__':
    unittest.main()
