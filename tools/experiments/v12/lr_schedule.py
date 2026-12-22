"""Mini training LR-only switch; keep the original optimizer/momentum policy."""
import math


def schedule_settings(name):
    if name == 'original':
        return dict(NAME=name, DESCRIPTION='Native VirConv OneCycle, parameters from OPTIMIZATION')
    if name != 'v10_cosine':
        raise ValueError('Unknown LR schedule: ' + str(name))
    return dict(NAME=name, START_LR=0.0003, PEAK_LR=0.01, MIN_LR=0.0000001,
                WARMUP_EPOCHS=3, DESCRIPTION='v10 curve shape with VirConv-T LR bounds; native optimizer and momentum retained')


def cosine_learning_rate(step, epoch_steps, epochs, settings):
    total = epochs * epoch_steps
    warmup = settings['WARMUP_EPOCHS'] * epoch_steps
    if epoch_steps < 1 or warmup < 2 or total - warmup < 2 or not 0 <= step < total:
        raise ValueError('Need >=2 warmup/decay steps and a valid zero-based optimizer step')
    start, peak, minimum = (settings[key] for key in ('START_LR', 'PEAK_LR', 'MIN_LR'))
    if not all(math.isfinite(v) and v > 0 for v in (start, peak, minimum)) or max(start, minimum) > peak:
        raise ValueError('Invalid cosine learning rates')
    if step < warmup:
        return start + (peak - start) * step / (warmup - 1)
    progress = (step - warmup) / (total - warmup - 1)
    return minimum + .5 * (peak - minimum) * (1. + math.cos(math.pi * progress))


class LROnlyCosine:
    """Delegate original momentum updates, then set the LR used by this step.

    train_one_epoch calls step(accumulated_iter) BEFORE each optimizer step.
    OptimWrapper.lr is a property updating every underlying parameter group.
    """
    def __init__(self, native_scheduler, optimizer, epoch_steps, epochs, settings):
        self.native_scheduler = native_scheduler
        self.optimizer = optimizer
        self.epoch_steps = epoch_steps
        self.epochs = epochs
        self.settings = dict(settings)
        self.optimizer.lr = cosine_learning_rate(0, epoch_steps, epochs, settings)

    def step(self, step):
        lr = cosine_learning_rate(step, self.epoch_steps, self.epochs, self.settings)
        self.native_scheduler.step(step)
        self.optimizer.lr = lr
