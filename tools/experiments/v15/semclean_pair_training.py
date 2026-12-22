"""Opt-in training controls for the SemClean gradient experiment."""
import hashlib
import json
import os
import random
import sys

import numpy as np

from tools.experiments.v14.g2.diagnose import array_hash, batch_input_hash


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def seed_worker(_worker_id):
    import torch

    seed = torch.initial_seed()
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)


class PairedTraining:
    def __init__(self, dataset, batch_size, workers, seed, out, reference, smoke):
        import torch
        from torch.utils.data import DataLoader, RandomSampler, Subset

        self.seed = seed
        self.out = out
        self.reference = reference
        self.sampler_rng = torch.Generator()
        self.worker_rng = torch.Generator()
        collate = dataset.collate_batch
        if smoke:
            # Two full batches per epoch, so worker state still resets at epoch 2.
            dataset = Subset(dataset, range(2 * batch_size))
        sampler = RandomSampler(dataset, generator=self.sampler_rng)
        self.loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                                 pin_memory=True, num_workers=workers,
                                 collate_fn=collate, worker_init_fn=seed_worker, generator=self.worker_rng)
        self.step = 0
        self.gradient_check = None

    def start_epoch(self, epoch):
        # Epoch-keyed streams are independent of previous epochs and model draws.
        self.sampler_rng.manual_seed(self.seed * 1000 + epoch)
        self.worker_rng.manual_seed(self.seed * 1000 + 100 + epoch)
        self.epoch = epoch

    def check_initial_state(self, model):
        import spconv
        import torch

        initial = dict(state_sha256=array_hash({k: v.detach().cpu().numpy()
                                                for k, v in model.state_dict().items()}),
                       python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       spconv=getattr(spconv, '__version__', None),
                       gpu=torch.cuda.get_device_name(), python_hash_seed=os.environ.get('PYTHONHASHSEED'),
                       seed=self.seed, batches_per_epoch=len(self.loader), workers=self.loader.num_workers)
        (self.out / 'paired_initial.json').write_text(json.dumps(initial, indent=2), encoding='utf-8')
        if self.reference and initial != json.loads((self.reference / 'paired_initial.json').read_text()):
            raise RuntimeError('Paired initialization, environment or loader settings differ')

    def train_epoch(self, train, model_func):
        from contextlib import ExitStack
        from pcdet.utils.common_utils import set_random_seed

        with ExitStack() as stack:
            audit = stack.enter_context((self.out / 'paired_batches.jsonl').open('a', encoding='utf-8'))
            reference = None
            if self.reference:
                reference = stack.enter_context((self.reference / 'paired_batches.jsonl').open(encoding='utf-8'))
                for _ in range(self.step):
                    next(reference)

            def audited_forward(model, batch):
                self.step += 1
                record = dict(epoch=self.epoch, step=self.step,
                              frames=list(map(str, batch['frame_id'])), input_sha256=batch_input_hash(batch))
                if reference is not None:
                    check_batch(record, reference)
                audit.write(json.dumps(record) + '\n')
                # Match the incoming RNG states even if earlier steps consumed different draws.
                set_random_seed((self.seed * 1000003 + self.step) % (2 ** 32))
                result = model_func(model, batch)
                if self.gradient_check is None and 'ground/detach_features' in result.tb_dict:
                    self.gradient_check = dict(record, **{key: value for key, value in result.tb_dict.items()
                                                          if key.startswith('ground/grad') or key == 'ground/detach_features'})
                    (self.out / 'paired_gradients.json').write_text(
                        json.dumps(self.gradient_check, indent=2, allow_nan=False), encoding='utf-8')
                return result

            return train(audited_forward)

    def finish(self, epochs, iteration):
        if self.gradient_check is None:
            raise RuntimeError('No reachable Ground batch passed the actual gradient check')
        if self.step != iteration or self.step != epochs * len(self.loader):
            raise RuntimeError('Paired training step count differs from the protocol')
        if self.reference:
            with (self.reference / 'paired_batches.jsonl').open(encoding='utf-8') as stream:
                if sum(1 for _ in stream) != self.step:
                    raise RuntimeError('Attached and detached audit lengths differ')


def check_batch(record, reference):
    line = next(reference, None)
    if line is None or json.loads(line) != record:
        raise RuntimeError('Paired input mismatch at epoch {epoch}, step {step}, frames {frames}'.format(**record))
