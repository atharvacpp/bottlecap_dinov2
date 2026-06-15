"""Learning-rate scheduler."""

from __future__ import annotations

import warnings

import numpy as np
from torch.optim.lr_scheduler import LRScheduler


class WarmCosineScheduler(LRScheduler):
    def __init__(
        self,
        optimizer,
        base_value: float,
        final_value: float,
        total_iters: int,
        warmup_iters: int = 0,
        start_warmup_value: float = 0.0,
    ) -> None:
        self.final_value = final_value
        self.total_iters = total_iters
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
        iters = np.arange(max(total_iters - warmup_iters, 1))
        schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
        self.schedule = np.concatenate((warmup_schedule, schedule))
        # Suppress the benign "step() before optimizer.step()" warning
        # triggered by _LRScheduler.__init__ calling self.step() internally.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch >= self.total_iters:
            return [self.final_value for _ in self.base_lrs]
        return [self.schedule[self.last_epoch] for _ in self.base_lrs]
