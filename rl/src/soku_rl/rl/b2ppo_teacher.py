"""Overlap frozen passive-corner inference with the next environment steps."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from .passive_corner_reference import PassiveCornerReference


class AsyncPassiveCornerReference(PassiveCornerReference):
    """One FIFO worker owns teacher recurrence, including inactive lanes."""

    max_pending = 8

    def __init__(self, raw, teacher, sites, coefficient):
        super().__init__(raw, teacher, sites, coefficient)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='b2PPO-teacher',
                                        initializer=torch.init_num_threads)
        self._pending = deque()
        self._reset_metrics()

    def _reset_metrics(self):
        self._rows = self._peak_pending = 0
        self._worker_seconds = self._wait_seconds = 0.

    def _on_rollout_start(self):
        self.drain()
        self._reset_metrics()
        super()._on_rollout_start()

    def _record_targets(self, observations, starts, position, slots, routes):
        # record() has already captured routes and cloned the masked observations.
        # Snapshot the remaining mutable inputs before control returns to SB3.
        while self._pending and (self._pending[0].done() or len(self._pending) >= self.max_pending):
            self._finish_one()
        self._pending.append(self._pool.submit(self._infer, observations, starts.clone(),
                                               int(position), tuple(slots), routes))
        self._peak_pending = max(self._peak_pending, len(self._pending))

    def _infer(self, observations, starts, position, slots, routes):
        start = perf_counter()
        super()._record_targets(observations, starts, position, slots, routes)
        return len(slots), perf_counter() - start

    def _finish_one(self):
        future = self._pending.popleft()
        start = perf_counter()
        try:
            rows, seconds = future.result()
        except BaseException:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pending.clear()
            raise
        self._wait_seconds += perf_counter() - start
        self._rows += rows
        self._worker_seconds += seconds

    def drain(self):
        """Finish all queued decisions before consuming targets or retiring lanes."""
        while self._pending:
            self._finish_one()

    def _on_rollout_end(self):
        self.drain()

    def close(self):
        try:
            self.drain()
        finally:
            self._pool.shutdown(wait=True)

    def metrics(self):
        """Completed work for this rollout, final after drain()."""
        return dict(rows=self._rows, worker_seconds=self._worker_seconds, wait_seconds=self._wait_seconds,
                    peak_pending=self._peak_pending, pending=len(self._pending))
