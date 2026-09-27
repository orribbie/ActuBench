"""Batched, optionally multi-process evaluation of a population of parameter vectors.

The logs are split into contiguous chunks, one per worker process (fork start method: each
worker inherits its chunk arrays, nothing big is pickled per call). A call sends the population
as {name: (P,) array} and gets back per-log MAE (P, n_chunk) from every worker.
"""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from . import sim
from .data import Batch
from .model import ParamSpace

_WORKER = {}


def _worker_init(chunks, flags, tau_max):
    _WORKER["chunks"] = chunks
    _WORKER["flags"] = flags
    _WORKER["tau_max"] = tau_max


def _worker_run(args):
    ci, V = args
    batch, binding, w = _WORKER["chunks"][ci]
    pp = ParamSpace.physical(V, binding)
    mae, _ = sim.rollout(batch, pp, _WORKER["flags"], _WORKER["tau_max"], w=w)
    return ci, mae


def default_workers() -> int:
    return max(1, min(12, (os.cpu_count() or 2) - 2))


class Evaluator:
    """Per-log weighted position MAE (deg) of a population over a fixed set of logs."""

    def __init__(self, space: ParamSpace, logs, dt: float, workers: int | None = None,
                 w_free: float = 1.0):
        self.space = space
        self.logs = list(logs)
        self.N = len(self.logs)
        self.flags = dict(space.flags)
        self.tau_max = space.tau_max
        workers = default_workers() if workers is None else int(workers)
        workers = max(1, min(workers, self.N))
        self.workers = workers
        bounds = np.linspace(0, self.N, workers + 1).round().astype(int)
        self.slices = [slice(bounds[i], bounds[i + 1]) for i in range(workers)]
        chunks = []
        for sl in self.slices:
            b = Batch(self.logs[sl], dt)
            chunks.append((b, space.bind(b.logs), b.weights(w_free)))
        self.chunks = chunks
        self.pool = None
        if workers > 1:
            ctx = mp.get_context("fork")
            self.pool = ctx.Pool(workers, initializer=_worker_init,
                                 initargs=(chunks, self.flags, self.tau_max))

    def per_log_values(self, V: dict) -> np.ndarray:
        """{name: (P,)} -> (P, N) MAE in degrees."""
        P = len(next(iter(V.values())))
        out = np.empty((P, self.N))
        if self.pool is None:
            batch, binding, w = self.chunks[0]
            pp = ParamSpace.physical(V, binding)
            out[:], _ = sim.rollout(batch, pp, self.flags, self.tau_max, w=w)
            return out
        for ci, mae in self.pool.imap_unordered(_worker_run,
                                                [(i, V) for i in range(len(self.chunks))]):
            out[:, self.slices[ci]] = mae
        return out

    def per_log_unit(self, X: np.ndarray) -> np.ndarray:
        return self.per_log_values(self.space.values_from_unit(X))

    def objective_unit(self, X: np.ndarray) -> np.ndarray:
        """Mean per-log MAE over the logs, for each member (P,)."""
        return self.per_log_unit(X).mean(axis=1)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
