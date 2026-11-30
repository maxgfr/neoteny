"""Gestation batches built ahead of the training loop (docs/M1.md: the batch build is 0.27 s of a
1.00 s step on an L40S when it runs serially).

A `Prefetcher` builds the batches of steps `start, start + 1, ...` in order, with its own copy of
the episode builder, in a background thread or a forked process. It uses the same random stream
as the serial loop: the builder's generator starts from the state the serial loop would have, and
batches are built in step order. Each batch comes with the generator's state right after it was
built, which is what the serial loop's checkpoint after that step saves. So batches, checkpoints
and resume are unchanged (`tests/test_prefetch.py`).

Modes: `off` (build in the loop), `thread`, `process` (fork; Linux), `auto` (process where fork
is available, thread otherwise).
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from typing import Callable

MODES = ("off", "thread", "process", "auto")


def resolve(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"prefetch mode {mode!r} not in {MODES}")
    if mode == "auto":
        return "process" if (sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods()) else "thread"
    return mode


def _produce(builder, args_of: Callable[[int], tuple], start: int, end: int, put: Callable, stop, parent: int | None) -> None:
    for step in range(start, end):
        if stop is not None and stop.is_set():
            return
        if parent is not None and os.getppid() != parent:  # the training process is gone
            os._exit(0)
        t0 = time.perf_counter()
        batch = builder.make_batch(*args_of(step))
        state = copy.deepcopy(builder.rng.bit_generator.state)
        built = time.perf_counter() - t0
        while True:
            try:
                put((step, batch, state, built), timeout=1.0)
                break
            except queue.Full:
                if stop is not None and stop.is_set():
                    return
                if parent is not None and os.getppid() != parent:
                    os._exit(0)


def _process_main(builder, args_of, start, end, q, parent) -> None:
    # The child builds batches with numpy and Python only (no torch thread pool, no CUDA), which
    # keeps a fork of a process that holds them safe. Tensors go through the queue as numpy arrays:
    # torch would send them as shared-memory file descriptors that this process must serve from a
    # thread, which waits for the GIL while the next batch is built, so the training loop would
    # wait for every build (M1, round 4: 0.33 s of wait per step for a 0.33 s build).
    def put(item, timeout):
        step, batch, state, built = item
        q.put((step, {k: v.numpy() for k, v in batch.items()}, state, built), timeout=timeout)

    _produce(builder, args_of, start, end, put, None, parent)


class Prefetcher:
    """Batches of steps [start, end) built ahead, `depth` at most in flight. `get(step)` returns
    (batch, numpy generator state after that batch)."""

    def __init__(self, builder, args_of: Callable[[int], tuple], start: int, end: int, mode: str = "auto", depth: int = 2):
        self.mode = resolve(mode)
        self.next = start
        self.builder = builder
        self.args_of = args_of
        self._stop = None
        self._worker = None
        self.build_seconds: list[float] = []  # producer time per batch (diagnostic)
        if self.mode == "off" or start >= end:
            self.mode = "off"
            return
        src = copy.deepcopy(builder.rng.bit_generator.state)
        if self.mode == "thread":
            b = copy.copy(builder)  # shares the read-only world and memmap, owns its generator
            b.rng = type(builder.rng)(type(builder.rng.bit_generator)())
            b.rng.bit_generator.state = src
            self._q: queue.Queue = queue.Queue(maxsize=depth)
            self._stop = threading.Event()
            self._worker = threading.Thread(target=_produce, args=(b, args_of, start, end, self._q.put, self._stop, None),
                                            daemon=True)
        else:
            ctx = mp.get_context("fork")
            self._q = ctx.Queue(maxsize=depth)
            self._worker = ctx.Process(target=_process_main, args=(builder, args_of, start, end, self._q, os.getpid()),
                                       daemon=True)
        self._worker.start()

    def get(self, step: int) -> tuple[dict, dict]:
        if step != self.next:
            raise RuntimeError(f"prefetcher expected step {self.next}, got {step}")
        self.next += 1
        if self.mode == "off":
            batch = self.builder.make_batch(*self.args_of(step))
            return batch, copy.deepcopy(self.builder.rng.bit_generator.state)
        while True:
            try:
                s, batch, state, built = self._q.get(timeout=5.0)
                self.build_seconds.append(built)
                break
            except queue.Empty:
                if not self._worker.is_alive():
                    raise RuntimeError("the batch prefetcher stopped")
        if s != step:
            raise RuntimeError(f"prefetcher produced step {s} for step {step}")
        if self.mode == "process":
            import torch

            batch = {k: torch.from_numpy(v) for k, v in batch.items()}
        return batch, state

    def close(self) -> None:
        if self._worker is None:
            return
        if self.mode == "thread":
            self._stop.set()
        else:
            self._worker.terminate()
        self._worker.join(timeout=5.0)
        self._worker = None
