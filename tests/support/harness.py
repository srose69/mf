# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The parallel runner of the Python tests (the counterpart of harness.hpp):
the tasks of a test run in worker processes, each task builds its data from its
own seed, so a task sees the same data on every number of workers.
MF_TEST_THREADS sets the number of workers (all CPUs by default),
MF_TEST_INNER the OpenMP threads of the library in each (2 by default).

    harness.limit_threads()
        before libmf is loaded
    pool = harness.Pool()
        before the library runs a kernel in this process (the workers are
        forked, and OpenMP threads do not survive a fork)
    pool.run(task_fn, tasks)
        task_fn(task) checks with harness.check(ok, message); the failures of
        the workers are counted here
    harness.failures()
        the failures so far"""
import multiprocessing
import os

_failures = 0


def workers():
    return int(os.environ.get("MF_TEST_THREADS") or os.cpu_count() or 1)


def limit_threads():
    os.environ.setdefault(
        "OMP_NUM_THREADS", os.environ.get("MF_TEST_INNER") or "2"
    )


def check(ok, message):
    """Counts and prints a failure."""
    global _failures
    if not ok:
        _failures += 1
        print("FAIL", message, flush=True)


def failures():
    return _failures


def _run_task(args):
    global _failures
    fn, task = args
    before = _failures
    fn(task)
    return _failures - before


def chunks(values, per_worker=4):
    """values in about per_worker pieces per worker, for Pool.map."""
    n = max(1, len(values) // (workers() * per_worker) + 1)
    return [values[i : i + n] for i in range(0, len(values), n)]


class Pool:
    def __init__(self):
        self._pool = multiprocessing.get_context("fork").Pool(workers())

    def map(self, fn, tasks):
        return self._pool.map(fn, tasks, chunksize=1)

    def run(self, fn, tasks):
        global _failures
        _failures += sum(
            self._pool.map(_run_task, [(fn, t) for t in tasks], chunksize=1)
        )

    def close(self):
        self._pool.close()
        self._pool.join()
