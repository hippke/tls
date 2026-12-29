"""TLS 2.5.2: inter-process lock around the first compilation, and a warning
for custom period grids much coarser than the default grid."""
import importlib
import multiprocessing
import time
import warnings

import numpy
import pytest

warmup = importlib.import_module("transitleastsquares.warmup")
from transitleastsquares.grid import custom_period_grid, period_grid


def _hold_lock(seconds, queue):
    with warmup._compile_lock():
        queue.put(("in", time.time()))
        time.sleep(seconds)
        queue.put(("out", time.time()))


def test_compile_lock_is_exclusive_between_processes():
    pytest.importorskip("fcntl")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork")
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_hold_lock, args=(1.0, queue)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    events = sorted([queue.get(timeout=5) for _ in range(4)], key=lambda e: e[1])
    # one process leaves before the other enters
    assert [e[0] for e in events] == ["in", "out", "in", "out"]


def test_ensure_compiled_takes_the_lock(monkeypatch):
    calls = []
    monkeypatch.setattr(warmup, "_DONE", set())
    monkeypatch.setattr(warmup, "_compile", lambda backend, verbose: calls.append("compile"))

    class Lock:
        def __enter__(self):
            calls.append("lock")

        def __exit__(self, *args):
            calls.append("unlock")

    monkeypatch.setattr(warmup, "_compile_lock", Lock)
    warmup.ensure_compiled("fused", verbose=False)
    warmup.ensure_compiled("fused", verbose=False)  # once per process
    assert calls == ["lock", "compile", "unlock"]


def test_coarse_custom_grid_warns_for_long_time_span():
    # two sectors two years apart: 200 periods over 0.25 days are too coarse
    with pytest.warns(UserWarning, match="times coarser than the default grid"):
        custom_period_grid(numpy.linspace(7.2, 7.45, 200), 1, 1, 757)


@pytest.mark.parametrize("periods, span", [
    (numpy.linspace(7.2, 7.45, 200), 27),  # one sector: fine enough
    (numpy.linspace(7.315, 7.325, 4000), 757),
    (None, 757),  # the default grid itself
])
def test_fine_custom_grid_does_not_warn(periods, span):
    if periods is None:
        periods = period_grid(1, 1, span)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        custom_period_grid(periods, 1, 1, span)
