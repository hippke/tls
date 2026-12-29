"""tls_constants.SIGNAL_DEPTH, the depth of the cached templates, is an
arbitrary normalisation: templates are rescaled to the fitted depth. The
overshoot (bottom depth / mean depth of a template) was correct only for the
default 0.5 (TLS <= 2.4.0); now no result depends on SIGNAL_DEPTH."""

import warnings

import numpy
import pytest
from golden_cases import trapezoid

from transitleastsquares import tls_constants, transitleastsquares
from transitleastsquares.grid import duration_grid
from transitleastsquares.transit import get_cache


def cache(maxwidth):
    durations = duration_grid(numpy.linspace(0.5, 30, 100), shortest=1, log_step=1.1)
    return get_cache(
        durations,
        maxwidth,
        per=tls_constants.DEFAULT_PERIOD,
        rp=tls_constants.DEFAULT_RP,
        a=tls_constants.DEFAULT_A,
        inc=tls_constants.DEFAULT_INC,
        ecc=tls_constants.DEFAULT_ECC,
        w=tls_constants.DEFAULT_W,
        u=tls_constants.DEFAULT_U,
        limb_dark=tls_constants.DEFAULT_LIMB_DARK,
        verbose=False,
    )


@pytest.mark.parametrize("signal_depth", [0.1, 0.4, 0.7, 0.9])
def test_overshoot_independent_of_signal_depth(signal_depth, monkeypatch):
    ref, _ = cache(2000)
    monkeypatch.setattr(tls_constants, "SIGNAL_DEPTH", signal_depth)
    ov, lc_arr = cache(2000)
    assert numpy.min(lc_arr[-1]) == pytest.approx(1 - signal_depth, abs=1e-3)
    numpy.testing.assert_allclose(ov["overshoot"], ref["overshoot"], rtol=1e-12)
    # bottom depth / mean depth of the widest template (reaches its full depth)
    s = lc_arr[-1]
    ratio = (1 - s.min()) / (1 - s.mean())
    assert ov["overshoot"][-1] == pytest.approx(ratio, rel=1e-6)


def test_overshoot_default_unchanged():
    """SIGNAL_DEPTH = 0.5: bit for bit the overshoot of TLS <= 2.4.0."""
    for maxwidth in (50, 2000):
        ov, lc_arr = cache(maxwidth)
        old = [1 / (2 - numpy.mean(s) / numpy.min(s)) for s in lc_arr]
        numpy.testing.assert_array_equal(ov["overshoot"], old)


def lc():
    rng = numpy.random.default_rng(11)
    t = numpy.arange(0, 30, 1 / 48)
    y = trapezoid(t, 4.37, 1.2, 0.15, 1.2e-3) + rng.normal(0, 3e-4, len(t))
    return t, y


@pytest.mark.parametrize("backend", ["fused", "fused-pl", "c", "numba"])
def test_search_independent_of_signal_depth(backend, monkeypatch):
    t, y = lc()

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return transitleastsquares(t, y, verbose=False).power(
                backend=backend,
                period_min=3,
                period_max=6,
                use_threads=1,
                show_progress_bar=False,
            )

    ref = run()
    monkeypatch.setattr(tls_constants, "SIGNAL_DEPTH", 0.4)
    new = run()
    assert abs(ref.period - 4.37) < 0.01
    assert new.period == ref.period and new.duration == ref.duration
    assert new.T0 == pytest.approx(ref.T0, abs=1e-9)
    for key in ("depth", "SDE", "rp_rs", "snr"):
        assert new[key] == pytest.approx(ref[key], rel=1e-9), key
    numpy.testing.assert_allclose(new.power, ref.power, rtol=1e-6, atol=1e-6)
