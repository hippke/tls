"""Regression tests for fixes ported from transitleastsquares 2.x."""
import numpy as np
import pytest

from foldedleastsquares import transitleastsquares

pytestmark = pytest.mark.integration


def light_curve(starts, period, duration=4 / 24, depth=5e-3, noise=5e-4):
    rng = np.random.default_rng(1)
    t = np.concatenate([np.arange(s, s + 27, 20 / 1440) for s in starts])
    in_transit = np.abs((t - starts[0] - 1 + period / 2) % period - period / 2) < duration / 2
    return t, 1 - depth * in_transit + rng.normal(0, noise, t.size), in_transit


def search(t, y, period):
    return transitleastsquares(t, y).power(
        period_grid=np.linspace(period * 0.995, period * 1.005, 1001),
        use_threads=1,
        show_progress_bar=False,
    )


@pytest.mark.parametrize("starts", ([1500], [1500, 2230]))
def test_duration_and_snr_with_long_gaps(starts):
    period = 5.3
    t, y, in_transit = light_curve(starts, period)
    results = search(t, y, period)
    expected = (1 - y[in_transit].mean()) / y[~in_transit].std() * in_transit.sum() ** 0.5
    assert results.duration == pytest.approx(4 / 24, rel=0.15)
    assert results.snr == pytest.approx(expected, rel=0.1)


def test_snr_mask_excludes_deep_transits():
    period = 10.0
    t, y, in_transit = light_curve([1500, 1528], period, duration=4 / 24, depth=1e-2, noise=5e-4)
    results = search(t, y, period)
    expected = (1 - y[in_transit].mean()) / y[~in_transit].std() * in_transit.sum() ** 0.5
    assert results.snr == pytest.approx(expected, rel=0.1)
