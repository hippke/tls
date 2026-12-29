"""period_min below the Roche limit of the default grid (a = 3 R_star) is
honored since TLS 2.5.1, with a warning."""
import warnings

import numpy
import pytest

from transitleastsquares import period_grid, transitleastsquares


def test_period_min_below_roche_is_honored():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = period_grid(2, 1, 27)
    assert default.min() > 1.4  # Roche limit of a 2 R_sun, 1 M_sun star
    with pytest.warns(UserWarning, match="shorter than the Roche limit"):
        grid = period_grid(2, 1, 27, period_min=0.5)
    assert 0.5 < grid.min() < 0.501
    # the same sampling, continued to shorter periods
    assert numpy.array_equal(grid[: default.size], default)
    assert numpy.all(numpy.diff(grid) < 0)


@pytest.mark.parametrize("period_min", [0, 0.7, 2.0])
def test_period_min_above_roche_unchanged(period_min):
    """No warning and the grid of TLS 2.5.0 without period_min or with one
    above the Roche limit (0.6 d for the Sun)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = period_grid(1, 1, 27)
        grid = period_grid(1, 1, 27, period_min=period_min)
    assert numpy.array_equal(grid, full[full > period_min])


def test_ultra_short_period_found_with_period_min():
    numpy.random.seed(3)
    t = numpy.arange(0, 12, 2 / 60 / 24)
    P, dur = 0.4, 0.03
    phase = ((t - 0.13) / P + 0.5) % 1 - 0.5
    y = numpy.random.normal(1, 2e-4, t.size)
    y[numpy.abs(phase * P) < dur / 2] -= 1e-3
    with pytest.warns(UserWarning, match="shorter than the Roche limit"):
        r = transitleastsquares(t, y, verbose=False).power(
            period_min=0.3, period_max=1.0, use_threads=4,
            show_progress_bar=False)
    assert abs(r.period - P) < 0.002
