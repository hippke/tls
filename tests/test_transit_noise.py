"""White and red noise on the time scale of a transit (snr_pink_per_transit):
the estimate must match the scatter of transit means in simulated noise."""

import warnings

import numpy
import pytest

from transitleastsquares import transitleastsquares
from transitleastsquares.stats import snr_stats, transit_noise

P = 5.66
T0 = 2.0
T14 = 4.2 / 24


def red_noise(t, tau, rng):
    """Ornstein-Uhlenbeck process of unit variance and correlation time tau"""
    e = rng.normal(size=len(t))
    a = numpy.exp(-numpy.diff(t) / tau)
    s = numpy.sqrt(1 - a * a)
    x = numpy.empty(len(t))
    x[0] = e[0]
    for i in range(1, len(t)):
        x[i] = a[i - 1] * x[i - 1] + s[i - 1] * e[i]
    return x


def times(cadence_min, second_block):
    c = cadence_min / 1440
    return numpy.concatenate(
        [numpy.arange(0, 27, c), numpy.arange(second_block, second_block + 27, c)]
    )


@pytest.mark.parametrize("second_block", [27, 1096])
@pytest.mark.parametrize("cadence_min", [10, 30, 120, 300])  # 25, 8, 2, 0-1 points
@pytest.mark.parametrize("tau", [None, 0.05, 0.5, 3])
def test_noise_matches_scatter_of_transit_means(cadence_min, second_block, tau):
    t = times(cadence_min, second_block)
    phase = (t - T0 + P / 2) % P - P / 2
    epoch = numpy.round((t - T0) / P)
    out = numpy.abs(phase) > T14
    transits = [
        numpy.flatnonzero((numpy.abs(phase) < T14 / 2) & (epoch == e))
        for e in numpy.unique(epoch)
    ]
    transits = [i for i in transits if len(i)]
    predicted, actual = [], []
    for seed in range(100):
        rng = numpy.random.default_rng(seed)
        y = rng.normal(size=len(t))
        if tau is not None:
            y += red_noise(t, tau, rng)
        white, red = transit_noise(t[out], y[out], T14)
        predicted += [white / len(i) + red for i in transits]
        actual += [numpy.mean(y[i]) ** 2 for i in transits]
    ratio = numpy.sqrt(numpy.mean(predicted) / numpy.mean(actual))
    assert ratio == pytest.approx(1, abs=0.1)


def test_components():
    """White and red noise are separated, and scale with the flux"""
    rng = numpy.random.default_rng(1)
    t = numpy.arange(0, 400, 1 / 144)
    noise = 3 * rng.normal(size=len(t))
    white, red = transit_noise(t, 1 + 1e-4 * noise, T14)
    assert white**0.5 == pytest.approx(3e-4, rel=0.02)
    assert red**0.5 < 0.1 * 3e-4
    noise += 2 * red_noise(t, 3, rng)
    white, red = transit_noise(t, 1 + 1e-4 * noise, T14)
    assert white**0.5 == pytest.approx(3e-4, rel=0.02)
    assert red**0.5 == pytest.approx(2e-4, rel=0.15)


def test_unsorted_time():
    rng = numpy.random.default_rng(2)
    t = times(10, 365)
    y = rng.normal(size=len(t)) + red_noise(t, 0.5, rng)
    i = rng.permutation(len(t))
    numpy.testing.assert_allclose(
        transit_noise(t[i], y[i], T14), transit_noise(t, y, T14), rtol=1e-9
    )


def test_degenerate_input():
    empty = numpy.array([])
    t = numpy.arange(10.0)
    assert numpy.all(numpy.isnan(transit_noise(empty, empty, 0.1)))
    assert numpy.all(numpy.isnan(transit_noise(t[:1], t[:1], 0.1)))
    assert numpy.all(numpy.isnan(transit_noise(t, t, numpy.nan)))
    assert transit_noise(t, numpy.ones(10), 3) == (0, 0)
    # One point per transit: the variance of the points
    white, red = transit_noise(t, t % 2, 0.1)
    assert (white, red) == (pytest.approx(numpy.var(t % 2, ddof=1)), 0)


def test_partial_transit():
    """Each transit has the noise of its own number of points"""
    t = numpy.arange(0, 30, 1 / 144)
    y = 1 + numpy.random.default_rng(3).normal(0, 1e-3, len(t))
    y[numpy.abs((t - T0 + P / 2) % P - P / 2) < T14 / 2] -= 0.01
    keep = (t < T0 - T14 / 4) | (t > T0 + T14)  # first transit: only the start
    t, y = t[keep], y[keep]
    transit_times = [T0 + P * k for k in range(5)]
    white, pink = snr_stats(t, y, P, T14, T0, transit_times, T14)
    assert white[0] < 0.65 * numpy.mean(white[1:])
    numpy.testing.assert_allclose(pink, white, rtol=0.15)


@pytest.mark.parametrize("red", [0, 1])
def test_snr_pink_in_search(red):
    """The full search: with red noise, snr_pink_per_transit is the depth in
    units of the true noise, and well below snr_per_transit."""
    t = times(10, 365)
    sigma = 2e-4
    rng = numpy.random.default_rng(4)
    y = 1 + sigma * rng.normal(size=len(t))
    y += red * sigma * red_noise(t, 0.5, rng)
    y[numpy.abs((t - T0 + P / 2) % P - P / 2) < T14 / 2] -= 3e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # transits without data
        r = transitleastsquares(t, y, verbose=False).power(
            period_min=5.6, period_max=5.75, use_threads=1, show_progress_bar=False
        )
    k = r.per_transit_count > 20
    # Variance of the mean of the red noise over T14, for tau = 0.5 d
    x = T14 / 0.5
    red_mean = red * 2 * (x - 1 + numpy.exp(-x)) / x**2
    expected = 3e-3 / (sigma * numpy.sqrt(1 / 25 + red_mean))
    assert numpy.median(r.snr_pink_per_transit[k]) == pytest.approx(expected, rel=0.15)
    if red:
        assert numpy.all(r.snr_pink_per_transit[k] < 0.5 * r.snr_per_transit[k])
