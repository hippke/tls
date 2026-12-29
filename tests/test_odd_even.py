"""odd_even_mismatch: significance (in standard deviations) of the difference
between the mean depths of the odd and the even transits. The two means come
from disjoint sets of transits, so their uncertainties add in quadrature
(TLS <= 2.4.0 added them linearly: up to sqrt(2) too low)."""

import warnings

import numpy
from golden_cases import trapezoid

from transitleastsquares import transitleastsquares

PERIOD, T0, DURATION = 2.0, 0.3, 0.1
DEPTH_EVEN, DEPTH_ODD, NOISE = 5e-4, 6e-4, 1e-3


def alternating_lc(seed=0):
    """Box-like transits, alternately 500 and 600 ppm deep, white noise
    (stronger than the depths: points at the transit edges hardly change the
    in-transit scatter)."""
    rng = numpy.random.default_rng(seed)
    t = numpy.arange(0, 60, 1 / 720)  # 2 min cadence
    even = trapezoid(t, 2 * PERIOD, T0, DURATION, DEPTH_EVEN, ingress_frac=0.02)
    odd = trapezoid(t, 2 * PERIOD, T0 + PERIOD, DURATION, DEPTH_ODD, ingress_frac=0.02)
    y = even + odd - 1 + rng.normal(0, NOISE, len(t))
    return t, y


def search(t, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return transitleastsquares(t, y, verbose=False).power(
            period_min=1.9,
            period_max=2.1,
            oversampling_factor=2,
            use_threads=1,
            show_progress_bar=False,
        )


def test_odd_even_mismatch_quadrature():
    t, y = alternating_lc()
    r = search(t, y)
    assert abs(r.period - PERIOD) < 0.01
    (d_even, s_even), (d_odd, s_odd) = r.depth_mean_even, r.depth_mean_odd
    expected = abs(d_odd - d_even) / numpy.hypot(s_odd, s_even)
    numpy.testing.assert_allclose(r.odd_even_mismatch, expected, rtol=1e-12)
    # The uncertainty of the difference against its true value, from the white
    # noise and the numbers of in-transit points of the odd and even transits
    n_even = numpy.sum(r.per_transit_count[0::2])
    n_odd = numpy.sum(r.per_transit_count[1::2])
    sigma_true = NOISE * numpy.sqrt(1 / n_odd + 1 / n_even)
    sigma_used = abs(d_odd - d_even) / r.odd_even_mismatch
    # TLS <= 2.4.0: s_odd + s_even, about sqrt(2) * sigma_true here
    assert abs(sigma_used / sigma_true - 1) < 0.1, (sigma_used, sigma_true)
