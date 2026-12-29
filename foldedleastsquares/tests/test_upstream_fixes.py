"""Regression tests for fixes ported from transitleastsquares 2.x."""
import numpy as np
import pytest

import foldedleastsquares.main as fls_main
from foldedleastsquares import DefaultTransitTemplateGenerator, transitleastsquares
from foldedleastsquares.stats import period_uncertainty, spectra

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


def test_short_grid_keeps_the_limits():
    grid = DefaultTransitTemplateGenerator().period_grid(
        0.3, 0.3, 27, period_min=3.3, period_max=3.4, n_transits_min=2
    )
    assert grid.min() > 3.3 and grid.max() <= 3.4


def test_empty_period_grid_raises():
    with pytest.raises(ValueError, match="Empty period grid"):
        DefaultTransitTemplateGenerator().period_grid(
            1.0, 1.0, 27, period_min=20.0, period_max=21.0, n_transits_min=2
        )


def test_sde_matches_highest_corrected_power_period():
    n = 400
    baseline = 1000.0
    chi2 = np.full(n, baseline + 5.0)
    chi2[200:300] = baseline - 2.0
    chi2[250] = baseline - 6.0
    chi2[100] = baseline - 10.0
    _, _, power, _, sde = spectra(chi2, oversampling_factor=1, chi2_baseline=baseline)
    assert np.argmax(power) == 250
    assert sde == pytest.approx(np.max(power))


def test_duration_comes_from_highest_power_period(monkeypatch):
    t, y, _ = light_curve([1500], 5.3)
    periods = np.linspace(4.0, 6.0, 200)
    baseline = float(len(y))
    chi2_map = {float(p): baseline + 5.0 for p in periods}
    row_map = {float(p): 1 for p in periods}
    for p in periods[110:150]:
        chi2_map[float(p)] = baseline - 2.0
    chi2_map[float(periods[130])] = baseline - 6.0
    row_map[float(periods[130])] = 2
    chi2_map[float(periods[30])] = baseline - 10.0
    row_map[float(periods[30])] = 0

    captured = {}
    orig_calc = DefaultTransitTemplateGenerator.calculate_results

    def spy_calc(self, no_transits_were_fit, chi2, chi2red, chi2_min, chi2red_min,
                 test_statistic_periods, test_statistic_depths, tls_obj, lc_arr,
                 best_row, period_grid, durations, duration, maxwidth_in_samples, chi2_baseline):
        captured["best_row"] = best_row
        return orig_calc(
            self, no_transits_were_fit, chi2, chi2red, chi2_min, chi2red_min,
            test_statistic_periods, test_statistic_depths, tls_obj, lc_arr,
            best_row, period_grid, durations, duration, maxwidth_in_samples, chi2_baseline,
        )

    monkeypatch.setattr(
        fls_main,
        "search_period",
        lambda *args, period, **kwargs: (
            period, chi2_map[float(period)], row_map[float(period)], 0.995
        ),
    )
    monkeypatch.setattr(DefaultTransitTemplateGenerator, "calculate_results", spy_calc)

    transitleastsquares(t, y).power(
        period_grid=periods, oversampling_factor=1, use_threads=1, show_progress_bar=False
    )
    assert captured["best_row"] == 2


def test_two_close_periods_are_not_a_missing_fit():
    t, y, _ = light_curve([1500], 5.3)
    results = transitleastsquares(t, y).power(
        period_grid=np.array([5.3, 5.3 + 1e-9]), use_threads=1, show_progress_bar=False
    )
    assert results.period == pytest.approx(5.3)


def test_odd_even_mismatch_in_quadrature():
    t, y, _ = light_curve([1500], 5.3)
    r = search(t, y, 5.3)
    expected = abs(r.depth_mean_odd[0] - r.depth_mean_even[0]) / np.hypot(
        r.depth_mean_odd[1], r.depth_mean_even[1]
    )
    assert r.odd_even_mismatch == pytest.approx(expected)


def test_period_uncertainty_does_not_wrap():
    periods = np.linspace(0.5, 20, 5000)
    assert period_uncertainty(periods, np.exp(-0.5 * ((periods - 0.505) / 0.02) ** 2)) == float("inf")
