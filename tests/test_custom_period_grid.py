"""User-supplied trial periods: power(period_grid=...) and gp.search(period_grid=...)."""

import warnings

import numpy
import pytest

from transitleastsquares import gp, gpu, period_grid, transitleastsquares
from transitleastsquares.backends import available_backends
from transitleastsquares.grid import custom_period_grid

PERIOD = 3.21
KW = dict(use_threads=2, show_progress_bar=False, verbose=False)
BUILTIN = ("c", "events", "events-ffa", "events-gpu", "fused", "fused-binned", "fused-pieces", "fused-pl",
           "fused-threads", "numba")


def light_curve(days=27.0, cadence=0.02, seed=1):
    rng = numpy.random.default_rng(seed)
    t = 100 + numpy.arange(0, days, cadence)
    dy = numpy.full(len(t), 5e-4) * rng.uniform(0.9, 1.1, len(t))
    y = 1 + rng.normal(0, 1, len(t)) * dy
    phase = (t - 101.3 + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD
    y[numpy.abs(phase) < 0.06] -= 1.5e-3
    return t, y, dy


def assert_identical(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if key != "baseline":
            numpy.testing.assert_array_equal(a[key], b[key], err_msg=key)


def power(lc, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return transitleastsquares(*lc, verbose=False).power(**{**KW, **kwargs})


def skip_unavailable(backend):
    if backend == "events-gpu" and not gpu.available():
        pytest.skip("no CUDA device")
    if backend == "c":
        from transitleastsquares.backends import get_backend

        try:
            get_backend("c")
        except (RuntimeError, OSError, ImportError) as error:
            pytest.skip(f"C backend not available: {error}")


def test_all_backends_covered():
    assert set(BUILTIN) <= set(available_backends())


@pytest.mark.parametrize("backend", BUILTIN)
def test_default_grid_identical(backend):
    """The default grid, passed in random order: every result is that of the default run, bit for bit."""
    skip_unavailable(backend)
    lc = light_curve()
    a = power(lc, backend=backend, oversampling_factor=2)
    shuffled = numpy.random.default_rng(5).permutation(a.periods)
    b = power(lc, backend=backend, oversampling_factor=2, period_grid=shuffled)
    assert abs(a.period - PERIOD) < 0.01
    assert_identical(a, b)


def test_default_grid_identical_binned():
    """As above with pre-binning (short cadence; default backend)."""
    lc = light_curve(days=20, cadence=0.0014)
    a = power(lc, backend="fused-pl")
    assert_identical(a, power(lc, backend="fused-pl", period_grid=a.periods))


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_gp_search(device):
    if device == "gpu" and not gpu.available():
        pytest.skip("no CUDA device")
    lc = light_curve()
    base = gp.SplineBaseline(1e-3, 5.0)
    a = gp.search(*lc, baseline=base, device=device)
    assert abs(a.period - PERIOD) < 0.01
    b = gp.search(*lc, baseline=base, device=device, period_grid=a.periods[::-1])
    assert_identical(a, b)
    with pytest.warns(UserWarning, match="Ignoring period_max because period_grid is given"):
        c = gp.search(*lc, baseline=base, device=device, period_grid=a.periods, period_max=2)
    assert_identical(a, c)
    with pytest.raises(ValueError, match="period_grid must be positive"):
        gp.search(*lc, baseline=base, period_grid=[-1, 2])


@pytest.mark.parametrize("backend", BUILTIN)
@pytest.mark.parametrize("grid", [
    numpy.arange(2, 5, 0.01),  # coarse
    numpy.linspace(3.1, 3.3, 401),  # fine
    numpy.concatenate([numpy.linspace(2, 2.4, 150), numpy.linspace(3, 3.4, 150)]),  # two ranges
], ids=["coarse", "fine", "split"])
def test_recovers_planet(backend, grid):
    skip_unavailable(backend)
    r = power(light_curve(), backend=backend, period_grid=grid)
    numpy.testing.assert_array_equal(r.periods, grid)
    assert len(r.power) == len(r.chi2) == len(grid)
    assert r.period in grid and abs(r.period - PERIOD) < 0.011
    assert abs((r.T0 - 101.3 + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD) < 0.03
    assert r.SDE == pytest.approx(numpy.max(r.power))


def test_few_periods():
    lc = light_curve()
    r = power(lc, period_grid=[PERIOD, 2.0])
    numpy.testing.assert_array_equal(r.periods, [2.0, PERIOD])
    assert r.period == PERIOD


def test_input_not_modified_and_reset():
    lc = light_curve()
    model = transitleastsquares(*lc, verbose=False)
    grid = numpy.array([4.0, PERIOD, 2.0, PERIOD, 3.0])
    copy = grid.copy()
    with pytest.warns(UserWarning, match="removed 1 duplicate"):
        r = model.power(period_grid=grid, **KW)
    numpy.testing.assert_array_equal(grid, copy)
    numpy.testing.assert_array_equal(r.periods, [2, 3, PERIOD, 4])
    numpy.testing.assert_array_equal(model.period_grid, r.periods)
    assert len(model.power(**KW).periods) > 1000  # the next run uses the default grid


def test_oversampling_factor_sets_median_only():
    lc = light_curve()
    grid = period_grid(R_star=1, M_star=1, time_span=numpy.ptp(lc[0]))
    a, b = (power(lc, period_grid=grid, oversampling_factor=k) for k in (3, 6))
    numpy.testing.assert_array_equal(a.periods, b.periods)
    numpy.testing.assert_array_equal(a.power_raw, b.power_raw)
    assert not numpy.array_equal(a.power, b.power)


def test_ignored_parameters():
    lc = light_curve()
    grid = numpy.linspace(3, 4, 50)
    model = transitleastsquares(*lc, verbose=False)
    with pytest.warns(UserWarning, match="Ignoring period_min, period_max because period_grid is given"):
        r = model.power(period_grid=grid, period_min=3.5, period_max=3.6, **KW)
    numpy.testing.assert_array_equal(r.periods, grid)
    with warnings.catch_warnings():  # oversampling_factor is used: no warning
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="period_grid is up to")  # coarse grid
        model.power(period_grid=grid, oversampling_factor=5, **KW)


@pytest.mark.parametrize("bad, message", [
    ([], "empty"),
    (3.2, "1-dimensional"),
    ([[1.0, 2.0]], "1-dimensional"),
    ([1.0, numpy.nan], "finite"),
    ([1.0, numpy.inf], "finite"),
    ([0.0, 1.0], "positive"),
    ([-1.0, 1.0], "positive"),
    (["a", "b"], "could not convert"),
    ([500.0, 600.0], "Empty period grid"),
])
def test_invalid(bad, message):
    with pytest.raises(ValueError, match=message):
        transitleastsquares(*light_curve(), verbose=False).power(period_grid=bad, **KW)


def test_range():
    """Periods longer than the default grid can reach are ignored, periods
    shorter than its Roche limit are kept (both with a warning)."""
    grid = numpy.array([0.1, 0.5, 0.7, 5, 13.4, 13.6, 26])
    with pytest.warns(UserWarning) as record:
        r = custom_period_grid(grid, 1, 1, 27)
    messages = " ".join(str(w.message) for w in record)
    assert "ignoring 2 of 7 periods longer" in messages
    assert "2 of 5 periods are shorter" in messages
    numpy.testing.assert_array_equal(r, [0.1, 0.5, 0.7, 5, 13.4])
    with pytest.warns(UserWarning, match="2 of 7 periods are shorter"):
        r = custom_period_grid(grid, 1, 1, 27, n_transits_min=1)
    numpy.testing.assert_array_equal(r, grid)
    with pytest.warns(UserWarning, match="1 of 7 periods are shorter"):  # M dwarf
        custom_period_grid(grid, 0.3, 0.3, 27, n_transits_min=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = custom_period_grid([0.7, 5, 13.4], 1, 1, 27)  # inside: no warning
    numpy.testing.assert_array_equal(r, [0.7, 5, 13.4])


def test_ultra_short_period_search():
    """An ultra-short-period planet below the Roche limit of the default grid
    is found with a custom grid."""
    numpy.random.seed(7)
    t = numpy.arange(0, 20, 2 / 60 / 24)
    P, dur = 0.35, 0.03
    phase = ((t - 0.1) / P + 0.5) % 1 - 0.5
    y = numpy.random.normal(1, 2e-4, t.size)
    y[numpy.abs(phase * P) < dur / 2] -= 1e-3
    grid = numpy.linspace(0.3, 0.45, 3000)
    with pytest.warns(UserWarning, match="shorter than"):
        r = transitleastsquares(t, y, verbose=False).power(
            period_grid=grid, use_threads=4, show_progress_bar=False)
    assert abs(r.period - P) < 0.002


@pytest.mark.parametrize("R_star, M_star", [(1, 1), (0.3, 0.3), (0.13, 0.1), (3, 1.5), (11, 1.2), (0.001, 1)])
@pytest.mark.parametrize("time_span", [0.1, 4, 27.3, 90])
@pytest.mark.parametrize("oversampling_factor", [0.5, 1, 3])
@pytest.mark.parametrize("n_transits_min", [1, 2, 3])
def test_default_grids_unchanged(R_star, M_star, time_span, oversampling_factor, n_transits_min):
    """Every default grid passes unchanged and without a warning, also the
    fallback grids (solar values, 5 days) and narrow period ranges."""
    for limits in ((0, numpy.inf), (0.7, 0.8), (4.5 / n_transits_min, 5 / n_transits_min)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                grid = period_grid(R_star, M_star, time_span, *limits, oversampling_factor, n_transits_min)
            except ValueError:
                continue  # no period in this range
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = custom_period_grid(grid, R_star, M_star, time_span, oversampling_factor, n_transits_min)
        numpy.testing.assert_array_equal(r, grid[::-1])
