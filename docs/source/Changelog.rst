Changelog
=========

This describes changes to TLS.

The versioning scheme is: major.minor.revision

:major: Will be increased when the API (the interface) changes in an incompatible way. Will be documented in this changelog.
:minor: Will be increased when adding functionality in a backwards-compatible manner. Will be documented in this changelog.
:revision: Will be increased for backwards-compatible bug fixes and very minor added functionality. Will not always be documented in this changelog.


Unreleased
------------------------------------

This fork (``foldedleastsquares``, https://github.com/martindevora/tls) has been released as 1.1.x without entries here; the changes of the
versions since 1.0.23 are in the commit history. What this section records starts with the work on the tests and the documents.

:Changed: ``tox`` has the stages ``py311-gha`` (offline and not slow: what the CI runs on every pull request), ``py311-local`` (the network and slow tests: what ``release.sh`` runs together with ``gha``) and ``py311-nightly``. The tests carry the markers ``unit``, ``integration``, ``e2e``, ``smoke``, ``regression``, ``perf`` (what they check) and ``network``, ``slow`` (what they need); see ``docs/TESTING.md``.
:Changed: The default ``use_threads`` of a search is ``multiprocessing.cpu_count()``, which ignores the CPU affinity and the limits of a container: a search that is given no number of processes starts as many as the machine has cores. The tests no longer depend on it (``conftest.py``); the behaviour of the package is unchanged.
:Fixed: The documents described the original package: ``pip install transitleastsquares``, ``from transitleastsquares import ...``, a ``transitleastsquares`` command that this package does not install, a ``period_grid`` function that is now ``DefaultTransitTemplateGenerator.period_grid``, a grid of 32172 periods (it is 48257) and an oversampling of 2 (it is 3). ``foldedleastsquares/tests/test_docs.py`` fails when a document shows an import, a command, an option or a number that the package does not have.
:Fixed: The CI of the repository ran for the branch ``main`` and the default branch is ``master``, so it never ran. It runs on ``master`` and ``main``, and checks the built package (``tools/verify_package.sh``).
:Changed: The work after the search of the periods is much faster, with the same results: the fit of the final ``T0`` sorts the light curve once instead of once for every trial epoch, the pink noise is compiled and ``cleaned_array`` is vectorised. On synthetic light curves of 19000 to 76000 points the CPU time of everything after the period scan fell about 18 times (one machine, best of 3). It matters most for long light curves and when the scan is done on a GPU.
:Changed: ``pink_noise`` returns NaN when the data have no complete window (``snr_stats`` already used NaN when it failed).
:Fixed: ``release.sh`` checks the built package with the Python 3.11 of the tests instead of the base Python of conda, for which the pinned ``numpy`` has no binary.
:Added: ``tools/verify_package.sh`` (builds the wheel, installs it in a clean environment, runs a search with it) and ``tools/verify_release.sh VERSION`` (the same from PyPI in a clean container).
:Fixed: Transit duration and folded model are no longer scaled by ``calculate_fill_factor``, fixing duration underestimation (up to 2x) and SNR/depth bias on light curves with multi-year gaps (ported from ``hippke/tls#83``).
:Fixed: Out-of-transit SNR mask now uses ``2 * transit_duration_in_days`` instead of the fractional ``duration``, preventing in-transit flux from inflating the noise estimate on deep transits (ported from TLS 2.0).
:Fixed: ``TransitTemplateGenerator.period_grid`` now preserves ``period_min``, ``period_max``, ``oversampling_factor``, and ``n_transits_min`` when retrying with solar density on grids shorter than 100 periods, instead of silently dropping the user's period limits (raises ``ValueError`` if the grid is still empty).
:Fixed: Duration template and reported ``SDE`` are now taken from the period with the highest corrected ``power`` rather than ``argmin(chi2)`` or the pre-correction peak (ported from TLS 2.0 and aligned with ``power_neighbour_correction``).
:Fixed: Unfitted searches are now detected from ``all(test_statistic_depths == 0)`` rather than ``max(chi2) == min(chi2)``, so a short grid of closely spaced periods with equal chi2 is no longer treated as a missing fit (ported from TLS 2.0).
:Fixed: ``odd_even_mismatch`` now combines the odd and even depth uncertainties in quadrature (``numpy.hypot``) instead of adding them linearly, so the reported value is in standard deviations as documented (ported from TLS 2.4.1).
:Fixed: ``period_uncertainty`` no longer wraps negative array indices when the peak is near ``period_min``, returning ``inf`` instead of a negative uncertainty (ported from TLS 2.0).


Version 1.0.23 (12 March 2019)
------------------------------------

:Fixed: A bug in the post-detection statistics which caused a delay in large dataset (e.g., Kepler K1)


Version 1.0.21 (14 February 2019)
------------------------------------

:Fixed: A bug in ``cleaned_array`` which caused an error in case invalid ``dy`` values were supplied. Relevant for TESS FITS files. These should now run including uncertainties.
:Added: New statistics: ``before_transit_count``, ``in_transit_count``, ``after_transit_count`` yield the number of data points in a bin of length transit duration before, in and after the phase-folded transit.
:Added: New parameter ``show_progress_bar`` *(bool, default: True)* When set to ``False``, no progress bar (using ``tqdm``) will be shown
:Added: Python 2 compatibility. For now, it is only single-core.


Version 1.0.20 (11 February 2019)
-----------------------------------

:Fixed: A bug which	erroneously interchanged `power` and `power_raw`


Version 1.0.19 (10 February 2019)
-----------------------------------

:Fixed: A bug in the calculation of statistics which caused TLS to stall in some cases



Version 1.0.17 (07 February 2019)
-----------------------------------

:Fixed: A bug in the calculation of the SNR statistic (post-fit statistics)
:Changed: Major code refactoring
:Added: Extensive test suite
:Added: Warnings for the user, e.g. in case inputs are dubious. Numpy warnings are now a bug (if any left) and no longer hidden.
:Added: Improved command line interface (now has its own command). Added all recent new functionality to the command line interface (all except custom transit shapes)


Version 1.0.16 (29 January 2019)
-----------------------------------

:Fixed: A bug which caused to return an empty SDE-ogram if very small uncertainties ``dy`` were provided.
:Changed: Switched linear interpolation code of model shapes to a numba implementation. It is 2x faster, 20ms --> 10ms which is currently irrelevant if the shape is calculated only once per light curve, but will become relevant when the compensation for morphological light-curve distortions will be implemented. Then, the shapes will be re-calculated many times for a range of periods. Another advantage is that the dependency on scipy can now be removed. Scipy is still required for testing, however.


Version 1.0.15 (27 January 2019)
-----------------------------------

:Changed: If no transits fits were performed during a search, a flat SDE-ogram and SDE=0 are returned, and a warning is raised. Previous behavior was to raise an exception and quit. This can happen if ``transit_depth_min`` is set to a large value (e.g., 1000 ppm) and the light curve is flat (e.g., Kepler-quality with good detrending and no transits), so that the threshold causes no transit fits to be performed.
:Changed: Only useful warnings are printed to the user console. Internal processing issues (e.g., NaN values) are now hidden.
:Changed: Catalog information (e.g., from the Kepler K2 EPIC catalog) which includes missing values now returns ``NaN`` values. Previously, ``--`` was returned. The ``NaN`` values must still be evaluated by the user before feeding them into a TLS model.
:Changed: Catalog information is now entirely pulled using AstroQuery, from Vizier (Kepler K1, K2) and MAST. Dependency to package ``kplr`` has been dropped. This increases reliability as the MAST API was unstable in the past.
:Fixed: A bug in the command-line version was fixed which caused the search to quit under certain circumstances.


Version 1.0.14. (24 January 2019)
----------------------------------

:Added: Automatically run ``cleaned_array`` before performing a search
:Added: New return value: ``results.transit_depths_uncertainties``
:Added: New parameter: ``use_threads``
:Changed: ``period_grid`` limited to physically plausible values to avoid generating empty or extremely large grids
:Removed: ``numpy.set_printoptions(threshold=numpy.nan)`` which fails in numpy 1.16+ (the latest version as of 24 Jan 2019)


Version 1.0 (01 January 2018)
-------------------------------

Initial release.
