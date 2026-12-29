![Logo](https://raw.githubusercontent.com/hippke/tls/master/docs/logo.png)
### An optimized transit-fitting algorithm to search for periodic transits of small planets
[![Image](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hippke/tls/blob/master/LICENSE)
[![Image](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://pypi.org/project/transitleastsquares/)
[![Image](https://img.shields.io/badge/pip%20install-transitleastsquares-blue.svg)](https://pypi.org/project/transitleastsquares/)
[![Image](https://img.shields.io/badge/documentation-%E2%9C%93-blue.svg)](https://github.com/hippke/tls/tree/master/docs)
[![Image](https://img.shields.io/badge/tutorials-%E2%9C%93-blue.svg)](https://github.com/hippke/tls/tree/master/tutorials)
[![Image](https://img.shields.io/badge/arXiv-1901.02015-blue.svg)](https://arxiv.org/abs/1901.02015)
[![Image](https://img.shields.io/badge/arXiv-2612.17665-blue.svg)](https://arxiv.org/abs/2612.17665)


## Motivation
We present a new method to detect planetary transits from time-series photometry, the *Transit Least Squares* (TLS) algorithm. While the commonly used Box Least Squares [(BLS, Kovács et al. 2002)](http://adsabs.harvard.edu/abs/2002A%26A...391..369K) algorithm searches for rectangular signals in stellar light curves, *TLS* searches for transit-like features with stellar limb-darkening and including the effects of planetary ingress and egress. Moreover, *TLS* analyses the entire, unbinned data of the phase-folded light curve. These improvements yield a ~10 % higher detection efficiency (and similar false alarm rates) compared to BLS. The higher detection efficiency of our freely available Python implementation comes at the cost of higher computational load, which we partly compensate by applying an optimized period sampling and transit duration sampling, constrained to the physically plausible range. A typical Kepler K2 light curve, worth of 90 d of observations at a cadence of 30 min, can be searched with *TLS* in about half a second on a standard laptop computer (after a one-time JIT compilation of a few seconds) — as fast as BLS.

![image](https://raw.githubusercontent.com/hippke/tls/master/docs/frontpage_rescaled.png)

## What's new in TLS 2
* **Fast:** a two-year PLATO light curve at 25 s cadence (2.5 million points) is searched with simultaneous GP detrending in 81 s on a single CPU core, 13 s on 16 cores, or about 2 s on a consumer GPU (RTX 5060), including the hyperparameter fit and flare clipping. On the same data, biweight detrending followed by TLS 2.0 takes 37 s on one core (4 s on 16 cores) and BLS 13 min; CETRA needs 12 min on the same GPU, `umbra` 1.9 h, TLS 1.32 about 3.5 d, and `nuance` years.

  <img src="https://raw.githubusercontent.com/hippke/tls/master/docs/fig_scaling.png" width="600" alt="Run time per light curve against the number of data points for TLS 2.0+GP (CPU and GPU), TLS 2.0, TLS 1.32, BLS, CETRA, umbra and nuance">

  *Run time per light curve against the number of data points, for a synthetic PLATO light curve from one month to two years at 25 s cadence, on one core of an AMD Ryzen 9 7950X and on an NVIDIA RTX 5060. Open markers and dashed lines are extrapolations; stars are published CETRA timings on other GPUs.*
* **Simultaneous GP detrending:** `from transitleastsquares import gp; results = gp.search(t, flux, flux_err)` models the star with a Gaussian process and integrates it out inside the search, instead of detrending first: every trial transit is fitted jointly with the stellar variability. It needs no detrending window and works on raw, normalised light curves. Tutorials: [📑13 TLS with a GP baseline](https://github.com/hippke/tls/blob/master/tutorials/13%20TLS%20with%20a%20GP%20baseline%20-%20a%20spotted%20star%20with%20a%20planet.ipynb) and [📑14 Reproducing the Talens et al. (2026) PLATO benchmark](https://github.com/hippke/tls/blob/master/tutorials/14%20Reproducing%20the%20Talens%20et%20al.%20(2026)%20PLATO%20benchmark.ipynb); documentation: [GP search](https://github.com/hippke/tls/blob/master/docs/GP-search.md).
* **GPU support**: `gp.search(..., device="gpu")` on an NVIDIA GPU (`pip install "transitleastsquares[gpu]"`), about 2 s per light curve even for two years of PLATO data. [📑13 TLS with a GP baseline](https://github.com/hippke/tls/blob/master/tutorials/13%20TLS%20with%20a%20GP%20baseline%20-%20a%20spotted%20star%20with%20a%20planet.ipynb) runs the same search on the CPU and the GPU.
* **Custom period grid:** `power(period_grid=periods)` searches your own trial periods (see the [Python interface](https://github.com/hippke/tls/blob/master/docs/Python-interface.md#custom-period-grid)).
* **Opt-in analytic SDE background** detrending: `power(SDE_detrend="hybrid")` (see the [Python interface](https://github.com/hippke/tls/blob/master/docs/Python-interface.md#sde-periodogram-detrending)).

## Installation

TLS can be installed conveniently using: `pip install transitleastsquares`

If you have multiple versions of Python and pip on your machine, try: `pip3 install transitleastsquares`

The latest version can be pulled from github:
```
git clone https://github.com/hippke/tls.git
cd tls
pip install .
```

For an editable (development) install, use `pip install -e .` instead of the last line.

For the GPU (NVIDIA, CUDA 13, driver 580 or later): `pip install "transitleastsquares[gpu]"`, or `pip install ".[gpu]"` in the cloned directory. For older drivers, install `numba-cuda[cu12]` instead.

Dependencies:
Python 3.9+ (tested up to 3.14),
[NumPy](http://www.numpy.org/) (>= 1.22),
[numba](http://numba.pydata.org/),
[tqdm](https://github.com/tqdm/tqdm),
optional:
[astroquery](https://astroquery.readthedocs.io/en/latest/) (for LD and stellar density priors from Kepler K1, K2, and TESS),
[batman-package](https://www.cfa.harvard.edu/~lkreidberg/batman/) (only needed to run the test suite).

If you have trouble installing, please [open an issue](https://github.com/hippke/tls/issues).


## Getting started
Here is a terminal recording of a real TLS 2.0 search: 231,000 trial periods on 8 CPU cores in about 6 seconds (3 years of simulated photometry of a solar-type star with an Earth-like planet). For more examples, have a look at the [tutorials](https://github.com/hippke/tls/tree/master/tutorials) and the [documentation](https://github.com/hippke/tls/tree/master/docs).
Two guided tours go from a raw light curve to a planet's posterior. The classical one, the [📑Grand Tour with wotan](https://github.com/hippke/tls/blob/master/tutorials/12%20The%20Grand%20Tour%20-%20from%20download%20to%20posterior.ipynb), downloads a TESS light curve with lightkurve, detrends it with [wotan](https://github.com/hippke/wotan), searches with TLS and fits with [pizzetti](https://github.com/hippke/pizzetti). The new one, the [📑Grand Tour with simultaneous GP](https://github.com/hippke/tls/blob/master/tutorials/15%20The%20Grand%20Tour%20with%20simultaneous%20GP%20-%20from%20download%20to%20posterior.ipynb), needs no detrending: a young, strongly variable K2 star is searched with TLS 2.0 + GP and the planet fitted with pizzetti and a Gaussian process.

![image](https://raw.githubusercontent.com/hippke/tls/master/docs/animation.gif)

## Attribution
Please cite [Hippke & Heller (2019, A&A 623, A39)](https://ui.adsabs.harvard.edu/#abs/2019A&A...623A..39H/abstract) if you find this code useful in your research. The BibTeX entry for the paper is:

```
@ARTICLE{2019A&A...623A..39H,
       author = {{Hippke}, Michael and {Heller}, Ren{\'e}},
        title = "{Optimized transit detection algorithm to search for periodic transits of small planets}",
      journal = {\aap},
         year = "2019",
        month = "Mar",
       volume = {623},
          eid = {A39},
        pages = {A39},
          doi = {10.1051/0004-6361/201834672},
archivePrefix = {arXiv},
       eprint = {1901.02015},
 primaryClass = {astro-ph.EP},
       adsurl = {https://ui.adsabs.harvard.edu/\#abs/2019A&A...623A..39H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

If you use TLS 2 (simultaneous GP detrending, the GPU search), please also cite [Hippke & Heller (2026), *Transit Least Squares 2.0 with simultaneous GP detrending: A fast and sensitive transit search*](https://arxiv.org/abs/2612.17665):

```
@ARTICLE{2026arXiv261217665H,
       author = {{Hippke}, Michael and {Heller}, Ren{\'e}},
        title = "{Transit Least Squares 2.0 with simultaneous GP detrending: A fast and sensitive transit search}",
      journal = {arXiv e-prints},
         year = 2026,
        month = dec,
          eid = {arXiv:2612.17665},
        pages = {arXiv:2612.17665},
archivePrefix = {arXiv},
       eprint = {2612.17665},
 primaryClass = {astro-ph.EP}
}
```

## Contributing
All my repositories embrace collaboration between humans and AI. Contributions are welcome, whether they are written by you, by an AI assistant, or by both together, and they will be handled promptly. Please open an [issue](https://github.com/hippke/tls/issues) or a pull request.

Copyright 2019-2026 Michael Hippke & René Heller.
