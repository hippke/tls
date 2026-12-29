"""Fast linear interpolation (numba), used to resample transit templates."""

from math import floor

import numba
import numpy


@numba.jit(nopython=True, cache=True)
def interpolation_search(x, z):
    n = len(x)
    assert n > 1
    if z < x[1] or n == 2:
        return 0
    elif z >= x[-2]:
        return n - 2
    imin = 0
    imax = n - 1
    while imax - imin > 1:
        s = (z - x[imin]) / (x[imax] - x[imin])
        j = int(imin + floor((imax - imin) * s))
        if z >= x[j + 1]:
            imin = j + 1
        elif z < x[j]:
            imax = j
        else:
            return j
    return imin


@numba.jit(nopython=True, cache=True)
def lerp(y, theta):
    return (1 - theta) * y[..., 0] + theta * y[..., 1]


@numba.jit(nopython=True, cache=True)
def _interp_linear(x_new, x, y):
    """Linear interpolation of y(x) at x_new (x ascending), extrapolating
    linearly from the first/last interval like the original gufunc."""
    y_new = numpy.empty(x_new.shape[0])
    for j in range(x_new.shape[0]):
        i = interpolation_search(x, x_new[j])
        t = (x_new[j] - x[i]) / (x[i + 1] - x[i])
        y_new[j] = (1 - t) * y[i] + t * y[i + 1]
    return y_new


class interp1d:
    """Linear interpolation from x to x_new, as interp1d(x_new, x)(y).

    Originally adapted from "Fast multithreaded linear interpolation" (Marco
    Maffezzoli, 2018) with numba gufuncs. Since TLS 2.5.2 it is a plain numba
    function: gufuncs with a signature are compiled (and written to numba's
    cache) at import time, so that processes importing TLS at the same time on
    a cold cache could corrupt the cache, and then crash.
    """

    def __init__(self, x_new, x):
        self._x_new = numpy.ascontiguousarray(x_new, dtype=numpy.float64)
        self._x = numpy.ascontiguousarray(x, dtype=numpy.float64)

    def __call__(self, y):
        return _interp_linear(
            self._x_new, self._x, numpy.ascontiguousarray(y, dtype=numpy.float64)
        )
