"""Forward model: advection-dispersion pathways convolved with an injection history."""
import numpy as np


def transit_density(t, tau, peclet):
    """Transit-time density of a 1-D advection-dispersion path (inverse Gaussian).

    ``tau`` is the mean transit time and ``peclet`` = uL/D. Integrates to one over t > 0.
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    p = t > 0
    out[p] = np.sqrt(peclet * tau / (4 * np.pi * t[p] ** 3)) * np.exp(
        -peclet * (t[p] - tau) ** 2 / (4 * tau * t[p]))
    return out


def predict(t, paths, injection_rate, production_rate):
    """Produced concentration on the uniform grid ``t`` (which must start at zero).

    paths: iterable of (recovered fraction, tau, peclet)
    injection_rate: tracer mass per unit time; production_rate: volume per unit time.
    """
    t = np.asarray(t, dtype=float)
    dt = t[1] - t[0]
    if t[0] != 0 or not np.allclose(np.diff(t), dt):
        raise ValueError("t must be a uniform grid starting at zero")
    kernel = sum(f * transit_density(t, tau, pe) for f, tau, pe in paths)
    g = np.broadcast_to(np.asarray(injection_rate, dtype=float), t.shape)
    full = np.convolve(g, kernel)[: t.size]
    flux = dt * (full - 0.5 * (g[0] * kernel + g * kernel[0]))  # trapezoidal end corrections
    flux[0] = 0.0
    return flux / production_rate


def recovered_mass(t, concentration, production_rate):
    """Cumulative produced tracer mass by the trapezoidal rule."""
    flux = np.asarray(concentration) * production_rate
    return np.concatenate([[0.0], np.cumsum(0.5 * np.diff(t) * (flux[1:] + flux[:-1]))])
