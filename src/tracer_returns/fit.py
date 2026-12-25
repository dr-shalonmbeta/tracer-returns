"""Maximum-likelihood fitting with left-censored (below detection limit) readings."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.stats import norm

from .model import predict


@dataclass
class FitResult:
    paths: list
    sigma: float
    loglik: float
    n_obs: int

    @property
    def n_params(self):
        return 3 * len(self.paths) + 1

    @property
    def aic(self):
        return 2 * self.n_params - 2 * self.loglik

    @property
    def bic(self):
        return self.n_params * np.log(self.n_obs) - 2 * self.loglik


def log_likelihood(observed, censored, predicted, sigma, detection_limit):
    """Gaussian likelihood; censored readings contribute P(reading < detection limit).

    A censored reading is not a zero. Values flagged as censored are ignored.
    """
    c = np.asarray(censored, dtype=bool)
    ll = norm.logpdf(np.asarray(observed)[~c], predicted[~c], sigma).sum()
    return ll + norm.logcdf((detection_limit - predicted[c]) / sigma).sum()


def _unpack(theta, n_paths, sigma_scale):
    p = theta[:-1].reshape(n_paths, 3)
    weights = np.exp(np.clip(p[:, 0], -30, 30))
    fractions = weights / (1 + weights.sum())  # each positive, total below one
    paths = sorted(((f, np.exp(a), np.exp(b)) for f, a, b in zip(fractions, p[:, 1], p[:, 2])),
                   key=lambda q: q[1])
    return paths, np.exp(theta[-1]) * sigma_scale


def _starting_points(t, index, observed, censored, g, q, limit, n_paths, n_starts):
    """Rank a coarse grid of transit times and Peclet numbers by non-negative least squares.

    The likelihood has several local maxima, so random starts alone are unreliable.
    """
    grid = [(tau, pe) for tau in np.geomspace(4 * t[1], t[-1], 14) for pe in (3.0, 10.0, 40.0)]
    unit = [predict(t, [(1.0, *p)], g, q)[index] for p in grid]
    target = np.where(censored, 0.5 * limit, observed)
    ranked = []
    for combo in combinations(range(len(grid)), n_paths):
        f, misfit = nnls(np.column_stack([unit[i] for i in combo]), target)
        ranked.append((misfit, combo, f))
    ranked.sort(key=lambda r: r[0])
    for misfit, combo, f in ranked[:n_starts]:
        f = np.clip(f, 1e-3, None)
        f = f * min(1.0, 0.95 / f.sum())
        start = []
        for i, w in zip(combo, f / (1 - f.sum())):
            start += [np.log(w), np.log(grid[i][0]), np.log(grid[i][1])]
        yield np.array(start + [np.log(max(misfit, 1e-12) / np.sqrt(index.size))])


def fit(t, index, observed, censored, injection_rate, production_rate, detection_limit,
        n_paths=1, n_starts=6):
    """Fit ``n_paths`` parallel pathways to readings taken at grid positions ``index``."""
    index = np.asarray(index)
    observed = np.asarray(observed, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    if (~censored).sum() < 3 * n_paths + 1:
        raise ValueError("too few detected readings for this model")
    scale = np.std(observed[~censored])
    lo, hi = np.log(t[1] * 2), np.log(t[-1] * 2)
    bounds = [(-12, 6), (lo, hi), (np.log(0.5), np.log(500))] * n_paths + [(-9, 2)]

    def objective(theta):
        paths, sigma = _unpack(theta, n_paths, scale)
        c = predict(t, paths, injection_rate, production_rate)[index]
        return -log_likelihood(observed, censored, c, sigma, detection_limit)

    best = None
    for start in _starting_points(t, index, observed, censored, injection_rate, production_rate,
                                  detection_limit, n_paths, n_starts):
        start[-1] = np.clip(start[-1] - np.log(scale), -9, 2)
        res = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    paths, sigma = _unpack(best.x, n_paths, scale)
    return FitResult(paths, sigma, -best.fun, observed.size)


def block_cross_validate(t, index, observed, censored, injection_rate, production_rate,
                         detection_limit, n_paths=1, n_blocks=12, **kw):
    """Held-out log-likelihood, withholding contiguous sampling periods.

    Random splits would leave neighbours of every test point in the training set.
    """
    index, observed, censored = map(np.asarray, (index, observed, censored))
    scores = []
    for test in np.array_split(np.arange(index.size), n_blocks):
        train = np.setdiff1d(np.arange(index.size), test)
        r = fit(t, index[train], observed[train], censored[train], injection_rate,
                production_rate, detection_limit, n_paths, **kw)
        c = predict(t, r.paths, injection_rate, production_rate)[index[test]]
        scores.append(log_likelihood(observed[test], censored[test], c, r.sigma, detection_limit))
    return np.array(scores)
