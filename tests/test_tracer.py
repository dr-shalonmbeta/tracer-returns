import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

import tracer_returns as tr

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from one_or_two_paths import synthetic  # noqa: E402

TWO = [(0.25, 30.0, 20.0), (0.35, 120.0, 15.0)]


def test_density_normalised_with_correct_mean():
    f = lambda t: float(tr.transit_density(np.array([t]), 30.0, 10.0)[0])
    assert quad(f, 0, 2000, limit=300, points=[30])[0] == pytest.approx(1, abs=1e-6)
    assert quad(lambda t: t * f(t), 0, 2000, limit=300, points=[30])[0] == pytest.approx(30, rel=1e-5)


def test_mass_balance_with_varying_production():
    t = np.linspace(0, 2000, 20001)
    g = np.where(t < 5, 10.0, 0.0)
    q = 100 + 20 * np.sin(t / 40)
    m = tr.recovered_mass(t, tr.predict(t, [(0.4, 50.0, 10.0)], g, q), q)
    injected = tr.recovered_mass(t, g, 1.0)[-1]
    assert m[-1] == pytest.approx(0.4 * injected, rel=2e-3)


def test_censored_reading_is_not_a_zero():
    pred = np.array([0.04])
    cens = tr.log_likelihood([0.0], [True], pred, 0.01, 0.05)
    zero = tr.log_likelihood([0.0], [False], pred, 0.01, 0.05)
    assert cens == pytest.approx(np.log(0.8413447), abs=1e-5)
    assert zero < cens


def test_two_path_parameters_recovered():
    r = tr.fit(**synthetic(TWO), n_paths=2)
    for got, true in zip(r.paths, TWO):
        assert got[0] == pytest.approx(true[0], rel=0.15)
        assert got[1] == pytest.approx(true[1], rel=0.15)


def test_two_paths_preferred_only_when_present():
    d = synthetic(TWO)
    assert tr.fit(**d, n_paths=2).bic < tr.fit(**d, n_paths=1).bic
    d = synthetic([(0.5, 60.0, 15.0)])
    assert tr.fit(**d, n_paths=1).bic < tr.fit(**d, n_paths=2).bic


def test_grid_validation():
    with pytest.raises(ValueError):
        tr.predict(np.array([0, 1, 3.0]), [(1, 1, 1)], 1.0, 1.0)
