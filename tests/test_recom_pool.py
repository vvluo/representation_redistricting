"""ReCom starter pools (pool.build_recom_pool) and the low-compactness penalty (ppfloor)."""
import warnings
import numpy as np
import pytest
from redistricting.states import load_state
from redistricting.rl.features import FlipFeatures
from redistricting.rl.pool import build_recom_pool, district_pp


@pytest.fixture(scope="module")
def F():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, p, tol = load_state("AL", "congress")
    return FlipFeatures(g, p, tol=tol)


def test_recom_pool_is_valid_compact_and_distinct(F):
    P, names = build_recom_pool(F, n=6, seed=3, chains=2, pp_min=0.05)
    assert len(P) == 6 and set(names) == {"recom"} and len({a.tobytes() for a in P}) == 6
    for a in P:
        dev = np.bincount(a, F.g.pop, F.p) / F.ideal - 1
        assert np.abs(dev).max() <= F.tol + 1e-12
        assert district_pp(F, a).min() >= 0.05
        assert len(np.unique(a)) == F.p


def test_ppfloor_values(F):
    pp = np.array([0.20, 0.10, 0.075, 0.05, 0.0])
    assert np.allclose(F._ppfloor(pp), [0, 0, 0.5, 1, 2])
    P, _ = build_recom_pool(F, n=1, seed=4, chains=1, pp_min=0.05)
    st = F.state(P[0])
    assert F.phi(st)["ppfloor"] == pytest.approx(-F._ppfloor(district_pp(F, P[0])).sum())
