"""Population repair at the end of evaluation rollouts (redistricting/rl/repair.py)."""
import warnings
import numpy as np
from redistricting.rl.env import RedistrictingEnv, _connected
from redistricting.rl.repair import repair
from experiments.train_dqn import rollout

W = {"compactness": 2, "excess": 1, "pair_ethnicity": 8, "pair_poverty": 1}


def make():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", explore_tol=0.05, weights=W, pool_size=3, horizon=200)
    return e


def outside_map(e, seed=0):
    """Random walk inside the 5% band until the map is outside the 1% tolerance."""
    rng = np.random.default_rng(seed)
    obs, info = e.reset(options={"index": 0})
    for _ in range(400):
        obs, r, term, trunc, info = e.step(int(rng.integers(int(obs["mask"].sum()))))
        if not info["within_tol"] and info["max_dev"] > e.tol + 0.005:
            return e.st.a.copy()
    raise AssertionError("walk never left the tolerance")


def test_repair_returns_valid_contiguous_map_and_leaves_env_alone():
    e = make()
    for seed in range(3):
        a = outside_map(e, seed); before = e.st.a.copy()
        ar, n = repair(e, a)
        assert ar is not None and n > 0
        ev = e.evaluate(ar)
        assert ev["within_tol"] and ev["contiguous"]
        assert np.array_equal(e.st.a, before)                     # env state untouched
        assert (ar != a).sum() <= n                               # at most one tract per flip


def test_repair_of_a_valid_map_is_a_no_op():
    e = make(); e.reset(options={"index": 0})
    ar, n = repair(e, e.st.a)
    assert n == 0 and np.array_equal(ar, e.st.a)


def test_rollout_best_never_worse_than_visited():
    e = make(); rng = np.random.default_rng(1)
    pick = lambda o: int(rng.integers(int(o["mask"].sum())))
    for i in range(3):
        r = rollout(e, pick, i, 150)
        assert r["J_best"] >= r["J_best_visited"] - 1e-9
        assert e.evaluate(e.rollout_maps[1])["within_tol"]
        if r["best_from_repair"]:
            assert r["J_best"] > r["J_best_visited"]
        r0 = rollout(e, pick, i, 150, repair=False)
        assert r0["J_best"] == r0["J_best_visited"] and not r0["best_from_repair"]
