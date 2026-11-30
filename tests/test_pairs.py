"""Pair cohesion: weights, exact dphi, incremental partner sums, opt-in."""
import warnings
import numpy as np
import pytest
from redistricting.rl.pairs import group_pairs, pair_matrix, cut_share


@pytest.fixture(scope="module")
def env():
    from redistricting.rl.env import RedistrictingEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RedistrictingEnv("IA", "congress", pool_size=2, horizon=10 ** 6,
                                weights={"compactness": 1, "pair_industry": 1, "pair_rurality": 1})


def test_opt_in(env):
    from redistricting.rl.env import RedistrictingEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = RedistrictingEnv("IA", "congress", pool_size=2)
    assert off.F.pairs is None and env.F.dim == off.F.dim + len(off.F.families)
    assert env.F.state_dim == off.F.state_dim + len(off.F.families)


def test_weights(env):
    g, F = env.g, env.F
    k = [gr.name for gr in F.groups].index("rural")
    ij, w, adj = group_pairs(g, np.flatnonzero(F.high[:, k]), boost=0.7)
    assert (w[adj] >= 0.7).all() and (w[~adj] > 0).all() and adj.any()
    assert np.median(w[adj]) > np.quantile(w[~adj], 0.99)        # adjacency dominates


def test_dphi_and_incremental(env):
    F = env.F; o, _ = env.reset(seed=0, options={"index": 0}); rng = np.random.default_rng(0)
    b = F.blocks["dphi"]; names = [n[2:] for n in F.names[b]]
    jp = [j for j, n in enumerate(names) if n.startswith("pair_")]
    for step in range(60):
        n = int(o["mask"].sum())
        if step % 20 == 0:
            phi0 = F.phi(env.st); X = o["x"][:n]
            for k in rng.choice(n, 10, replace=False):
                i, t = env.cand[k]; a2 = env.st.a.copy(); a2[i] = t
                phi1 = F.phi(F.state(a2))
                for j in jp:
                    assert X[k, b][j] == pytest.approx(phi1[names[j]] - phi0[names[j]], abs=1e-12)
        o, *_ = env.step(int(rng.integers(n)))
    assert np.allclose(env.st.Q, pair_matrix(F.pairs, env.st.a, env.p))
    cs = cut_share(F.pairs, env.st.a)
    W = np.bincount(F.pairs.fam, F.pairs.w, F.pairs.n_fam) / 2      # everything cut
    assert ((cs >= 0) & (cs <= W + 1e-12)).all()
    assert cut_share(F.pairs, np.zeros_like(env.st.a)).max() == 0     # one district cuts nothing


def test_far_tracts_are_not_paired(env):
    g, F = env.g, env.F
    k = [gr.name for gr in F.groups].index("rural")
    mem = np.flatnonzero(F.high[:, k])
    ij, w, adj = group_pairs(g, mem, reach=5.0)
    r = np.sqrt(g.area); ri, rj = r[ij[:, 0]], r[ij[:, 1]]
    d = np.hypot(*(g.xy[ij[:, 0]] - g.xy[ij[:, 1]]).T)
    s = np.sqrt(ri * rj); gap = np.maximum(0, d - (ri + rj) / 2)
    assert (gap[~adj] <= 4.0 * s[~adj] + 1e-9).all() and (w[~adj] >= 1 / 25 - 1e-12).all()
    assert np.allclose(w[~adj], (s / (s + gap))[~adj] ** 2)
    assert len(w) < len(mem) * 40                                    # local: ~linear in |H|


def test_mixed_sizes_use_small_scale():
    """1 km^2 and 200 km^2 square tracts side by side: distance thresholds by size."""
    import math
    from types import SimpleNamespace
    def pair(A1, A2, gap):
        r1, r2 = math.sqrt(A1), math.sqrt(A2)
        g = SimpleNamespace(xy=np.array([[0.0, 0.0], [r1 / 2 + r2 / 2 + gap, 0.0]]), area=np.array([A1, A2]),
                            perim=np.array([4 * r1, 4 * r2]), border={})
        _, w, _ = group_pairs(g, [0, 1])
        return w[0] if len(w) else 0.0
    assert pair(1, 1, 3.9) > 0 and pair(1, 1, 4.1) == 0                 # small-small: ~4 km
    assert pair(200, 200, 56) > 0 and pair(200, 200, 57.5) == 0         # large-large: ~57 km
    s = math.sqrt(math.sqrt(200))
    assert pair(1, 200, 4 * s - 0.1) > 0 and pair(1, 200, 4 * s + 0.1) == 0   # mixed: ~15 km
    assert pair(1, 200, 0.5) == pytest.approx((s / (s + 0.5)) ** 2)
