"""county_out: -(people outside their county's k_c largest district pieces) / state population,
the people-weighted county term (redistricting/rl/features.py + state.py)."""
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv
from redistricting.rl.features import FlipFeatures

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1, "county_out": 8, "ppfloor": 2}


def make(moves="flip", weights=W, state="NM", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv(state, "congress", explore_tol=0.05, weights=weights, pool_size=3, horizon=40,
                             moves=moves, **kw)
    e.reset(options={"index": 0})
    return e


def names(F):
    return [n[2:] for n in F.names[F.blocks["dphi"]]]


def test_topk_and_metric_by_hand():
    M = np.array([[5.0, 1.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    assert FlipFeatures._topk(M, np.array([1, 2])).tolist() == [5.0, 4.0]
    e = make(); F = e.F
    a = np.zeros(e.g.N, np.int64)
    assert F.county_out(a) == 0                          # one district: nobody outside
    c0 = np.flatnonzero(F.cid == F.cid[0])
    a[c0[:1]] = 1                                        # one tract of county 0 in a second district
    want = 0.0 if F.kc[F.cid[0]] >= 2 else e.g.pop[c0[:1]].sum() / e.g.pop.sum()
    if F.kc[F.cid[0]] == 1 and len(c0) > 1 and e.g.pop[c0[0]] * 2 > e.g.pop[c0].sum():   # it is the larger piece
        want = (e.g.pop[c0].sum() - e.g.pop[c0[0]]) / e.g.pop.sum()
    assert np.isclose(F.county_out(a), -want)


def test_flip_dphi_exact():
    e = make(); F = e.F; st = e.st
    assert "d_county_out" in F.names and not F.county
    acts, mask = F.actions(st); acts = acts[mask]
    X = F.features(st, acts)
    for r in range(len(acts)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2); s2.apply(*map(int, acts[r])); ph1 = F.phi(s2)
        assert np.allclose(X[r, F.blocks["dphi"]], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


@pytest.mark.parametrize("state,extra", [("NM", {}),        # UT: Salt Lake County needs 2 districts (k = 2)
                                         ("UT", {"county_pieces": 2, "county_cut": 2, "place_pieces": 2, "place_cut": 2})])
def test_patch_dphi_exact(state, extra):
    e = make("flip,patch", weights={**W, **extra}, state=state); F = e.F; st = e.st
    assert state == "NM" or F.kc.max() >= 2
    acts, mask = F.actions(st)
    anc, mem = e.mgen.patches(st, acts[mask], np.random.default_rng(0))
    D, _ = F.patch_dphi(st, mem, anc[:, 1])
    for r in range(len(anc)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2)
        for u in mem[r][mem[r] >= 0]:
            s2.apply(int(u), int(anc[r, 1]))
        ph1 = F.phi(s2)
        assert np.allclose(D[r], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


@pytest.mark.parametrize("moves,state", [("flip", "NM"), ("flip,patch,recomp", "NM"), ("flip,patch,recomp", "UT")])
def test_env_phi_stays_exact(moves, state):
    e = make(moves, state=state, recomp={"every": 4, "until": 1.0}); rng = np.random.default_rng(1); obs = e._observe()
    for _ in range(30):
        obs, r, term, trunc, info = e.step(int(rng.integers(int(obs["mask"].sum()))))
        ph = e.F.phi(e.F.state(e.st.a))
        assert max(abs(ph[k] - e.phi_now[k]) for k in ph) < 1e-9
        M = np.zeros_like(e.st.cdpop); np.add.at(M, (e.F.cid, e.st.a), e.g.pop)
        assert np.allclose(e.st.cdpop, M)
        if term or trunc:
            break


def test_off_by_default_and_reported_in_evaluate():
    e = make(weights={"compactness": 1})
    assert not e.F.cout and "d_county_out" not in e.F.names and "county_out" not in e.F.state_names
    assert "county_out" in e.evaluate(e.st.a)["phi"]
    e2 = make(weights={"compactness": 1, "county_pieces": 1})    # the count terms alone leave it off
    assert e2.F.county and not e2.F.cout
