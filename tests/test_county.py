"""County-preservation terms: county_pieces (excess district pieces) and county_cut (within-county
border cut), redistricting/rl/features.py + state.py."""
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1, "county_pieces": 4, "county_cut": 4, "ppfloor": 2}


def make(moves="flip", weights=W):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", explore_tol=0.05, weights=weights, pool_size=4, horizon=40, moves=moves)
    e.reset(options={"index": 0})
    return e


def names(F):
    return [n[2:] for n in F.names[F.blocks["dphi"]]]


def test_county_metrics_by_hand():
    e = make(); F = e.F
    a = np.zeros(e.g.N, np.int64)                       # everything in district 0: no county split
    m = F.county_metrics(a)
    assert m["county_pieces"] == 0 and m["county_cut"] == 0 and m["counties_split"] == 0
    c0 = np.flatnonzero(F.cid == F.cid[0])              # split one county in two
    if len(c0) > 1:
        a[c0[: len(c0) // 2]] = 1
        m = F.county_metrics(a)
        assert m["counties_split"] == 1 and m["county_cut"] < 0
        assert m["county_pieces"] == -max(0, 2 - F.kc[F.cid[0]])


def test_flip_dphi_exact():
    e = make(); F = e.F; st = e.st
    acts, mask = F.actions(st); acts = acts[mask]
    X = F.features(st, acts)
    for r in range(len(acts)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2); s2.apply(*map(int, acts[r])); ph1 = F.phi(s2)
        assert np.allclose(X[r, F.blocks["dphi"]], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


def test_patch_dphi_exact():
    e = make("flip,patch"); F = e.F; st = e.st
    acts, mask = F.actions(st)
    anc, mem = e.mgen.patches(st, acts[mask], np.random.default_rng(0))
    D, _ = F.patch_dphi(st, mem, anc[:, 1])
    for r in range(len(anc)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2)
        for u in mem[r][mem[r] >= 0]:
            s2.apply(int(u), int(anc[r, 1]))
        ph1 = F.phi(s2)
        assert np.allclose(D[r], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


@pytest.mark.parametrize("moves", ["flip", "flip,patch,recom"])
def test_env_phi_stays_exact(moves):
    e = make(moves); rng = np.random.default_rng(1); obs = e._observe()
    for _ in range(30):
        obs, r, term, trunc, info = e.step(int(rng.integers(int(obs["mask"].sum()))))
        ph = e.F.phi(e.F.state(e.st.a))
        assert max(abs(ph[k] - e.phi_now[k]) for k in ph) < 1e-9
        assert e.st.npieces.tolist() == (np.bincount(e.F.cid * e.p + e.st.a, minlength=e.F.nC * e.p)
                                         .reshape(e.F.nC, e.p) > 0).sum(1).tolist()
        if term or trunc:
            break


def test_off_by_default_and_reported_in_evaluate():
    e = make(weights={"compactness": 1})
    assert not e.F.county and "d_county_pieces" not in e.F.names
    ev = e.evaluate(e.st.a)
    assert {"county_pieces", "county_cut", "counties_split"} <= set(ev["phi"])
