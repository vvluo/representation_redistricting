"""Locality (city / village / township) terms: place_pieces and place_cut (rl/features.py, state.py),
from data/localities/<ST>_tract_locality.csv (experiments/build_localities.py)."""
import warnings
from pathlib import Path
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv, load_localities

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/localities/UT_tract_locality.csv").exists(),
                                reason="no locality table for UT")
W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "place_pieces": 4, "place_cut": 4, "ppfloor": 2}


def make(moves="flip", weights=W, horizon=40):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("UT", "congress", explore_tol=0.05, weights=weights, pool_size=3, horizon=horizon,
                             moves=moves, feature_set="v2")
    e.reset(options={"index": 0})
    return e


def names(F):
    return [n[2:] for n in F.names[F.blocks["dphi"]]]


def test_place_metrics_by_hand():
    e = make(); F = e.F
    a = np.zeros(e.g.N, np.int64)
    m = F.place_metrics(a)
    assert m["place_pieces"] == 0 and m["place_cut"] == 0 and m["places_split"] == 0
    big = np.bincount(F.lid, e.g.pop, F.nL)[:-1].argmax()          # largest locality (last = catch-all)
    mem = np.flatnonzero(F.lid == big)
    a[mem[: len(mem) // 2]] = 1                                     # split it in two
    m = F.place_metrics(a)
    assert m["places_split"] == 1 and m["place_cut"] < 0
    assert m["place_pieces"] == -max(0, 2 - F.kl[big])


def test_flip_dphi_exact():
    e = make(); F = e.F; st = e.st
    acts, mask = F.actions(st); acts = acts[mask][:60]
    X = F.features(st, acts)
    for r in range(len(acts)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2); s2.apply(*map(int, acts[r])); ph1 = F.phi(s2)
        assert np.allclose(X[r, F.blocks["dphi"]], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


def test_patch_dphi_exact_with_county_too():
    w = {**W, "county_pieces": 2, "county_cut": 2}
    e = make("flip,patch", weights=w); F = e.F; st = e.st
    assert F.county and F.place
    acts, mask = F.actions(st)
    anc, mem = e.mgen.patches(st, acts[mask], np.random.default_rng(0))
    D, _ = F.patch_dphi(st, mem, anc[:, 1])
    for r in range(min(len(anc), 40)):
        s2 = F.state(st.a.copy()); ph0 = F.phi(s2)
        for u in mem[r][mem[r] >= 0]:
            s2.apply(int(u), int(anc[r, 1]))
        ph1 = F.phi(s2)
        assert np.allclose(D[r], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


@pytest.mark.parametrize("moves", ["flip", "flip,patch,recom"])
def test_env_phi_and_piece_counts_stay_exact(moves):
    e = make(moves); rng = np.random.default_rng(1); obs = e._observe(); F = e.F
    for _ in range(30):
        obs, r, term, trunc, info = e.step(int(rng.integers(int(obs["mask"].sum()))))
        ph = F.phi(F.state(e.st.a))
        assert max(abs(ph[k] - e.phi_now[k]) for k in ph) < 1e-9
        ref = (np.bincount(F.lid * e.p + e.st.a, minlength=F.nL * e.p).reshape(F.nL, e.p) > 0).sum(1)
        assert e.st.lpieces.tolist() == ref.tolist()
        if term or trunc:
            break


def test_off_by_default_but_reported():
    e = make(weights={"compactness": 1})
    assert not e.F.place and "d_place_pieces" not in e.F.names
    ev = e.evaluate(e.st.a)
    assert {"place_pieces", "place_cut", "places_split"} <= set(ev["phi"])


def test_missing_table_gives_none_and_place_weight_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", pool_size=2, weights={"compactness": 1})
    assert load_localities(e.g, "NM") is None and e.F.lid is None
    with pytest.raises(ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            RedistrictingEnv("NM", "congress", pool_size=2, weights={"compactness": 1, "place_cut": 1})
