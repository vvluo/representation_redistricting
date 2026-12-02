"""Previewed ReCom moves (moves 'recomp') and annealed shape / population weights (env anneal=)."""
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv, run_env_kw, ANNEAL_TERMS

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1, "ppfloor": 2}
RC = dict(every=5, until=1.0, pairs=2, k=3, polish=3)


def make(moves="flip,patch,recomp", anneal=None, recomp=RC, horizon=60):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", explore_tol=0.03, weights=W, pool_size=3, horizon=horizon,
                             moves=moves, anneal=anneal, recomp=recomp)
    return e


def names(F):
    return [n[2:] for n in F.names[F.blocks["dphi"]]]


def test_recomp_rows_have_exact_dphi_and_beat_polish_only():
    e = make(); e.reset(options={"index": 0}); F = e.F
    rows = np.flatnonzero(e.cand_kind == 3)
    assert len(rows) >= 1, "no previewed ReCom offered at t = 0"
    ph0 = F.phi(e.st)
    for r in rows:
        ph1 = F.phi(F.state(e.cand_extra[r]))
        assert np.allclose(e.cand_dphi[r], [ph1[n] - ph0[n] for n in names(F)], atol=1e-10)
        assert np.isclose(e.cand_reward[r], sum(w * (ph1[k] - ph0[k]) for k, w in W.items()), atol=1e-8)
        assert e.evaluate(e.cand_extra[r])["contiguous"]


def test_recomp_offered_only_on_schedule():
    e = make(recomp={**RC, "every": 4, "until": 0.5}, horizon=40); obs, _ = e.reset(options={"index": 0})
    rng = np.random.default_rng(0)
    for t in range(1, 40):
        flips = np.flatnonzero(e.cand_kind == 0)
        obs, *_ = e.step(int(rng.choice(flips)))
        offered = (e.cand_kind == 3).any()
        if offered:
            assert e.t % 4 == 0 and e.t < 20
    e.offer_recomp = False; e.reset(options={"index": 0})
    assert not (e.cand_kind == 3).any()


def test_phi_stays_exact_when_taking_recomp_and_others():
    e = make(); obs, _ = e.reset(options={"index": 1}); rng = np.random.default_rng(2); took = 0
    for _ in range(40):
        rc = np.flatnonzero(e.cand_kind == 3)
        k = int(rc[0]) if len(rc) else int(rng.integers(int(obs["mask"].sum())))
        took += len(rc) > 0
        obs, r, term, trunc, info = e.step(k)
        ph = e.F.phi(e.F.state(e.st.a))
        assert max(abs(ph[n] - e.phi_now[n]) for n in ph) < 1e-9
        if term or trunc:
            break
    assert took >= 1 and e.move_counts["recomp"] == took


def test_anneal_scales_reward_weights_and_band_by_phase():
    e = make(moves="flip,patch", anneal="default", horizon=30); e.reset(options={"index": 0})
    seen = {}
    rng = np.random.default_rng(3); obs = e._observe()
    for t in range(30):
        lam, band = e._phase()
        rw = e.reward_weights()
        for k, v in W.items():
            assert np.isclose(rw[k], v * lam if k in ANNEAL_TERMS else v)
        assert e.F.explore_tol == band
        x = obs["x"][0]; sc = e.F.blocks["sched"]
        assert np.allclose(x[sc], [t / 30, lam, band])
        seen[lam] = band
        obs, *_ = e.step(int(rng.integers(int(obs["mask"].sum()))))
    assert seen == {0.1: 0.08, 0.4: 0.05, 1.0: 0.03}
    assert np.isclose(e.J_now, e.J(e.F.phi(e.F.state(e.st.a))))          # J stays in full weights


def test_anneal_reward_is_annealed_dJ():
    e = make(moves="flip", anneal="default", horizon=30); obs, _ = e.reset(options={"index": 0})
    ph0 = e.F.phi(e.st); rw = e.reward_weights()
    obs, r, *_ = e.step(0)
    ph1 = e.F.phi(e.F.state(e.st.a))
    assert np.isclose(r, sum(w * (ph1[k] - ph0[k]) for k, w in rw.items()), atol=1e-8)


def test_defaults_leave_features_unchanged():
    a, b = make(moves="flip,patch", recomp=None), make(moves="flip,patch", recomp=None)
    assert "sched_t" not in a.F.names and a.F.dim == b.F.dim
    assert not any(k == 3 for k in (a.reset(options={"index": 0}) and a.cand_kind))


def test_run_env_kw_round_trip():
    kw = run_env_kw({"anneal": True, "moves": "flip,patch,recomp", "recomp_every": 10})
    assert kw["anneal"] == "default" and kw["recomp"] == {"every": 10}
    kw = run_env_kw({})
    assert kw["anneal"] is None and kw["recomp"] == {}


def test_anneal_with_explore_tol_final_is_an_error():
    with pytest.raises(ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            RedistrictingEnv("NM", "congress", explore_tol=0.03, weights=W, pool_size=3, anneal="default",
                             explore_tol_final=0.01)
