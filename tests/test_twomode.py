"""Two-mode representation / cohesion term (twomode.py): modes, exact dphi, opt-in."""
import warnings
import numpy as np
import pytest


@pytest.fixture(scope="module")
def env():
    from redistricting.rl.env import RedistrictingEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RedistrictingEnv("GA", "congress", pool_size=2, horizon=10 ** 6,
                                weights={"compactness": 1, "tm_ethnicity": 1, "tm_poverty": 1})


def test_opt_in_and_modes(env):
    F = env.F
    assert F.tm is not None and "d_tm_ethnicity" in F.names and "tm_ethnicity" in F.state_names
    info = {d["name"]: d for d in F.tm.info}
    assert info["black"]["rep_tracts"] > 0.9 * info["black"]["high"]       # majority-scale area
    assert info["asian"]["rep_tracts"] == 0 and info["asian"]["coh_pieces"] > 0   # cannot reach 40%
    for f in range(F.tm.n_fam):                      # sum_g coef_g |H_g| = sum_g gate_g M_g^b / sum M^b <= 1
        ks = np.flatnonzero(F.tm.fam == f)
        assert (F.tm.coef[ks] * F.high[:, ks].sum(0)).sum() <= 1 + 1e-9
    env.reset(seed=0, options={"index": 0})
    ph = F.phi(env.st)
    assert -1.0 - 1e-9 <= ph["tm_ethnicity"] <= 0.0


def test_dphi_matches_recomputation(env):
    F = env.F; o, _ = env.reset(seed=0, options={"index": 0}); rng = np.random.default_rng(0)
    b = F.blocks["dphi"]; names = [n[2:] for n in F.names[b]]
    jt = [j for j, n in enumerate(names) if n.startswith("tm_")]
    checked = 0
    for step in range(40):
        n = int(o["mask"].sum())
        if step % 10 == 0:
            phi0 = F.phi(env.st); X = o["x"][:n]
            for k in rng.choice(n, 15, replace=False):
                i, t = env.cand[k]; a2 = env.st.a.copy(); a2[i] = t
                phi1 = F.phi(F.state(a2))
                for j in jt:
                    assert X[k, b][j] == pytest.approx(phi1[names[j]] - phi0[names[j]], abs=1e-9), (names[j], i, t)
                    checked += 1
        o, *_ = env.step(int(rng.integers(n)))
    assert checked > 0


def test_signal_is_nonzero(env):
    o, _ = env.reset(seed=0, options={"index": 0})
    j = env.F.names.index("d_tm_ethnicity")
    assert np.abs(o["x"][:int(o["mask"].sum()), j]).max() > 0


def test_parts_and_stats(env):
    from redistricting.rl.twomode import tm_parts, tm_stats, tm_phi, piece_split
    F = env.F; env.reset(seed=0, options={"index": 0}); a = env.st.a
    sh = F._shares(env.st.sums, F.ix_gnum, F.ix_gden).T
    r, c = tm_parts(F.tm, a, sh, F.p)
    assert np.allclose(r + c, tm_phi(F.tm, a, sh, F.p)) and (r <= 1e-12).all() and (c <= 1e-12).all()
    st = tm_stats(F.tm, a, sh, F.p, F.families, F.groups)
    assert 0 <= st["rep_ok_ethnicity"] <= 1 and 0 <= st["coh_whole_ethnicity"] <= 1
    assert st["maj_black"] >= 0 and ((piece_split(F.tm, a, F.p) >= 0) & (piece_split(F.tm, a, F.p) <= 1)).all()
    ev = env.evaluate(a)["phi"]                                     # reported in evaluation
    assert "tm_rep_ethnicity" in ev and "tmstat_coh_whole_ethnicity" in ev and "tmstat_maj_black" in ev
    assert ev["tm_ethnicity"] == pytest.approx(ev["tm_rep_ethnicity"] + ev["tm_coh_ethnicity"])
    one = np.zeros_like(a)                                          # one district: nothing split
    assert (piece_split(F.tm, one, F.p) == 0).all()
