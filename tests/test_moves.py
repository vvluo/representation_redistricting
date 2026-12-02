"""Patch and ReCom moves, and the narrowing exploration band (redistricting/rl/moves.py, env.moves)."""
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv, _connected, run_env_kw

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1, "coh_ethnicity": 1, "ppfloor": 2}


def make(moves="flip", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RedistrictingEnv("NM", "congress", explore_tol=0.05, weights=W, pool_size=4, horizon=40,
                                moves=moves, **kw)


def names(F):
    return [n[2:] for n in F.names[F.blocks["dphi"]]]


def contiguous(env):
    return all(_connected(np.flatnonzero(env.st.a == d), env.g.nbr) for d in range(env.p))


def test_patch_dphi_is_exact():
    env = make("flip,patch"); env.reset(options={"index": 0}); F = env.F
    rng = np.random.default_rng(0)
    for _ in range(25):
        st = F.state(env.st.a); acts, mask = F.actions(st)
        i, t = acts[mask][rng.integers(mask.sum())]; s = st.a[i]; mem = [int(i)]
        while len(mem) < rng.integers(1, 7):
            fr = [v for m in mem for v in env.g.nbr[m] if st.a[v] == s and v not in mem]
            if not fr:
                break
            mem.append(int(rng.choice(fr)))
        M = np.full((1, 6), -1); M[0, :len(mem)] = mem
        D, _ = F.patch_dphi(st, M, np.array([t]))
        ph0 = F.phi(st); st2 = F.state(st.a.copy())
        for m in mem:
            st2.apply(m, int(t))
        ph1 = F.phi(st2)
        assert np.allclose(D[0], [ph1[n] - ph0[n] for n in names(F)], atol=1e-12)


def test_patches_are_legal():
    env = make("flip,patch"); env.reset(options={"index": 1}); F = env.F
    acts, mask = F.actions(env.st)
    anc, mem = env.mgen.patches(env.st, acts[mask], np.random.default_rng(1))
    assert len(anc) > 0
    for (i, t), m in zip(anc, mem):
        m = m[m >= 0]; s = env.st.a[m[0]]
        assert (env.st.a[m] == s).all() and len(m) in env.mgen.sizes
        a1 = env.st.a.copy(); a1[m] = t
        assert _connected(np.flatnonzero(a1 == s), env.g.nbr) and _connected(np.flatnonzero(a1 == t), env.g.nbr)
        P = np.bincount(a1, env.g.pop, env.p) / F.ideal - 1; P0 = np.bincount(env.st.a, env.g.pop, env.p) / F.ideal - 1
        for d in (s, t):
            assert abs(P[d]) <= F.explore_tol + 1e-12 or abs(P[d]) < abs(P0[d])


def test_recom_keeps_contiguity_and_band():
    env = make("flip,recom"); env.reset(options={"index": 0}); F = env.F
    rng = np.random.default_rng(2); made = 0
    for d1, d2 in env.mgen.pairs(env.st):
        a1 = env.mgen.recom(env.st, int(d1), int(d2), rng)
        if a1 is None:
            continue
        made += 1
        assert (np.flatnonzero(np.isin(a1, [d1, d2])) == np.flatnonzero(np.isin(env.st.a, [d1, d2]))).all()
        r = np.bincount(a1, env.g.pop, env.p) / F.ideal - 1
        assert abs(r[d1]) <= F.explore_tol + 1e-9 and abs(r[d2]) <= F.explore_tol + 1e-9
        assert _connected(np.flatnonzero(a1 == d1), env.g.nbr) and _connected(np.flatnonzero(a1 == d2), env.g.nbr)
    assert made > 0


@pytest.mark.parametrize("moves", ["flip,patch", "flip,recom", "flip,patch,recom"])
def test_env_steps_keep_phi_exact(moves):
    env = make(moves); obs, _ = env.reset(options={"index": 2}); rng = np.random.default_rng(3)
    seen = set()
    for k in range(30):
        kinds = env.cand_kind; n = int(obs["mask"].sum())
        want = [1, 2, 0][k % 3]
        pool = np.flatnonzero(kinds == want) if (kinds == want).any() else np.arange(n)
        obs, r, term, trunc, info = env.step(int(rng.choice(pool)))
        seen.add(info["kind"])
        ph = env.F.phi(env.F.state(env.st.a))
        assert max(abs(ph[q] - env.phi_now[q]) for q in ph) < 1e-9
        assert abs(env.J(ph) - env.J_now) < 1e-6
        assert contiguous(env)
        if term or trunc:
            break
    assert set(moves.split(",")) - {"flip"} <= seen


def test_default_env_has_no_move_columns():
    a, b = make(), make("flip,patch")
    assert "move_patch" not in a.F.names and a.F.dim + 3 == b.F.dim
    assert a.F.names == b.F.names[:a.F.dim]
    oa, _ = a.reset(options={"index": 0}); ob, _ = b.reset(options={"index": 0})
    n = int(oa["mask"].sum())
    flips = ob["x"][:int(ob["mask"].sum())][b.cand_kind == 0]
    assert np.array_equal(oa["x"][:n], flips[:, :a.F.dim])


def test_band_narrows_to_final():
    env = make(explore_tol_final=0.01)
    env.reset(options={"index": 0})
    assert env.F.explore_tol == pytest.approx(0.05)
    for _ in range(env.horizon):
        obs, r, term, trunc, _ = env.step(int(np.argmax(env.cand_reward)))
        if term or trunc:
            break
    assert env.F.explore_tol == pytest.approx(0.01)


def test_run_env_kw_defaults_for_old_runs():
    kw = run_env_kw({"state": "NM"})
    assert kw["feature_set"] == "v1" and kw["moves"] == "flip" and kw["explore_tol_final"] is None


def test_ppo_smoke_with_moves(tmp_path):
    from experiments import train_ppo
    import pandas as pd, glob, torch
    train_ppo.main(["--state", "NM", "--total-timesteps", "256", "--num-steps", "32", "--horizon", "30",
                    "--eval-horizon", "40", "--eval-episodes", "2", "--pool-size", "3", "--explore-tol", "0.05",
                    "--moves", "flip,patch,recom", "--explore-tol-final", "0.02", "--norm-steps", "60",
                    "--out-dir", str(tmp_path)])
    run = glob.glob(str(tmp_path / "NM_congress_ppo_*"))[0]
    E = pd.read_csv(run + "/eval.csv")
    assert {"moved_best", "moved_final", "n_patch", "n_recom"} <= set(E.columns)
    assert E.moved_best.between(0, 1).all()
    P = pd.read_csv(run + "/progress.csv")
    assert {"share_patch", "share_recom"} <= set(P.columns)
    ck = torch.load(run + "/model.pt", weights_only=False)
    assert "move_patch" in ck["names"] and ck["dim"] == len(ck["names"])


def test_recom_rows_have_no_reward_preview():
    env = make("flip,recom"); env.reset(options={"index": 0})
    k = env.cand_kind
    assert (k == 2).any() and np.isneginf(env.cand_reward[k == 2]).all() and np.isfinite(env.cand_reward[k != 2]).all()
    assert env.cand_kind[int(np.argmax(env.cand_reward))] != 2
