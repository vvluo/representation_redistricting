"""reward_groups: restrict a family's reward terms to chosen groups (FlipFeatures / env)."""
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv, run_env_kw

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1, "coh_ethnicity": 1, "ethnicity": 1, "ppfloor": 2}
ETH = ["black", "hispanic", "asian", "native"]


def make(rg=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", explore_tol=0.05, weights=W, pool_size=3, horizon=30, reward_groups=rg)
    e.reset(options={"index": 0})
    return e


def obs_x(e):
    o = e._observe(); return o["x"][:int(o["mask"].sum())]


def test_all_groups_listed_is_no_mask():
    a, b = make(), make(ETH)
    assert np.array_equal(obs_x(a), obs_x(b))


def test_mask_changes_only_that_familys_reward_columns():
    a, b = make(), make(["hispanic"])
    xa, xb = obs_x(a), obs_x(b); names = a.F.names
    changed = {names[k] for k in np.flatnonzero(np.abs(xa - xb).max(0) > 0)}
    assert changed and changed <= {"d_ethnicity", "d_coh_ethnicity", "d_pair_ethnicity"}
    assert b.F.gate[[k for k, g in enumerate(b.F.groups) if g.name == "black"]].sum() == 0


def test_masked_dphi_still_exact():
    e = make(["hispanic"]); F = e.F; names = [n[2:] for n in F.names[F.blocks["dphi"]]]
    acts, mask = F.actions(e.st); acts = acts[mask][:40]
    X = F.features(e.st, acts)
    for r in range(len(acts)):
        st2 = F.state(e.st.a.copy()); ph0 = F.phi(st2); st2.apply(*map(int, acts[r])); ph1 = F.phi(st2)
        assert np.allclose(X[r, F.blocks["dphi"]], [ph1[n] - ph0[n] for n in names], atol=1e-12)


def test_top_ethnic_resolves_and_unknown_raises():
    e = make("top_ethnic")
    assert len(e.F.reward_groups) == 1 and e.F.reward_groups[0] in ETH
    with pytest.raises(ValueError):
        make(["no_such_group"])


def test_run_env_kw_passes_reward_groups():
    assert run_env_kw({"reward_groups": "top_ethnic"})["reward_groups"] == "top_ethnic"
    assert run_env_kw({})["reward_groups"] is None


def test_top_industry_respects_land_cap():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", explore_tol=0.05, weights={"compactness": 1, "pair_industry": 1},
                             pool_size=3, reward_groups="top_industry", d_gate=None)
    F = e.F; name = F.reward_groups[0]; k = [i for i, g in enumerate(F.groups) if g.name == name][0]
    area = F.g.area / F.g.area.sum()
    assert name.startswith("ind_") and area[F.high[:, k]].sum() <= 0.10 and F.high[:, k].sum() >= 25
    ind = [i for i, g in enumerate(F.groups) if g.family == "industry"]
    assert F.gate[k] == 1.0 and F.gate[ind].sum() == 1.0          # ungated, and only that sector


def test_no_gate_round_trips_through_run_env_kw():
    assert run_env_kw({"no_gate": True})["d_gate"] is None
    assert run_env_kw({})["d_gate"] == "default"
