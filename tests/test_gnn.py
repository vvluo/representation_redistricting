"""GNN actor / critic (redistricting/rl/gnn.py) and its PPO wiring."""
import warnings
import numpy as np
import pytest
import torch
from redistricting.rl.env import RedistrictingEnv
from redistricting.rl.gnn import TractGraph, GraphActor, GraphCritic, build_ctx, extras, NEG
from redistricting.rl.ppo import load_actor, policy_logits, critic_columns


@pytest.fixture(scope="module")
def setup():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = RedistrictingEnv("NM", "congress", explore_tol=0.03, horizon=50, pool_size=3)
    torch.manual_seed(0)
    g = TractGraph(env.F)
    actor = GraphActor(env.F.dim, g, (32, 16), gnn_hidden=8, gnn_layers=2, district_layers=2)
    with torch.no_grad():                                 # a non-trivial head, so logits differ by row
        for p in actor.head.parameters():
            p.normal_(0, 0.3)
    obs = [env.reset(options={"index": k})[0] for k in range(2)]
    return env, g, actor, obs


def item(o):
    n = int(o["mask"].sum())
    return (o["a"], o["acts"][:n], o["dist"]), n


def logits_of(actor, g, obs_list):
    its = [item(o) for o in obs_list]; K = max(n for _, n in its)
    X = np.zeros((len(obs_list), K, obs_list[0]["x"].shape[1]), np.float32); M = np.zeros((len(obs_list), K), bool)
    for b, (o, (_, n)) in enumerate(zip(obs_list, its)):
        X[b, :n] = o["x"][:n]; M[b, :n] = True
    with torch.no_grad():
        return actor.logits(torch.as_tensor(X), torch.as_tensor(M), build_ctx(g, [it for it, _ in its], K)), M


def test_masking_and_softmax(setup):
    env, g, actor, obs = setup
    L, M = logits_of(actor, g, obs)
    assert torch.all(L[~torch.as_tensor(M)] == NEG)
    p = torch.softmax(L, -1)
    assert torch.allclose(p.sum(-1), torch.ones(len(obs))) and float(p[~torch.as_tensor(M)].sum()) == 0


def test_batched_equals_single(setup):
    env, g, actor, obs = setup
    L, M = logits_of(actor, g, obs)
    for b, o in enumerate(obs):
        n = int(o["mask"].sum())
        assert torch.allclose(L[b, :n], policy_logits(actor, o), atol=1e-5)


def test_fast_logits_match_explicit(setup):
    """logits() (split first layer, flat gathers, sparse neighbour means) == head(cat[norm x, context]),
    cached or not, and with the rollout's precomputed neighbour lists."""
    env, g, actor, obs = setup
    its = [item(o) for o in obs]; K = max(n for _, n in its)
    X = torch.zeros(len(obs), K, env.F.dim); M = torch.zeros(len(obs), K, dtype=torch.bool)
    for b, (o, (_, n)) in enumerate(zip(obs, its)):
        X[b, :n] = torch.as_tensor(o["x"][:n]); M[b, :n] = True
    ctx = build_ctx(g, [it for it, _ in its], K)
    pre = build_ctx(g, [it + (extras(g, *it[:2]),) for it, _ in its], K)
    with torch.no_grad():
        ref = actor.logits_explicit(X, M, ctx)
        assert torch.allclose(actor.logits(X, M, ctx), ref, atol=1e-5)
        assert torch.allclose(actor.logits(X, M, pre), ref, atol=1e-5)
        actor.cache()
        try:
            assert torch.allclose(actor.logits(X, M, ctx), ref, atol=1e-5)
        finally:
            actor.uncache()


def test_district_relabelling_invariance(setup):
    env, g, actor, obs = setup
    o = obs[0]; perm = np.random.default_rng(0).permutation(env.p)
    q = dict(o); q["a"] = perm[o["a"]].astype(np.int16)
    q["acts"] = o["acts"].copy(); q["acts"][:, 1] = perm[o["acts"][:, 1]]
    q["dist"] = np.empty_like(o["dist"]); q["dist"][perm] = o["dist"]
    with torch.no_grad():
        assert torch.allclose(policy_logits(actor, o), policy_logits(actor, q), atol=1e-5)


def test_gradients_reach_every_part(setup):
    env, g, actor, obs = setup
    critic = GraphCritic(critic_columns(env.F.state_blocks), g, (16,), gnn_hidden=8, gnn_layers=2, district_layers=2)
    its = [item(o) for o in obs]; K = max(n for _, n in its)
    X = torch.zeros(len(obs), K, env.F.dim); M = torch.zeros(len(obs), K, dtype=torch.bool)
    for b, (o, (_, n)) in enumerate(zip(obs, its)):
        X[b, :n] = torch.as_tensor(o["x"][:n]); M[b, :n] = True
    ctx = build_ctx(g, [it for it, _ in its], K)
    S = torch.as_tensor(np.stack([o["s"] for o in obs]))
    loss = -actor.dist(X, M, ctx).entropy().mean() + actor.logits(X, M, ctx)[M].mean() + critic(S, ctx).pow(2).mean()
    actor.zero_grad(); critic.zero_grad(); loss.backward()
    for m in (actor, critic):
        for name in ("body.tin.weight", "body.tl.0.weight", "body.din.weight", "body.dl.0.weight"):
            assert m.get_parameter(name).grad.abs().sum() > 0, name
    assert actor.head[0].weight.grad.abs().sum() > 0 and critic.mlp[0].weight.grad.abs().sum() > 0


def test_checkpoint_round_trip(setup, tmp_path):
    env, g, actor, obs = setup
    ck = {"model": actor.state_dict(), "dim": env.F.dim, "hidden": [32, 16], "arch": "gnn",
          "gnn": {"gnn_hidden": 8, "gnn_layers": 2, "district_layers": 2}, "gnn_head": "relu"}
    torch.save(ck, tmp_path / "m.pt")
    a2 = load_actor(torch.load(tmp_path / "m.pt", weights_only=False), env)
    with torch.no_grad():
        assert torch.allclose(policy_logits(actor, obs[0]), policy_logits(a2, obs[0]))


def test_ppo_smoke_gnn(tmp_path):
    from experiments import train_ppo
    import pandas as pd, glob
    train_ppo.main(["--state", "NM", "--arch", "gnn", "--total-timesteps", "512", "--num-steps", "64",
                    "--horizon", "40", "--eval-horizon", "60", "--eval-episodes", "2", "--pool-size", "3",
                    "--explore-tol", "0.03", "--gnn-hidden", "8", "--norm-steps", "100", "--out-dir", str(tmp_path)])
    run = glob.glob(str(tmp_path / "NM_congress_ppo_gnn_*"))[0]
    E = pd.read_csv(run + "/eval.csv")
    assert set(E.method) == {"agent", "agent_sample", "greedy"} and E.J_best.notna().all()
    ck = torch.load(run + "/model.pt", weights_only=False)
    assert ck["arch"] == "gnn" and ck["gnn"]["gnn_hidden"] == 8


def test_endpoints_readout(setup, tmp_path):
    """readout="endpoints" drops the two neighbour means: 3H context, fast == explicit, and the
    choice survives a checkpoint round trip."""
    env, g, _, obs = setup
    torch.manual_seed(1)
    a = GraphActor(env.F.dim, g, (32, 16), gnn_hidden=8, gnn_layers=2, district_layers=2, readout="endpoints")
    with torch.no_grad():
        for p in a.head.parameters():
            p.normal_(0, 0.3)
    assert a.head[0].in_features == env.F.dim + 3 * 8 and a.parts == ("e_i", "g_src", "g_dst")
    (it, n) = item(obs[0])
    X = torch.as_tensor(obs[0]["x"][:n])[None]; M = torch.ones(1, n, dtype=torch.bool)
    ctx = build_ctx(g, [it], n)
    with torch.no_grad():
        assert a.context(ctx).shape == (1, n, 24)
        assert torch.allclose(a.logits(X, M, ctx), a.logits_explicit(X, M, ctx), atol=1e-5)
    ck = {"model": a.state_dict(), "dim": env.F.dim, "hidden": [32, 16], "arch": "gnn", "gnn_head": "relu",
          "gnn": {"gnn_hidden": 8, "gnn_layers": 2, "district_layers": 2, "readout": "endpoints"}}
    a2 = load_actor(ck, env)
    with torch.no_grad():
        assert torch.allclose(policy_logits(a, obs[0]), policy_logits(a2, obs[0]))
