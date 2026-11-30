"""Discrete SAC (experiments.train_sac): replay that stores each state once, and the update."""
import copy, math
import numpy as np
import torch
from experiments.train_sac import StateReplay, update, soft_policy, parse
from redistricting.rl.ppo import Actor
from redistricting.rl.qnet import QNetwork


def test_replay_links_next_state_to_following_slot():
    rb = StateReplay(4, 2, half=False, seed=0)
    S = [np.full((k + 1, 2), k, np.float32) for k in range(7)]      # state k has k+1 rows of value k
    # episode A: s0 -> s1 -> s2 (ends, next s3 stored explicitly); episode B: s4 -> s5 -> s6 ...
    rb.add(S[0], 0, 1.0, False, False); rb.add(S[1], 0, 1.0, False, False)
    rb.add(S[2], 0, 1.0, True, True, S[3]); rb.add(S[4], 0, 1.0, False, False)
    rb.add(S[5], 0, 1.0, False, False)                               # overwrites slot 0 (s0)
    assert [len(rb._next(k)) for k in (1, 2, 3)] == [3, 4, 6]          # s1 -> s2, s2 -> s3 (stored), s4 -> s5
    for _ in range(20):                                                # the newest slot (s5) is never sampled
        X, M, a, r, d, X2, M2 = rb.sample(8)
        nx = X2[:, 0, 0].numpy(); cur = X[:, 0, 0].numpy()
        assert 5 not in cur and np.all((nx == cur + 1) | (cur == 2) & (nx == 3))


def test_update_runs_and_targets_are_finite():
    torch.manual_seed(0); dim = 5
    actor, q1, q2 = Actor(dim, (8,)), QNetwork(dim, (8,)), QNetwork(dim, (8,))
    t1, t2 = copy.deepcopy(q1), copy.deepcopy(q2)
    log_alpha = torch.tensor(math.log(0.1), requires_grad=True)
    opts = {"q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), 1e-3),
            "pi": torch.optim.Adam(actor.parameters(), 1e-3), "alpha": torch.optim.Adam([log_alpha], 1e-3)}
    args = parse(["--gamma", "0.9"])
    rb = StateReplay(64, dim, seed=1); rng = np.random.default_rng(0)
    for t in range(40):
        n = int(rng.integers(1, 6))
        rb.add(rng.normal(size=(n, dim)), int(rng.integers(n)), float(rng.normal()), t % 13 == 12, t % 13 == 12,
               np.zeros((0, dim)) if t % 13 == 12 else None)
    s = update(rb.sample(16), actor, q1, q2, t1, t2, log_alpha, opts, args)
    assert all(np.isfinite(v) for v in s.values())
    X, M, *_ = rb.sample(4)
    p, lp = soft_policy(actor, X, M)
    assert torch.allclose(p.sum(-1), torch.ones(4), atol=1e-5) and float(p[~M].abs().sum()) == 0.0
