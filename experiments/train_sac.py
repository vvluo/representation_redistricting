"""Discrete soft actor-critic (SAC) on the redistricting env (Christodoulou 2019, as cleanrl/sac_atari.py).

Same action space as train_dqn / train_ppo: every legal flip is one feature row x(s, a), and
every network scores rows, so the action set may change size from state to state.

    pi(a | s)     = softmax over legal rows of the actor's logit l(s, a)      (ppo.Actor)
    Q_k(s, a)     = w_k^T h_k(x(s, a)) + b_k,  k = 1, 2                       (qnet.QNetwork)
    V(s')         = sum_a' pi(a'|s') [min_k Qbar_k(s', a') - alpha log pi(a'|s')]   (exact sum, discrete)
    y             = r + gamma (1 - d) V(s')                     d = 1 only on termination
    L_Q           = sum_k (Q_k(s, a) - y)^2
    L_pi          = sum_a pi(a|s) [alpha log pi(a|s) - min_k Q_k(s, a)]
    L_alpha       = log alpha (H[pi(.|s)] - H_target(s)),   H_target(s) = c log n_legal(s)

Qbar are Polyak-averaged target copies (tau per update).  The entropy target scales with each
state's own number of legal flips (c = --target-entropy-scale), since that number varies from
hundreds to thousands; a fixed target in nats would mean near-uniform play in one state and
near-greedy play in another.

Replay stores each visited state's legal rows once, in float16 (--store-half): a transition's
next state is the following slot's state unless the episode ended there, when the next rows are
stored with it.  Memory ~ buffer x mean legal moves x F x 2 bytes (half the DDQN buffer at the
same size, since DDQN keeps float32 next rows only and SAC needs both ends).

Evaluation is train_ppo's: argmax pi ("agent"), a ~ pi ("agent_sample") and greedy one-step
reward, on the same held-out starts and horizon.

    python -m experiments.train_sac --state GA --total-timesteps 16384 --horizon 400 --gamma 0.9

Writes outputs/runs/<run>/{args.json, weights.json, progress.csv, episodes.csv, eval.csv, maps.npz, model.pt}.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, copy, csv, json, math, random, sys, time, uuid
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv
from redistricting.rl.qnet import QNetwork, soft_update
from redistricting.rl.ppo import Actor, NEG
from experiments.train_dqn import legal, rollout, save_maps


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--exp-name", default="sac"); a("--algo", default="sac", choices=["sac"]); a("--seed", type=int, default=1)
    a("--torch-deterministic", type=int, default=1)
    # environment (as train_dqn)
    a("--state", default="IA"); a("--level", default="congress", choices=["congress", "house"])
    a("--tol", type=float, default=None); a("--explore-tol", type=float, default=None)
    a("--horizon", type=int, default=200); a("--pool-size", type=int, default=32)
    a("--pool-strategy", default="mixed", choices=["mixed", "recom"])
    a("--pool-pp-min", type=float, default=0.05)
    a("--feature-set", default="v2", choices=["v1", "v2"],
      help="groups in the features / reward (redistricting.rl.groups.FEATURE_SETS): v1 = before the ACS tables, v2 = all")
    a("--water", default="drop", choices=["drop", "keep"])
    a("--valid-pp-min", type=float, default=None)
    a("--weights", default=None); a("--normalized-weights", action="store_true")
    # algorithm
    a("--total-timesteps", type=int, default=50000)
    a("--buffer-size", type=int, default=4096)
    a("--gamma", type=float, default=0.9)
    a("--tau", type=float, default=0.005, help="Polyak rate of the target critics, per update")
    a("--batch-size", type=int, default=64)
    a("--learning-starts", type=int, default=1000)
    a("--policy-lr", type=float, default=3e-4); a("--q-lr", type=float, default=3e-4)
    a("--train-frequency", type=int, default=10, help="env steps per update (DDQN's 10 = same compute budget)")
    a("--updates-per-train", type=int, default=1, help="replay ratio: gradient updates each time it trains")
    a("--alpha", type=float, default=0.05, help="initial (or, without --autotune, fixed) entropy temperature")
    a("--autotune", type=int, default=1)
    a("--target-entropy-scale", type=float, default=0.3, help="H_target(s) = scale x log(legal moves in s)")
    a("--hidden", default="120,84")
    a("--store-half", type=int, default=1, help="store replay rows in float16")
    a("--reward-scale", default="auto"); a("--norm-steps", type=int, default=1000)
    a("--eval-episodes", type=int, default=16); a("--eval-pool-seed", type=int, default=1000)
    a("--out-dir", default="outputs/runs")
    return ap.parse_args(argv)


class StateReplay:
    """Ring buffer of transitions that stores each state's legal rows once (see module doc)."""

    def __init__(self, cap, dim, half=True, seed=0):
        self.cap, self.dim = cap, dim
        self.dt = np.float16 if half else np.float32
        self.rows = [None] * cap; self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32); self.d = np.zeros(cap, np.float32)
        self.end = np.zeros(cap, bool); self.nxt = [None] * cap
        self.n = 0; self.i = 0; self.rng = np.random.default_rng(seed)

    def add(self, rows, a, r, terminated, ended, next_rows=None):
        k = self.i
        self.rows[k] = np.asarray(rows, self.dt); self.a[k] = a; self.r[k] = r
        self.d[k] = float(terminated); self.end[k] = ended
        self.nxt[k] = np.asarray(next_rows, self.dt) if ended else None
        self.i = (k + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def __len__(self):
        return self.n

    def _next(self, k):
        return self.nxt[k] if self.end[k] else self.rows[(k + 1) % self.cap]

    def sample(self, batch):
        newest = (self.i - 1) % self.cap                 # its successor is not stored yet
        ok = np.ones(self.n, bool)
        if not self.end[newest]:
            ok[newest] = False
        idx = self.rng.choice(np.flatnonzero(ok), size=batch)
        cur = [self.rows[k] for k in idx]; nx = [self._next(k) for k in idx]
        X, M = _pad(cur, self.dim); X2, M2 = _pad(nx, self.dim)
        return X, M, torch.as_tensor(self.a[idx]), torch.as_tensor(self.r[idx]), torch.as_tensor(self.d[idx]), X2, M2


def _pad(rows, dim):
    K = max(1, max(len(x) for x in rows))
    X = np.zeros((len(rows), K, dim), np.float32); M = np.zeros((len(rows), K), bool)
    for b, x in enumerate(rows):
        X[b, :len(x)] = x; M[b, :len(x)] = True
    return torch.as_tensor(X), torch.as_tensor(M)


def soft_policy(actor, X, M):
    """(pi, log pi) over rows, zero on padding."""
    lg = actor(X).masked_fill(~M, NEG)
    logp = torch.log_softmax(lg, -1)
    p = logp.exp() * M
    return p, torch.where(M, logp, torch.zeros_like(logp))


def update(batch, actor, q1, q2, t1, t2, log_alpha, opts, args):
    X, M, a, r, d, X2, M2 = batch
    alpha = float(log_alpha.exp())
    with torch.no_grad():
        p2, lp2 = soft_policy(actor, X2, M2)
        qn = torch.min(t1(X2), t2(X2)).masked_fill(~M2, 0.0)
        v = (p2 * (qn - alpha * lp2)).sum(-1)
        v = torch.where(M2.any(1), v, torch.zeros_like(v))
        y = r + args.gamma * (1 - d) * v
    xa = X[torch.arange(len(a)), a]
    qa1, qa2 = q1(xa), q2(xa)
    lq = F.mse_loss(qa1, y) + F.mse_loss(qa2, y)
    opts["q"].zero_grad(); lq.backward(); opts["q"].step()

    p, lp = soft_policy(actor, X, M)
    with torch.no_grad():
        qmin = torch.min(q1(X), q2(X)).masked_fill(~M, 0.0)
    lpi = (p * (alpha * lp - qmin)).sum(-1).mean()
    opts["pi"].zero_grad(); lpi.backward(); opts["pi"].step()

    H = -(p * lp).sum(-1).detach()
    Ht = args.target_entropy_scale * torch.log(M.sum(-1).clamp(min=1).float())
    la = torch.zeros(())
    if args.autotune:
        la = (log_alpha * (H - Ht)).mean()
        opts["alpha"].zero_grad(); la.backward(); opts["alpha"].step()
    soft_update(t1, q1, args.tau); soft_update(t2, q2, args.tau)
    return dict(q_loss=float(lq), pi_loss=float(lpi), alpha=float(log_alpha.exp()), entropy=float(H.mean()),
                target_entropy=float(Ht.mean()), q_values=float(qa1.mean()))


def fit_scales(env, nets, steps, seed, scale_arg):
    rng = np.random.default_rng(seed); rows, rewards = [], []
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        n = legal(obs)
        if n == 0:
            obs, _ = env.reset(); continue
        rows.append(obs["x"][:n][rng.choice(n, min(n, 16), replace=False)])
        obs, r, term, trunc, _ = env.step(int(rng.integers(n))); rewards.append(r)
        if term or trunc:
            obs, _ = env.reset()
    R = np.vstack(rows)
    for net in nets:
        net.norm.fit(R)
    sd = float(np.std(rewards))
    return (1.0 / sd if sd > 0 else 1.0) if scale_arg == "auto" else float(scale_arg)


def main(argv=None):
    args = parse(argv)
    tag = "sac" + (f"_explore{args.explore_tol}" if args.explore_tol else "")
    run = f"{args.state}_{args.level}_{tag}_s{args.seed}_{time.strftime('%m%d-%H%M%S')}_{uuid.uuid4().hex[:4]}"
    out = ROOT / args.out_dir / run; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = bool(args.torch_deterministic)
    rng = torch.Generator().manual_seed(args.seed)

    weights = json.loads(args.weights) if args.weights else None
    mk = lambda **kw: RedistrictingEnv(args.state, args.level, tol=args.tol, explore_tol=args.explore_tol,
                                       weights=weights, horizon=args.horizon, pool_strategy=args.pool_strategy,
                                       pool_pp_min=args.pool_pp_min, valid_pp_min=args.valid_pp_min, water=args.water, feature_set=args.feature_set, **kw)
    env = mk(pool_size=args.pool_size); sd = None
    if args.normalized_weights and weights:
        from experiments.weight_grid import gate_preserving_sd
        sd = gate_preserving_sd(env, lambda: mk(pool_size=args.pool_size, d_gate=None), seed=args.seed)
        weights = {k: v / sd[k] for k, v in weights.items()}
        env.weights = dict(weights)
    json.dump({"raw_weights": env.weights, "term_sd": sd}, open(out / "weights.json", "w"), indent=1)

    hidden = tuple(int(h) for h in args.hidden.split(","))
    actor, q1, q2 = Actor(env.F.dim, hidden), QNetwork(env.F.dim, hidden), QNetwork(env.F.dim, hidden)
    scale = fit_scales(env, (actor, q1, q2), args.norm_steps, args.seed, args.reward_scale)
    t1, t2 = copy.deepcopy(q1), copy.deepcopy(q2)
    log_alpha = torch.tensor(math.log(args.alpha), requires_grad=bool(args.autotune))
    opts = {"q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.q_lr),
            "pi": torch.optim.Adam(actor.parameters(), lr=args.policy_lr)}
    if args.autotune:
        opts["alpha"] = torch.optim.Adam([log_alpha], lr=args.q_lr)
    rb = StateReplay(args.buffer_size, env.F.dim, half=bool(args.store_half), seed=args.seed)
    print(f"{run}: {env.state_abbr} {env.level} p={env.p} tol={env.tol} explore={env.explore_tol} "
          f"F={env.F.dim} max_actions={env.max_actions} reward_scale={scale:.3g} weights={env.weights}", flush=True)

    cols = ["step", "q_loss", "pi_loss", "alpha", "entropy", "target_entropy", "q_values", "sps"]
    prog = csv.writer(open(out / "progress.csv", "w")); prog.writerow(cols)
    eps_log = csv.writer(open(out / "episodes.csv", "w"))
    eps_log.writerow(["step", "return", "length", "J_final", "best_J", "final_within_tol", "cracked_final"])
    obs, info = env.reset(seed=args.seed); ep_ret, ep_len = 0.0, 0
    t0 = time.time(); stats = None
    for step in range(args.total_timesteps):
        n = legal(obs)
        if n == 0:
            obs, info = env.reset(); continue
        rows = obs["x"][:n].copy()
        if step < args.learning_starts:
            a = int(torch.randint(n, (1,), generator=rng))
        else:
            with torch.no_grad():
                a = int(torch.multinomial(torch.softmax(actor(torch.as_tensor(rows)), 0), 1, generator=rng))
        nobs, r, term, trunc, info = env.step(a)
        ended = bool(term or trunc)
        rb.add(rows, a, r * scale, term, ended, nobs["x"][:legal(nobs)] if ended else None)
        ep_ret += r; ep_len += 1; obs = nobs
        if ended:
            eps_log.writerow([step, ep_ret, ep_len, info["J"], info["best_J"], info["within_tol"],
                              sum(info["cracked"].values())])
            obs, info = env.reset(); ep_ret, ep_len = 0.0, 0
        if step >= args.learning_starts and step % args.train_frequency == 0 and len(rb) > args.batch_size:
            for _ in range(args.updates_per_train):
                stats = update(rb.sample(args.batch_size), actor, q1, q2, t1, t2, log_alpha, opts, args)
            if step % 100 == 0:
                sps = int(step / (time.time() - t0))
                prog.writerow([step] + [stats[c] for c in cols[1:-1]] + [sps])
                if step % 5000 == 0:
                    print(f"step {step}  q_loss {stats['q_loss']:.4g}  q {stats['q_values']:.3g}  alpha {stats['alpha']:.3g}  "
                          f"H {stats['entropy']:.2f}/{stats['target_entropy']:.2f}  SPS {sps}", flush=True)

    torch.save({"model": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(), "args": vars(args),
                "dim": env.F.dim, "names": env.F.names, "hidden": hidden, "reward_scale": scale,
                "alpha": float(log_alpha.exp()), "algo": "sac"}, out / "model.pt")

    ev = mk(pool_size=args.eval_episodes, pool_seed=args.eval_pool_seed, max_actions=env.max_actions)
    ev.weights = dict(env.weights)
    overlap = len({a.tobytes() for a in ev.pool} & {a.tobytes() for a in env.pool})
    erng = torch.Generator().manual_seed(args.seed)

    def agent(o):
        with torch.no_grad():
            return int(actor(torch.as_tensor(o["x"][:legal(o)])).argmax())

    def agent_sample(o):
        with torch.no_grad():
            return int(torch.multinomial(torch.softmax(actor(torch.as_tensor(o["x"][:legal(o)])), 0), 1, generator=erng))

    def greedy(o):
        return int(np.argmax(ev.cand_reward))
    out_rows, maps = [], []
    for i in range(len(ev.pool)):
        for name, pick in (("agent", agent), ("agent_sample", agent_sample), ("greedy", greedy)):
            out_rows.append({"start": i, "method": name, **rollout(ev, pick, i, args.horizon)})
            maps.append(ev.rollout_maps)
    save_maps(out, out_rows, maps)
    print(f"eval on {len(ev.pool)} held-out starts ({overlap} also in the training pool)")
    with open(out / "eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    import pandas as pd
    Ev = pd.DataFrame(out_rows)
    Ev["dJ_best"] = Ev.J_best - Ev.J_start
    print(Ev.groupby("method")[["dJ_best", "final_within_tol"]].mean().round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return out


if __name__ == "__main__":
    main()
