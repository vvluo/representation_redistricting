"""PPO on the redistricting env, following cleanrl/ppo.py.

Actor and critic (redistricting/rl/ppo.py):
    pi_theta(a | s) = softmax_a  W_pi^T h_theta(x(s, a)) + b_pi     over the legal flips
    V_phi(s)        = MLP_phi(x_state(s))
h_theta is the Q-network's embedding (same class, same 120 -> 84 default), so
--init-embedding can start it from a trained DQN/DDQN model.pt.  x_state is the map's
features that belong to no single flip: districts + family blocks by default; add
--critic-phi (objective levels phi(s)) and --critic-time (t / horizon) to give the
critic more.  --baseline expected adds b(s) = sum_a pi(a|s) r(s, a), the policy's exact expected
immediate reward (every candidate's reward is computed anyway), to V_phi, which then only learns the
remainder; the advantage becomes r(s, a) - E_pi[r] + gamma-discounted future terms.

Same loop and defaults as CleanRL where they apply (Adam 2.5e-4 annealed to 0, 4 envs
x 128 steps per rollout, GAE gamma 0.99 lambda 0.95, 4 epochs x 4 minibatches, clip
0.2, clipped value loss, entropy 0.01, value 0.5, grad norm 0.5).  Differences, all
forced by the env: the policy is a softmax over a variable number of legal rows (padded
per minibatch and masked); features are standardised and rewards rescaled once from a
short random rollout (as train_dqn); truncation at the horizon bootstraps,
r_T += gamma V(s_T), instead of treating the time limit as termination.

    python -m experiments.train_ppo --state IA --level congress --total-timesteps 100000

Writes outputs/runs/<run>/{args.json, weights.json, progress.csv, episodes.csv,
eval.csv, maps.npz, model.pt}; eval.csv has the same columns as train_dqn's (methods: agent =
argmax pi, agent_sample = a ~ pi, greedy = best one-step reward).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, json, random, sys, time, uuid
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv
from redistricting.rl.ppo import Actor, Critic, critic_columns, gae, pad, policy_logits
from experiments.train_dqn import rollout, save_maps


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--exp-name", default="ppo"); a("--seed", type=int, default=1)
    a("--torch-deterministic", type=int, default=1)
    # environment (as train_dqn)
    a("--state", default="IA"); a("--level", default="congress", choices=["congress", "house"])
    a("--tol", type=float, default=None); a("--explore-tol", type=float, default=None)
    a("--horizon", type=int, default=200); a("--pool-size", type=int, default=32)
    a("--eval-horizon", type=int, help="moves per held-out eval rollout (default: --horizon)")
    a("--pool-strategy", default="mixed", choices=["mixed", "recom"],
      help="starter maps: mixed initialisations + flip repair, or ReCom chain samples")
    a("--pool-pp-min", type=float, default=0.05, help="recom pools: drop plans with a district below this PP")
    a("--moves", default="flip", help="move types, comma-separated from flip,patch,recom,recomp (redistricting/rl/moves.py); "
      "recomp = previewed ReCom (sampled redraws, polished, offered with their exact reward)")
    a("--county-recom", action="store_true",
      help="county-aware ReCom: ReCom starts and ReCom moves cut along county lines (search.recom.tree_region)")
    a("--recomp-every", type=int, default=None, help="recomp: offer every this many moves (default 25)")
    a("--recomp-until", type=float, default=None, help="recomp: offer while t < this fraction of the horizon (default 0.5)")
    a("--recomp-pairs", type=int, default=None, help="recomp: district pairs per offer (default 2)")
    a("--recomp-k", type=int, default=None, help="recomp: redraws per pair (default 4)")
    a("--recomp-polish", type=int, default=None, help="recomp: greedy flips polishing each redraw (default 10)")
    a("--anneal", action="store_true",
      help="anneal shape and population: their weights x0.1 / x0.4 / x1 and band 8% / 5% / explore-tol over "
           "thirds of each episode (env DEFAULT_ANNEAL); the actor sees the phase, the critic t / horizon")
    a("--patch-sizes", default="3,6", help="patch move sizes (units per patch)")
    a("--patch-max", type=int, default=64, help="patch anchors drawn per step")
    a("--explore-tol-final", type=float, default=None,
      help="narrow the exploration band linearly from --explore-tol to this value over each episode")
    a("--no-gate", action="store_true",
      help="no dissimilarity gate: every group's coh_ / pair_ / tm_ terms at full strength")
    a("--reward-groups", default=None,
      help="restrict the reward terms of the families containing these groups to them (comma list, or top_ethnic)")
    a("--feature-set", default="v2", choices=["v1", "v2"],
      help="groups in the features / reward (redistricting.rl.groups.FEATURE_SETS): v1 = before the ACS tables, v2 = all")
    a("--water", default="drop", choices=["drop", "keep"],
      help="drop water-only tracts (no people, no land) before bridging; keep = graph of runs before 2026-11-29")
    a("--valid-pp-min", type=float, default=None,
      help="a map counts as valid (for 'best') only if no district is below this PP")
    a("--weights", default=None, help='JSON, e.g. \'{"compactness": 1, "poverty": 1}\'; default: env default')
    a("--normalized-weights", action="store_true",
      help="--weights are in units of each term's per-move std (as experiments/weight_grid.py)")
    # algorithm (CleanRL names and defaults)
    a("--total-timesteps", type=int, default=100000)
    a("--learning-rate", type=float, default=2.5e-4)
    a("--num-envs", type=int, default=4)
    a("--num-steps", type=int, default=128, help="steps per env per rollout")
    a("--anneal-lr", type=int, default=1)
    a("--gamma", type=float, default=0.99); a("--gae-lambda", type=float, default=0.95)
    a("--num-minibatches", type=int, default=4); a("--update-epochs", type=int, default=4)
    a("--norm-adv", type=int, default=1)
    a("--clip-coef", type=float, default=0.2); a("--clip-vloss", type=int, default=1)
    a("--ent-coef", type=float, default=0.01); a("--vf-coef", type=float, default=0.5)
    a("--max-grad-norm", type=float, default=0.5)
    a("--target-kl", type=float, default=None)
    # networks
    a("--hidden", default="120,84", help="h_theta, as the Q-network")
    a("--critic-hidden", default="64,64")
    a("--critic-phi", action="store_true", help="critic also sees the objective levels phi(s)")
    a("--critic-time", action="store_true", help="critic also sees t / horizon")
    a("--baseline", default="critic", choices=["critic", "expected"],
      help="value baseline: 'critic' = V_phi(s); 'expected' = b(s) + V_phi(s), b(s) = sum_a pi(a|s) r(s, a), "
           "the policy's exact expected immediate reward (every candidate's reward is known), so the critic "
           "learns only the remainder")
    a("--arch", default="mlp", choices=["mlp", "gnn"],
      help="mlp: actor on the flip rows only; gnn: rows + graph context (redistricting/rl/gnn.py)")
    a("--gnn-hidden", type=int, default=32); a("--gnn-layers", type=int, default=3, help="tract-graph hops")
    a("--district-layers", type=int, default=2, help="message-passing rounds on the district adjacency graph")
    a("--gnn-readout", default="full", choices=["full", "endpoints"],
      help="actor context per row: full = e_i, g_src, g_dst + mean e of i's neighbours in src / dst; endpoints = first three")
    a("--init-embedding", default=None, help="a DQN/DDQN model.pt: start h_theta (and its feature norm) from it")
    a("--reward-scale", default="auto", help="'auto' = 1 / std of random-rollout rewards, or a number")
    a("--norm-steps", type=int, default=1000)
    a("--eval-episodes", type=int, default=16)
    a("--eval-pool-seed", type=int, default=1000, help="held-out starter maps for evaluation")
    a("--out-dir", default="outputs/runs")
    return ap.parse_args(argv)


def legal(obs):
    return int(obs["mask"].sum())


def fit_scales(env, actor, critic, steps, seed, scale_arg, fit_actor_norm=True):
    """Random rollout: fit both feature standardisations and the reward scale."""
    rng = np.random.default_rng(seed); rows, states, rewards, dists = [], [], [], []
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        n = legal(obs)
        if n == 0:
            obs, _ = env.reset(); continue
        rows.append(obs["x"][:n][rng.choice(n, min(n, 16), replace=False)]); states.append(obs["s"]); dists.append(obs["dist"])
        obs, r, term, trunc, _ = env.step(int(rng.integers(n))); rewards.append(r)
        if term or trunc:
            obs, _ = env.reset()
    if fit_actor_norm:
        actor.norm.fit(np.vstack(rows))
    critic.norm.fit(critic.select(torch.as_tensor(np.array(states))).numpy())
    for m in (actor, critic):
        if hasattr(m, "body"):
            m.body.dnorm.fit(np.vstack(dists))
    sd = float(np.std(rewards))
    return (1.0 / sd if sd > 0 else 1.0) if scale_arg == "auto" else float(scale_arg)


def main(argv=None):
    args = parse(argv)
    tag = "ppo" + ("_gnn" if args.arch == "gnn" else "") + ("_ep" if args.arch == "gnn" and args.gnn_readout == "endpoints" else "") + (f"_explore{args.explore_tol}" if args.explore_tol else "")
    run = f"{args.state}_{args.level}_{tag}_s{args.seed}_{time.strftime('%m%d-%H%M%S')}_{uuid.uuid4().hex[:4]}"
    out = ROOT / args.out_dir / run; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = bool(args.torch_deterministic)

    weights = json.loads(args.weights) if args.weights else None
    def mk(horizon=args.horizon, **kw):
        kw.setdefault("d_gate", None if args.no_gate else "default")
        return _mk(horizon=horizon, **kw)
    _mk = lambda horizon=args.horizon, **kw: RedistrictingEnv(args.state, args.level, tol=args.tol, explore_tol=args.explore_tol,
                                       weights=weights, horizon=horizon, pool_strategy=args.pool_strategy, pool_pp_min=args.pool_pp_min, valid_pp_min=args.valid_pp_min, water=args.water, feature_set=args.feature_set, moves=args.moves,
                                       patch_sizes=tuple(int(k) for k in args.patch_sizes.split(",")), patch_max=args.patch_max,
                                       explore_tol_final=args.explore_tol_final, reward_groups=args.reward_groups,
                                       anneal="default" if args.anneal else None, county_recom=args.county_recom,
                                       recomp={k: getattr(args, f"recomp_{k}") for k in ("every", "until", "pairs", "k", "polish")
                                               if getattr(args, f"recomp_{k}") is not None}, **kw)
    envs = [mk(pool_size=args.pool_size) for _ in range(args.num_envs)]
    env = envs[0]
    sd = None
    if args.normalized_weights and weights:
        from experiments.weight_grid import gate_preserving_sd
        sd = gate_preserving_sd(env, lambda: mk(pool_size=args.pool_size, d_gate=None), seed=args.seed)
        weights = {k: v / sd[k] for k, v in weights.items()}
    for e in envs:
        if weights is not None:
            e.weights = dict(weights)
    json.dump({"raw_weights": env.weights, "term_sd": sd}, open(out / "weights.json", "w"), indent=1)

    hidden = tuple(int(h) for h in args.hidden.split(","))
    chidden = tuple(int(h) for h in args.critic_hidden.split(","))
    extra = [b for b, on in (("phi", args.critic_phi), ("time", args.critic_time or args.anneal)) if on]
    cols = critic_columns(env.F.state_blocks, extra)
    gnn = args.arch == "gnn"
    if gnn and args.moves != "flip":
        raise SystemExit("patch / recom / recomp moves are for the MLP actor (their rows have no tract-graph context)")
    if gnn and args.anneal:
        raise SystemExit("--anneal is for the MLP actor (the GNN actor has no schedule inputs)")
    if gnn and args.baseline == "expected":
        raise SystemExit("--baseline expected is for the MLP actor")
    expected = args.baseline == "expected"
    gk = dict(gnn_hidden=args.gnn_hidden, gnn_layers=args.gnn_layers, district_layers=args.district_layers, readout=args.gnn_readout)
    if gnn:
        from redistricting.rl.gnn import TractGraph, GraphActor, GraphCritic, build_ctx, extras
        if args.init_embedding:
            raise SystemExit("--init-embedding is for the MLP actor")
        graph = TractGraph(env.F)
        actor, critic = GraphActor(env.F.dim, graph, hidden, **gk), GraphCritic(cols, graph, chidden, **gk)
        item = lambda o, n: (o["a"], o["acts"][:n], o["dist"])
        vctx = lambda obs_list: build_ctx(graph, [item(o, 0) for o in obs_list], 1, neighbours=False)
    else:
        actor, critic = Actor(env.F.dim, hidden), Critic(cols, chidden)
    if args.init_embedding:
        actor.load_embedding(torch.load(args.init_embedding, weights_only=False))
    scale = fit_scales(env, actor, critic, args.norm_steps, args.seed, args.reward_scale,
                       fit_actor_norm=not args.init_embedding)
    params = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=args.learning_rate, eps=1e-5)
    E, T = args.num_envs, args.num_steps
    batch = E * T; mb = batch // args.num_minibatches
    iters = max(1, args.total_timesteps // batch)
    print(f"{run}: {env.state_abbr} {env.level} p={env.p} tol={env.tol} explore={env.explore_tol} "
          f"F={env.F.dim} x_state={len(cols)}/{env.F.state_dim} ({'+'.join(['districts', 'family'] + extra)}) "
          f"reward_scale={scale:.3g} weights={env.weights} | {iters} iterations x {batch} steps", flush=True)

    prog = csv.writer(open(out / "progress.csv", "w"))
    prog.writerow(["step", "lr", "pg_loss", "v_loss", "entropy", "old_approx_kl", "approx_kl", "clipfrac",
                   "explained_var", "mean_return", "sps", "share_patch", "share_recom", "recom_fail", "share_recomp"])
    eps_log = csv.writer(open(out / "episodes.csv", "w"))
    eps_log.writerow(["step", "return", "length", "J_final", "best_J", "final_within_tol", "cracked_final"])

    def eb(e, o, probs=None):
        """b(s) = sum_a pi(a|s) r(s, a) in scaled reward units, for e's current observation o (--baseline expected)."""
        n = legal(o)
        if not expected or n == 0:
            return 0.0
        if probs is None:
            with torch.no_grad():
                probs = torch.softmax(actor(torch.as_tensor(o["x"][:n])), 0)
        cr = np.asarray(e.cand_reward[:n], float)
        return scale * float(probs.numpy().astype(float) @ np.where(np.isfinite(cr), cr, 0.0))

    obs = [e.reset(seed=args.seed + k)[0] for k, e in enumerate(envs)]
    done = torch.zeros(E); ep_ret = np.zeros(E); ep_len = np.zeros(E, int)
    step = 0; t0 = time.time(); recent = []; kinds = {"flip": 0, "patch": 0, "recom": 0, "recomp": 0}; fails = 0
    for it in range(1, iters + 1):
        if args.anneal_lr:
            opt.param_groups[0]["lr"] = (1.0 - (it - 1) / iters) * args.learning_rate
        rows = [[None] * E for _ in range(T)]; items = [[None] * E for _ in range(T)]
        if gnn:                                               # parameters fixed until the update
            actor.cache(); critic.body.cache(graph)
        S = torch.zeros(T, E, env.F.state_dim); A = torch.zeros(T, E, dtype=torch.long)
        LP = torch.zeros(T, E); R = torch.zeros(T, E); D = torch.zeros(T, E); V = torch.zeros(T, E)
        B = torch.zeros(T, E)                                  # b(s) part of V (--baseline expected)
        for t in range(T):
            step += E
            D[t] = done
            for k, e in enumerate(envs):
                n = legal(obs[k]); x = obs[k]["x"][:n].copy(); s = torch.as_tensor(obs[k]["s"])
                rows[t][k] = x; S[t, k] = s
                with torch.no_grad():
                    if gnn:                                   # extras kept for the update
                        it_ = item(obs[k], n)
                        items[t][k] = (it_[0].copy(), it_[1].copy(), it_[2].copy(), extras(graph, it_[0], it_[1]))
                        c1 = build_ctx(graph, [items[t][k]], n)
                        V[t, k] = critic(s[None], c1)[0]
                        if n:
                            dist = actor.dist(torch.as_tensor(x)[None], torch.ones(1, n, dtype=torch.bool), c1)
                            a = dist.sample()[0]; A[t, k] = a; LP[t, k] = dist.log_prob(a[None])[0]
                    else:
                        V[t, k] = critic(s)
                        if n:
                            dist = actor.dist(torch.as_tensor(x), torch.ones(n, dtype=torch.bool))
                            a = dist.sample(); A[t, k] = a; LP[t, k] = dist.log_prob(a)
                        if expected:
                            B[t, k] = eb(e, obs[k], dist.probs if n else None); V[t, k] += B[t, k]
                nobs, r, term, trunc, info = e.step(int(A[t, k]) if n else 0)
                if "kind" in info:
                    kinds[info["kind"]] += 1
                    fails += info["kind"] == "recom" and info["dphi"] and not any(info["dphi"].values())
                rr = r * scale
                if trunc and not term:                         # time limit: bootstrap from V(s_T)
                    with torch.no_grad():
                        sT = torch.as_tensor(nobs["s"])
                        rr += args.gamma * (float(critic(sT[None], vctx([nobs]))[0] if gnn else critic(sT)) + eb(e, nobs))
                R[t, k] = rr; ep_ret[k] += r; ep_len[k] += 1
                if n == 0:
                    term = True                               # no legal flip: nothing to learn here
                if term or trunc:
                    eps_log.writerow([step, ep_ret[k], ep_len[k], info["J"], info["best_J"], info["within_tol"],
                                      sum(info["cracked"].values())])
                    recent.append(ep_ret[k]); ep_ret[k] = 0; ep_len[k] = 0
                    nobs, _ = e.reset()
                obs[k] = nobs; done[k] = float(term or trunc)

        with torch.no_grad():
            sN = torch.as_tensor(np.array([o["s"] for o in obs]))
            nv = critic(sN, vctx(obs)) if gnn else critic(sN)
            if expected:
                nv = nv + torch.tensor([eb(e, obs[k]) for k, e in enumerate(envs)], dtype=nv.dtype)
        if gnn:
            actor.uncache(); critic.body.uncache()
        adv, ret = gae(R, V, D, nv, done, args.gamma, args.gae_lambda)

        # flatten; drop steps with no legal flip (their logprob is undefined)
        flat_rows = [rows[t][k] for t in range(T) for k in range(E)]
        flat_items = [items[t][k] for t in range(T) for k in range(E)]
        keep = np.array([len(x) > 0 for x in flat_rows])
        idx_all = np.flatnonzero(keep)
        bS, bA, bLP = S.reshape(-1, env.F.state_dim), A.reshape(-1), LP.reshape(-1)
        bAdv, bRet, bV, bB = adv.reshape(-1), ret.reshape(-1), V.reshape(-1), B.reshape(-1)
        rng = np.random.default_rng(args.seed * 100003 + it)
        clipfracs = []
        for epoch in range(args.update_epochs):
            perm = rng.permutation(idx_all)
            for st in range(0, len(perm), mb):
                ix = perm[st:st + mb]
                X, M = pad([flat_rows[i] for i in ix], env.F.dim)
                ix_t = torch.as_tensor(ix)
                if gnn:
                    ctx = build_ctx(graph, [flat_items[i] for i in ix], X.shape[1])
                    dist = actor.dist(X, M, ctx); newv = critic(bS[ix_t], ctx)
                else:
                    dist = actor.dist(X, M); newv = critic(bS[ix_t]) + bB[ix_t]
                newlp = dist.log_prob(bA[ix_t]); ent = dist.entropy()
                logratio = newlp - bLP[ix_t]; ratio = logratio.exp()
                with torch.no_grad():
                    old_kl = (-logratio).mean(); kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(float(((ratio - 1).abs() > args.clip_coef).float().mean()))
                a_ = bAdv[ix_t]
                if args.norm_adv and len(ix) > 1:
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                if args.clip_vloss:
                    vc = bV[ix_t] + (newv - bV[ix_t]).clamp(-args.clip_coef, args.clip_coef)
                    vl = 0.5 * torch.max((newv - bRet[ix_t]) ** 2, (vc - bRet[ix_t]) ** 2).mean()
                else:
                    vl = 0.5 * ((newv - bRet[ix_t]) ** 2).mean()
                loss = pg - args.ent_coef * ent.mean() + args.vf_coef * vl
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, args.max_grad_norm); opt.step()
            if args.target_kl is not None and float(kl) > args.target_kl:
                break

        yv, yr = bV[idx_all].numpy(), bRet[idx_all].numpy()
        var = np.var(yr); ev_ = float("nan") if var == 0 else 1 - np.var(yr - yv) / var
        sps = int(step / (time.time() - t0))
        mret = float(np.mean(recent[-20:])) if recent else float("nan")
        nk = max(1, sum(kinds.values()))
        prog.writerow([step, opt.param_groups[0]["lr"], float(pg), float(vl), float(ent.mean()), float(old_kl),
                       float(kl), float(np.mean(clipfracs)), ev_, mret, sps, kinds["patch"] / nk, kinds["recom"] / nk, fails,
                       kinds["recomp"] / nk])
        kinds = {"flip": 0, "patch": 0, "recom": 0, "recomp": 0}; fails = 0
        if it % max(1, iters // 10) == 0 or it == iters:
            print(f"step {step}  ret {mret:.4g}  pg {float(pg):.3g}  v {float(vl):.3g}  H {float(ent.mean()):.3g}  "
                  f"kl {float(kl):.3g}  clip {np.mean(clipfracs):.2f}  EV {ev_:.2f}  SPS {sps}", flush=True)

    torch.save({"model": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args), "dim": env.F.dim,
                "names": env.F.names, "hidden": hidden, "critic_hidden": chidden, "critic_cols": cols,
                "state_names": env.F.state_names, "reward_scale": scale, "algo": "ppo", "arch": args.arch,
                **({"gnn": gk, "gnn_head": "relu"} if gnn else {})}, out / "model.pt")

    # evaluation on held-out starts, as train_dqn: argmax pi, a ~ pi, and greedy one-step reward
    eh = args.eval_horizon or args.horizon
    if gnn:
        actor.cache()
    ev = mk(horizon=eh, pool_size=args.eval_episodes, pool_seed=args.eval_pool_seed, max_actions=env.max_actions)
    ev.weights = dict(env.weights)
    overlap = len({a.tobytes() for a in ev.pool} & {a.tobytes() for a in env.pool})
    erng = torch.Generator().manual_seed(args.seed)

    def agent(o):
        with torch.no_grad():
            return int(policy_logits(actor, o).argmax())

    def agent_sample(o):
        with torch.no_grad():
            p = torch.softmax(policy_logits(actor, o), 0)
            return int(torch.multinomial(p, 1, generator=erng))

    def greedy(o):                                     # flips only: the same baseline in every arm
        r = np.where(ev.cand_kind == 0, ev.cand_reward, -np.inf)
        return int(np.argmax(r))
    out_rows, maps = [], []
    sched = ev.anneal
    for i in range(len(ev.pool)):
        for name, pick in (("agent", agent), ("agent_sample", agent_sample), ("greedy", greedy)):
            # greedy is the plain baseline in every arm: full weights, fixed band, no previewed ReCom
            ev.anneal = None if name == "greedy" else sched; ev.offer_recomp = name != "greedy"
            out_rows.append({"start": i, "method": name, **rollout(ev, pick, i, eh)})
            maps.append(ev.rollout_maps)
    save_maps(out, out_rows, maps)
    print(f"eval on {len(ev.pool)} held-out starts ({overlap} also in the training pool)")
    with open(out / "eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    import pandas as pd
    Ev = pd.DataFrame(out_rows)
    Ev["dJ_final"] = Ev.J_final - Ev.J_start; Ev["dJ_best"] = Ev.J_best - Ev.J_start
    print(Ev.groupby("method")[["dJ_final", "dJ_best", "final_within_tol", "cracked_start",
                                "cracked_final", "cracked_best"]].mean().round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return out


if __name__ == "__main__":
    main()
