"""Longer evaluation rollouts: does a trained policy keep finding better maps past the 400-move horizon?

    python -m experiments.long_rollout outputs/sweeps/probe7 --state GA --match _ppo_explore0.03_s1_ \\
        --gamma 0.3 --horizon 1600 --samples 3 --coi-tag _representable --suffix _ppo1
    python -m experiments.long_rollout outputs/sweeps/probe7 --state GA --match _ppo_explore0.03_s1_ \\
        --walker --temps 0.1,0.3,1 --horizon 1600 --samples 3 --suffix _walk1

No retraining: each matched run's saved actor (model.pt; PPO or SAC) plays --samples sampled
rollouts (a ~ pi) of --horizon moves from each of the run's held-out starts, and the best valid
map so far (valid = within tol and, if the run used it, no district below valid-pp-min) is
recorded at every checkpoint (400, 800, ... by default).  With --walker the policy is replaced
by a reward-weighted random walker that knows nothing learned: it picks each legal move with
probability proportional to exp(r / (T sd(r))), r the moves' immediate rewards in that state and
T each of --temps (small T ~ greedy, large T ~ uniform); it runs once per (heuristic, seed) of
the matched runs, which share reward weights.  Same horizon, samples and checkpoints, so the two
are directly comparable: if the walker matches the policy, the policy's gain over greedy comes
from the noisy search, not from what it learned.
Writes <sweep>/long_<ST><suffix>.csv (J and, with --coi-tag, community fragmentation F of each
best-so-far map).  Compare with greedy to convergence in polish_control_<ST>*.csv.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv, run_env_kw
from redistricting.rl.ppo import load_actor, policy_logits
from redistricting.states import water_for_maps
from experiments.polish import heuristic


def play(env, a0, horizon, checkpoints, pick):
    """One rollout from a0; {checkpoint: (best J, best map)} with best = best valid map so far."""
    obs, _ = env.reset(options={"start": a0}); out = {}
    for t in range(1, horizon + 1):
        n = int(obs["mask"].sum())
        if n == 0:
            break
        obs, _, term, _, _ = env.step(pick(obs, n))
        if t in checkpoints:
            out[t] = (env.best_J, None if env.best_assignment is None else env.best_assignment.copy())
        if term:
            break
    last = (env.best_J, None if env.best_assignment is None else env.best_assignment.copy())
    return {c: out.get(c, last) for c in checkpoints}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("sweep"); a("--state", required=True); a("--match", default="_ppo_")
    a("--gamma", type=float, help="only runs with this gamma"); a("--steps", type=int, help="only runs with this many training steps")
    a("--horizon", type=int, default=1600); a("--every", type=int, default=400, help="checkpoint spacing")
    a("--samples", type=int, default=3); a("--seed", type=int, default=0)
    a("--walker", action="store_true"); a("--temps", default="0.1,0.3,1")
    a("--coi-tag"); a("--suffix", default="")
    A = ap.parse_args(argv)
    st = A.state.upper(); cps = list(range(A.every, A.horizon + 1, A.every)); rows = []; coi = None; seen = set()
    for d in sorted(glob.glob(str(Path(A.sweep) / "runs" / f"{st}_*"))):
        if A.match not in Path(d).name or not Path(d, "model.pt").exists():
            continue
        args = json.load(open(Path(d, "args.json")))
        if (A.gamma is not None and args["gamma"] != A.gamma) or (A.steps and args["total_timesteps"] != A.steps):
            continue
        h = heuristic(json.loads(args["weights"])); key = (h, args["seed"])
        if A.walker and key in seen:
            continue
        seen.add(key)
        Z = np.load(Path(d, "maps.npz")); lv = args.get("level", "congress")
        W = json.load(open(Path(d, "weights.json")))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = RedistrictingEnv(st, lv, tol=args.get("tol"), explore_tol=args.get("explore_tol"),
                                   weights=W.get("raw_weights") or json.loads(args["weights"]), horizon=10 ** 9,
                                   pool=Z["start"][:1], valid_pp_min=args.get("valid_pp_min"),
                                   **run_env_kw(args),
                                   water=args.get("water") or water_for_maps(st, lv, Z["start"].shape[1]))
        if A.coi_tag and coi is None:
            from redistricting import coi as C
            coi = C.load(env.g, st, A.coi_tag, p=env.p); coi.align(env.F)
        starts = {int(i): Z["start"][j].astype(np.int64) for j, i in enumerate(Z["start_idx"])}
        rng = np.random.default_rng([A.seed, int(args["seed"]), len(h)])
        if A.walker:
            pickers = {}
            for T in (float(x) for x in A.temps.split(",")):
                def pk(obs, n, T=T):
                    r = env.cand_reward[:n]; z = r / (T * max(r.std(), 1e-12))
                    p = np.exp(z - z.max()); return int(rng.choice(n, p=p / p.sum()))
                pickers[f"walker_T{T:g}"] = pk
        else:
            ck = torch.load(Path(d, "model.pt"), weights_only=False)
            actor = load_actor(ck, env)
            gen = torch.Generator().manual_seed(int(args["seed"]))

            def pk(obs, n):
                with torch.no_grad():
                    return int(torch.multinomial(torch.softmax(policy_logits(actor, obs), 0), 1, generator=gen))
            pickers = {f"{ck.get('algo', args.get('algo', 'ppo'))}_sample": pk}
        for i, a0 in sorted(starts.items()):
            J0 = env.evaluate(a0)["J"]
            for name, pick in pickers.items():
                for s in range(A.samples):
                    for c, (J, m) in play(env, a0, A.horizon, cps, pick).items():
                        row = {"run": Path(d).name, "heuristic": h, "seed": int(args["seed"]),
                               "algo": args.get("algo", "ppo"), "gamma": args["gamma"], "steps": args["total_timesteps"],
                               "method": name, "start": i, "sample": s, "checkpoint": c, "J_start": J0,
                               "J": J if m is not None else np.nan}
                        if coi is not None and m is not None:
                            row.update({k: float(v[0]) for k, v in coi.score_many(m[None], env.p).items()})
                        rows.append(row)
        print(f"{Path(d).name}: {len(starts)} starts x {len(pickers)} x {A.samples} rollouts of {A.horizon}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(Path(A.sweep) / f"long_{st}{A.suffix}.csv", index=False)
    if len(R):
        print(R.groupby(["heuristic", "method", "checkpoint"]).J.median().unstack("checkpoint").round(1).to_string())
    return R


if __name__ == "__main__":
    main()
