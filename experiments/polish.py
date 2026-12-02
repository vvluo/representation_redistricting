"""Greedy polish: does a trained agent's map get better than greedy's once greedy finishes it?

    python -m experiments.polish outputs/sweeps/probe6 --state GA [--coi-tag _representable]

For every run of the state in the sweep (maps.npz + weights.json), each eval rollout's best map
(argmax agent, sampled agent a ~ pi, greedy; --methods) is polished with the run's own reward:
from that map, repeatedly take the legal move with the largest immediate reward while it is
positive (a local optimum), up to --max-steps; the
polished map is the best valid map visited (valid = within tol and, if the run used it, no
district below valid-pp-min).  Both the agent's and greedy's best maps are polished, so the
comparison is fair.  Reports per heuristic / algorithm / method: the objective J, mean
Polsby-Popper and, with --coi-tag, community fragmentation F on the submitted communities
(redistricting.coi; overall and per aligned group) for start, best and best + polish.
Writes <sweep>/polish_<ST><suffix>.csv and .npz (the polished maps); --match / --suffix split the
runs across jobs.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv, run_env_kw
from redistricting.states import water_for_maps


def heuristic(w):
    return next((p for p in ("coh", "pair", "tm") if any(k.startswith(p + "_") for k in w)), "threshold")


def polish(env, a, max_steps):
    obs, info = env.reset(options={"start": a})
    steps = 0
    while steps < max_steps and len(env.cand) and env.cand_reward.max() > 1e-12:
        obs, r, term, trunc, info = env.step(int(np.argmax(env.cand_reward)))
        steps += 1
        if term:
            break
    return (env.best_assignment if env.best_assignment is not None else env.start_assignment).copy(), steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--state", required=True)
    ap.add_argument("--max-steps", type=int, default=5000); ap.add_argument("--coi-tag")
    ap.add_argument("--match", default="", help="only runs whose folder name contains this (e.g. _ppo_explore0.03_s1_)")
    ap.add_argument("--suffix", default="", help="output polish_<ST><suffix>.csv/.npz (for split jobs)")
    ap.add_argument("--methods", default="agent,agent_sample,greedy",
                    help="eval rollouts to polish: agent (argmax), agent_sample (a ~ pi), greedy")
    A = ap.parse_args(argv)
    st = A.state.upper(); rows, maps = [], []; methods = set(A.methods.split(","))
    coi = None
    for d in sorted(glob.glob(str(Path(A.sweep) / "runs" / f"{st}_*"))):
        if not Path(d, "maps.npz").exists() or A.match not in Path(d).name:
            continue
        args = json.load(open(Path(d, "args.json"))); W = json.load(open(Path(d, "weights.json")))
        weights = W.get("raw_weights") or json.loads(args["weights"])
        Z = np.load(Path(d, "maps.npz"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = RedistrictingEnv(st, args.get("level", "congress"), tol=args.get("tol"),
                                   explore_tol=args.get("explore_tol"), weights=weights, horizon=10 ** 9,
                                   pool=Z["start"][:1], valid_pp_min=args.get("valid_pp_min"),
                                   **run_env_kw(args),
                                   water=args.get("water") or water_for_maps(st, args.get("level", "congress"),
                                                                             Z["start"].shape[1]))
        if A.coi_tag and coi is None:
            from redistricting import coi as C
            coi = C.load(env.g, st, A.coi_tag, p=env.p); coi.align(env.F)
        for j in range(len(Z["method"])):
            m = str(Z["method"][j])
            if m not in methods:
                continue
            best = Z["best"][j].astype(np.int64)
            pol, steps = polish(env, best, A.max_steps)
            maps.append(pol)
            for kind, a in (("start", Z["start"][j].astype(np.int64)), ("best", best), ("polished", pol)):
                ev = env.evaluate(a)
                row = {"run": Path(d).name, "heuristic": heuristic(json.loads(args["weights"])),
                       "algo": args.get("algo", "ppo"), "method": m, "start": int(Z["start_idx"][j]), "kind": kind,
                       "J": ev["J"], "mean_pp": float(np.mean(ev["district_pp"])), "min_pp": ev["min_pp"],
                       "polish_steps": steps if kind == "polished" else 0}
                if coi is not None:
                    row.update({k: float(v[0]) for k, v in coi.score_many(a[None], env.p).items()})
                rows.append(row)
        print(f"{Path(d).name}: polished {sum(1 for x in Z['method'] if str(x) in methods)} maps", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(Path(A.sweep) / f"polish_{st}{A.suffix}.csv", index=False)
    np.savez_compressed(Path(A.sweep) / f"polish_{st}{A.suffix}.npz", maps=np.array(maps, dtype=np.int8))
    R["who"] = np.where(R.method == "greedy", "greedy", R.algo + np.where(R.method == "agent_sample", " sampled", " agent"))
    show = ["J", "mean_pp", "min_pp"] + [c for c in ("F", "F_black", "F_poverty", "F_asian") if c in R]
    M = R.groupby(["heuristic", "who", "kind"])[show].median().unstack("kind")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\nmedian over runs and starts (J is on each run's own reward scale; compare within a row)")
    print(M.round(4).to_string())
    print("\nmedian greedy polish steps:", R[R.kind == "polished"].groupby("who").polish_steps.median().to_dict())
    return R


if __name__ == "__main__":
    main()
