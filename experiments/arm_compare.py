"""Compare the arms of a sweep on the same held-out starts, under one reward.

    python -m experiments.arm_compare outputs/sweeps/probe11_explore_oh --state OH [--coi-tag ""] [--ref base]

Arms are the sweep's algo entries (tasks.jsonl); each run is matched to its task by its args.
Arms can normalise weights differently (term_sd comes from each arm's own random walk), so every
start / best map and every greedy map is rescored under one weight set: the reference arm's
raw weights for the same budget and seed.  Per rollout:

  rel        (J(best) - J(start)) / (J(greedy) - J(start)), all under the common weights, where
             greedy is the reference arm's flips-only greedy rollout from the same start
  beat       J(best) > J(greedy)
  moved      population share whose district changed, start -> best and start -> final
  n_patch, n_recom   larger moves used (move-type arms)
  F, H, ESI  submitted-community splitting of the best map (with --coi-tag), minus greedy's

Plus per run: end-of-training entropy, training steps/s.  Writes <sweep>/arm_compare.csv.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv
from experiments.sweep import parse_args, load

KEYS = ["moves", "explore_tol", "explore_tol_final", "gamma", "horizon", "ent_coef", "total_timesteps", "seed",
        "weights", "arch", "reward_groups", "no_gate", "patch_sizes", "anneal", "baseline",
        "recomp_every", "recomp_until", "recomp_pairs", "recomp_k", "recomp_polish", "county_recom"]


DEFAULTS = {"moves": "flip", "explore_tol_final": None, "reward_groups": None, "no_gate": False,
            "patch_sizes": "3,6", "arch": "mlp", "anneal": False, "baseline": "critic",
            "recomp_every": None, "recomp_until": None, "recomp_pairs": None, "recomp_k": None, "recomp_polish": None, "county_recom": False}   # for runs saved before these flags existed


def run_key(a):
    return tuple(str(a.get(k, DEFAULTS.get(k))) for k in KEYS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--state", required=True)
    ap.add_argument("--coi-tag", default=None, help="score submitted-community splitting (\"\" for Districtr states)")
    ap.add_argument("--ref", default="base", help="reference arm: algo name or its suffix (ppo_base -> base)")
    A = ap.parse_args(argv)
    sw = Path(A.sweep); st = A.state.upper()
    arm_of = {}
    for t in load(sw, "tasks.jsonl"):
        if t["state"] != st:
            continue
        arm_of[run_key(vars(parse_args(t)))] = t["algo"].removeprefix("ppo_")
    runs = []
    for d in sorted(glob.glob(str(sw / "runs" / f"{st}_*"))):
        a = json.load(open(Path(d, "args.json")))
        arm = arm_of.get(run_key(a))
        if arm is None or not (Path(d, "maps.npz").exists() and Path(d, "eval.csv").exists()):
            continue
        runs.append((d, a, arm))
    ref = A.ref.removeprefix("ppo_")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w0 = json.loads(runs[0][1]["weights"])
        env = RedistrictingEnv(st, runs[0][1].get("level", "congress"), explore_tol=0.03, weights=w0, pool_size=1,
                               feature_set=runs[0][1].get("feature_set") or "v1")
    F = env.F
    coi = None
    if A.coi_tag is not None:
        from redistricting import coi as C
        coi = C.load(env.g, st, A.coi_tag, p=env.p)
    phi_cache = {}

    def phi(a):
        k = a.tobytes()
        if k not in phi_cache:
            phi_cache[k] = F.phi(F.state(a.astype(np.int64)))
        return phi_cache[k]

    # common weights: the reference arm's raw weights, per (budget, seed)
    W = {}
    for d, a, arm in runs:
        if arm == ref:
            W[(a["total_timesteps"], a["seed"])] = json.load(open(Path(d, "weights.json")))["raw_weights"]
    Jc = lambda a, w: sum(v * phi(a)[k] for k, v in w.items())
    greedy = {}                                       # (steps, seed, start) -> reference greedy best map
    for d, a, arm in runs:
        if arm != ref:
            continue
        Z = np.load(Path(d, "maps.npz"))
        for j, m in enumerate(Z["method"]):
            if m == "greedy":
                greedy[(a["total_timesteps"], a["seed"], int(Z["start_idx"][j]))] = Z["best"][j]
    rows, rinfo = [], []
    for d, a, arm in runs:
        key = (a["total_timesteps"], a["seed"]); w = W[key]
        Z = np.load(Path(d, "maps.npz")); E = pd.read_csv(Path(d, "eval.csv"))
        P = pd.read_csv(Path(d, "progress.csv"))
        rinfo.append(dict(arm=arm, steps=key[0], seed=key[1], entropy_end=P.entropy.iloc[-1], sps=P.sps.median(),
                          train_h=key[0] / P.sps.median() / 3600))
        S = pd.DataFrame(coi.score_many(Z["best"], env.p)) if coi is not None else None
        G = {}
        if coi is not None:
            gm = [greedy[(key[0], key[1], int(s))] for s in Z["start_idx"]]
            G = pd.DataFrame(coi.score_many(np.array(gm), env.p))
        for j, m in enumerate(Z["method"]):
            if m == "greedy" and arm != ref:
                continue
            s = int(Z["start_idx"][j]); a0, b = Z["start"][j], Z["best"][j]; g = greedy[(key[0], key[1], s)]
            J0, Jb, Jg = Jc(a0, w), Jc(b, w), Jc(g, w)
            er = E.iloc[j]
            row = dict(arm=arm, steps=key[0], seed=key[1], method=str(m), start=s, rel=(Jb - J0) / (Jg - J0),
                       beat=Jb > Jg + 1e-12, moved_best=er.get("moved_best"), moved_final=er.get("moved_final"),
                       n_patch=er.get("n_patch", 0), n_recom=er.get("n_recom", 0), min_pp=er.best_min_pp)
            if coi is not None:
                for k in ("F", "H", "ESI"):
                    row[k] = S[k].iloc[j] - G[k].iloc[j]
            rows.append(row)
        print(Path(d).name, arm, flush=True)
    R, RI = pd.DataFrame(rows), pd.DataFrame(rinfo)
    R.to_csv(sw / "arm_compare.csv", index=False); RI.to_csv(sw / "arm_compare_runs.csv", index=False)
    pd.set_option("display.width", 250)
    order = list(dict.fromkeys([ref] + sorted(R.arm.unique())))
    agg = {"rel": "median", "beat": "mean", "moved_best": "median", "moved_final": "median", "n_patch": "mean", "n_recom": "mean"}
    if coi is not None:
        agg["F"] = "median"
    for m in ("agent", "agent_sample"):
        T = R[R.method == m].groupby(["arm", "steps"]).agg(agg).unstack("steps")
        print(f"\n== {m} (median over 3 seeds x starts; rel under common weights)")
        print(T.reindex(order).round(3).to_string())
    B = R[R.method == "agent_sample"].pivot_table(index=["steps", "seed", "start"], columns="arm", values="rel")
    print("\n== sampled: paired vs the reference arm (same budget, seed, start)")
    out = []
    for arm in order[1:]:
        for steps, X in B.groupby(level="steps"):
            dlt = (X[arm] - X[ref]).dropna()
            out.append(dict(arm=arm, steps=steps, d_rel=dlt.median(), wins=(dlt > 0).mean(), n=len(dlt)))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("\n== runs")
    print(RI.groupby(["arm", "steps"])[["entropy_end", "sps", "train_h"]].median().reindex(order, level=0).round(2).to_string())
    return R


if __name__ == "__main__":
    main()
