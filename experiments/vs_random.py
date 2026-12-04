"""How do a sweep's maps compare with random valid maps on the group-splitting metrics?

    python -m experiments.vs_random outputs/sweeps/probe11_explore_oh --state OH --coi-tag "" --arms base,patch --steps 65536
    python -m experiments.vs_random ... --enacted path/to/enacted_tract_assignment.csv

Random maps: a ReCom ensemble (redistricting.mcmc.recom) at the final tolerance, chains seeded
from the starter pool, burn-in dropped, thinned (as experiments.coi_eval).  Every map, random or
not, is scored on

  F, H, ESI         splitting of the submitted communities (redistricting.coi), lower = better
  F_<group>         the same over the communities aligned with a group (attainable or not)
  cut_<group>       share of a group's pair weight cut by district lines (rl/pairs.py: nearby
                    high tracts of the group; ungated, one group at a time), lower = better
  county_excess     district pieces of counties beyond the fewest their population needs
  counties_split    counties touching more than one district
  county_cut        share of within-county tract border cut by district lines
  mean_pp, min_pp   Polsby-Popper

and placed in the random distribution: pct = share of random maps that score better (0 = better
than every random map).  ReCom maps are less compact than optimised ones, so the script also
reports the random maps in the top decile of compactness, to show how far compactness alone
moves each metric.  With --enacted (csv: geoid, district), the enacted plan is scored too.
Writes <sweep>/vs_random_<ST>.csv (one row per scored map) and _ensemble.csv.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv
from redistricting.rl.pairs import build_pairs, cut_share
from redistricting.mcmc.recom import ReComChain
from redistricting import coi as C
from experiments.sweep import load, parse_args
from experiments.arm_compare import run_key

GROUPS = ("black", "hispanic", "poverty")
LOWER = ["F", "H", "ESI"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--state", required=True)
    ap.add_argument("--coi-tag", default=None); ap.add_argument("--arms", default=None)
    ap.add_argument("--steps", type=int, default=None, help="only runs with this training budget")
    ap.add_argument("--chains", type=int, default=4); ap.add_argument("--chain-steps", type=int, default=6000)
    ap.add_argument("--burn", type=int, default=1000); ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--enacted", help="csv with geoid, district (an enacted plan on the same tracts)")
    A = ap.parse_args(argv)
    sw = Path(A.sweep); st = A.state.upper()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = RedistrictingEnv(st, "congress", pool_size=64, pool_strategy="recom", weights={"compactness": 1})
    g, p, F = env.g, env.p, env.F
    gi = {gr.name: k for k, gr in enumerate(F.groups)}
    groups = [x for x in GROUPS if x in gi and F.high[:, gi[x]].sum() >= 5]
    pairs = {x: build_pairs(g, [F.groups[gi[x]]], F.high[:, [gi[x]]], [F.groups[gi[x]].family]) for x in groups}
    coi = None
    if A.coi_tag is not None:
        coi = C.load(g, st, A.coi_tag, p=p); coi.align(F, attainable_only=False)

    def score(maps):
        maps = np.asarray(maps, np.int64)
        out = pd.DataFrame({"mean_pp": [F._pp(*_ap(F, a)).mean() for a in maps],
                            "min_pp": [F._pp(*_ap(F, a)).min() for a in maps]})
        for x in groups:
            out[f"cut_{x}"] = [float(cut_share(pairs[x], a)[0]) for a in maps]
        cm = [F.county_metrics(a) for a in maps]               # lower = better for all three
        out["county_excess"] = [-c["county_pieces"] for c in cm]
        out["counties_split"] = [c["counties_split"] for c in cm]
        out["county_cut"] = [-c["county_cut"] for c in cm]
        if coi is not None:
            S = coi.score_many(maps, p)
            for k in ["F", "H", "ESI"] + [f"F_{x}" for x in groups if f"F_{x}" in S]:
                out[k] = S[k]
        return out

    # random valid maps
    ens = []
    for c in range(A.chains):
        ch = ReComChain(g, env.pool[c % len(env.pool)], p, env.tol, 1000 + c)
        for t in range(1, A.chain_steps + 1):
            ch.step()
            if t > A.burn and (t - A.burn) % A.thin == 0:
                a = np.array(ch.a)
                if np.abs(np.bincount(a, g.pop, p) / F.ideal - 1).max() <= env.tol + 1e-12:
                    ens.append(a)
    sw.mkdir(parents=True, exist_ok=True)
    E = score(ens); E.to_csv(sw / f"vs_random_{st}_ensemble.csv", index=False)
    metrics = [c for c in E.columns]
    print(f"random: {len(E)} ReCom maps; mean PP median {E.mean_pp.median():.3f}")

    # the sweep's maps
    sw.mkdir(parents=True, exist_ok=True)                 # a sweep, or just an output folder (enacted vs random)
    arm_of = {run_key(vars(parse_args(t))): t["algo"].removeprefix("ppo_") for t in load(sw, "tasks.jsonl")
              if t["state"] == st} if (sw / "tasks.jsonl").exists() else {}
    arms = set(A.arms.split(",")) if A.arms else None
    rows, maps = [], []
    for d in sorted(glob.glob(str(sw / "runs" / f"{st}_*"))):
        if not (Path(d, "maps.npz").exists() and Path(d, "eval.csv").exists()):
            continue                                  # unfinished (e.g. a preempted run that was requeued)
        a = json.load(open(Path(d, "args.json"))); arm = arm_of.get(run_key(a))
        if arm is None or (arms and arm not in arms) or (A.steps and a["total_timesteps"] != A.steps):
            continue
        Z = np.load(Path(d, "maps.npz"))
        for j, m in enumerate(Z["method"]):
            for kind in ("start", "best"):
                if kind == "start" and m != "greedy":
                    continue                              # one copy of each start
                rows.append(dict(arm=arm, seed=a["seed"], start=int(Z["start_idx"][j]),
                                 who="start (ReCom sample)" if kind == "start" else
                                 {"agent": f"{arm}: top move", "agent_sample": f"{arm}: sampled", "greedy": "greedy"}[str(m)]))
                maps.append(Z[kind][j])
    if A.enacted:
        X = pd.read_csv(A.enacted, dtype={"geoid": str})
        lab = X.set_index("geoid").district.reindex(g.gid)
        codes = {v: i for i, v in enumerate(sorted(lab.dropna().unique()))}
        a = lab.map(codes).fillna(-1).astype(int).to_numpy()
        if (a < 0).any():
            print(f"enacted: {int((a < 0).sum())} tracts unassigned -> nearest neighbour's district")
            for u in np.flatnonzero(a < 0):
                nb = [v for v in g.nbr[u] if a[v] >= 0]; a[u] = a[nb[0]] if nb else 0
        rows.append(dict(arm="enacted", seed=0, start=-1, who="enacted plan")); maps.append(a)
    if not maps:
        raise SystemExit("no maps to score: give a sweep with runs for this state, or --enacted")
    R = pd.concat([pd.DataFrame(rows), score(maps)], axis=1)
    for k in metrics:                                     # share of random maps that do better
        better_low = not k.endswith("pp")
        ev = np.sort(E[k].to_numpy())
        R[f"pct_{k}"] = np.searchsorted(ev, R[k], side="left") / len(ev) if better_low else \
            1 - np.searchsorted(ev, R[k], side="right") / len(ev)
    R.to_csv(sw / f"vs_random_{st}.csv", index=False)
    pd.set_option("display.width", 250)
    top = E[E.mean_pp >= E.mean_pp.quantile(0.9)]
    ref = pd.DataFrame([E[metrics].median(), top[metrics].median()], index=["random maps (median)", "most compact 10% of random"])
    T = pd.concat([ref, R.groupby("who")[metrics].median()])
    print("\n== medians"); print(T.round(3).to_string())
    print("\n== share of random maps that do better (median over maps; 0 = better than all)")
    print(R.groupby("who")[[f"pct_{k}" for k in metrics]].median().round(3).to_string())
    return R


def _ap(F, a):
    S = np.zeros((F.p, F.C.shape[1])); np.add.at(S, a, F.C)
    per = np.bincount(a, F.g.perim, F.p).astype(float)
    for (i, j), L in F.g.border.items():
        if a[i] == a[j]:
            per[a[i]] -= 2 * L
    return S[:, 1], per


if __name__ == "__main__":
    main()
