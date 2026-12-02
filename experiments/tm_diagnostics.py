"""Is the two-mode term's representation side or cohesion side succeeding?  From saved maps.

    python -m experiments.tm_diagnostics outputs/sweeps/probe5

For every run's maps.npz (start / best / final map of each eval rollout) this scores, with the
current two-mode definition (D gate on), per family:
  tm_rep_f, tm_coh_f   the representation and cohesion parts of phi_tm (they sum to tm_f; <= 0)
  rep_ok_f             share of representation-mode high tracts whose district is at or above T
  coh_whole_f          share of cohesion pieces kept whole (< 1% of the piece's group outside
                       its main district(s))
  coh_split_f          median share split off, over the pieces that are split (the saturation
                       check: it can fall while the pieces still count as split)
and per ethnicity group, maj_g = districts with the group at >= 50%.
Writes <sweep>/tm_diagnostics.csv and prints start -> best medians by heuristic, algorithm and
method.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.states import load_state, water_for_maps
from redistricting.rl.features import FlipFeatures
from redistricting.rl.twomode import tm_parts, tm_stats


def heuristic(weights):
    return next((p for p in ("coh", "pair", "tm") if any(k.startswith(p + "_") for k in weights)), "threshold")


def score(F, a):
    S = np.zeros((F.p, F.C.shape[1])); np.add.at(S, a, F.C)
    sh = F._shares(S, F.ix_gnum, F.ix_gden).T
    r, c = tm_parts(F.tm, a, sh, F.p)
    out = {**{f"tm_rep_{f}": r[k] for k, f in enumerate(F.families)},
           **{f"tm_coh_{f}": c[k] for k, f in enumerate(F.families)}}
    out.update(tm_stats(F.tm, a, sh, F.p, F.families, F.groups))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--families", nargs="+", default=["poverty", "ethnicity"])
    A = ap.parse_args(argv)
    rows, Fs = [], {}
    for d in sorted(glob.glob(str(Path(A.sweep) / "runs" / "*"))):
        if not Path(d, "maps.npz").exists():
            continue
        args = json.load(open(Path(d, "args.json")))
        st, algo = args["state"], args.get("algo", "ppo")
        Z = np.load(Path(d, "maps.npz")); lv = args.get("level", "congress")
        water = args.get("water") or water_for_maps(st, lv, Z["start"].shape[1])
        if (st, water) not in Fs:                     # first run per state sets its feature set
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g, p, tol = load_state(st, lv, water=water)
                Fs[st, water] = FlipFeatures(g, p, tol=tol, tm=True, feature_set=args.get("feature_set") or "v1")
        F = Fs[st, water]
        for j in range(len(Z["method"])):
            for kind in ("start", "best"):
                rows.append({"run": Path(d).name, "state": st, "algo": algo,
                             "heuristic": heuristic(json.loads(args["weights"])), "method": str(Z["method"][j]),
                             "start": int(Z["start_idx"][j]), "kind": kind, **score(F, Z[kind][j].astype(np.int64))})
    R = pd.DataFrame(rows)
    R.to_csv(Path(A.sweep) / "tm_diagnostics.csv", index=False)
    cols = [c for f in A.families for c in (f"tm_rep_{f}", f"tm_coh_{f}", f"rep_ok_{f}", f"coh_whole_{f}", f"coh_split_{f}")]
    maj = [c for c in R if c.startswith("maj_")]
    M = R.groupby(["heuristic", "algo", "method", "kind"])[cols + maj].median()
    W = M.xs("start", level="kind"); B = M.xs("best", level="kind")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("median over runs and starts; start -> best (D = best - start)")
    for f in A.families:
        T = pd.DataFrame({
            "rep part D": B[f"tm_rep_{f}"] - W[f"tm_rep_{f}"],
            "coh part D": B[f"tm_coh_{f}"] - W[f"tm_coh_{f}"],
            "at/above T start": W[f"rep_ok_{f}"], "best": B[f"rep_ok_{f}"],
            "pieces whole start": W[f"coh_whole_{f}"], "best ": B[f"coh_whole_{f}"],
            "split share start": W[f"coh_split_{f}"], "best  ": B[f"coh_split_{f}"]})
        print(f"\n{f}\n" + T.round(3).to_string())
    if maj:
        print("\nmajority (>= 50%) districts, summed over states (median start / median best per run):")
        S = R.groupby(["heuristic", "algo", "method", "kind", "run"])[maj].median().groupby(
            ["heuristic", "algo", "method", "kind"]).sum()
        print(S.unstack("kind").round(1).to_string())
    return R


if __name__ == "__main__":
    main()
