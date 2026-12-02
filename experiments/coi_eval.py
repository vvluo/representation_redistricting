"""How much do our maps split submitted communities of interest, against a ReCom baseline?

    python -m experiments.coi_eval GA --tag _representable
    python -m experiments.coi_eval GA --tag _representable --maps 'outputs/runs/GA_*/maps.npz'

1. Loads the cleaned COI set (redistricting.coi; needs experiments/coi_tracts.py output),
   in both views (every submission / consensus communities), aligns each with the groups,
   and writes outputs/coi/<ST><tag>_coi_clean_<view>.csv.
2. Baseline ensemble: --chains ReCom chains (redistricting.mcmc.recom, population band = the
   state's tol, so every kept plan is valid) from different starter maps, --burn steps
   dropped, then every --thin-th step kept.  ReCom favours compact plans; on top of that
   each scored map is compared only with ensemble plans at least as compact (mean
   Polsby-Popper >= the map's), so "conditional on compactness and population" holds.
3. Scores the starter pool and every map in --maps (maps.npz written by train_dqn /
   train_ppo: start / best / final per eval rollout) and reports, per map and measure,
   the value and its percentile in the compactness-matched ensemble (low = splits less).

Writes outputs/coi/<ST><tag>_coi_eval.csv (one row per scored map and view) and
outputs/coi/<ST><tag>_coi_ensemble.csv (the baseline plans' scores).
"""
import argparse, glob, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting import coi as COI
from redistricting.states import load_state
from redistricting.rl.env import RedistrictingEnv
from redistricting.mcmc.recom import ReComChain


def mean_pp(maps, g, area, p):
    """Mean Polsby-Popper of each map (n, N) -> (n,)."""
    E = np.array(list(g.border.keys())); L = np.array(list(g.border.values()), float)
    out = np.empty(len(maps))
    for k, a in enumerate(maps):
        per = np.bincount(a, g.perim, p)
        same = a[E[:, 0]] == a[E[:, 1]]
        per -= 2 * np.bincount(a[E[same, 0]], L[same], p)
        ar = np.bincount(a, area, p)
        out[k] = np.mean(np.where(per > 0, 4 * np.pi * ar / per ** 2, 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("state"); a("--tag", default=""); a("--level", default="congress")
    a("--maps", help="glob of maps.npz files from training runs")
    a("--pool-size", type=int, default=32, help="starter pool to score (cached pools are reused)")
    a("--pool-strategy", default="mixed", choices=["mixed", "recom"],
      help="starter pool (also seeds the baseline chains); recom is much faster for big states")
    a("--water", default="drop", choices=["drop", "keep"], help="water-only tracts (see redistricting.states)")
    a("--chains", type=int, default=4); a("--steps", type=int, default=6000)
    a("--burn", type=int, default=1000); a("--thin", type=int, default=10); a("--seed", type=int, default=0)
    a("--min-matched", type=int, default=50, help="fewer compactness-matched plans -> percentile NaN")
    a("--weight", default="pop", choices=["pop", "support"])
    a("--feature-set", default="v1", choices=["v1", "v2"],
      help="groups the communities are labelled with (meta 'groups'); v1 keeps earlier outputs comparable")
    A = ap.parse_args(argv)
    st = A.state.upper(); od = ROOT / "outputs" / "coi"

    env = RedistrictingEnv(st, A.level, pool_size=A.pool_size, weights={"compactness": 1},
                           pool_strategy=A.pool_strategy, water=A.water, feature_set=A.feature_set)
    g, p, F = env.g, env.p, env.F
    area = F.C[:, 1]
    views = {}
    for v in ("entries", "consensus"):
        c = COI.load(g, st, A.tag, p=p, view=v); c.align(F)
        c.meta.to_csv(od / f"{st}{A.tag}_coi_clean_{v}.csv", index=False)
        views[v] = c
        print(f"{v}: {c.C} communities (dropped {c.dropped}); aligned: "
              + ", ".join(f"{k} {len(i)}" for k, i in c.aligned.items() if len(i)))

    # -- baseline ensemble
    t0 = time.time(); ens = []
    for k in range(A.chains):
        ch = ReComChain(g, env.pool[k % len(env.pool)], p, env.tol, A.seed + k)
        ch.run(A.burn)
        ens.append(ch.run(A.steps - A.burn, thin=A.thin, keep_tol=env.tol))
        print(f"chain {k}: {ch.accepted}/{ch.steps} accepted, {len(ens[-1])} kept", flush=True)
    ens = np.vstack(ens)
    ens_pp = mean_pp(ens, g, area, p)
    print(f"ensemble: {len(ens)} plans ({len({x.tobytes() for x in ens})} distinct) in {time.time() - t0:.0f}s; "
          f"mean PP {ens_pp.mean():.3f} [{ens_pp.min():.3f}, {ens_pp.max():.3f}]")
    E = {v: c.score_many(ens, p, A.weight) for v, c in views.items()}
    pd.DataFrame({"pp": ens_pp, **{f"{v}:{k}": x for v, S in E.items() for k, x in S.items()}}) \
        .to_csv(od / f"{st}{A.tag}_coi_ensemble.csv", index=False)

    # -- maps to score
    maps, labels = [env.pool], [pd.DataFrame({"source": "pool", "method": "start", "start": range(len(env.pool)),
                                              "kind": "start"})]
    for f in sorted(glob.glob(A.maps)) if A.maps else []:
        Z = np.load(f, allow_pickle=False)
        if Z["start"].shape[1] != g.N:
            print(f"skip {f}: {Z['start'].shape[1]} tracts, graph has {g.N} (try --water "
                  f"{'keep' if A.water == 'drop' else 'drop'})", flush=True)
            continue
        for kind in ("start", "best", "final"):
            maps.append(Z[kind]); labels.append(pd.DataFrame({"source": Path(f).parent.name, "method": Z["method"],
                                                               "start": Z["start_idx"], "kind": kind}))
    M = np.vstack(maps).astype(np.int64); L = pd.concat(labels, ignore_index=True)
    L["pp"] = mean_pp(M, g, area, p)
    rows = []
    for v, c in views.items():
        S = c.score_many(M, p, A.weight)
        R = L.copy(); R["view"] = v
        matched = ens_pp[None, :] >= L.pp.to_numpy()[:, None]                   # (maps, ensemble)
        R["n_matched"] = matched.sum(1)
        for k, x in S.items():
            R[k] = x
            pct = (matched * (E[v][k][None, :] < x[:, None])).sum(1) / np.maximum(R.n_matched, 1)
            R[f"{k}_pct"] = np.where(R.n_matched >= A.min_matched, pct, np.nan)
        rows.append(R)
    R = pd.concat(rows, ignore_index=True)
    R.to_csv(od / f"{st}{A.tag}_coi_eval.csv", index=False)
    show = ["F", "split_share"] + [k for k in ("F_poverty", "F_black", "F_hispanic", "F_asian", "F_native") if k in R]
    print("\nmedian over maps (value / percentile in the compactness-matched ensemble; low = splits less):")
    print(R.groupby(["view", "source", "method", "kind"])[["pp", "n_matched"] + [x for k in show for x in (k, f"{k}_pct")]]
          .median().round(3).to_string())
    print("\nensemble medians:", {f"{v}:{k}": round(float(np.median(E[v][k])), 3) for v in E for k in show if k in E[v]})
    return R


if __name__ == "__main__":
    main()
