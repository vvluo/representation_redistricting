"""How much of each state do its submitted communities of interest cover?

    python -m experiments.coi_coverage OH MO MI WI GA:_representable UT:_representable NC:_representable

For each state (optionally STATE:tag for the outputs of experiments.coi_tracts), after the
cleaning in redistricting.coi.load (test entries, < min_core core tracts, duplicate shapes):

  entries / consensus   communities kept, in each view, and per congressional district
  tracts_cov, pop_cov   share of tracts / people in at least one kept community's core tracts
  counties_cov          share of counties with a core tract; pop_cov_counties weights by people
  metro / nonmetro      pop_cov within RUCA 1-3 tracts and within 4-10 tracts (urban bias)
  top_county_share      share of kept communities whose largest piece lies in the busiest county
  districts_touched     median over the starter pool's districts of the share of each district's
                        people covered (how evenly a map's districts are covered)

Writes outputs/coi/coverage.csv (one row per state) and, with --maps, a PNG per state of the
covered tracts (outputs/coi/coverage_<ST>.png).
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting import coi as C
from redistricting.states import load_state


def coverage(st, tag="", maps=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, p, _ = load_state(st, "congress")
    e = C.load(g, st, tag, p=p, view="entries"); c = C.load(g, st, tag, p=p, view="consensus")
    S = pd.read_csv(ROOT / "outputs" / "coi" / f"{st}{tag}_coi_summary.csv")
    cov = np.zeros(g.N, int); big = []
    for ts, ws in e.tracts:
        cov[ts] += 1; big.append(ts[np.argmax(ws)] if len(ts) else -1)
    pop = g.pop.astype(float); on = cov > 0
    county = np.array([x[:5] for x in g.gid])
    cty = pd.DataFrame({"c": county, "on": on, "people": pop}).groupby("c").agg(on=("on", "max"), people=("people", "sum"))
    ruca = g.features["ruca_primary"].to_numpy(float) if "ruca_primary" in g.features else np.full(g.N, np.nan)
    metro = ruca <= 3
    bc = pd.Series(county[[b for b in big if b >= 0]]).value_counts()
    row = dict(state=st, tag=tag or "(districtr)", districts=p, tracts=g.N, raw=len(S), entries=e.C,
               consensus=c.C, per_district=round(e.C / p, 1),
               dropped=", ".join(f"{k} {v}" for k, v in e.dropped.items() if v),
               tracts_cov=on.mean(), pop_cov=pop[on].sum() / pop.sum(),
               counties_cov=cty.on.mean(), pop_cov_counties=cty.people[cty.on].sum() / cty.people.sum(),
               metro=pop[on & metro].sum() / max(pop[metro].sum(), 1),
               nonmetro=pop[on & ~metro].sum() / max(pop[~metro].sum(), 1),
               top_county=bc.index[0] if len(bc) else "", top_county_share=bc.iloc[0] / bc.sum() if len(bc) else np.nan,
               median_layers=float(np.median(cov[on])) if on.any() else 0.0)
    if maps:
        draw(g, cov, st, row)
    return row


def draw(g, cov, st, row):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import PathPatch
    from experiments.coi_clusters import shapes
    P = shapes(g)
    fig, ax = plt.subplots(figsize=(7, 7))
    lvl = np.minimum(cov, 3)
    cols = {0: "#e9e7e1", 1: "#9ecae1", 2: "#4292c6", 3: "#08519c"}
    patches = [PathPatch(P[u]) for u in range(g.N) if P.get(u) is not None]
    colors = [cols[int(lvl[u])] for u in range(g.N) if P.get(u) is not None]
    ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="white", linewidth=0.1))
    ax.autoscale(); ax.set_aspect(1 / np.cos(np.radians(np.nanmean(g._lat)))); ax.axis("off")
    ax.set_title(f"{st}: {row['entries']} communities; {row['pop_cov']:.0%} of people, "
                 f"{row['counties_cov']:.0%} of counties covered\n(light 1, mid 2, dark 3+ communities)", fontsize=10)
    fig.savefig(ROOT / "outputs" / "coi" / f"coverage_{st}.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("states", nargs="+", help="ST or ST:tag")
    ap.add_argument("--maps", action="store_true", help="also draw coverage_<ST>.png")
    A = ap.parse_args(argv)
    rows = []
    for x in A.states:
        st, tag = (x.split(":") + [""])[:2]
        rows.append(coverage(st.upper(), tag, A.maps)); print(st, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "outputs" / "coi" / "coverage.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["state", "districts", "raw", "entries", "consensus", "per_district", "tracts_cov", "pop_cov", "counties_cov",
            "metro", "nonmetro", "top_county_share", "median_layers"]
    print(R[show].round(3).to_string(index=False))
    print("\ndropped:"); print(R[["state", "dropped"]].to_string(index=False))
    return R


if __name__ == "__main__":
    main()
