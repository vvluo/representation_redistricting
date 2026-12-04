"""Tract -> locality (incorporated city / village, else township) tables for the place term.

    python -I -m experiments.build_localities MI OH MO WI UT

Inputs (relationship_geographic/baf2020/, next to the repo):
  extracted/BlockAssign_ST<fips>_<ST>_INCPLACE_CDP.txt   block -> place (Census 2020 block assignment file)
  extracted/BlockAssign_ST<fips>_<ST>_MCD.txt            block -> county subdivision (only some states)
  blockpop/<ST>_blockpop.csv, <ST>_place_names.csv, <ST>_cousub_names.csv   (Census API, 2020 PL P1)
A block's locality is its incorporated place (census-designated places, "CDP", are not local
governments and are skipped); failing that, its county subdivision where the state has an MCD file
(MI, WI: townships), else none.  A tract takes the locality holding most of its population (block
counts if it has none).  Writes data/localities/<ST>_tract_locality.csv:
  geoid, loc (id, "" = none), name, kind (place / mcd / ""), share (of the tract's population).
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "relationship_geographic" / "baf2020"
FIPS = {"AL": "01", "AZ": "04", "CA": "06", "GA": "13", "IA": "19", "IL": "17", "MI": "26", "MO": "29", "NM": "35",
        "NC": "37", "OH": "39", "TX": "48", "UT": "49", "WI": "55"}


def build(st):
    f = FIPS[st]; ex = SRC / "extracted"
    pl = pd.read_csv(ex / f"BlockAssign_ST{f}_{st}_INCPLACE_CDP.txt", sep="|", dtype=str)
    pop = pd.read_csv(SRC / "blockpop" / f"{st}_blockpop.csv", dtype={"geoid15": str, "pop": int})
    B = pop.rename(columns={"geoid15": "BLOCKID"}).merge(pl, on="BLOCKID", how="left")
    names = pd.read_csv(SRC / "blockpop" / f"{st}_place_names.csv", dtype=str).set_index("placefp").name
    inc = names[~names.str.contains(r" CDP,")]                        # incorporated places only
    B["loc"] = ""; B["name"] = ""; B["kind"] = ""
    m = B.PLACEFP.isin(inc.index)
    B.loc[m, "loc"] = "P" + B.PLACEFP[m]; B.loc[m, "name"] = B.PLACEFP[m].map(inc); B.loc[m, "kind"] = "place"
    mcd = ex / f"BlockAssign_ST{f}_{st}_MCD.txt"
    if mcd.exists():
        M = pd.read_csv(mcd, sep="|", dtype=str); B = B.merge(M, on="BLOCKID", how="left")
        cn = pd.read_csv(SRC / "blockpop" / f"{st}_cousub_names.csv", dtype=str)
        cn = cn.set_index(cn.countyfp + cn.cousubfp).name
        key = B.COUNTYFP.fillna("") + B.COUSUBFP.fillna("")
        m2 = ~m & B.COUSUBFP.notna() & (B.COUSUBFP != "00000")
        B.loc[m2, "loc"] = "M" + key[m2]; B.loc[m2, "name"] = key[m2].map(cn); B.loc[m2, "kind"] = "mcd"
    B["geoid"] = B.BLOCKID.str[:11]
    B["w"] = B["pop"].where(B.groupby("geoid")["pop"].transform("sum") > 0, 1)   # empty tracts: block counts
    agg = B.groupby(["geoid", "loc", "name", "kind"], as_index=False).w.sum()
    agg["share"] = agg.w / agg.groupby("geoid").w.transform("sum")
    T = agg.sort_values(["geoid", "share"], ascending=[True, False]).drop_duplicates("geoid")
    out = ROOT / "data" / "localities"; out.mkdir(parents=True, exist_ok=True)
    T[["geoid", "loc", "name", "kind", "share"]].to_csv(out / f"{st}_tract_locality.csv", index=False)
    k = T.kind.value_counts().to_dict(); n_loc = T["loc"][T["loc"] != ""].nunique()
    print(f"{st}: {len(T)} tracts -> place {k.get('place', 0)}, township {k.get('mcd', 0)}, none {k.get('', 0)}; "
          f"{n_loc} localities; median share {T.share.median():.2f}")
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("states", nargs="+")
    for st in ap.parse_args(argv).states:
        build(st.upper())


if __name__ == "__main__":
    main()
