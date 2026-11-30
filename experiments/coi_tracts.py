"""Submitted communities of interest (Districtr / Representable GeoJSON) -> 2020 tracts.

    python -m experiments.coi_tracts OH [--coi-dir ../COI_data_redistricting_data_hub]
    python -m experiments.coi_tracts TX --files '../COI_data_representable/Texas_communities.geojson' --tag _representable

Each file holds one or more communities; every feature is a census unit (2010 block or
block group, 2016 precinct, 2020 VTD or block group, ...) tagged with a "community"
name, or a Representable entry (one drawn polygon).  Unit types differ between files,
so the conversion is geometric: sample points uniformly inside each unit, locate each
point in a 2020 TIGER tract, and give it the unit's population / n (or, for units
without a population field, area / n times the tract's population density).  That
unit-side estimate is noisy for large polygons (each point stands for a lot of area), so
coverage normally comes from the tract side instead: uniform points inside every tract,
coverage = share of them inside the community's units, pop_in = coverage * tract pop
(so population is taken as uniform within a tract).  Communities too small to hit
--min-tract-hits tract points keep the unit-side estimate, capped at 1.

Writes outputs/coi/<ST>_coi_tracts.csv (community, geoid, pop_in, coverage = pop_in /
tract pop) and outputs/coi/<ST>_coi_summary.csv (one row per community).
A tract is a "core" tract of a community when coverage >= 0.5.
"""
import argparse, glob, json, math, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting import config
from redistricting.shapefile import read_dbf, read_shp

KM_LAT = 110.57


def compound(rings):
    """matplotlib Path over rings (lists of (x, y)); nonzero winding handles holes."""
    verts, codes = [], []
    for r in rings:
        r = np.asarray(r, float)
        if len(r) < 3:
            continue
        verts += [r, r[:1]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(r) - 1) + [MPath.CLOSEPOLY]
    return MPath(np.vstack(verts), codes) if verts else None


def ring_area_km2(r, lat0):
    r = np.asarray(r, float); x, y = r[:, 0], r[:, 1]
    a = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return a * KM_LAT * KM_LAT * math.cos(math.radians(lat0))


def utm_to_lonlat(xy, zone):
    """Inverse transverse Mercator on GRS80 (NAD83 / UTM, EPSG:269<zone>), Snyder (1987)."""
    a, f, k0 = 6378137.0, 1 / 298.257222101, 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    x = xy[:, 0] - 500000.0; y = xy[:, 1]
    M = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    C1 = ep2 * np.cos(p1) ** 2; T1 = np.tan(p1) ** 2
    N1 = a / np.sqrt(1 - e2 * np.sin(p1) ** 2); R1 = a * (1 - e2) / (1 - e2 * np.sin(p1) ** 2) ** 1.5
    D = x / (N1 * k0)
    lat = p1 - (N1 * np.tan(p1) / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
                                         + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = (D - (1 + 2 * T1 + C1) * D ** 3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) / np.cos(p1)
    return np.column_stack([math.radians(zone * 6 - 183) + lon, lat]) * 180 / math.pi


def crs_zone(d):
    """UTM zone for an EPSG:269xx (NAD83 / UTM) file, else None (lon/lat assumed)."""
    name = ((d.get("crs") or {}).get("properties") or {}).get("name", "")
    code = name.rsplit(":", 1)[-1]
    return int(code) - 26900 if code.isdigit() and 26901 <= int(code) <= 26923 else None


def geom_polys(geom, zone=None):
    """Polygons of a GeoJSON Polygon / MultiPolygon as lists of (k, 2) lon/lat rings (outer first)."""
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    out = []
    for p in polys:
        R = [np.asarray(r, float)[:, :2] for r in p if len(r) >= 3]
        if R:
            out.append([utm_to_lonlat(r, zone) for r in R] if zone else R)
    return out


def sample(path, bbox, n, rng, tries=40):
    (x0, y0), (x1, y1) = bbox
    out = np.zeros((0, 2))
    for _ in range(tries):
        P = np.column_stack([rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n)])
        out = np.vstack([out, P[path.contains_points(P)]])
        if len(out) >= n:
            return out[:n]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("state"); ap.add_argument("--coi-dir", default=str(ROOT.parent / "COI_data_redistricting_data_hub"))
    ap.add_argument("--files", help="glob of GeoJSON files (default <coi-dir>/<ST>/*.geojson)")
    ap.add_argument("--tag", default="", help="suffix for the output names, e.g. _representable")
    ap.add_argument("--tiger-dir", default=str(ROOT.parent / "TIGER"))
    ap.add_argument("--km2-per-point", type=float, default=0.05)
    ap.add_argument("--max-points", type=int, default=60)
    ap.add_argument("--tract-km2-per-point", type=float, default=0.02)
    ap.add_argument("--tract-min-points", type=int, default=50)
    ap.add_argument("--tract-max-points", type=int, default=400)
    ap.add_argument("--min-tract-hits", type=int, default=3,
                    help="communities hitting fewer tract points fall back to the unit-side estimate")
    A = ap.parse_args(argv)
    st = A.state.upper()
    T = pd.read_csv(config.data_dir() / "states" / f"{st}_tract_features.csv", dtype={"geoid": str})
    fips = T.geoid.iloc[0][:2]
    base = Path(A.tiger_dir) / f"tl_2026_{fips}_tract" / f"tl_2026_{fips}_tract"
    dbf, shp = read_dbf(str(base) + ".dbf"), read_shp(str(base) + ".shp")
    tg = [r["GEOID"] for r in dbf]
    paths, cen, rad = [], [], []
    for rings in shp:
        R = [np.frombuffer(b, "<f8").reshape(-1, 2) for b in rings]
        paths.append(compound(R)); allv = np.vstack(R)
        lo, hi = allv.min(0), allv.max(0); cen.append((lo + hi) / 2); rad.append(np.hypot(*(hi - lo)) / 2)
    cen, rad = np.array(cen), np.array(rad)
    pop_t = T.set_index("geoid")["pop"].reindex(tg).fillna(0).to_numpy()
    area_t = T.set_index("geoid")["area_land_km2"].reindex(tg).fillna(0).to_numpy() + \
             T.set_index("geoid")["area_water_km2"].reindex(tg).fillna(0).to_numpy()

    # -- sample every unit of every community
    rng = np.random.default_rng(0)
    pts, w_pop, w_area, cid, meta, upaths = [], [], [], [], [], []
    files = sorted(glob.glob(A.files or str(Path(A.coi_dir) / st / "*.geojson")))
    for f in files:
        comm = {}; d = json.load(open(f)); zone = crs_zone(d)
        for x in d.get("features", []):
            g, p = x.get("geometry"), x.get("properties") or {}
            if not g:
                continue
            name = p.get("community") or p.get("entry_name") or Path(f).stem
            key = (Path(f).name, str(name), p.get("entry_ID"))     # Representable: one entry per feature
            if key not in comm:
                comm[key] = len(meta); meta.append(dict(file=key[0], community=key[1], entry_id=key[2], units=0,
                                                         source="representable" if "entry_ID" in p else "districtr",
                                                         text=" | ".join(str(p.get(k) or "") for k in
                                                                         ("cultural_interests", "economic_interests", "comm_activities")).strip(" |")))
                upaths.append([])
            c = comm[key]; meta[c]["units"] += 1
            polys = geom_polys(g, zone)
            allr = [r for P_ in polys for r in P_]
            path = compound(allr)
            if path is None:
                continue
            V = np.vstack(allr); lat0 = V[:, 1].mean()
            lo, hi = V.min(0), V.max(0); upaths[c].append((path, (lo + hi) / 2, np.hypot(*(hi - lo)) / 2))
            area = sum(ring_area_km2(P_[0], lat0) - sum(ring_area_km2(h, lat0) for h in P_[1:]) for P_ in polys)
            area = max(area, 1e-6)
            n = int(min(A.max_points, max(1, round(area / A.km2_per_point))))
            P = sample(path, (V.min(0), V.max(0)), n, rng)
            if not len(P):
                P = V.mean(0, keepdims=True)
            tp = p.get("TOTPOP", p.get("TOTPOPX"))
            pts.append(P); cid.append(np.full(len(P), c))
            w_pop.append(np.full(len(P), np.nan if tp is None else float(tp) / len(P)))
            w_area.append(np.full(len(P), area / len(P)))
    pts, cid, w_pop, w_area = map(np.concatenate, (pts, cid, w_pop, w_area))

    # -- locate points in tracts
    tract_of = np.full(len(pts), -1)
    tree = cKDTree(pts)
    for k, path in enumerate(paths):
        if path is None:
            continue
        cand = np.array(tree.query_ball_point(cen[k], rad[k] * 1.001), dtype=np.int64)
        cand = cand[tract_of[cand] < 0] if len(cand) else cand
        if len(cand):
            tract_of[cand[path.contains_points(pts[cand])]] = k
    out_state = tract_of < 0
    ok = ~out_state
    dens = np.where(area_t > 0, pop_t / np.maximum(area_t, 1e-9), 0)
    w = np.where(np.isnan(w_pop), w_area * dens[np.maximum(tract_of, 0)], w_pop)
    w[out_state] = 0

    # -- unit-side estimate: (community, tract) -> people, from the unit points.  Only used for
    #    communities too small for the tract-side grid: a capped number of points per unit
    #    makes each point of a large polygon stand for km^2, over-filling small dense tracts.
    U = pd.DataFrame(dict(c=cid[ok], t=tract_of[ok], w=w[ok])).groupby(["c", "t"], as_index=False).w.sum()
    U["coverage"] = np.minimum(U.w / np.maximum(pop_t[U.t], 1), 1.0)

    # -- tract-side estimate: uniform points in every tract; coverage = share inside the
    #    community's units (union, so overlapping units count once); pop_in = coverage * pop
    rng_t = np.random.default_rng(1)
    Q, tq, K = [], [], np.zeros(len(paths), int)
    for k, path in enumerate(paths):
        if path is None:
            continue
        n = int(np.clip(round(area_t[k] / A.tract_km2_per_point), A.tract_min_points, A.tract_max_points))
        V = path.vertices
        P = sample(path, (V.min(0), V.max(0)), n, rng_t)
        Q.append(P); tq.append(np.full(len(P), k)); K[k] = len(P)
    Q, tq = np.vstack(Q), np.concatenate(tq)
    qtree = cKDTree(Q)
    rows, method = [], []
    for c, units in enumerate(upaths):
        hit = []
        for path, cc, rr in units:
            cand = np.array(qtree.query_ball_point(cc, rr * 1.001), dtype=np.int64)
            if len(cand):
                hit.append(cand[path.contains_points(Q[cand])])
        hit = np.unique(np.concatenate(hit)) if hit else np.zeros(0, np.int64)
        if len(hit) >= A.min_tract_hits:
            n_in = np.bincount(tq[hit], minlength=len(paths)); ts = np.flatnonzero(n_in)
            cov = n_in[ts] / K[ts]
            rows.append(pd.DataFrame(dict(c=c, t=ts, coverage=cov, w=cov * pop_t[ts]))); method.append("tract")
        else:
            rows.append(U[U.c == c][["c", "t", "coverage"]].assign(w=lambda d: d.coverage * pop_t[d.t])); method.append("unit")
    df = pd.concat(rows, ignore_index=True)

    # -- aggregate
    df["geoid"] = [tg[t] for t in df.t]
    M = pd.DataFrame(meta)
    df["community"] = M.community.to_numpy()[df.c]; df["file"] = M.file.to_numpy()[df.c]
    od = ROOT / "outputs" / "coi"; od.mkdir(parents=True, exist_ok=True)
    df.rename(columns={"w": "pop_in", "c": "cid"})[["cid", "file", "community", "geoid", "pop_in", "coverage"]] \
        .to_csv(od / f"{st}{A.tag}_coi_tracts.csv", index=False)
    S = []                                          # row c of the summary = cid c of the tracts file
    for c, m in enumerate(meta):
        d = df[df.c == c]; core = d[d.coverage >= 0.5]
        tot = d.w.sum()
        S.append({**m, "method": method[c], "pop_est": round(tot), "tracts_touched": len(d), "core_tracts": len(core),
                  "core_pop_share": round(core.w.sum() / tot, 3) if tot else np.nan,
                  "outside_state_pts": int(out_state[cid == c].sum()), "points": int((cid == c).sum())})
    S = pd.DataFrame(S); S.to_csv(od / f"{st}{A.tag}_coi_summary.csv", index=False)
    print(f"{st}: {len(files)} files, {len(S)} communities, {len(pts)} sample points "
          f"({out_state.mean():.1%} outside the state's tracts)")
    return S


if __name__ == "__main__":
    main()
