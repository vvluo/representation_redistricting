"""Synthetic communities of interest: cluster each group's high tracts and map them.

A is the chosen definition (2026-11-28); B, D and E are kept as comparisons.

    python -m experiments.coi_clusters IA:ind_01_agriculture_mining VA:rent_burdened WV:snap \
        WI:nursing_facilities WY:uninsured WY:micropolitan

High tracts H_g: tract share >= tau_g (national US-tract mean + 1 SD, data/group_thresholds.csv),
with population and a denominator.  Groups outside the state files (housing, health, food,
group quarters, ...) are merged in from ../extracted/acs_api/{US_2024,US_2020_P5}.csv.

A  gap-tolerant graph + Louvain.  Nodes H_g; edges = the pair rule of rl/pairs.py (touching
   tracts w = b / min(P) + boost, near tracts w = (s / (s + gap))^2 within the reach, all
   relative to tract size, and no near link across a gap over --max-gap-km, default 15 km,
   so very large rural tracts cannot chain across a state), then Louvain modularity
   communities on w (--resolution, default 1; higher = smaller communities).
B  HDBSCAN on the high tracts' planar centroids (km): density clusters of varying density,
   scattered tracts labelled noise.  Ignores adjacency.  --min-cluster-size tracts.
D  Seeded growth: share smoothed over A's graph; seeds = tracts whose smoothed share is a
   local maximum; every high tract joins the seed it reaches most cheaply (Dijkstra, edge
   cost 1 / w), so regions grow outward from neighbourhood centres until they meet.
E  Tree splits: connected pieces of A's graph; any piece with more people than
   --e-target x the ideal district is cut along its maximum-weight spanning tree at the
   most balanced edge, recursively, until every piece is under the target.

A community needs >= 2 tracts (a single tract cannot be split by a tract map); single tracts
(and B's noise) are "leftovers".  Writes outputs/coi/clusters/<ST>_<group>.{png,csv}
(geoid and a label per method; -1 = leftover) and clusters_summary.csv; --web DIR also writes the
JSON for the interactive map page (simplified outlines, labels, per-community stats).
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import PathPatch, Patch
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting import config
from redistricting.geo import Geo
from redistricting.states import _unit_dir, districts
from redistricting.shapefile import read_dbf, read_shp
from redistricting.rl.groups import default_groups, derive_counts, load_thresholds, frequency_weight, dissimilarity, d_gate
from redistricting.rl.pairs import group_pairs
from experiments.coi_tracts import compound

# 8 categorical colours (validated default palette order); clusters are coloured greedily
# so that neighbouring clusters differ, leftovers in ink grey
PALETTE = ["#2a78d6", "#e8743b", "#1f9e74", "#c94c8a", "#8a63d2", "#d4a72c", "#16a3b8", "#b5523b"]
LEFT, BASE_FILL, BASE_EDGE = "#55575c", "#eceae4", "#cfccc4"
TITLES = {"A": "graph + Louvain", "B": "HDBSCAN on centroids", "D": "seeded growth from peaks", "E": "tree splits under a size target"}


def load(st):
    d = _unit_dir(st) or config.data_dir() / "states"
    g = Geo.load(f"{st}_tract", D=1, data_dir=d)
    F = g.features
    acs = Path(config.data_dir()).resolve().parents[1] / "extracted" / "acs_api"
    for f in ("US_2024.csv", "US_2020_P5.csv"):
        if (acs / f).exists():
            X = pd.read_csv(acs / f, dtype={"geoid": str})
            X = X[X.geoid.str[:2] == g.gid[0][:2]]
            F = F.merge(X.drop(columns=[c for c in X if c in F and c != "geoid"]), on="geoid", how="left")
    g.features = derive_counts(F)
    return g


def high_tracts(g, name):
    gr = {x.name: x for x in default_groups(g.features.columns)}[name]
    num = sum(g.col(c) for c in gr.num); den = g.col(gr.den)
    share = np.where(den > 0, num / np.maximum(den, 1e-12), 0)
    tau = load_thresholds()[name]
    return np.flatnonzero((den > 0) & (g.pop > 0) & (share >= tau)), share, num, tau, gr


def cluster_A(g, mem, resolution, boost, reach, seed, max_gap_km=None):
    ij, w, adj = group_pairs(g, mem, boost, reach, max_gap_km)
    G = nx.Graph(); G.add_nodes_from(mem.tolist())
    G.add_weighted_edges_from([(int(a), int(b), float(x)) for (a, b), x in zip(ij, w)])
    comps = [c for c in nx.connected_components(G) if len(c) >= 2]
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    lab = {u: -1 for u in mem}
    for k, c in enumerate(sorted((c for c in comms if len(c) >= 2), key=len, reverse=True)):
        for u in c:
            lab[u] = k
    return np.array([lab[u] for u in mem]), len(comps), G


def cluster_B(g, mem, min_size, min_samples):
    if len(mem) < max(2, min_size):
        return np.full(len(mem), -1)
    return HDBSCAN(min_cluster_size=min_size, min_samples=min_samples).fit(g.xy[mem]).labels_


def pair_graph(g, mem, A):
    ij, w, _ = group_pairs(g, mem, A.boost, A.reach, A.cap)
    G = nx.Graph(); G.add_nodes_from(mem.tolist())
    G.add_weighted_edges_from([(int(a), int(b), float(x)) for (a, b), x in zip(ij, w)])
    return G


def relabel(mem, groups):
    """Node sets -> label array over mem (largest first; sets of < 2 tracts -> -1)."""
    lab = {u: -1 for u in mem.tolist()}
    for k, c in enumerate(sorted((c for c in groups if len(c) >= 2), key=len, reverse=True)):
        for u in c:
            lab[u] = k
    return np.array([lab[u] for u in mem.tolist()])


def cluster_D(g, mem, G, share):
    sh = {u: share[u] for u in G.nodes}
    sm = {}
    for u in G.nodes:                                 # share smoothed over linked tracts
        ws = sum(d["weight"] for _, _, d in G.edges(u, data=True))
        sm[u] = (sh[u] + sum(d["weight"] * sh[v] for _, v, d in G.edges(u, data=True))) / (1 + ws)
    seeds = [u for u in G.nodes if all((sm[u], -u) > (sm[v], -v) for v in G.neighbors(u))]
    for _, _, d in G.edges(data=True):
        d["cost"] = 1.0 / max(d["weight"], 1e-9)
    owner = {}
    dist = nx.multi_source_dijkstra_path(G, seeds, weight="cost")   # path starts at its seed
    for u, path in dist.items():
        owner[u] = path[0]
    groups = {}
    for u, s0 in owner.items():
        groups.setdefault(s0, set()).add(u)
    return relabel(mem, groups.values()), len(seeds)


def cluster_E(g, mem, G, target):
    pop = {u: g.pop[u] for u in G.nodes}
    out, stack = [], [set(c) for c in nx.connected_components(G)]
    while stack:
        c = stack.pop()
        tot = sum(pop[u] for u in c)
        if tot <= target or len(c) < 2:
            out.append(c); continue
        T = nx.maximum_spanning_tree(G.subgraph(c), weight="weight")
        root = next(iter(c)); parent = {root: None}; order = [root]
        for a, b in nx.dfs_edges(T, root):
            parent[b] = a; order.append(b)
        sub = {u: pop[u] for u in c}
        for u in reversed(order[1:]):
            sub[parent[u]] += sub[u]
        v = min(order[1:], key=lambda u: abs(sub[u] - tot / 2))      # most balanced cut
        T.remove_edge(v, parent[v])
        stack += [set(x) for x in nx.connected_components(T)]
    return relabel(mem, out)


def modes(g, mem, num, den, A, ideal, family, tau):
    """Vicinity pieces (connected pieces of A's links) and their mode.  attainable = best group share
    of a district-sized region grown from the piece's 5 largest tracts (groups._grow).  Representation
    mode if attainable >= the switch (A.t_swap for ethnicity, else the group's tau), else cohesion."""
    from redistricting.rl.groups import _grow
    G = pair_graph(g, mem, A)
    switch = A.t_swap if family == "ethnicity" else tau
    pos = {u: i for i, u in enumerate(mem.tolist())}
    lab = np.full(len(mem), -1); pieces = []
    for P in sorted(nx.connected_components(G), key=len, reverse=True):
        P = np.array(sorted(P))
        seeds = P[np.argsort(-num[P])[:5]]
        att = max(_grow(g, int(u), num, den, np.zeros(g.N, bool), ideal * 0.99)[1] for u in seeds)
        k = len(pieces)
        for u in P:
            lab[pos[int(u)]] = k
        pieces.append(dict(id=k, tracts=len(P), group=round(float(num[P].sum())), pop=round(float(g.pop[P].sum())),
                           att=round(float(att), 3),
                           mode="single" if len(P) == 1 else ("representation" if att >= switch else "cohesion")))
    for c in pieces:
        c["color"] = {"representation": 0, "cohesion": 1, "single": 8}[c["mode"]]
    return lab, pieces, switch


def colour(labels, mem, g, reach=5.0):
    """Greedy colouring of clusters: clusters with touching / near tracts get different colours."""
    ks = sorted(set(labels) - {-1}); cl = dict(zip(mem.tolist(), labels))
    near = {k: set() for k in ks}
    ij, _, _ = group_pairs(g, mem, 0.7, reach)
    for a, b in ij:
        ka, kb = cl[int(a)], cl[int(b)]
        if ka != kb and ka >= 0 and kb >= 0:
            near[ka].add(kb); near[kb].add(ka)
    col = {}
    for k in sorted(ks, key=lambda k: -len(near[k])):
        used = {col[o] for o in near[k] if o in col}
        col[k] = next((c for c in range(len(PALETTE)) if c not in used), k % len(PALETTE))
    return col                                       # cluster -> palette index


def shapes(g):
    fips = g.gid[0][:2]
    base = ROOT.parent / "TIGER" / f"tl_2026_{fips}_tract" / f"tl_2026_{fips}_tract"
    dbf, shp = read_dbf(str(base) + ".dbf"), read_shp(str(base) + ".shp")
    out = {}
    for r, rings in zip(dbf, shp):
        if r["GEOID"] in g.idx:
            out[g.idx[r["GEOID"]]] = compound([np.frombuffer(b, "<f8").reshape(-1, 2) for b in rings])
    return out


def draw(ax, g, P, mem, labels, title, sub):
    lat0 = np.nanmean(g._lat)
    ax.add_collection(PatchCollection([PathPatch(p) for p in P.values() if p is not None],
                                      facecolor=BASE_FILL, edgecolor=BASE_EDGE, linewidth=0.15))
    cmap = {k: PALETTE[c] for k, c in colour(labels, mem, g).items()}
    pats, fc = [], []
    for u, k in zip(mem, labels):
        if P.get(u) is not None:
            pats.append(PathPatch(P[u])); fc.append(cmap.get(k, LEFT))
    ax.add_collection(PatchCollection(pats, facecolor=fc, edgecolor="white", linewidth=0.2))
    V = np.vstack([p.vertices for p in P.values() if p is not None])
    ax.set_xlim(V[:, 0].min(), V[:, 0].max()); ax.set_ylim(V[:, 1].min(), V[:, 1].max())
    ax.set_aspect(1 / math.cos(math.radians(lat0))); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#1d1f23")
    ax.text(0, 1.0, sub, transform=ax.transAxes, fontsize=8.5, color="#55575c", va="bottom")


def stats(labels, wpop):
    ks = [k for k in set(labels) if k >= 0]
    sizes = np.array([(labels == k).sum() for k in ks]) if ks else np.zeros(0, int)
    return dict(n=len(ks), leftover=int((labels < 0).sum()),
                med=float(np.median(sizes)) if len(sizes) else 0, max=int(sizes.max()) if len(sizes) else 0,
                pop_in=float(wpop[labels >= 0].sum() / max(wpop.sum(), 1e-12)))


def rdp(P, tol):
    """Douglas-Peucker simplification of a polyline (k, 2)."""
    if len(P) < 4:
        return P
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True; st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]; ab = b - a; L = np.hypot(*ab)
        seg = P[i + 1:j] - a
        d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / L if L > 0 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True; st += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]


def web_geometry(g, P, width=1000.0, tol_px=0.25):
    """Tract outlines as SVG path strings in a width-px frame (equirectangular, y down)."""
    lat0 = math.radians(np.nanmean(g._lat))
    V = np.vstack([p.vertices for p in P.values() if p is not None])
    x0, y1 = V[:, 0].min(), V[:, 1].max()
    sx = width / ((V[:, 0].max() - x0) * math.cos(lat0))
    tf = lambda v: np.column_stack([(v[:, 0] - x0) * math.cos(lat0) * sx, (y1 - v[:, 1]) * sx])
    paths = {}
    for u, p in P.items():
        if p is None:
            continue
        parts, ring = [], []
        for v, c in zip(p.vertices, p.codes):
            if c == 1 and ring:                      # MOVETO starts a new ring
                parts.append(np.array(ring)); ring = []
            if c != 79:                              # CLOSEPOLY carries a dummy vertex
                ring.append(v)
        if ring:
            parts.append(np.array(ring))
        d = []
        for r in parts:
            r = rdp(tf(r), tol_px)
            if len(r) >= 3:
                d.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in r) + "Z")
        paths[u] = "".join(d)
    h = (V[:, 1].max() - V[:, 1].min()) * sx
    return paths, (width, h)


def sweep(g, mem, A):
    """Community counts under nearby settings (how sensitive the count is)."""
    out = []
    capname = lambda c: "no cap" if c is None else ("touching only" if c == 0 else f"{c:g} km")
    for cap in (None, 25.0, 15.0, 10.0, 0.0):
        la, nc, _ = cluster_A(g, mem, A.resolution, A.boost, A.reach, A.seed, cap)
        out.append(dict(method="A", setting=f"gap cap {capname(cap)}" + (" (default)" if cap == A.cap else ""),
                        n=int(la.max() + 1) if len(la) else 0, leftover=int((la < 0).sum()), components=nc))
    for res in sorted({0.5, 2.0, 5.0} - {A.resolution}):
        la, nc, _ = cluster_A(g, mem, res, A.boost, A.reach, A.seed, A.cap)
        out.append(dict(method="A", setting=f"Louvain resolution {res:g}", n=int(la.max() + 1) if len(la) else 0,
                        leftover=int((la < 0).sum()), components=nc))
    for m in (2, 3, 5):
        lb = cluster_B(g, mem, m, max(1, min(A.min_samples, m - 1)) if m != A.min_cluster_size else A.min_samples)
        out.append(dict(method="B", setting=f"min cluster size {m}" + (" (default)" if m == A.min_cluster_size else ""),
                        n=int(lb.max() + 1) if len(lb) else 0, leftover=int((lb < 0).sum())))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tests", nargs="+", help="ST:group, e.g. VA:rent_burdened")
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--e-target", type=float, default=0.25, help="E: max community population, x ideal district")
    ap.add_argument("--t-swap", type=float, default=0.40,
                    help="mode switch for ethnicity: a piece whose best district share reaches this is in "
                         "representation mode (other families switch at their tau)")
    ap.add_argument("--boost", type=float, default=0.7); ap.add_argument("--reach", type=float, default=5.0)
    ap.add_argument("--max-gap-km", type=float, default=15.0,
                    help="absolute cap on a near (non-touching) link's gap; <= 0 disables the cap")
    ap.add_argument("--min-cluster-size", type=int, default=3); ap.add_argument("--min-samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--web", help="also write <dir>/data/{geo_<ST>,tests}.json for the map page")
    A = ap.parse_args(argv)
    A.cap = A.max_gap_km if A.max_gap_km and A.max_gap_km > 0 else None
    web_tests, web_geo = [], {}
    od = ROOT / "outputs" / "coi" / "clusters"; od.mkdir(parents=True, exist_ok=True)
    rows, cache = [], {}
    for t in A.tests:
        st, name = t.split(":"); st = st.upper()
        if st not in cache:
            cache[st] = (load(st),); cache[st] += (shapes(cache[st][0]),)
        g, P = cache[st]
        mem, share, num, tau, gr = high_tracts(g, name)
        import time
        tm = {}; t0 = time.time()
        la, ncomp, G = cluster_A(g, mem, A.resolution, A.boost, A.reach, A.seed, A.cap); tm["A"] = time.time() - t0
        t0 = time.time(); lb = cluster_B(g, mem, A.min_cluster_size, A.min_samples); tm["B"] = time.time() - t0
        t0 = time.time(); ld, nseeds = cluster_D(g, mem, G, share); tm["D"] = time.time() - t0
        ideal = g.pop.sum() / max(1, districts(st, "congress"))
        t0 = time.time(); le = cluster_E(g, mem, G, A.e_target * ideal); tm["E"] = time.time() - t0
        L = {"A": la, "B": lb, "D": ld, "E": le}
        den = g.col(gr.den)
        lm, mpieces, switch = modes(g, mem, num, den, A, ideal, gr.family, tau)
        nrep = sum(c["tracts"] for c in mpieces if c["mode"] == "representation")
        ncoh = sum(c["tracts"] for c in mpieces if c["mode"] == "cohesion")
        wpop = num[mem]
        freq = len(mem) / g.N
        Gt = nx.Graph(); Gt.add_nodes_from(mem.tolist())             # touching tracts only
        ms = set(mem.tolist()); Gt.add_edges_from((i, j) for (i, j) in g.border if i in ms and j in ms)
        touch = sorted((len(c) for c in nx.connected_components(Gt)), reverse=True)
        uniq = lambda l: np.where(l >= 0, l, -1 - np.arange(len(l)))     # leftovers = own singletons
        row = dict(state=st, group=name, family=gr.family, tau=round(tau, 4), tracts=g.N, high=len(mem),
                   freq=round(freq, 4), freq_weight=round(float(frequency_weight(freq)), 3),
                   touch_pieces=sum(1 for x in touch if x >= 2),
                   largest_touch_share=round(touch[0] / len(mem), 3) if touch else 0.0,
                   dissimilarity=round(dissimilarity(num, den), 3), gate=round(d_gate(dissimilarity(num, den)), 3),
                   A_components=ncomp, D_seeds=nseeds, ideal=round(ideal), mode_switch=round(switch, 4),
                   rep_tracts=nrep, coh_tracts=ncoh, single_tracts=len(mem) - nrep - ncoh,
                   rep_pieces=sum(c["mode"] == "representation" for c in mpieces),
                   coh_pieces=sum(c["mode"] == "cohesion" for c in mpieces),
                   best_attainable=max(c["att"] for c in mpieces) if mpieces else 0.0)
        M = {}
        for m, l in L.items():
            s_ = stats(l, wpop)
            pops = [g.pop[mem[l == k]].sum() for k in set(l) if k >= 0]
            M[m] = dict(n=s_["n"], leftover=s_["leftover"], med=s_["med"], max=s_["max"], pop_in=round(s_["pop_in"], 3),
                        largest_district=round(max(pops) / ideal, 3) if pops else 0.0,
                        ari_vs_A=round(adjusted_rand_score(uniq(la), uniq(l)), 3) if len(mem) > 1 else None,
                        seconds=round(tm[m], 2))
            row.update({f"{m}_{k}": v for k, v in M[m].items()})
        rows.append(row)
        pd.DataFrame({"geoid": [g.gid[u] for u in mem], "share": share[mem], **L}).to_csv(od / f"{st}_{name}.csv", index=False)
        if A.web:
            if st not in web_geo:
                web_geo[st] = web_geometry(g, P)
            comms = {}
            for m, lab in L.items():
                col = colour(lab, mem, g); rows_c = []
                for k in sorted(set(lab) - {-1}):
                    ii = mem[lab == k]
                    rows_c.append(dict(id=int(k), color=int(col[k]), tracts=len(ii),
                                       group=round(float(num[ii].sum())), pop=round(float(g.pop[ii].sum()))))
                comms[m] = rows_c
            web_tests.append(dict(id=f"{st}-{name}".replace("_", "-").lower(), state=st, group=name, family=gr.family,
                                  num=list(gr.num), den=gr.den, tau=tau, tracts=g.N, high=len(mem), ideal=round(ideal),
                                  summary=row, methods=M, members=[int(u) for u in mem],
                                  share=[round(float(x), 4) for x in share[mem]],
                                  labels={**{m: [int(x) for x in l] for m, l in L.items()}, "M": [int(x) for x in lm]},
                                  communities={**comms, "M": mpieces},
                                  sweep=sweep(g, mem, A)))
        fig, axs = plt.subplots(2, 2, figsize=(12, 11), facecolor="white"); axs = axs.ravel()
        for ax, (m, l) in zip(axs, L.items()):
            draw(ax, g, P, mem, l, f"{m}  {TITLES[m]}",
                 f"{M[m]['n']} communities (median {M[m]['med']:.0f} tracts, largest {M[m]['max']}), {M[m]['leftover']} leftover")
        fig.suptitle(f"{st} · {name.replace('_', ' ')}  —  {len(mem)} high tracts of {g.N} (share ≥ {tau:.3g})",
                     x=0.01, ha="left", fontsize=13, fontweight="bold", color="#1d1f23")
        fig.legend(handles=[Patch(color=PALETTE[0], label="community (colours separate neighbours)"),
                            Patch(color=LEFT, label="leftover: single tract / noise"),
                            Patch(facecolor=BASE_FILL, edgecolor=BASE_EDGE, label="other tracts")],
                   loc="lower left", ncol=3, frameon=False, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.03, 1, 0.96)); fig.savefig(od / f"{st}_{name}.png", dpi=110); plt.close(fig)
        print(f"{st} {name}: modes (switch {switch:.0%}) representation {row['rep_pieces']} pieces / {nrep} tracts, "
              f"cohesion {row['coh_pieces']} pieces / {ncoh} tracts, single {row['single_tracts']}; best attainable {row['best_attainable']:.0%}")
        print(f"{st} {name}: {len(mem)} high | " + " | ".join(
            f"{m} {M[m]['n']} ({M[m]['leftover']} left, largest {M[m]['largest_district']:.2f} dist, {tm[m]:.1f}s)" for m in L), flush=True)
    S = pd.DataFrame(rows); S.to_csv(od / "clusters_summary.csv", index=False)
    if A.web:
        import json
        wd = Path(A.web) / "data"; wd.mkdir(parents=True, exist_ok=True)
        for st, (paths, (w, h)) in web_geo.items():
            g = cache[st][0]
            json.dump(dict(state=st, width=w, height=h, tracts=[dict(i=int(u), gid=g.gid[u], d=d) for u, d in paths.items()]),
                      open(wd / f"geo_{st}.json", "w"), separators=(",", ":"))
        params = dict(t_swap=A.t_swap, resolution=A.resolution, boost=A.boost, reach=A.reach, max_gap_km=A.cap, e_target=A.e_target,
                      min_cluster_size=A.min_cluster_size, min_samples=A.min_samples)
        json.dump(dict(params=params, tests=web_tests), open(wd / "tests.json", "w"), separators=(",", ":"))
        print(f"web data -> {wd}")
    return S


if __name__ == "__main__":
    main()
