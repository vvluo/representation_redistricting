"""Pair cohesion: the cost of separating two nearby tracts of the same category.

For a group g with high tracts H_g (tract share >= tau_g), two tracts i, j in H_g form a
pair when they touch or are close, with a dimensionless weight

    adjacent      w_ij = b_ij / min(P_i, P_j) + c           shared border over the smaller
                                                           perimeter, plus a boost c
    close         w_ij = (s_ij / (s_ij + gap_ij))^2   if gap_ij <= (k - 1) s_ij
    otherwise     no pair

    s_ij   = sqrt(r_i r_j)                       geometric mean of the tract widths
    gap_ij = max(0, d_ij - (r_i + r_j) / 2)      estimated edge-to-edge gap

with r = sqrt(A) a tract's width (as a square of the same area), d_ij the distance
between the tracts' interior points (TIGER INTPTLAT/LON), b border length, P perimeter.
The gap removes the centroid offset that a large tract's own half-width adds, and the
geometric-mean ruler keeps a small tract next to a large one from inheriting the large
tract's scale: two 1 km^2 tracts are distant beyond a ~4 km gap, two 200 km^2 tracts
beyond ~57 km, and a 1 km^2 + 200 km^2 pair beyond ~15 km.  k ("reach", default 5)
drops pairs with weight < 1/k^2 = 0.04: distant tracts are never pulled together.  The
default c = 0.7 puts ~95% of adjacent pairs above ~99% of non-adjacent ones (AL, GA,
IA, metro and not).

The group's loss is the cut pair weight per high tract,

    L_g(z) = sum_{i<j} w_ij 1[z_i != z_j] / |H_g|,

so it does not grow with the size of the group (each tract has a bounded amount of
nearby weight), and a group whose few tracts are scattered has almost no weight to cut
and exerts almost no pull.  A family's term is phi_pair = -(1/n_f) sum_{g in f} gate_g L_g,
n_f = the number of its groups with any pair, gate_g = the dissimilarity gate (groups.d_gate;
1 for every group when no gate is given).  The gate is absolute: it is not renormalised, so a
family of diffuse groups (e.g. poverty alone, gate 0.40) carries only that share of its weight.

Incremental form: Q[u, d, f] = sum over u's partners j (any group of family f) of
w_uj / (|H_g| n_f) [z_j = d].  Moving unit i from s to t changes the family's loss by
Q[i, s, f] - Q[i, t, f], so dphi_pair = Q[i, t, f] - Q[i, s, f], and the move updates Q
only at i's partners.  Pairs are local, so their number grows ~linearly with |H_g|.
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Pairs:
    ptr: np.ndarray        # (N + 1,) CSR over source units
    dst: np.ndarray        # partner unit of each directed pair
    fam: np.ndarray        # family index of each directed pair
    w: np.ndarray          # normalised weight w_ij / (|H_g| n_f)
    n_fam: int
    groups: list           # per group: dict(name, family, members, n_pairs, n_adjacent, W)


def group_pairs(g, members, boost=0.7, reach=5.0, max_gap_km=None):
    """Undirected pairs (unit pairs (m, 2), w, adjacent) among `members` (unit indices).
    max_gap_km: optional absolute cap on the gap of a close (non-touching) pair, on top of
    the size-relative rule (None = no cap, as the reward uses)."""
    members = np.asarray(members, dtype=np.int64)
    empty = np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0, bool)
    if len(members) < 2:
        return empty
    pos = {int(u): k for k, u in enumerate(members)}
    xy, P = g.xy[members], g.perim[members]
    r = np.sqrt(g.area[members])
    out = {}
    for (i, j), L in g.border.items():               # adjacent pairs (island bridges have b = 0)
        if i in pos and j in pos:
            a, b = sorted((pos[i], pos[j]))
            out[(a, b)] = (L / max(min(P[a], P[b]), 1e-12) + boost, True)
    # gap <= (k-1) sqrt(r_a r_b) implies d <= k max(r_a, r_b): search each tract's ball
    # of radius k r_a, then apply the exact test
    tree = cKDTree(xy)
    for a, nb in enumerate(tree.query_ball_point(xy, reach * r)):
        for b in nb:
            key = (a, b) if a < b else (b, a)
            if a == b or key in out:
                continue
            d = float(np.hypot(*(xy[a] - xy[b])))
            s = math.sqrt(r[a] * r[b])
            gap = max(0.0, d - (r[a] + r[b]) / 2)
            if gap <= (reach - 1) * s and (max_gap_km is None or gap <= max_gap_km):
                out[key] = ((s / (s + gap)) ** 2, False)
    if not out:
        return empty
    ij = np.array(list(out.keys()), dtype=np.int64)
    w = np.array([v[0] for v in out.values()]); adj = np.array([v[1] for v in out.values()])
    return members[ij], w, adj


def build_pairs(g, groups, high, families, boost=0.7, reach=5.0, gate=None):
    """Directed CSR of normalised pair weights over all groups (see module doc).
    high: (N, G) bool high-tract matrix; groups: list with .name/.family.
    gate: optional (G,) group weights in [0, 1] (the dissimilarity gate), applied absolutely:
    the family term is sum_g gate_g L_g / n_f with n_f = the number of its groups with pairs,
    so a diffuse group's term shrinks even when it is alone in its family."""
    gate = np.ones(len(groups)) if gate is None else np.asarray(gate, float)
    per, info = [], []
    n_f = np.zeros(len(families))
    for k, gr in enumerate(groups):
        if gr.family not in families:
            continue
        mem = np.flatnonzero(high[:, k])
        ij, w, adj = group_pairs(g, mem, boost, reach)
        info.append(dict(name=gr.name, family=gr.family, members=len(mem), n_pairs=len(w),
                         n_adjacent=int(adj.sum()), W=float(w.sum()), gate=float(gate[k])))
        if len(w):
            n_f[families.index(gr.family)] += 1
            if gate[k] > 0:
                per.append((families.index(gr.family), ij, gate[k] * w / len(mem), gate[k]))
    src, dst, fam, ww = [], [], [], []
    for f, ij, w, _ in per:
        w = w / n_f[f]
        for a, b in ((0, 1), (1, 0)):                 # both directions
            src.append(ij[:, a]); dst.append(ij[:, b]); fam.append(np.full(len(w), f)); ww.append(w)
    if src:
        src, dst, fam, ww = map(np.concatenate, (src, dst, fam, ww))
    else:
        src = dst = fam = np.zeros(0, np.int64); ww = np.zeros(0)
    o = np.argsort(src, kind="stable")
    ptr = np.searchsorted(src[o], np.arange(g.N + 1))
    return Pairs(ptr, dst[o].astype(np.int64), fam[o].astype(np.int64), ww[o], len(families), info)


def pair_matrix(P, a, p):
    """Q (N, p, F) from scratch: Q[u, d, f] = sum of u's partners' weights in district d."""
    Q = np.zeros((len(P.ptr) - 1, p, P.n_fam))
    src = np.repeat(np.arange(len(P.ptr) - 1), np.diff(P.ptr))
    np.add.at(Q, (src, a[P.dst], P.fam), P.w)
    return Q


def cut_share(P, a):
    """Per family: (1/n_f) sum_g L_g(a), computed directly from the pair list."""
    src = np.repeat(np.arange(len(P.ptr) - 1), np.diff(P.ptr))
    cut = a[src] != a[P.dst]
    return np.bincount(P.fam[cut], P.w[cut], P.n_fam) / 2          # each pair listed twice
