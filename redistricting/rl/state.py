"""Incremental districting state for single-tract flips.

Keeps, for an assignment a (unit -> district 0..p-1):
  sums[d, k]   district sums of every count column the features need
  perim[d]     district perimeter = sum of unit perimeters - 2 * internal borders
  size[d]      units per district
  artic[d]     articulation units of district d's induced subgraph: moving one out
               would disconnect d (cached, recomputed only for the two districts a
               flip touches)
  ccount/cpop  for every protected-group cluster, its units / population per district

apply(i, t) moves unit i to district t in O(deg(i) + |district|) time.
"""
import numpy as np


def articulation(nodes, nbr, a=None, d=None):
    """Articulation points of the subgraph induced by `nodes` (a set, or any iterable;
    a and d are unused, kept for old callers).  Iterative Tarjan; returns a set."""
    if len(nodes) < 3:
        return set()
    inset = nodes if isinstance(nodes, (set, frozenset)) else set(nodes)
    disc, low, out = {}, {}, set()
    t = 0
    for root in nodes:
        if root in disc:
            continue
        disc[root] = low[root] = t; t += 1
        stack = [(root, -1, iter(nbr[root]))]; children = 0
        while stack:
            u, parent, it = stack[-1]
            advanced = False
            for v in it:
                if v not in inset:
                    continue
                if v not in disc:
                    disc[v] = low[v] = t; t += 1
                    stack.append((v, u, iter(nbr[v])))
                    if u == root:
                        children += 1
                    advanced = True
                    break
                elif v != parent:
                    low[u] = min(low[u], disc[v])
            if not advanced:
                stack.pop()
                if stack:
                    w = stack[-1][0]
                    low[w] = min(low[w], low[u])
                    if w != root and low[u] >= disc[w]:
                        out.add(w)
        if children > 1:
            out.add(root)
    return out


class DistrictState:
    def __init__(self, g, a, p, C, clusters, pairs=None, county=None, place=None):
        """g: Geo;  a: assignment;  C: (N, K) count matrix;  clusters: list of int arrays
        (unit -> cluster id or -1), one per protected group, ids global across groups;
        pairs: optional pairs.Pairs, whose partner sums Q (N, p, F) are kept current."""
        self.g, self.p = g, p
        self.a = np.asarray(a, dtype=np.int64).copy()
        self.C = C
        self.nbr = [list(v) for v in g.nbr]
        self.sums = np.zeros((p, C.shape[1]))
        np.add.at(self.sums, self.a, C)
        self.size = np.bincount(self.a, minlength=p)
        if self.size.min() == 0:
            raise ValueError("every district needs at least one unit")
        self.perim = np.bincount(self.a, g.perim, p)
        for (i, j), L in g.border.items():
            if self.a[i] == self.a[j]:
                self.perim[self.a[i]] -= 2 * L
        self.clusters = clusters
        self.ncl = 1 + max((int(c.max()) for c in clusters if c.size and c.max() >= 0), default=-1)
        self.ccount = np.zeros((max(self.ncl, 1), p)); self.cpop = np.zeros((max(self.ncl, 1), p))
        self.unit_cl = [np.array([c[u] for c in clusters if c[u] >= 0], dtype=np.int64)
                        for u in range(g.N)]
        for u in range(g.N):
            for c in self.unit_cl[u]:
                self.ccount[c, self.a[u]] += 1; self.cpop[c, self.a[u]] += g.pop[u]
        self.pairs = pairs
        if pairs is not None:
            from .pairs import pair_matrix
            self.Q = pair_matrix(pairs, self.a, p)
        self.cid = None
        if county is not None:                         # units of county c in district d; pieces per county
            self.cid, nC = county
            self.ccnt = np.zeros((nC, p), np.int64); np.add.at(self.ccnt, (self.cid, self.a), 1)
            self.npieces = (self.ccnt > 0).sum(1)
            self.cdpop = np.zeros((nC, p)); np.add.at(self.cdpop, (self.cid, self.a), g.pop)   # county pop by district
        self.lid = None
        if place is not None:                          # the same for localities (rl/features.py place terms)
            self.lid, nL = place
            self.lcnt = np.zeros((nL, p), np.int64); np.add.at(self.lcnt, (self.lid, self.a), 1)
            self.lpieces = (self.lcnt > 0).sum(1)
        self.members = [set(np.flatnonzero(self.a == d).tolist()) for d in range(p)]
        self.artic = [articulation(self.members[d], self.nbr) for d in range(p)]
        self.is_art = np.zeros(g.N, bool)             # u is an articulation unit of its district
        for d in range(p):
            self.is_art[list(self.artic[d])] = True

    def shared(self, i, d):
        return sum(self.g.bl(i, j) for j in self.nbr[i] if self.a[j] == d)

    def apply(self, i, t):
        s = int(self.a[i]); t = int(t)
        if s == t:
            return
        Ls, Lt = self.shared(i, s), self.shared(i, t)
        self.perim[s] -= self.g.perim[i] - 2 * Ls
        self.perim[t] += self.g.perim[i] - 2 * Lt
        self.sums[s] -= self.C[i]; self.sums[t] += self.C[i]
        self.size[s] -= 1; self.size[t] += 1
        for c in self.unit_cl[i]:
            self.ccount[c, s] -= 1; self.ccount[c, t] += 1
            self.cpop[c, s] -= self.g.pop[i]; self.cpop[c, t] += self.g.pop[i]
        self.a[i] = t
        if self.cid is not None:
            c = self.cid[i]
            self.ccnt[c, s] -= 1
            if self.ccnt[c, s] == 0:
                self.npieces[c] -= 1
            if self.ccnt[c, t] == 0:
                self.npieces[c] += 1
            self.ccnt[c, t] += 1
            self.cdpop[c, s] -= self.g.pop[i]; self.cdpop[c, t] += self.g.pop[i]
        if self.lid is not None:
            c = self.lid[i]
            self.lcnt[c, s] -= 1
            if self.lcnt[c, s] == 0:
                self.lpieces[c] -= 1
            if self.lcnt[c, t] == 0:
                self.lpieces[c] += 1
            self.lcnt[c, t] += 1
        if self.pairs is not None:                     # i's partners now see i in t, not s
            P = self.pairs; k = slice(P.ptr[i], P.ptr[i + 1])
            np.add.at(self.Q, (P.dst[k], s, P.fam[k]), -P.w[k])
            np.add.at(self.Q, (P.dst[k], t, P.fam[k]), P.w[k])
        self.members[s].discard(i); self.members[t].add(i)
        for d in (s, t):
            self.is_art[list(self.artic[d])] = False
            self.artic[d] = articulation(self.members[d], self.nbr)
            self.is_art[list(self.artic[d])] = True
