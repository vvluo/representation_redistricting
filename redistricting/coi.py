"""Submitted communities of interest (COI) on tracts, and how much a map splits them.

    coi = load(g, "GA", tag="_representable")        # from experiments/coi_tracts.py output
    coi.align(F)                                     # groups each community is "about"
    s = coi.score(a, p)                              # one map
    S = coi.score_many(maps, p)                      # (n_maps,) arrays, vectorised

Communities.  Each submission's CORE tracts (coverage >= core, default 0.5) with weight
pop_in = people of the community in that tract.  Dropped: obvious test entries and
communities with fewer than `min_core` core tracts (a one-tract community cannot be split
by a tract map).  Entries larger than a district are kept and flagged; k_c handles them.

Consensus.  Leader clustering on core-set Jaccard: the submission with the most others at
Jaccard >= `merge_j` leads a consensus community with all of those not yet taken, and so
on (one hop only, so a chain of neighbourhoods cannot merge into a whole city).  Its tracts
are those in at least half of the members, weight = mean pop_in over members, support =
number of members.
`view="entries"` scores every submission, `view="consensus"` the merged communities.

Fragmentation of community c in map a.  M_cd = people of c in district d, M_c = sum_d M_cd,
P_c its population and k_c = ceil(P_c / ideal) the fewest districts it could lie in.
    F_c = 1 - (sum of the k_c largest M_cd) / M_c     share of c outside its k_c main districts
    split_c = [#districts touched > k_c],  excess_c = #districts touched - k_c
Map level: F = sum_c M_c F_c / sum_c M_c (people-weighted; `weight="support"` multiplies by
support), plus the share of communities split and the mean excess.  Per group g, the same
over the communities aligned with g (>= `align_frac` of core tracts high for g).
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

JUNK = re.compile(r"\b(?:test|trial|asdf|demo)\b", re.I)


class COI:
    def __init__(self, tracts, P, meta, ideal):
        self.tracts, self.P, self.meta, self.ideal = tracts, np.asarray(P, float), meta, ideal
        self.C = len(tracts)
        self.k = np.maximum(1, np.ceil(self.P / ideal - 1e-9)).astype(int)
        self.ci = np.concatenate([np.full(len(t), c) for c, (t, _) in enumerate(tracts)])
        self.ti = np.concatenate([t for t, _ in tracts])
        self.w = np.concatenate([w for _, w in tracts])
        self.M = np.bincount(self.ci, self.w, self.C)
        self.support = np.asarray(meta["support"], float)
        self.aligned = None

    # ------------------------------------------------------------ alignment
    def align(self, F, frac=0.5, attainable_only=True):
        """meta['groups']: groups with >= frac of the community's core tracts high."""
        ks = [k for k, gr in enumerate(F.groups) if gr.N >= 1 or not attainable_only]
        names = [F.groups[k].name for k in ks]
        H = F.high[:, ks].astype(float)
        share = np.zeros((self.C, len(ks)))
        np.add.at(share, self.ci, H[self.ti])
        share /= np.bincount(self.ci, minlength=self.C)[:, None]
        self.aligned = {n: np.flatnonzero(share[:, j] >= frac) for j, n in enumerate(names)}
        self.meta["groups"] = [", ".join(n for j, n in enumerate(names) if share[c, j] >= frac)
                               for c in range(self.C)]
        return self.aligned

    # ------------------------------------------------------------ scoring
    def _Mcd(self, maps, p):
        maps = np.atleast_2d(maps)
        n = len(maps)
        d = maps[:, self.ti].astype(np.int64)                              # (n, L)
        flat = (np.arange(n)[:, None] * self.C + self.ci[None]) * p + d
        return np.bincount(flat.ravel(), np.tile(self.w, n), n * self.C * p).reshape(n, self.C, p)

    def per_community(self, maps, p):
        """F_c, touched_c, excess_c, split_c as (n_maps, C) arrays."""
        Mcd = self._Mcd(maps, p)
        srt = -np.sort(-Mcd, axis=2)
        top = np.take_along_axis(np.cumsum(srt, axis=2), (self.k - 1)[None, :, None].repeat(len(Mcd), 0), 2)[..., 0]
        Fc = 1 - top / np.maximum(self.M, 1e-12)[None]
        touched = (Mcd > 0).sum(2)
        excess = np.maximum(touched - self.k[None], 0)
        return Fc, touched, excess, excess > 0

    def score_many(self, maps, p, weight="pop"):
        Fc, touched, excess, split = self.per_community(maps, p)
        wt = self.M * (self.support if weight == "support" else 1)
        out = {"F": Fc @ wt / wt.sum(), "split_share": split.mean(1), "excess_mean": excess.mean(1)}
        for g, idx in (self.aligned or {}).items():
            if len(idx):
                out[f"F_{g}"] = Fc[:, idx] @ wt[idx] / wt[idx].sum()
                out[f"split_share_{g}"] = split[:, idx].mean(1)
        return out

    def score(self, a, p, weight="pop"):
        return {k: float(v[0]) for k, v in self.score_many(np.asarray(a)[None], p, weight).items()}


def load(g, state, tag="", p=None, core=0.5, min_core=2, view="entries", merge_j=0.5, coi_dir=None):
    """COI for state graph g (tract order g.gid) from outputs/coi/<ST><tag>_coi_*.csv."""
    d = Path(coi_dir) if coi_dir else Path(__file__).resolve().parents[1] / "outputs" / "coi"
    T = pd.read_csv(d / f"{state}{tag}_coi_tracts.csv", dtype={"geoid": str})
    S = pd.read_csv(d / f"{state}{tag}_coi_summary.csv")
    S["cid"] = np.arange(len(S))
    pos = {x: i for i, x in enumerate(g.gid)}
    T = T[T.geoid.isin(pos) & (T.coverage >= core)].copy()
    T["t"] = T.geoid.map(pos)
    name = S.community.astype(str)
    S["junk"] = name.str.contains(JUNK) | (name.str.strip().str.len() <= 2)
    ncore = T.groupby("cid").size().reindex(S.cid).fillna(0).astype(int).to_numpy()
    keep = S[(~S.junk) & (ncore >= min_core)].cid.to_numpy()
    ideal = g.pop.sum() / p if p else None

    sets = {c: dict(zip(G.t, G.pop_in)) for c, G in T[T.cid.isin(keep)].groupby("cid")}
    keep = [c for c in keep if c in sets]
    if view == "entries":
        groups = [[c] for c in keep]
    else:                                                    # consensus: leader clustering, one hop
        by_t = {}
        for c in keep:
            for t in sets[c]:
                by_t.setdefault(t, []).append(c)
        near = {c: [] for c in keep}
        for c in keep:
            A = set(sets[c])
            for o in {o for t in A for o in by_t[t] if o != c}:
                B = set(sets[o])
                if len(A & B) / len(A | B) >= merge_j:
                    near[c].append(o)
        groups, done = [], set()
        for c in sorted(keep, key=lambda c: (-len(near[c]), c)):  # most-agreed-with entry leads
            if c in done:
                continue
            mem = [c] + [o for o in near[c] if o not in done]
            done.update(mem); groups.append(mem)

    tracts, P, rows = [], [], []
    for mem in groups:
        cnt, wsum = {}, {}
        for c in mem:
            for t, w in sets[c].items():
                cnt[t] = cnt.get(t, 0) + 1; wsum[t] = wsum.get(t, 0) + w
        ts = np.array(sorted(t for t in cnt if cnt[t] >= len(mem) / 2), dtype=np.int64)
        ws = np.array([wsum[t] / len(mem) for t in ts])
        tracts.append((ts, ws)); P.append(ws.sum())
        s0 = S.loc[mem[0]]
        rows.append(dict(members=" ".join(map(str, mem)), support=len(mem), community=s0.community,
                         file=s0.file, core_tracts=len(ts), pop=round(ws.sum())))
    meta = pd.DataFrame(rows)
    if ideal is not None:
        meta["over_district"] = meta["pop"] > ideal
    coi = COI(tracts, P, meta, ideal if ideal else np.inf)
    coi.dropped = {"junk": int(S.junk.sum()), "below_min_core": int(((~S.junk) & (ncore < min_core)).sum())}
    return coi
