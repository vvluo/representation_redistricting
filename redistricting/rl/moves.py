"""Larger moves for the environment (env.moves): patches and ReCom redraws.

patch   k connected units of district s moved to a neighbouring district t in one step.
        Grown from a legal flip (i, t) by adding, one at a time, the unit of s next to the
        patch that touches t (then the one nearest t's population centroid).  Legal when s
        keeps a unit and stays connected without the patch, and neither district moves
        outside the exploration band, or further outside it (the flip rule, FlipFeatures._valid,
        applied to the patch's population).  Its dphi is exact (FlipFeatures.patch_dphi).
recom   two adjacent districts merged and split again: a uniform spanning tree of their union
        (Wilson, search/recom.py) cut at a random edge leaving both halves within the band, as
        in mcmc/recom.ReComChain.  Random, so its reward is only known once it is made.
        With region (county ids) the tree and cut follow county lines (search.recom.tree_region).
"""
import random
import numpy as np
from ..search.recom import induced, tree_ust, tree_region, region_cut


class MoveGen:
    def __init__(self, F, sizes=(3, 6), max_patches=64, region=None):
        self.F, self.g = F, F.g
        self.region = None if region is None else np.asarray(region).tolist()
        self.sizes = tuple(sorted(int(k) for k in sizes)); self.kmax = max(self.sizes)
        self.max_patches = int(max_patches)
        self.xy = F.g.xy.tolist()

    # ---------------------------------------------------------------- patches
    def patches(self, st, flips, rng):
        """Legal patches grown from up to max_patches random legal flips; one per size per
        anchor, duplicates dropped.  Returns anchors (A, 2) and members (A, kmax), -1 padded."""
        if not len(flips) or not self.max_patches:
            return np.zeros((0, 2), np.int64), np.zeros((0, self.kmax), np.int64)
        pick = rng.choice(len(flips), min(self.max_patches, len(flips)), replace=False)
        cen = (st.sums[:, 2:4] / np.maximum(st.sums[:, :1], 1e-12)).tolist()
        xy, a, nbr = self.xy, st.a.tolist(), st.nbr
        seen, anchors, mems = set(), [], []
        for i, t in flips[pick].tolist():
            s = a[i]; cx, cy = cen[t]
            mem, inmem = [i], {i}
            fr = {v for v in nbr[i] if a[v] == s}
            for k in self.sizes:
                while len(mem) < k:
                    if not fr:
                        break
                    v = min(fr, key=lambda v: (not any(a[u] == t for u in nbr[v]),
                                               (xy[v][0] - cx) ** 2 + (xy[v][1] - cy) ** 2, v))
                    mem.append(v); inmem.add(v); fr.discard(v)
                    fr.update(u for u in nbr[v] if a[u] == s and u not in inmem)
                if len(mem) < k:
                    break
                key = (frozenset(mem), t)
                if key in seen:
                    continue
                seen.add(key)
                if self.legal_patch(st, mem, s, t, a):
                    anchors.append((i, t)); mems.append(list(mem))
        M = np.full((len(mems), self.kmax), -1, np.int64)
        for r, m in enumerate(mems):
            M[r, :len(m)] = m
        return np.array(anchors, np.int64).reshape(-1, 2), M

    def legal_patch(self, st, mem, s, t, a=None):
        F = self.F
        if st.size[s] <= len(mem):
            return False
        P = st.sums[:, 0]; pm = float(self.g.pop[mem].sum()); e = F.explore_tol
        rs0, rs1 = abs(P[s] / F.ideal - 1), abs((P[s] - pm) / F.ideal - 1)
        rt0, rt1 = abs(P[t] / F.ideal - 1), abs((P[t] + pm) / F.ideal - 1)
        if not ((rs1 <= e or rs1 < rs0) and (rt1 <= e or rt1 < rt0)):
            return False
        return self._still_connected(st, mem, s, st.a.tolist() if a is None else a)

    @staticmethod
    def _still_connected(st, mem, s, a):
        """s without the patch is connected iff the patch's neighbours in s lie in one component
        of it (s was connected, so every component of s minus the patch touches the patch).
        BFS from one of them, stopping once all are reached."""
        nbr = st.nbr; ms = set(mem)
        targets = {v for m in mem for v in nbr[m] if a[v] == s and v not in ms}
        if not targets:
            return False
        start = next(iter(targets)); seen = {start}; stk = [start]; left = len(targets) - 1
        while stk and left:
            u = stk.pop()
            for v in nbr[u]:
                if a[v] == s and v not in ms and v not in seen:
                    seen.add(v); stk.append(v)
                    if v in targets:
                        left -= 1
        return left == 0

    # ---------------------------------------------------------------- ReCom
    def pairs(self, st):
        """Adjacent district pairs (d1 < d2), (B, 2)."""
        a = st.a; F = self.F; p = F.p
        cross = a[F.du] != a[F.dv]
        x, y = a[F.du[cross]], a[F.dv[cross]]
        key = np.unique(np.minimum(x, y) * p + np.maximum(x, y))
        return np.column_stack([key // p, key % p])

    def recom(self, st, d1, d2, rng, tries=5):
        """A new assignment with districts d1, d2 redrawn (both halves within the current band),
        or None when none of `tries` spanning trees has a balanced cut."""
        for _ in range(tries):
            out = self._recom_once(st, d1, d2, rng)
            if out is not None:
                return out
        return None

    def _recom_once(self, st, d1, d2, rng):
        F, g = self.F, self.g
        r = random.Random(int(rng.integers(2 ** 31)))
        nodes = np.flatnonzero((st.a == d1) | (st.a == d2)).tolist()
        lo, hi = F.ideal * (1 - F.explore_tol), F.ideal * (1 + F.explore_tol)
        sub = induced(g, nodes)
        parent = tree_ust(g, sub, r) if self.region is None else tree_region(g, sub, r, self.region)
        children = {}; root = None
        for v, q in parent.items():
            if q is None:
                root = v
            else:
                children.setdefault(q, []).append(v)
        order, stk = [], [root]
        while stk:
            u = stk.pop(); order.append(u); stk.extend(children.get(u, []))
        sub = {}
        for u in reversed(order):
            sub[u] = g.pop[u] + sum(sub[c] for c in children.get(u, []))
        tot = sub[root]
        ok = [v for v in order if v != root and lo <= sub[v] <= hi and lo <= tot - sub[v] <= hi]
        if not ok:
            return None
        v = r.choice(ok) if self.region is None else region_cut(ok, parent, self.region, r)
        A, stk = set(), [v]
        while stk:
            u = stk.pop(); A.add(u); stk.extend(children.get(u, []))
        out = st.a.copy()
        for u in nodes:
            out[u] = d1 if u in A else d2
        return out

    # ------------------------------------------------------------- previewed ReCom
    def recomp_pairs(self, st, n, rng):
        """n adjacent district pairs for previewed ReCom: half involve the least compact district,
        the rest are drawn at random from the other pairs."""
        F = self.F; P = self.pairs(st)
        worst = int(np.argmin(F._pp(st.sums[:, 1], st.perim)))
        on = (P[:, 0] == worst) | (P[:, 1] == worst)
        A, B = P[on], P[~on]
        k = min(len(A), max(1, n // 2))
        pick = [A[j] for j in rng.choice(len(A), k, replace=False)] if k else []
        m = min(len(B), n - len(pick))
        pick += [B[j] for j in rng.choice(len(B), m, replace=False)] if m > 0 else []
        return np.array(pick, dtype=np.int64).reshape(-1, 2)

    def polish(self, a, d1, d2, n, weights):
        """Up to n greedy flips touching districts d1 or d2 (under `weights`, within the
        current band) -> DistrictState."""
        F = self.F; st = F.state(np.asarray(a).copy())
        for _ in range(n):
            acts, m = F.actions(st)
            sel = m & (np.isin(st.a[acts[:, 0]], (d1, d2)) | np.isin(acts[:, 1], (d1, d2)))
            if not sel.any():
                break
            A = acts[sel]; r = F.reward(F.features(st, A), weights); j = int(np.argmax(r))
            if r[j] <= 1e-12:
                break
            st.apply(int(A[j, 0]), int(A[j, 1]))
        return st

    def preview_recom(self, st, pairs, k, n_polish, weights, J, rng):
        """Previewed ReCom offers.  For each pair: k redraws, each polished with n_polish greedy
        flips touching the pair; the best is offered only if it beats the same polish applied to
        the current map (so the offer is worth the redraw, not just the free polish).
        J(phi) scores a state's objective under `weights`.
        -> list of (d1, d2, new assignment, its phi)."""
        F = self.F; out = []
        for d1, d2 in pairs:
            d1, d2 = int(d1), int(d2)
            ctrl = J(F.phi(self.polish(st.a, d1, d2, n_polish, weights)))
            best = None
            for _ in range(k):
                a1 = self.recom(st, d1, d2, rng)
                if a1 is None:
                    continue
                s1 = self.polish(a1, d1, d2, n_polish, weights); ph = F.phi(s1); j = J(ph)
                if j > ctrl + 1e-9 and (best is None or j > best[0]):
                    best = (j, s1.a.copy(), ph)
            if best is not None:
                out.append((d1, d2, best[1], best[2]))
        return out


def moved_share(pop, a0, a1, p):
    """Population share whose district changed from map a0 to a1, after matching a1's districts
    to a0's by maximum population overlap (district labels are arbitrary)."""
    from scipy.optimize import linear_sum_assignment
    M = np.zeros((p, p)); np.add.at(M, (np.asarray(a0), np.asarray(a1)), pop)
    r, c = linear_sum_assignment(-M)
    return float(1 - M[r, c].sum() / M.sum())

