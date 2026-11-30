"""Two-mode representation / cohesion term, H4 in docs/heuristics.tex (opt-in: tm_<family>).

Vicinity pieces: connected pieces of a group's high tracts H_g under the pair rule of
pairs.py, with near (non-touching) links capped at `cap_km`.  For each piece of >= 2 tracts,
attainable(P) = the best group share of a contiguous district-sized region grown greedily
from its 5 largest tracts (groups._grow).  attainable >= switch (t_swap for ethnicity, else
tau_g) puts the piece in REPRESENTATION mode, otherwise COHESION mode; single tracts are inert.

  representation   each tract i scores rho_i = clip((T - s_g(z_i)) / (T - lo), 0, 1), its
                   own district's group share against T (T_eth for ethnicity, else tau_g)
                   and lo = lo_frac * T
  cohesion         the piece scores kappa_P = |P| (1 - exp(-x_P / x0)), x_P = share of its
                   group count outside its k_P = ceil(pop(P) / ideal) largest districts

  L_g = (rho sum + kappa sum) / |H_g|
  phi_tm_f = -sum_{g in f} gate_g M_g^beta L_g / sum_{g in f} M_g^beta,  M_g = group count in H_g

The gate is absolute (the denominator ignores it).  Moving tract i from s to t changes only
the shares of s and t (representation part) and the pieces that contain i (cohesion part),
so dphi is exact and vectorised over candidate moves.
"""
from dataclasses import dataclass
import numpy as np
from .pairs import group_pairs
from .groups import _grow


@dataclass
class TwoMode:
    fam: np.ndarray          # (G,) family index, -1 = not used
    coef: np.ndarray         # (G,) gate_g M_g^beta / (sum_f M^beta |H_g|)
    rep: np.ndarray          # (N, G) high tract in representation mode
    T: np.ndarray            # (G,) no-penalty share
    lo: np.ndarray           # (G,) full-penalty share
    piece_of: np.ndarray     # (N, G) cohesion piece id, -1 = none
    pg: np.ndarray           # (n_pieces,) group of each piece
    pk: np.ndarray           # (n_pieces,) k_P
    psize: np.ndarray        # (n_pieces,) |P|
    pt_piece: np.ndarray     # flat (piece, tract) membership
    pt_tract: np.ndarray
    num: np.ndarray          # (N, G) group counts
    n_fam: int
    x0: float
    info: list               # per group: name, family, high, rep_tracts, coh_tracts, coh_pieces, gate, coef


def _components(n, ij):
    parent = list(range(n))
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in ij:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    comp = {}
    for x in range(n):
        comp.setdefault(root(x), []).append(x)
    return list(comp.values())


def build_twomode(g, groups, high, families, num, den, p, gate, t_swap=0.40, T_eth=0.5,
                  lo_frac=0.4, cap_km=15.0, boost=0.7, reach=5.0, x0=0.05, beta=0.5):
    N, G = num.shape
    ideal = g.pop.sum() / p
    fam = np.full(G, -1); coef = np.zeros(G); T = np.ones(G); lo = np.zeros(G)
    rep = np.zeros((N, G), bool); piece_of = np.full((N, G), -1, np.int64)
    pg, pk, psize, ptp, ptt, info = [], [], [], [], [], []
    Mb = {}
    for k, gr in enumerate(groups):
        if gr.family not in families:
            continue
        mem = np.flatnonzero(high[:, k])
        if not len(mem):
            continue
        f = families.index(gr.family); fam[k] = f
        Mb[k] = num[mem, k].sum() ** beta
        eth = gr.family == "ethnicity"
        T[k] = T_eth if eth else gr.tau; lo[k] = lo_frac * T[k]
        switch = t_swap if eth else gr.tau
        n_rep = n_coh = n_pieces = 0
        if gate[k] > 0:
            ij, _, _ = group_pairs(g, mem, boost, reach, cap_km)
            pos = {int(u): j for j, u in enumerate(mem)}
            for P in _components(len(mem), [(pos[int(a)], pos[int(b)]) for a, b in ij]):
                if len(P) < 2:
                    continue
                P = mem[np.array(P)]
                seeds = P[np.argsort(-num[P, k])[:5]]
                att = max(_grow(g, int(u), num[:, k], den[:, k], np.zeros(N, bool), ideal * 0.99)[1]
                          for u in seeds)
                if att >= switch:
                    rep[P, k] = True; n_rep += len(P)
                else:
                    pid = len(pg); piece_of[P, k] = pid
                    pg.append(k); psize.append(len(P))
                    pk.append(max(1, int(np.ceil(g.pop[P].sum() / ideal - 1e-9))))
                    ptp += [pid] * len(P); ptt += P.tolist()
                    n_coh += len(P); n_pieces += 1
        info.append(dict(name=gr.name, family=gr.family, high=len(mem), rep_tracts=n_rep,
                         coh_tracts=n_coh, coh_pieces=n_pieces, gate=float(gate[k])))
    for f in range(len(families)):
        ks = [k for k in Mb if fam[k] == f]
        Z = sum(Mb[k] for k in ks)
        for k in ks:
            coef[k] = gate[k] * Mb[k] / Z / high[:, k].sum() if Z > 0 else 0.0
    for d in info:
        d["coef"] = float(coef[[gr.name for gr in groups].index(d["name"])])
    a = lambda x, t=np.int64: np.array(x, dtype=t)
    return TwoMode(fam, coef, rep, T, lo, piece_of, a(pg), a(pk), a(psize), a(ptp), a(ptt),
                   np.asarray(num, float), len(families), x0, info)


def _rho(sh, T, lo):
    return np.clip((T - sh) / np.maximum(T - lo, 1e-12), 0.0, 1.0)


def _kappa(M, k, size, x0):
    """M (..., p) group counts of pieces by district -> kappa (...)."""
    tot = M.sum(-1)
    srt = -np.sort(-M, axis=-1)
    top = np.take_along_axis(np.cumsum(srt, -1), (k - 1)[..., None], -1)[..., 0]
    x = np.where(tot > 0, 1 - top / np.maximum(tot, 1e-300), 0.0)
    return size * (1 - np.exp(-x / x0))


def _nrep(tm, a, p):
    ti, gi = np.nonzero(tm.rep)
    out = np.zeros((tm.rep.shape[1], p)); np.add.at(out, (gi, a[ti]), 1.0)
    return out


def _mpd(tm, a, p):
    M = np.zeros((len(tm.pg), p))
    if len(tm.pt_piece):
        np.add.at(M, (tm.pt_piece, a[tm.pt_tract]), tm.num[tm.pt_tract, tm.pg[tm.pt_piece]])
    return M


def tm_parts(tm, a, sh, p):
    """(representation part, cohesion part) of phi_tm per family; they sum to tm_phi.
    sh (G, p) district shares."""
    Lr, Lc = np.zeros(tm.n_fam), np.zeros(tm.n_fam)
    nrep = _nrep(tm, a, p)
    for k in np.flatnonzero(tm.rep.any(0) & (tm.coef > 0)):
        Lr[tm.fam[k]] += tm.coef[k] * (nrep[k] * _rho(sh[k], tm.T[k], tm.lo[k])).sum()
    if len(tm.pg):
        kap = _kappa(_mpd(tm, a, p), tm.pk, tm.psize, tm.x0)
        np.add.at(Lc, tm.fam[tm.pg], tm.coef[tm.pg] * kap)
    return -Lr, -Lc


def tm_phi(tm, a, sh, p):
    """phi_tm per family; sh (G, p) district shares."""
    r, c = tm_parts(tm, a, sh, p)
    return r + c


def piece_split(tm, a, p):
    """x_P for every cohesion piece: share of its group count outside its k_P largest districts."""
    if not len(tm.pg):
        return np.zeros(0)
    M = _mpd(tm, a, p); tot = M.sum(1)
    top = np.take_along_axis(np.cumsum(-np.sort(-M, 1), 1), (tm.pk - 1)[:, None], 1)[:, 0]
    return np.where(tot > 0, 1 - top / np.maximum(tot, 1e-300), 0.0)


def tm_stats(tm, a, sh, p, families, groups, whole=0.01, majority=0.5):
    """Plain-language success measures (evaluation only), per family f:
      rep_ok_f       share of representation-mode high tracts whose district is at or above T
      coh_whole_f    share of cohesion pieces kept whole (x_P < `whole`)
      coh_split_f    median x_P over the pieces that are split (nan if none)
    and per ethnicity group g: maj_g = number of districts with s_g >= `majority`."""
    out = {}
    nrep = _nrep(tm, a, p)
    x = piece_split(tm, a, p)
    for f, fam in enumerate(families):
        ks = np.flatnonzero((tm.fam == f) & (tm.coef > 0) & tm.rep.any(0))
        n = nrep[ks].sum()
        ok = sum((nrep[k] * (sh[k] >= tm.T[k] - 1e-12)).sum() for k in ks)
        out[f"rep_ok_{fam}"] = float(ok / n) if n else float("nan")
        sel = np.isin(tm.pg, np.flatnonzero(tm.fam == f))
        xs = x[sel]
        out[f"coh_whole_{fam}"] = float((xs < whole).mean()) if len(xs) else float("nan")
        out[f"coh_split_{fam}"] = float(np.median(xs[xs >= whole])) if (xs >= whole).any() else float("nan")
    for k, gr in enumerate(groups):
        if gr.family == "ethnicity":
            out[f"maj_{gr.name}"] = int((sh[k] >= majority).sum())
    return out


def tm_dphi(tm, a, acts, sh, shs, sht, p):
    """(A, F) exact change of phi_tm for moves acts[:, 0] -> acts[:, 1]."""
    i, t = acts[:, 0], acts[:, 1]; s = a[i]; A = len(acts)
    dL = np.zeros((A, tm.n_fam))
    ks = np.flatnonzero(tm.rep.any(0) & (tm.coef > 0))
    if len(ks):
        nrep = _nrep(tm, a, p)[ks]                                     # (K, p)
        T, lo = tm.T[ks], tm.lo[ks]
        ri = tm.rep[i][:, ks].astype(float)                           # (A, K)
        ns, nt = nrep[:, s].T, nrep[:, t].T                           # (A, K)
        s0, t0 = _rho(sh[ks][:, s].T, T, lo), _rho(sh[ks][:, t].T, T, lo)
        s1, t1 = _rho(shs[:, ks], T, lo), _rho(sht[:, ks], T, lo)
        d = (ns - ri) * s1 + (nt + ri) * t1 - ns * s0 - nt * t0
        for j, k in enumerate(ks):
            dL[:, tm.fam[k]] += tm.coef[k] * d[:, j]
    if len(tm.pg):
        ai, gk = np.nonzero(tm.piece_of[i] >= 0)                      # (move, group) pairs
        if len(ai):
            pid = tm.piece_of[i[ai], gk]
            M0 = _mpd(tm, a, p)[pid]                                  # (m, p)
            M1 = M0.copy(); w = tm.num[i[ai], gk]; r = np.arange(len(ai))
            M1[r, s[ai]] -= w; M1[r, t[ai]] += w
            dk = _kappa(M1, tm.pk[pid], tm.psize[pid], tm.x0) - _kappa(M0, tm.pk[pid], tm.psize[pid], tm.x0)
            np.add.at(dL, (ai, tm.fam[gk]), tm.coef[gk] * dk)
    return -dL
