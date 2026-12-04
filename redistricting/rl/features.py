"""Action features x(s, a) and objective changes for single-tract flips a = (i, t).

    F = FlipFeatures(g, p, tol=0.05)                # groups, thresholds, clusters
    st = F.state(assignment)                        # incremental DistrictState
    acts, mask = F.actions(st)                      # all boundary flips, validity
    X = F.features(st, acts)                        # (A, F.dim), names in F.names
    R = F.reward(X, {"poverty": 1, "ethnicity": 1, "industry": 1})
    st.apply(i, t)

Objective terms phi (higher is better); the first feature block is their change
dphi = phi(s') - phi(s) under each action:

  population   -sum_d r_d^2,  r_d = pop_d / ideal - 1
  excess       -sum_d max(0, |r_d| - tol): how far districts sit outside the FINAL
               tolerance; zero on valid maps.  With explore_tol > tol the mask lets
               intermediate maps leave tol (up to explore_tol) and this term, weighted,
               pulls them back.
  compactness  mean_d Polsby-Popper 4 pi A_d / P_d^2
  ppfloor      -sum_d max(0, (0.10 - PP_d) / 0.05): a penalty on badly shaped districts only
               (0 at PP >= 0.10, 1 at 0.05, 2 at 0)
  <family>     -L_family, the representation shortfall of one protected family (the
               families in groups.py that have data: poverty, ethnicity, industry,
               rurality, education, ... ):

      L_family = (1/Z) sum_{g in family} sum_{m=1}^{N_g} alpha^(m-1) max(0, 1 - s_g^(m) / tau_g)

      s_g^(m)  the m-th largest district share of group g
      tau_g    the share at which a district represents g     (groups.py)
      N_g      districts that can represent g at once          (groups.py)
      Z        sum of the weights, so L in [0, 1]: 0 = every attainable district
               reaches tau, 1 = none has any of the group

  Losing a group's only district costs weight 1; merging two into one costs alpha.

  coh_<family> border cohesion, an alternative to the quota term: per group
      C_g(z) = sum_E b_ij f_i f_j 1[z_i = z_j] / sum_E b_ij f_i f_j
  (b_ij shared border length, f_i the group's share of tract i), averaged over the
  family's groups, each multiplied by its dissimilarity gate (groups.d_gate: a group
  whose tract-level dissimilarity D is <= 0.25 is a diffuse condition and gets 0,
  >= 0.50 gets 1, linear between; absolute, not renormalised, so poverty alone at
  gate 0.40 tops out at 0.40; d_gate=None weights every group 1).
  A group that neutral maps always represent (N_g reached anyway) contributes ~0.

  pair_<family> pair cohesion (opt-in, FlipFeatures(pair=True); pairs.py): minus the
      cut pair weight per high tract, gate-weighted mean over the family's groups, where two high
      tracts of a group are a pair with w = b_ij / min(P_i, P_j) + c if adjacent and
      (s_ij / (s_ij + gap_ij))^2 if the edge gap is
      within k - 1 tract widths (pairs.py).  Unlike coh_, it also links close
      tracts that do not touch.

  tm_<family> two-mode representation / cohesion (opt-in, FlipFeatures(tm=True);
      twomode.py, H4 in docs/heuristics.tex): high tracts in pieces that can reach
      a majority-scale district are scored by their own district's share; other
      pieces by a smoothed 0/1 penalty for being split; gated, sqrt group size.

Reward: r(s, a) = sum_k w_k dphi_k over the chosen terms -- a linear function of the
first feature block, so a grid search over w only re-weights precomputed columns.

Feature blocks (names in self.names, slices in self.blocks):
  dphi         objective changes above, plus d_maxdev (change in max |r_d|) and
               d_excess
  tract        unit i: population / ideal, log income (z), poverty, CVAP race shares,
               BA+ share, 13 industry shares
  src, dst     district before the move: signed deviation, |deviation| after the
               move, Polsby-Popper, composition (poverty, race, BA+, income), and per
               family the share of i's main group g* relative to tau and whether the
               district is among g*'s top-N_g
  geo          neighbours (all / in src / in dst), distinct neighbouring districts,
               shared-border fraction with src and dst, outer-boundary fraction,
               distance to the src and dst population centroids
  community    per family: whether i is a high tract for g*, fraction of i's high
               neighbours in src and dst, fraction of i's cluster's population in
               src and dst, cluster population / ideal
  consequence  per family: change in districts spanned by i's cluster
               (+1 = fragments it, -1 = reunites it); population slack to the
               tolerance for src and dst after the move; whether i is an
               articulation unit of src

g*(i) for a family = the group in which tract i is most concentrated relative to
tau.  A cluster = a connected set of tracts whose share of a group is >= tau.
"""
import math
import numpy as np
import pandas as pd
from .groups import build_groups, group_matrices, dissimilarity, d_gate as _d_gate, D_GATE, DEFAULT_FEATURE_SET
from .state import DistrictState

FAMILIES = ("poverty", "ethnicity", "industry", "rurality", "education", "income",
            "class_of_worker", "housing", "health", "food", "language", "group_quarters")
COMPOSITION = [("poverty", ("pov_below",), "pov_total"),
               ("white", ("cvap_white",), "cvap_total"),
               ("black", ("cvap_black",), "cvap_total"),
               ("hispanic", ("cvap_hispanic",), "cvap_total"),
               ("asian", ("cvap_asian",), "cvap_total"),
               ("native", ("cvap_aian", "cvap_nhpi"), "cvap_total"),
               ("ba_plus", ("edu_ba_plus",), "edu_total")]


def _components(units, nbr):
    """Connected components of the subgraph induced by a set of units."""
    units = set(units); comp = {}; k = 0
    for u in units:
        if u in comp:
            continue
        comp[u] = k; st = [u]
        while st:
            x = st.pop()
            for y in nbr[x]:
                if y in units and y not in comp:
                    comp[y] = k; st.append(y)
        k += 1
    return comp, k


class FlipFeatures:
    def __init__(self, g, p, tol=0.05, alpha=0.25, tau=None, families=None, thresholds=None,
                 explore_tol=None, pair=False, pair_boost=0.7, pair_reach=5.0, d_gate=D_GATE,
                 tm=False, tm_kw=None, pp_soft=0.10, pp_span=0.05, feature_set=DEFAULT_FEATURE_SET,
                 move_cols=False, reward_groups=None, county=False, sched_cols=False,
                 place_ids=None, place=False, county_out=False):
        self.g, self.p, self.tol, self.alpha = g, p, tol, alpha
        # tol: the final requirement;  explore_tol: the band the action mask enforces on
        # intermediate maps (>= tol; default tol, i.e. every visited map within tol)
        self.explore_tol = tol if explore_tol is None else max(explore_tol, tol)
        self.pp_soft, self.pp_span = pp_soft, pp_span
        self.ideal = g.pop.sum() / p
        self.feature_set = feature_set
        self.move_cols = bool(move_cols)              # move block (patch / ReCom moves, env.moves)
        self.sched_cols = bool(sched_cols)            # sched block (annealed weights; filled by the env)
        self.groups = build_groups(g, p, tol=tol, tau=tau, thresholds=thresholds, feature_set=feature_set)
        # families: those with data (in FAMILIES order) unless given; a given family
        # without data yields zero columns, so dimensions can be pinned across states
        have = {gr.family for gr in self.groups}
        self.families = [f for f in FAMILIES if f in have] if families is None else list(families)
        cols = set(g.features.columns)

        # ---- count matrix: pop, area, pop*x, pop*y, pop*log-income-z, then every column
        xy = g.xy
        inc = g.features["median_hh_income"].to_numpy(float) if "median_hh_income" in cols \
            else np.full(g.N, np.nan)
        linc = np.log(np.where(np.isfinite(inc) & (inc > 0), inc, np.nanmedian(inc)))
        self.lz = (linc - linc.mean()) / (linc.std() or 1.0)
        base = [g.pop, g.area, g.pop * xy[:, 0], g.pop * xy[:, 1], g.pop * self.lz]
        self.comp = [c for c in COMPOSITION if c[2] in cols and all(x in cols for x in c[1])]
        num_g, den_g = group_matrices(g, self.groups) if self.groups else (np.zeros((g.N, 0)),) * 2
        num_c = np.column_stack([sum(g.col(x) for x in c[1]) for c in self.comp]) if self.comp \
            else np.zeros((g.N, 0))
        den_c = np.column_stack([g.col(c[2]) for c in self.comp]) if self.comp else np.zeros((g.N, 0))
        G, Q = len(self.groups), len(self.comp)
        self.C = np.column_stack(base + [num_g, den_g, num_c, den_c])
        o = 5
        self.ix_gnum = slice(o, o + G); self.ix_gden = slice(o + G, o + 2 * G)
        self.ix_cnum = slice(o + 2 * G, o + 2 * G + Q); self.ix_cden = slice(o + 2 * G + Q, o + 2 * G + 2 * Q)

        # ---- tract-level static attributes
        with np.errstate(divide="ignore", invalid="ignore"):
            self.tshare = np.where(den_g > 0, num_g / den_g, 0.0)           # (N, G)
            self.tcomp = np.where(den_c > 0, num_c / den_c, 0.0)            # (N, Q)
        # dissimilarity of each group over tracts and its weight in the geographic preservation
        # terms (coh_, pair_): diffuse conditions (low D) drop out; d_gate=None keeps every group
        self.D = np.array([dissimilarity(num_g[:, k], den_g[:, k]) for k in range(G)])
        self.gate = np.array([_d_gate(x, *d_gate) for x in self.D]) if d_gate else np.ones(G)
        self.ind_idx = [k for k, gr in enumerate(self.groups) if gr.family == "industry"]
        self.tau = np.array([gr.tau for gr in self.groups], float)
        self.Ng = np.array([gr.N for gr in self.groups], int)
        self.fam_idx = {f: [k for k, gr in enumerate(self.groups) if gr.family == f] for f in self.families}

        # main group per family and tract; high flags; clusters per group
        self.gstar = {}
        for f, ks in self.fam_idx.items():
            if ks:
                r = self.tshare[:, ks] / np.where(np.isfinite(self.tau[ks]), self.tau[ks], np.inf)
                self.gstar[f] = np.array(ks)[np.argmax(r, axis=1)]
            else:
                self.gstar[f] = np.full(g.N, -1)
        self.high = (self.tshare >= np.where(np.isfinite(self.tau), self.tau, np.inf)) & (g.pop[:, None] > 0)
        # reward_groups: restrict the reward terms (quota, coh_, pair_, tm_) of every family that
        # contains a listed group to the listed groups; features and other families are unchanged.
        # "top_ethnic" = the ethnicity group with the most high tracts among those with D >= 0.50;
        # "top_industry" = the sector concentrated in one part of the state (_top_industry)
        self.reward_groups = self._resolve_reward_groups(reward_groups, num_g, den_g)
        self.rmask = np.ones(G, bool)
        if self.reward_groups:
            fams = {gr.family for gr in self.groups if gr.name in self.reward_groups}
            self.rmask = np.array([gr.family not in fams or gr.name in self.reward_groups for gr in self.groups])
            self.gate = self.gate * self.rmask
        self.clusters = []; nxt = 0
        self.cl_of = np.full((g.N, G), -1, dtype=np.int64)
        for k in range(G):
            comp, n = _components(np.flatnonzero(self.high[:, k]).tolist(), g.nbr)
            lab = np.full(g.N, -1, dtype=np.int64)
            for u, c in comp.items():
                lab[u] = c + nxt
            self.clusters.append(lab); self.cl_of[:, k] = lab; nxt += n

        # ---- directed edges (u -> v) with shared length
        E = np.array(list(g.border.keys()), dtype=np.int64).reshape(-1, 2)
        Lk = np.array(list(g.border.values()), float)
        self.du = np.concatenate([E[:, 0], E[:, 1]]); self.dv = np.concatenate([E[:, 1], E[:, 0]])
        self.dl = np.concatenate([Lk, Lk])
        self.deg = np.bincount(self.du, minlength=g.N).astype(float)
        self.outer = np.maximum(g.perim - np.bincount(self.du, self.dl, g.N), 0.0)
        # high-neighbour weights: v is high in u's main group of the family
        # border cohesion: per group w_ij = b_ij f_i f_j / sum_E b f f; family weight = sum of
        # gate_g w_g over its groups with a non-zero denominator / their number (the gate is
        # absolute: not renormalised; undirected sum over E = directed sum / 2)
        self.cohw = {}
        for f in self.families:
            W = np.zeros_like(self.dl); n = 0.0
            for k in self.fam_idx[f]:
                w = self.dl * self.tshare[self.du, k] * self.tshare[self.dv, k]
                Zk = w.sum() / 2
                if Zk > 0:
                    W += self.gate[k] * w / Zk; n += 1
            self.cohw[f] = W / n if n else W
        self.hiw = {}
        for f in self.families:
            gs = self.gstar[f][self.du]
            self.hiw[f] = np.where(gs >= 0, self.high[self.dv, np.maximum(gs, 0)], False).astype(float)

        # out-edges of each unit (stable order = the order the full bincount sums in, so
        # per-unit sums are bit-identical) and every per-edge weight the features sum over
        # a unit's neighbours by district: border length, count, cohesion, high-neighbour
        self.e_order = np.argsort(self.du, kind="stable")
        self.e_ptr = np.searchsorted(self.du[self.e_order], np.arange(g.N + 1))
        # counties (county_pieces / county_cut): k_c = fewest districts county c must touch;
        # cty_w = border length of within-county edges / total within-county border (undirected)
        self.county = bool(county)
        self.cid = pd.factorize(np.array([x[:5] for x in g.gid]))[0]; self.nC = int(self.cid.max()) + 1
        cpop = np.bincount(self.cid, g.pop, self.nC)
        self.kc = np.maximum(np.ceil(cpop / self.ideal - 1e-9), 1).astype(int)
        samec = self.cid[self.du] == self.cid[self.dv]
        self.cty_w = np.where(samec, self.dl, 0.0) / max(float((self.dl * samec).sum()) / 2, 1e-12)
        # county_out: -(people outside their county's k_c largest district pieces) / state population.
        # People-weighted, unlike county_pieces: an extra piece of a big county costs its population.
        self.cout = bool(county_out)
        self.pop_total = float(g.pop.sum())
        # localities (place_pieces / place_cut): incorporated cities / villages, else townships
        # (data/localities, experiments/build_localities.py).  place_ids: (N,) locality id, -1 = none;
        # units with none share one catch-all region that is never penalised (k = p).
        self.place = bool(place)
        if place and place_ids is None:
            raise ValueError("place terms need place_ids (data/localities/<ST>_tract_locality.csv)")
        self.lid = None
        if place_ids is not None:
            pid = np.asarray(place_ids, np.int64); n0 = int(pid.max()) + 1
            self.lid = np.where(pid >= 0, pid, n0); self.nL = n0 + 1
            lpop = np.bincount(self.lid, g.pop, self.nL)
            self.kl = np.maximum(np.ceil(lpop / self.ideal - 1e-9), 1).astype(int); self.kl[n0] = p
            samel = (self.lid[self.du] == self.lid[self.dv]) & (pid[self.du] >= 0)
            self.plc_w = np.where(samel, self.dl, 0.0) / max(float((self.dl * samel).sum()) / 2, 1e-12)
        self.nbW = np.column_stack([self.dl, np.ones_like(self.dl)]
                                   + [self.cohw[f] for f in self.families] + [self.hiw[f] for f in self.families]
                                   + ([self.cty_w] if self.county else []) + ([self.plc_w] if self.place else []))
        self.nbcol = {"len": 0, "cnt": 1, **{f"coh_{f}": 2 + k for k, f in enumerate(self.families)},
                      **{f"hi_{f}": 2 + len(self.families) + k for k, f in enumerate(self.families)},
                      **({"cty": 2 + 2 * len(self.families)} if self.county else {}),
                      **({"plc": 2 + 2 * len(self.families) + int(self.county)} if self.place else {})}

        # hinge weights c[g, m] = alpha^(m-1) for m <= N_g
        self.Nmax = int(self.Ng.max()) if G else 0
        m = np.arange(max(self.Nmax, 1))
        self.cw = np.where(m[None, :] < self.Ng[:, None], alpha ** m[None, :], 0.0)
        self.Z = {f: float(self.cw[ks].sum()) for f, ks in self.fam_idx.items()}
        # groups that enter the hinge: N_g >= 1 (the others have zero weight)
        self.fam_att = {f: [k for k in ks if self.Ng[k] >= 1 and self.rmask[k]] for f, ks in self.fam_idx.items()}
        self.radius = math.sqrt(g.area.sum() / p / math.pi)
        # pair cohesion (pairs.py): opt-in, adds d_pair_<family> / pair_<family> columns
        self.pair = bool(pair)
        if self.pair:
            from .pairs import build_pairs
            self.pairs = build_pairs(g, self.groups, self.high, self.families, boost=pair_boost,
                                     reach=pair_reach, gate=self.gate)
        else:
            self.pairs = None
        # two-mode representation / cohesion (twomode.py): opt-in, adds d_tm_<family> / tm_<family>
        if tm:
            from .twomode import build_twomode
            self.tm = build_twomode(g, self.groups, self.high, self.families, num_g, den_g, p,
                                    self.gate, **(tm_kw or {}))
        else:
            self.tm = None
        self._names()

    def _resolve_reward_groups(self, spec, num_g, den_g):
        if not spec:
            return ()
        names = [x.strip() for x in (spec.split(",") if isinstance(spec, str) else spec) if x.strip()]
        out = []
        for n in names:
            if n == "top_ethnic":
                with np.errstate(divide="ignore", invalid="ignore"):
                    sh = np.where(den_g > 0, num_g / den_g, 0.0)
                cand = [(int(((sh[:, k] >= gr.tau) & (self.g.pop > 0)).sum()), gr.name) for k, gr in enumerate(self.groups)
                        if gr.family == "ethnicity" and np.isfinite(gr.tau) and self.D[k] >= D_GATE[1]]
                if not cand:
                    raise ValueError("top_ethnic: no ethnicity group with dissimilarity >= %.2f" % D_GATE[1])
                out.append(max(cand)[1])
            elif n == "top_industry":
                out.append(self._top_industry(num_g))
            elif n in {gr.name for gr in self.groups}:
                out.append(n)
            else:
                raise ValueError(f"unknown reward group {n!r}")
        return tuple(out)

    def _top_industry(self, num_g, min_high=25, max_land=0.10):
        """The industry concentrated in one part of the state: among sectors with >= min_high
        high tracts covering <= max_land of the state's land, the highest D x (share of the
        sector's high-tract workers in its top two counties).  A sector whose high tracts are
        spread over most rural land (agriculture in Iowa) is excluded by the land cap."""
        area = self.g.area / max(self.g.area.sum(), 1e-12)
        cty = np.array([x[:5] for x in self.g.gid])
        best = None
        for k, gr in enumerate(self.groups):
            if gr.family != "industry" or not np.isfinite(gr.tau):
                continue
            hi = np.flatnonzero(self.high[:, k])
            if len(hi) < min_high or area[hi].sum() > max_land:
                continue
            w = pd.Series(num_g[hi, k]).groupby(cty[hi]).sum().sort_values(ascending=False)
            top2 = float(w.iloc[:2].sum() / max(w.sum(), 1e-12))
            score = self.D[k] * top2
            if best is None or score > best[0]:
                best = (score, gr.name)
        if best is None:
            raise ValueError("top_industry: no sector with enough high tracts on <= %.0f%% of the land" % (100 * max_land))
        return best[1]

    # ------------------------------------------------------------------ names
    def _names(self):
        fam = self.families
        comp = [c[0] for c in self.comp]
        ind = [self.groups[k].name for k in self.ind_idx]
        dist = lambda pre: ([f"{pre}_dev", f"{pre}_absdev_after", f"{pre}_pp", f"{pre}_log_income"]
                            + [f"{pre}_{c}" for c in comp]
                            + [f"{pre}_{f}_share_over_tau" for f in fam]
                            + [f"{pre}_{f}_in_topN" for f in fam])
        B = {"dphi": ["d_population", "d_compactness"] + [f"d_{f}" for f in fam] + ["d_maxdev", "d_excess"] + [f"d_coh_{f}" for f in fam]
                     + ([f"d_pair_{f}" for f in fam] if self.pair else [])
                     + ([f"d_tm_{f}" for f in fam] if self.tm is not None else [])
                     + (["d_county_pieces", "d_county_cut"] if self.county else [])
                     + (["d_place_pieces", "d_place_cut"] if self.place else [])
                     + (["d_county_out"] if self.cout else [])
                     + ["d_ppfloor"],
             "tract": ["pop_over_ideal", "log_income"] + [f"t_{c}" for c in comp] + [f"t_{n}" for n in ind]
                      + [f"t_{f}_share_over_tau" for f in fam],
             "src": dist("src"), "dst": dist("dst"),
             "geo": ["n_nbr", "n_nbr_src", "n_nbr_dst", "n_nbr_districts", "border_frac_src",
                     "border_frac_dst", "outer_frac", "dist_src_centroid", "dist_dst_centroid"],
             "community": sum([[f"{f}_is_high", f"{f}_hi_nbr_frac_src", f"{f}_hi_nbr_frac_dst",
                                f"{f}_cluster_frac_src", f"{f}_cluster_frac_dst", f"{f}_cluster_size"]
                               for f in fam], []),
             "consequence": [f"{f}_d_span" for f in fam] + ["src_slack_after", "dst_slack_after",
                                                            "src_articulation"]}
        if self.move_cols:
            B["move"] = ["move_patch", "move_recom", "move_size"]
        if self.sched_cols:                           # where the episode is in the annealing schedule
            B["sched"] = ["sched_t", "sched_lam", "sched_band"]
        self.names, self.blocks, o = [], {}, 0
        for b, nm in B.items():
            self.blocks[b] = slice(o, o + len(nm)); self.names += nm; o += len(nm)
        self.dim = o

        # state features x_state(s): the parts of x(s, a) that describe the map rather
        # than one candidate flip, summarised over all districts (see state_features)
        per = ["dev", "absdev", "pp", "log_income"] + comp
        SB = {"districts": [f"{st}_{c}" for c in per for st in ("mean", "std", "min", "max")],
              "family": sum([[f"{f}_frac_represented", f"{f}_mean_top_share_over_tau"] for f in fam], []),
              "phi": ["population", "compactness"] + list(fam) + ["maxdev", "excess"] + [f"coh_{f}" for f in fam]
                     + ([f"pair_{f}" for f in fam] if self.pair else [])
                     + ([f"tm_{f}" for f in fam] if self.tm is not None else [])
                     + (["county_pieces", "county_cut"] if self.county else [])
                     + (["place_pieces", "place_cut"] if self.place else [])
                     + (["county_out"] if self.cout else []) + ["ppfloor"],
              "time": ["t_over_horizon"]}
        self.state_names, self.state_blocks, o = [], {}, 0
        for b, nm in SB.items():
            self.state_blocks[b] = slice(o, o + len(nm)); self.state_names += nm; o += len(nm)
        self.state_dim = o
        self.district_dim = 4 + len(self.comp) + len(self.groups)            # district_matrix columns

    # ------------------------------------------------------------------ state
    def state(self, a):
        return DistrictState(self.g, a, self.p, self.C, self.clusters, self.pairs, county=(self.cid, self.nC),
                             place=(self.lid, self.nL) if self.lid is not None else None)

    def actions(self, st):
        """All boundary flips (i, t), t != a[i] a district touching i; and a validity
        mask: src keeps >= 1 unit and stays connected, and neither district moves
        outside the population tolerance unless it moves toward it."""
        a = st.a
        cross = a[self.du] != a[self.dv]
        key = np.unique(self.du[cross] * self.p + a[self.dv[cross]])
        acts = np.column_stack([key // self.p, key % self.p])
        mask = self._valid(st, acts)
        return acts, mask

    def _valid(self, st, acts):
        i, t = acts[:, 0], acts[:, 1]; s = st.a[i]
        P = st.sums[:, 0]; pi = self.g.pop[i]
        r_s0 = np.abs(P[s] / self.ideal - 1); r_s1 = np.abs((P[s] - pi) / self.ideal - 1)
        r_t0 = np.abs(P[t] / self.ideal - 1); r_t1 = np.abs((P[t] + pi) / self.ideal - 1)
        e = self.explore_tol
        ok_pop = ((r_s1 <= e) | (r_s1 < r_s0)) & ((r_t1 <= e) | (r_t1 < r_t0))
        return (st.size[s] > 1) & ~st.is_art[i] & ok_pop

    # ------------------------------------------------------------------ objectives
    def _shares(self, S, num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(S[..., den] > 0, S[..., num] / S[..., den], 0.0)

    def _pp(self, area, perim):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(perim > 0, 4 * math.pi * area / perim ** 2, 0.0)

    def _hinge(self, vals, ks):
        """vals (..., len(ks), Nmax) sorted high->low -> weighted shortfall per row."""
        tau = self.tau[ks][:, None]
        h = np.maximum(0.0, 1.0 - vals / tau)
        return (h * self.cw[ks]).sum(axis=(-1, -2))

    def phi(self, st):
        """Objective values of a state, computed from scratch (no caches)."""
        a = st.a; p = self.p
        S = np.zeros((p, self.C.shape[1])); np.add.at(S, a, self.C)
        per = np.bincount(a, self.g.perim, p)
        for (i, j), L in self.g.border.items():
            if a[i] == a[j]:
                per[a[i]] -= 2 * L
        r = S[:, 0] / self.ideal - 1
        out = {"population": -float((r ** 2).sum()), "compactness": float(self._pp(S[:, 1], per).mean()),
               "maxdev": float(np.abs(r).max()),
               "excess": -float(np.maximum(np.abs(r) - self.tol, 0).sum())}
        sh = self._shares(S, self.ix_gnum, self.ix_gden).T            # (G, p)
        srt = -np.sort(-sh, axis=1)
        for f in self.families:
            ks = self.fam_att[f]
            if not ks or self.Z[f] == 0:
                out[f] = 0.0; continue
            v = srt[ks][:, :self.Nmax] if self.Nmax <= p else srt[ks]
            out[f] = -float(self._hinge(v, ks)) / self.Z[f]
        same = a[self.du] == a[self.dv]
        for f in self.families:
            out[f"coh_{f}"] = float(self.cohw[f][same].sum() / 2)
        if self.pair:
            from .pairs import cut_share
            cs = cut_share(self.pairs, a)
            for k, f in enumerate(self.families):
                out[f"pair_{f}"] = -float(cs[k])
        if self.tm is not None:
            from .twomode import tm_phi
            v = tm_phi(self.tm, a, sh, p)
            for k, f in enumerate(self.families):
                out[f"tm_{f}"] = float(v[k])
        if self.county:
            out.update(self.county_metrics(a, splits=False))
        if self.place:
            out.update(self.place_metrics(a, splits=False))
        if self.cout:
            out["county_out"] = self.county_out(a)
        out["ppfloor"] = -float(self._ppfloor(self._pp(S[:, 1], per)).sum())
        return out

    def _ppfloor(self, pp):
        """Low-compactness penalty per district: 0 at PP >= pp_soft, 1 at pp_soft - pp_span, linear
        (and still rising) below.  Defaults 0.10 / 0.05: PP 0.05-0.10 is discouraged, below 0.05
        costs a full unit or more."""
        return np.maximum(0.0, (self.pp_soft - pp) / self.pp_span)

    def _dphi(self, st, acts, nb=None):
        i, t = acts[:, 0], acts[:, 1]; s = st.a[i]; A = len(acts)
        nb = self._nb_rows(st, i) if nb is None else nb             # (A, p, K)
        rows = np.arange(A)
        Ci = self.C[i]
        Ss, St = st.sums[s] - Ci, st.sums[t] + Ci
        # perimeters after the move
        nb_len = nb[:, :, self.nbcol["len"]]
        Ls, Lt = nb_len[rows, s], nb_len[rows, t]
        Ps = st.perim[s] - self.g.perim[i] + 2 * Ls
        Pt = st.perim[t] + self.g.perim[i] - 2 * Lt
        dcoh = []
        for f in self.families:                     # edges to t become internal, edges to s cut
            c = nb[:, :, self.nbcol[f"coh_{f}"]]
            dcoh.append(c[rows, t] - c[rows, s])
        dpair = None
        if self.pair:                               # pairs to s become cut, pairs to t uncut
            Qi = st.Q[i]                                               # (A, p, F)
            dpair = [Qi[rows, t, k] - Qi[rows, s, k] for k in range(len(self.families))]
        tm_fn = None
        if self.tm is not None:                     # shares of s and t, and i's cohesion pieces
            from .twomode import tm_dphi
            tm_fn = lambda sh, shs, sht: tm_dphi(self.tm, st.a, acts, sh, shs, sht, self.p)
        dcty = None
        if self.county:
            c = self.cid[i]; P0 = st.npieces[c]
            P1 = P0 - (st.ccnt[c, s] == 1) + (st.ccnt[c, t] == 0)
            ex = lambda P_: np.maximum(P_ - self.kc[c], 0)
            ct = nb[:, :, self.nbcol["cty"]]
            dcty = [-(ex(P1) - ex(P0)).astype(float), ct[rows, t] - ct[rows, s]]
        if self.place:
            c = self.lid[i]; P0 = st.lpieces[c]
            P1 = P0 - (st.lcnt[c, s] == 1) + (st.lcnt[c, t] == 0)
            exl = lambda P_: np.maximum(P_ - self.kl[c], 0)
            cl = nb[:, :, self.nbcol["plc"]]
            dcty = (dcty or []) + [-(exl(P1) - exl(P0)).astype(float), cl[rows, t] - cl[rows, s]]
        if self.cout:
            c = self.cid[i]; M0 = st.cdpop[c]                          # (A, p) county c's pop by district
            M1 = M0.copy(); w_ = self.g.pop[i]
            M1[rows, s] -= w_; M1[rows, t] += w_
            dcty = (dcty or []) + [(self._topk(M1, self.kc[c]) - self._topk(M0, self.kc[c])) / self.pop_total]
        D, aux = self._dphi_tail(st, s, t, Ss, St, Ps, Pt, dcoh, dpair, tm_fn, dcty)
        aux.update(Ls=Ls, Lt=Lt, nb=nb)
        return D, aux

    def _dphi_tail(self, st, s, t, Ss, St, Ps, Pt, dcoh, dpair, tm_fn, dcty=None):
        """dphi columns from the source / destination districts after the move (sums Ss, St,
        perimeters Ps, Pt) and the cohesion / pair changes; shared by flips and patches."""
        A = len(s)
        r = st.sums[:, 0] / self.ideal - 1
        rs1, rt1 = Ss[:, 0] / self.ideal - 1, St[:, 0] / self.ideal - 1
        d_pop = -(rs1 ** 2 + rt1 ** 2 - r[s] ** 2 - r[t] ** 2)
        pp = self._pp(st.sums[:, 1], st.perim)
        d_comp = (self._pp(Ss[:, 1], Ps) + self._pp(St[:, 1], Pt) - pp[s] - pp[t]) / self.p
        # max |r| after: max over untouched districts and the two new values
        absr = np.abs(r); top3 = np.argsort(-absr)[:3]
        ok = (top3[None] != s[:, None]) & (top3[None] != t[:, None])
        rest = np.where(ok, absr[top3][None], -np.inf).max(axis=1)
        rest = np.where(np.isfinite(rest), rest, 0.0)
        d_max = np.maximum(rest, np.maximum(np.abs(rs1), np.abs(rt1))) - absr.max()
        out = [d_pop, d_comp]
        sh = self._shares(st.sums, self.ix_gnum, self.ix_gden).T      # (G, p)
        shs = self._shares(Ss, self.ix_gnum, self.ix_gden)             # (A, G)
        sht = self._shares(St, self.ix_gnum, self.ix_gden)
        K = min(self.Nmax + 2, self.p)
        for f in self.families:
            ks = self.fam_att[f]
            if not ks or self.Z[f] == 0:
                out.append(np.zeros(A)); continue
            cur = -np.sort(-sh[ks], axis=1)[:, :self.Nmax]
            L0 = self._hinge(cur, ks)
            idx = np.argsort(-sh[ks], axis=1)[:, :K]                    # (Gf, K)
            val = np.take_along_axis(sh[ks], idx, axis=1)
            V = np.broadcast_to(val, (A,) + val.shape).copy()
            drop = (idx[None] == s[:, None, None]) | (idx[None] == t[:, None, None])
            V[drop] = -np.inf
            V = np.concatenate([V, shs[:, ks, None], sht[:, ks, None]], axis=2)
            V = -np.sort(-V, axis=2)[:, :, :self.Nmax]
            L1 = self._hinge(V, ks)
            out.append(-(L1 - L0) / self.Z[f])
        out.append(d_max)
        ex = lambda x: np.maximum(np.abs(x) - self.tol, 0.0)
        out.append(-(ex(rs1) + ex(rt1) - ex(r[s]) - ex(r[t])))
        out += list(dcoh)
        if self.pair:
            out += list(dpair)
        if self.tm is not None:
            Dm = tm_fn(sh, shs, sht)
            for k in range(len(self.families)):
                out.append(Dm[:, k])
        if self.county or self.place or self.cout:   # county pair, place pair, county_out
            out += list(dcty)
        h = self._ppfloor                           # only districts s and t change shape
        out.append(-(h(self._pp(Ss[:, 1], Ps)) + h(self._pp(St[:, 1], Pt)) - h(pp[s]) - h(pp[t])))
        return np.column_stack(out), dict(Ss=Ss, St=St, rs1=rs1, rt1=rt1, sh=sh)

    def patch_dphi(self, st, members, t):
        """Exact dphi of moving each patch (a connected set of units, all in one district s)
        to district t, as one super-unit.  members: (A, k) unit ids padded with -1; t: (A,).
        Edges inside a patch stay internal, so they are taken out of the patch's neighbour
        sums: perimeters lose 2 x their length, cohesion and pair sums their weight."""
        if self.tm is not None:
            raise ValueError("patch moves do not support the tm_ terms")
        M = np.asarray(members); t = np.asarray(t); A, k = M.shape
        on = M >= 0; Mi = np.where(on, M, 0); s = st.a[Mi[:, 0]]
        w = on[..., None].astype(float)
        Ci = (self.C[Mi] * w).sum(1)
        Ss, St = st.sums[s] - Ci, st.sums[t] + Ci
        nb = self._nb_rows(st, Mi.ravel()).reshape(A, k, self.p, -1) * on[..., None, None]
        NB = nb.sum(1)                                                  # (A, p, K)
        rows = np.arange(A)
        Lint = np.zeros(A); Wint = np.zeros((A, len(self.families))); Pint = np.zeros((A, len(self.families)))
        coh_cols = [self.nbcol[f"coh_{f}"] for f in self.families] + ([self.nbcol["cty"]] if self.county else []) \
            + ([self.nbcol["plc"]] if self.place else [])
        Wint = np.zeros((A, len(coh_cols)))
        dv, P = self.dv, self.pairs
        for a_ in range(A):                         # within-patch edges and pairs (k <= ~6)
            mem = M[a_][on[a_]].tolist(); ms = set(mem)
            inn, inq = [], []
            for m in mem:
                inn += [x for x in self.e_order[self.e_ptr[m]:self.e_ptr[m + 1]].tolist() if dv[x] in ms]
                if self.pair:
                    inq += [x for x in range(P.ptr[m], P.ptr[m + 1]) if P.dst[x] in ms]
            if inn:
                Lint[a_] = self.dl[inn].sum() / 2
                Wint[a_] = self.nbW[inn][:, coh_cols].sum(0)             # directed: both ends
            if inq:
                Pint[a_] = np.bincount(P.fam[inq], P.w[inq], len(self.families))
        perim = (self.g.perim[Mi] * on).sum(1)
        L = NB[:, :, self.nbcol["len"]]
        Ps = st.perim[s] - perim + 2 * L[rows, s] - 2 * Lint
        Pt = st.perim[t] + perim - 2 * L[rows, t] - 2 * Lint
        dcoh = [NB[rows, t, c] - (NB[rows, s, c] - Wint[:, j]) for j, c in enumerate(coh_cols)]
        dcty = None
        dplc = dcoh.pop() if self.place else None
        if self.county:
            dcut = dcoh.pop()
            dpc = np.zeros(A)
            for a_ in range(A):                     # per county touched by the patch
                mem = M[a_][on[a_]]; cs, m = np.unique(self.cid[mem], return_counts=True)
                P0 = st.npieces[cs]; P1 = P0 - (st.ccnt[cs, s[a_]] == m) + (st.ccnt[cs, t[a_]] == 0)
                dpc[a_] = -(np.maximum(P1 - self.kc[cs], 0) - np.maximum(P0 - self.kc[cs], 0)).sum()
            dcty = [dpc, dcut]
        if self.place:
            dpl = np.zeros(A)
            for a_ in range(A):                     # per locality touched by the patch
                mem = M[a_][on[a_]]; cs, m = np.unique(self.lid[mem], return_counts=True)
                P0 = st.lpieces[cs]; P1 = P0 - (st.lcnt[cs, s[a_]] == m) + (st.lcnt[cs, t[a_]] == 0)
                dpl[a_] = -(np.maximum(P1 - self.kl[cs], 0) - np.maximum(P0 - self.kl[cs], 0)).sum()
            dcty = (dcty or []) + [dpl, dplc]
        if self.cout:
            dco = np.zeros(A)
            for a_ in range(A):                     # per county touched by the patch
                mem = M[a_][on[a_]]; cs, inv = np.unique(self.cid[mem], return_inverse=True)
                wc = np.bincount(inv, self.g.pop[mem], len(cs))
                M0 = st.cdpop[cs]; M1 = M0.copy(); M1[:, s[a_]] -= wc; M1[:, t[a_]] += wc
                dco[a_] = (self._topk(M1, self.kc[cs]) - self._topk(M0, self.kc[cs])).sum() / self.pop_total
            dcty = (dcty or []) + [dco]
        dpair = None
        if self.pair:
            Q = (st.Q[Mi] * w[..., None]).sum(1)                         # (A, p, F)
            dpair = [Q[rows, t, j] - Q[rows, s, j] + Pint[:, j] for j in range(len(self.families))]
        return self._dphi_tail(st, s, t, Ss, St, Ps, Pt, dcoh, dpair, None, dcty)

    def county_metrics(self, a, splits=True):
        """county_pieces = -(excess pieces: sum_c max(0, districts touching c - k_c)), county_cut =
        -(share of within-county border cut by district lines), and counties_split (> 1 piece)."""
        a = np.asarray(a, np.int64)
        M = np.zeros((self.nC, self.p), bool); M[self.cid, a] = True
        pieces = M.sum(1)
        out = {"county_pieces": -float(np.maximum(pieces - self.kc, 0).sum()),
               "county_cut": -float(self.cty_w[a[self.du] != a[self.dv]].sum() / 2)}
        if splits:
            out["counties_split"] = int((pieces > 1).sum())
            out["county_out"] = self.county_out(a)
        return out

    @staticmethod
    def _topk(M, k):
        """Row sums of the k (per row) largest entries of M (rows, p)."""
        cs = np.cumsum(-np.sort(-M, axis=1), axis=1)
        return np.take_along_axis(cs, (np.asarray(k) - 1)[:, None], 1)[:, 0]

    def county_out(self, a):
        """-(people outside their county's k_c largest district pieces) / state population."""
        M = np.zeros((self.nC, self.p)); np.add.at(M, (self.cid, np.asarray(a, np.int64)), self.g.pop)
        return -float((M.sum(1) - self._topk(M, self.kc)).sum() / self.pop_total)

    def place_metrics(self, a, splits=True):
        """place_pieces = -(excess pieces over localities: sum_L max(0, districts touching L - k_L)),
        place_cut = -(share of within-locality border cut by district lines), places_split."""
        a = np.asarray(a, np.int64)
        M = np.zeros((self.nL, self.p), bool); M[self.lid, a] = True
        pieces = M.sum(1)
        out = {"place_pieces": -float(np.maximum(pieces - self.kl, 0).sum()),
               "place_cut": -float(self.plc_w[a[self.du] != a[self.dv]].sum() / 2)}
        if splits:
            out["places_split"] = int((pieces[:-1] > 1).sum())
        return out

    def _nb(self, st, w):
        """(N, p): sum over i's neighbours v in district d of w(i -> v)."""
        return np.bincount(self.du * self.p + st.a[self.dv], w, self.g.N * self.p).reshape(self.g.N, self.p)

    def _nb_rows(self, st, i):
        """(len(i), p, K): for each listed unit, the sums over its neighbours in each
        district of every column of self.nbW (= _nb rows, computed only for the units
        that have a candidate flip, all weights at once)."""
        U, inv = np.unique(i, return_inverse=True)
        lo, hi = self.e_ptr[U], self.e_ptr[U + 1]; n = hi - lo
        tot = int(n.sum())
        pos = np.arange(tot) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        e = self.e_order[pos]
        key = np.repeat(np.arange(len(U)), n) * self.p + st.a[self.dv[e]]
        W = self.nbW[e]; m = len(U) * self.p
        R = np.stack([np.bincount(key, W[:, k], m) for k in range(W.shape[1])], axis=1)
        return R.reshape(len(U), self.p, -1)[inv]

    # ------------------------------------------------------------------ features
    def features(self, st, acts):
        i, t = acts[:, 0], acts[:, 1]; s = st.a[i]; A = len(acts); p = self.p
        nb = self._nb_rows(st, i); rows = np.arange(A)
        dphi, aux = self._dphi(st, acts, nb)
        cols = [dphi]

        # tract block
        fam_ratio = []
        for f in self.families:
            gs = self.gstar[f][i]
            fam_ratio.append(np.where(gs >= 0, self.tshare[i, np.maximum(gs, 0)] /
                                      np.where(gs >= 0, self.tau[np.maximum(gs, 0)], 1.0), 0.0))
        cols.append(np.column_stack([self.g.pop[i] / self.ideal, self.lz[i], self.tcomp[i],
                                     self.tshare[i][:, self.ind_idx]] + fam_ratio))

        # district blocks (before the move)
        S = st.sums; r = S[:, 0] / self.ideal - 1
        pp = self._pp(S[:, 1], st.perim)
        inc = np.where(S[:, 0] > 0, S[:, 4] / np.maximum(S[:, 0], 1e-12), 0.0)
        comp = self._shares(S, self.ix_cnum, self.ix_cden)            # (p, Q)
        sh = aux["sh"]                                                 # (G, p)
        rank = np.argsort(np.argsort(-sh, axis=1), axis=1)             # 0 = highest share
        for d, r_after in ((s, aux["rs1"]), (t, aux["rt1"])):
            fr, top = [], []
            for f in self.families:
                gs = self.gstar[f][i]; k = np.maximum(gs, 0)
                fr.append(np.where(gs >= 0, sh[k, d] / self.tau[k], 0.0))
                top.append(np.where(gs >= 0, rank[k, d] < self.Ng[k], False).astype(float))
            cols.append(np.column_stack([r[d], np.abs(r_after), pp[d], inc[d], comp[d]] + fr + top))

        # local geography
        nb_cnt = nb[:, :, self.nbcol["cnt"]]
        nb_len = nb[:, :, self.nbcol["len"]]
        per = np.maximum(self.g.perim[i], 1e-12)
        cen = S[:, 2:4] / np.maximum(S[:, :1], 1e-12)
        xy = self.g.xy[i]
        cols.append(np.column_stack([
            self.deg[i], nb_cnt[rows, s], nb_cnt[rows, t], (nb_cnt > 0).sum(axis=1),
            nb_len[rows, s] / per, nb_len[rows, t] / per, self.outer[i] / per,
            np.linalg.norm(xy - cen[s], axis=1) / self.radius,
            np.linalg.norm(xy - cen[t], axis=1) / self.radius]))

        # community structure and consequences
        comm, cons = [], []
        for f in self.families:
            gs = self.gstar[f][i]; k = np.maximum(gs, 0); has = gs >= 0
            hn = nb[:, :, self.nbcol[f"hi_{f}"]]
            nh = np.maximum(hn.sum(axis=1), 1e-12)
            is_high = has & self.high[i, k]
            cl = np.where(is_high, self.cl_of[i, k], -1); c = np.maximum(cl, 0)
            ctot = np.maximum(st.cpop[c].sum(axis=1), 1e-12)
            on = cl >= 0
            comm += [is_high.astype(float), hn[rows, s] / nh * (hn.sum(axis=1) > 0),
                     hn[rows, t] / nh * (hn.sum(axis=1) > 0),
                     np.where(on, st.cpop[c, s] / ctot, 0.0), np.where(on, st.cpop[c, t] / ctot, 0.0),
                     np.where(on, st.cpop[c].sum(axis=1) / self.ideal, 0.0)]
            span = -(st.ccount[c, s] == 1).astype(float) + (st.ccount[c, t] == 0).astype(float)
            cons.append(np.where(on, span, 0.0))
        art = st.is_art[i].astype(float)
        cons += [self.tol - np.abs(aux["rs1"]), self.tol - np.abs(aux["rt1"]), art]
        cols.append(np.column_stack(comm)); cols.append(np.column_stack(cons))
        if self.move_cols:
            cols.append(np.column_stack([np.zeros(A), np.zeros(A), self.g.pop[i] / self.ideal]))
        if self.sched_cols:
            cols.append(np.zeros((A, 3)))
        X = np.column_stack(cols)
        assert X.shape == (A, self.dim)
        return X

    def patch_features(self, st, anchors, members):
        """Rows for patch moves: the anchor flip's features (anchors (A, 2) = (i, t), i a patch
        member on the boundary with t), with the exact patch dphi and the population columns
        that depend on what moves (absolute deviation and slack after) recomputed."""
        X = self.features(st, anchors)
        D, aux = self.patch_dphi(st, members, anchors[:, 1])
        X[:, self.blocks["dphi"]] = D
        ix = {n: k for k, n in enumerate(self.names)}
        X[:, ix["src_absdev_after"]] = np.abs(aux["rs1"]); X[:, ix["dst_absdev_after"]] = np.abs(aux["rt1"])
        X[:, ix["src_slack_after"]] = self.tol - np.abs(aux["rs1"])
        X[:, ix["dst_slack_after"]] = self.tol - np.abs(aux["rt1"])
        M = np.asarray(members); pop = (self.g.pop[np.where(M >= 0, M, 0)] * (M >= 0)).sum(1)
        X[:, ix["move_patch"]] = 1.0; X[:, ix["move_size"]] = pop / self.ideal
        return X

    def recom_features(self, st, pairs):
        """Rows for ReCom moves on adjacent district pairs (B, 2): the two districts'
        descriptors in the src / dst blocks (per family: the best share / tau over its groups,
        and whether the district is in any group's top N), slack to tol, the move block, and
        zeros elsewhere (the redraw is random, so its dphi is unknown until it is made)."""
        pairs = np.asarray(pairs); B = len(pairs)
        X = np.zeros((B, self.dim))
        S = st.sums; r = S[:, 0] / self.ideal - 1
        pp = self._pp(S[:, 1], st.perim)
        inc = np.where(S[:, 0] > 0, S[:, 4] / np.maximum(S[:, 0], 1e-12), 0.0)
        comp = self._shares(S, self.ix_cnum, self.ix_cden)
        sh = self._shares(S, self.ix_gnum, self.ix_gden).T              # (G, p)
        rank = np.argsort(np.argsort(-sh, axis=1), axis=1)
        tau = np.where(np.isfinite(self.tau), self.tau, np.inf)[:, None]
        fr, top = [], []
        for f in self.families:
            ks = self.fam_idx[f]
            fr.append((sh[ks] / tau[ks]).max(0) if ks else np.zeros(self.p))
            top.append((rank[ks] < self.Ng[ks][:, None]).any(0).astype(float) if ks else np.zeros(self.p))
        D = np.column_stack([r, np.abs(r), pp, inc, comp] + fr + top)  # (p, src block width)
        X[:, self.blocks["src"]] = D[pairs[:, 0]]; X[:, self.blocks["dst"]] = D[pairs[:, 1]]
        ix = {n: k for k, n in enumerate(self.names)}
        X[:, ix["src_slack_after"]] = self.tol - np.abs(r[pairs[:, 0]])
        X[:, ix["dst_slack_after"]] = self.tol - np.abs(r[pairs[:, 1]])
        X[:, ix["move_recom"]] = 1.0
        X[:, ix["move_size"]] = (S[pairs[:, 0], 0] + S[pairs[:, 1], 0]) / self.ideal
        return X

    # ------------------------------------------------------------------ state features
    def state_features(self, st, phi=None, t_frac=0.0):
        """x_state(s), one vector per map (names in self.state_names, slices in
        self.state_blocks).  Nothing in it depends on a candidate flip:

          districts  the district descriptors of the src / dst blocks (signed and
                     absolute deviation, Polsby-Popper, log income, composition),
                     for every district, as mean / std / min / max over districts
                     (invariant to district labels and the same length for any p)
          family     per family, over its attainable groups (N_g >= 1): the fraction
                     with a district at tau, and the mean over groups and their top
                     N_g districts of share / tau (the hinge's inputs; the state-level
                     counterpart of {src,dst}_<family>_share_over_tau and _in_topN)
          phi        the objective levels phi_k(s) whose changes are the dphi block
                     (from `phi`, a dict as returned by phi(); zeros if None)
          time       t / horizon
        """
        S = st.sums; r = S[:, 0] / self.ideal - 1
        pp = self._pp(S[:, 1], st.perim)
        inc = np.where(S[:, 0] > 0, S[:, 4] / np.maximum(S[:, 0], 1e-12), 0.0)
        comp = self._shares(S, self.ix_cnum, self.ix_cden)
        D = np.column_stack([r, np.abs(r), pp, inc, comp])               # (p, 4 + Q)
        agg = np.stack([D.mean(0), D.std(0), D.min(0), D.max(0)], axis=1).ravel()
        sh = self._shares(S, self.ix_gnum, self.ix_gden).T              # (G, p)
        srt = -np.sort(-sh, axis=1)
        fam = []
        for f in self.families:
            ks = [k for k in self.fam_idx[f] if self.Ng[k] >= 1 and np.isfinite(self.tau[k])]
            if not ks:
                fam += [0.0, 0.0]; continue
            fam.append(float(np.mean(srt[ks, 0] >= self.tau[ks])))
            top = [srt[k, :self.Ng[k]] / self.tau[k] for k in ks]
            fam.append(float(np.mean(np.concatenate(top))))
        ph = self.state_names[self.state_blocks["phi"]]
        ph = [float(phi[n]) for n in ph] if phi is not None else [0.0] * len(ph)
        x = np.concatenate([agg, fam, ph, [t_frac]])
        assert x.shape == (self.state_dim,)
        return x

    # ------------------------------------------------------------------ graph inputs (rl/gnn.py)
    def _over_tau(self, sh):
        """Share / tau for groups with a finite tau (0 otherwise), capped at 3."""
        t = np.where(np.isfinite(self.tau), self.tau, np.inf)
        return np.minimum(np.where(np.isfinite(t), sh / t, 0.0), 3.0)

    def district_matrix(self, st):
        """Per-district descriptors (p, 4 + Q + G): signed and absolute deviation,
        Polsby-Popper, log income, composition, and every group's share / tau.  Rows
        follow district ids, but a model that pools or message-passes over them is
        invariant to relabelling."""
        S = st.sums; r = S[:, 0] / self.ideal - 1
        pp = self._pp(S[:, 1], st.perim)
        inc = np.where(S[:, 0] > 0, S[:, 4] / np.maximum(S[:, 0], 1e-12), 0.0)
        comp = self._shares(S, self.ix_cnum, self.ix_cden)
        sh = self._shares(S, self.ix_gnum, self.ix_gden)               # (p, G)
        return np.column_stack([r, np.abs(r), pp, inc, comp, self._over_tau(sh)])

    def tract_matrix(self):
        """Static per-tract inputs (N, .), independent of the map: population / ideal,
        log income (z), composition, every group's share and share / tau, high flags,
        degree and outer-boundary fraction."""
        per = np.maximum(self.g.perim, 1e-12)
        return np.column_stack([self.g.pop / self.ideal, self.lz, self.tcomp, self.tshare,
                                self._over_tau(self.tshare), self.high.astype(float),
                                self.deg, self.outer / per])

    # ------------------------------------------------------------------ reward
    def reward(self, X, w):
        """r = sum_k w_k * dphi_k;  w maps term names (population, compactness, excess,
        maxdev, and the family names) to weights."""
        b = self.blocks["dphi"]; names = self.names[b]
        W = np.array([w.get(n[2:], 0.0) for n in names])
        return X[:, b] @ W

    def representation(self, st):
        """Cracking metrics per group: n = districts at or above tau, N = attainable,
        cracked = N >= 1 but n = 0, shortfall = max(0, N - n).  Returns (per-group rows,
        per-family totals)."""
        sh = self._shares(st.sums, self.ix_gnum, self.ix_gden).T          # (G, p)
        rows = []
        for k, gr in enumerate(self.groups):
            n = int((sh[k] >= gr.tau).sum()) if np.isfinite(gr.tau) else 0
            rows.append(dict(group=gr.name, family=gr.family, tau=gr.tau, N=gr.N, n=n,
                             best_share=float(sh[k].max()), cracked=bool(gr.N >= 1 and n == 0),
                             shortfall=max(0, gr.N - n)))
        fam = {}
        for f in self.families:
            R = [r for r in rows if r["family"] == f and r["N"] >= 1]
            fam[f] = dict(groups_at_risk=len(R), groups_cracked=sum(r["cracked"] for r in R),
                          district_shortfall=sum(r["shortfall"] for r in R))
        return rows, fam

    def summary(self):
        rows = [(gr.name, gr.family, round(gr.tau, 4), gr.N, gr.tau_source) for gr in self.groups]
        return rows
