"""Gymnasium environment: single-tract flips on a fixed state graph.

    env = RedistrictingEnv("IA", "congress", weights={"poverty": 1, "industry": 1})
    obs, info = env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(action)

State       an assignment of every tract to one of p districts (p, tolerance and data
            from redistricting.states: any state, congress or house).
Actions     the LEGAL flips (i, t) of the current state, listed in obs["x"] (one row of
            features x(s, a) each, see features.py) and padded to max_actions;
            obs["mask"][k] = 1 for real rows.  obs["s"] is x_state(s), the map's
            features that belong to no single flip (FlipFeatures.state_features;
            for a critic V(s)).  The action is the row index.  Legal =
            source district stays non-empty and connected (hard contiguity) and no
            district moves outside the exploration band `explore_tol`, or further
            outside it.  explore_tol defaults to tol (every visited map valid); set it
            wider (e.g. 0.05 for congress) to let intermediate maps leave tol, with the
            `excess` reward term (default weight 1 when explore_tol > tol) pulling them
            back.  `tol` remains the requirement for a valid final / best map.
            An index on a padding row is a no-op with reward 0 and info["invalid"].
Reward      r(s, a) = sum_k w_k dphi_k(s, a) -- the change in J(s) = sum_k w_k phi_k(s),
            so an episode's return is J(final) - J(start).
Episode     reset draws a starter map from a pool (pool.py), or takes options["start"].
            Ends when no legal flip remains (terminated) or after `horizon` flips
            (truncated).  info tracks the best J among maps within tol and that map
            ("best_assignment"), so evaluation reports both the final and the best
            valid map.
Metrics     every step: J, max deviation, and per family the number of groups cracked
            (attainable N_g >= 1 but no district at tau); at episode end the full
            per-group table for the final and the best map.
"""
import hashlib, os
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .. import config
from ..states import load_state
from .features import FlipFeatures
from .groups import DEFAULT_FEATURE_SET, LEGACY_FEATURE_SET
from .pool import build_pool, build_recom_pool


# annealing (env anneal=...): shape and population terms are scaled by lam, and the band set,
# by phase of the episode (t / horizon).  Each phase: (ends at fraction, lam, band; None = explore_tol).
DEFAULT_ANNEAL = ((1 / 3, 0.1, 0.08), (2 / 3, 0.4, 0.05), (1.0, 1.0, None))
ANNEAL_TERMS = ("compactness", "ppfloor", "excess", "maxdev", "population")
RECOMP_DEFAULTS = dict(every=25, until=0.5, pairs=2, k=4, polish=10)


def load_localities(g, state):
    """(N,) locality id per unit from data/localities/<ST>_tract_locality.csv (-1 = none), or None
    when the state has no table (experiments/build_localities.py)."""
    import pandas as pd
    f = Path(__file__).resolve().parents[2] / "data" / "localities" / f"{state}_tract_locality.csv"
    if not f.exists():
        return None
    L = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("geoid")["loc"]
    loc = L.reindex(list(g.gid)).fillna("").to_numpy()
    ids = {v: k for k, v in enumerate(sorted(set(loc) - {""}))}
    return np.array([ids.get(v, -1) for v in loc], np.int64)


def default_weights(families, explore=False):
    w = {"compactness": 1.0, **{f: 1.0 for f in families}}
    if explore:
        w["excess"] = 1.0
    return w


def run_env_kw(args):
    """Env keywords that a saved run (its args.json dict) needs to be rebuilt as trained: feature
    set (runs before 2026-12-01 are v1), move types and the narrowing band (flips only and a
    constant band before them)."""
    sizes = args.get("patch_sizes") or "3,6"
    return dict(feature_set=args.get("feature_set") or LEGACY_FEATURE_SET, moves=args.get("moves") or "flip",
                patch_sizes=tuple(int(k) for k in str(sizes).split(",")), patch_max=args.get("patch_max") or 64,
                explore_tol_final=args.get("explore_tol_final"), reward_groups=args.get("reward_groups"),
                d_gate=None if args.get("no_gate") else "default",
                anneal="default" if args.get("anneal") else None, county_recom=bool(args.get("county_recom")),
                recomp={k: args[f"recomp_{k}"] for k in RECOMP_DEFAULTS if args.get(f"recomp_{k}") is not None})


class RedistrictingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, state="IA", level="congress", p=None, tol=None, weights=None,
                 explore_tol=None, horizon=None, pool=None, pool_size=32, pool_seed=0, strict_pool=True,
                 pool_strategy="mixed", pool_pp_min=0.05, valid_pp_min=None,
                 max_actions=None, families=None, alpha=0.25, tau=None, data_dir=None,
                 pool_dir=None, pair=None, pair_boost=0.7, pair_reach=5.0, d_gate="default",
                 tm=None, tm_kw=None, water="drop", feature_set=None, moves=("flip",), patch_sizes=(3, 6),
                 patch_max=64, explore_tol_final=None, reward_groups=None, county=None, place=None,
                 county_out=None, county_recom=False,
                 anneal=None, recomp=None):
        super().__init__()
        self.g, self.p, self.tol = load_state(state, level, p=p, tol=tol, data_dir=data_dir, water=water)
        self.state_abbr, self.level = state.upper(), level
        if pair is None:                              # on when the reward uses a pair_ term
            pair = any(k.startswith("pair_") for k in (weights or {}))
        gate_kw = {} if d_gate == "default" else {"d_gate": d_gate}      # None = no gate
        if tm is None:                                # on when the reward uses a tm_ term
            tm = any(k.startswith("tm_") for k in (weights or {}))
        gate_kw.update(tm=tm, tm_kw=tm_kw)
        if county is None:                            # on when the reward uses county_pieces / county_cut
            county = any(k in ("county_pieces", "county_cut") for k in (weights or {}))
        if county_out is None:                        # on when the reward uses county_out
            county_out = "county_out" in (weights or {})
        if place is None:                             # on when the reward uses a place_ term
            place = any(k.startswith("place_") for k in (weights or {}))
        place_ids = load_localities(self.g, self.state_abbr)      # None when no table for this state
        self.moves = tuple(moves.split(",")) if isinstance(moves, str) else tuple(moves or ("flip",))
        if not set(self.moves) <= {"flip", "patch", "recom", "recomp"} or "flip" not in self.moves:
            raise ValueError(f"moves must include flip and be drawn from flip, patch, recom, recomp: {self.moves}")
        # annealing: None, "default" (DEFAULT_ANNEAL) or a list of (ends at fraction, lam, band)
        self.anneal = DEFAULT_ANNEAL if anneal == "default" else (tuple(map(tuple, anneal)) if anneal else None)
        if self.anneal and explore_tol_final is not None:
            raise ValueError("anneal sets the band itself: drop explore_tol_final")
        self.recomp = {**RECOMP_DEFAULTS, **(recomp or {})}
        self.offer_recomp = True                      # evaluation turns it off for flips-only greedy
        if "patch" in self.moves and tm:
            raise ValueError("patch moves do not support tm_ terms")
        self.F = FlipFeatures(self.g, self.p, tol=self.tol, alpha=alpha, tau=tau, families=families,
                              pair=pair, pair_boost=pair_boost, pair_reach=pair_reach,
                              explore_tol=explore_tol, feature_set=feature_set or DEFAULT_FEATURE_SET,
                              move_cols=self.moves != ("flip",), reward_groups=reward_groups, county=county,
                              place_ids=place_ids, place=place, county_out=county_out,
                              sched_cols=self.anneal is not None, **gate_kw)
        self.explore_tol = self.F.explore_tol
        # the band may narrow over an episode: explore_tol -> explore_tol_final (>= tol) linearly in t / horizon
        self.explore_tol_final = None if explore_tol_final is None else max(float(explore_tol_final), self.tol)
        self.mgen = None
        if self.moves != ("flip",):
            from .moves import MoveGen
            self.mgen = MoveGen(self.F, patch_sizes, patch_max if "patch" in self.moves else 0,
                                region=self.F.cid if county_recom else None)
        self._pair_args, self._eval_pairs = (pair_boost, pair_reach), None
        self._eval_tm, self._tm_kw = None, tm_kw
        self.weights = dict(weights) if weights is not None else \
            default_weights(self.F.families, explore=self.explore_tol > self.tol)
        unknown = set(self.weights) - {n[2:] for n in self.F.names[self.F.blocks["dphi"]]}
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}")
        self.horizon = horizon or self.g.N
        self.pool_strategy, self.pool_pp_min, self.valid_pp_min = pool_strategy, pool_pp_min, valid_pp_min
        # county_recom: ReCom starts (pool_strategy recom) and ReCom moves follow county lines
        self.county_recom = bool(county_recom)
        self.pool = np.asarray(pool) if pool is not None else self._pool(pool_size, pool_seed, strict_pool, pool_dir)

        if max_actions is None:                      # headroom over the pool's legal-move counts
            counts = [int(self.F.actions(self.F.state(a))[1].sum()) for a in self.pool[:8]]
            max_actions = min(len(self.F.du), max(64, int(2 * max(counts))))
        self.n_flip_rows = int(max_actions)                # flips beyond this are subsampled
        if self.mgen is not None:                          # room for patch and ReCom rows
            max_actions = int(max_actions) + (self.mgen.max_patches * len(self.mgen.sizes) if "patch" in self.moves else 0) \
                + (3 * self.p if "recom" in self.moves else 0) \
                + (int(self.recomp["pairs"]) if "recomp" in self.moves else 0)
        self.max_actions = int(max_actions)
        self.observation_space = spaces.Dict({
            "x": spaces.Box(-np.inf, np.inf, (self.max_actions, self.F.dim), np.float32),
            "mask": spaces.MultiBinary(self.max_actions),
            "s": spaces.Box(-np.inf, np.inf, (self.F.state_dim,), np.float32),
            "a": spaces.Box(0, self.p - 1, (self.g.N,), np.int16),            # assignment (for rl/gnn.py)
            "acts": spaces.Box(0, max(self.g.N, self.p), (self.max_actions, 2), np.int32),   # (i, t) per row
            "dist": spaces.Box(-np.inf, np.inf, (self.p, self.F.district_dim), np.float32)})
        self.action_space = spaces.Discrete(self.max_actions)
        self.st = None

    # ---------------------------------------------------------------- pool
    def _pool(self, n, seed, strict, pool_dir):
        d = Path(pool_dir) if pool_dir else config.pool_dir()
        key = hashlib.md5(("".join(self.g.gid) + str(len(self.g.border))).encode()).hexdigest()[:8]
        tag = "strict" if strict else "loose"
        if self.pool_strategy == "recom":                 # ReCom pools: own cache name incl. the PP floor
            from .pool import RECOM_POOL_VERSION
            tag = f"recom{RECOM_POOL_VERSION}_pp{self.pool_pp_min or 0}" + ("_cty" if self.county_recom else "")
        f = d / f"{self.state_abbr}_{self.level}_p{self.p}_tol{self.tol}_n{n}_s{seed}_{tag}_{key}.npz"
        if f.exists():
            return np.load(f)["pool"]
        if self.pool_strategy == "recom":
            P, names = build_recom_pool(self.F, n=n, seed=seed, pp_min=self.pool_pp_min,
                                        region=self.F.cid if self.county_recom else None)
        else:
            P, names = build_pool(self.F, n=n, seed=seed, strict=strict)
        d.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")     # atomic: parallel jobs may race
        np.savez_compressed(tmp, pool=P, strategy=np.array(names))
        os.replace(tmp, f)
        return P

    # ---------------------------------------------------------------- core
    def J(self, phi):
        return float(sum(w * phi[k] for k, w in self.weights.items()))

    def _phase(self):
        """(lam, band) of the annealing phase at the current step."""
        f = self.t / max(self.horizon, 1)
        for end, lam, band in self.anneal:
            if f < end or end >= 1.0:
                return float(lam), float(self.explore_tol if band is None else max(band, self.tol))
        return 1.0, float(self.explore_tol)

    def reward_weights(self):
        """The weights rewards are paid in: self.weights, with the shape and population terms
        scaled down while annealing.  J, best map and evaluation always use self.weights."""
        if not self.anneal:
            return self.weights
        lam = self._phase()[0]
        return {k: (v * lam if k in ANNEAL_TERMS else v) for k, v in self.weights.items()}

    def _band(self):
        """The exploration band at the current step (annealing phase, or narrowing if
        explore_tol_final is set)."""
        if self.anneal:
            return self._phase()[1]
        if self.explore_tol_final is None:
            return self.explore_tol
        f = min(1.0, self.t / max(self.horizon, 1))
        return self.explore_tol + (self.explore_tol_final - self.explore_tol) * f

    def _observe(self):
        self.F.explore_tol = self._band()
        acts, mask = self.F.actions(self.st)
        acts = acts[mask]
        self.truncated_actions = 0
        cap = self.n_flip_rows if self.mgen is not None else self.max_actions
        flips_all = acts
        if len(acts) > cap:                           # keep a random subset of the legal moves
            self.truncated_actions = len(acts) - cap
            acts = acts[self.np_random.choice(len(acts), cap, replace=False)]
        X = self.F.features(self.st, acts) if len(acts) else np.zeros((0, self.F.dim))
        self.cand_kind = np.zeros(len(acts), np.int8)                   # 0 flip, 1 patch, 2 recom
        self.cand_extra = [None] * len(acts)
        if self.mgen is not None:
            parts, rows = [X], [acts]
            if "patch" in self.moves:
                anc, mem = self.mgen.patches(self.st, flips_all, self.np_random)
                if len(anc):
                    parts.append(self.F.patch_features(self.st, anc, mem)); rows.append(anc)
                    self.cand_kind = np.concatenate([self.cand_kind, np.ones(len(anc), np.int8)])
                    self.cand_extra += [m[m >= 0] for m in mem]
            if "recom" in self.moves:
                pr = self.mgen.pairs(self.st)
                parts.append(self.F.recom_features(self.st, pr)); rows.append(np.zeros_like(pr))
                self.cand_kind = np.concatenate([self.cand_kind, np.full(len(pr), 2, np.int8)])
                self.cand_extra += [tuple(map(int, q)) for q in pr]
            if "recomp" in self.moves and self._recomp_now():
                rw = self.reward_weights(); Jw = lambda ph: float(sum(w * ph[k] for k, w in rw.items()))
                names = [n[2:] for n in self.F.names[self.F.blocks["dphi"]]]
                pr = self.mgen.recomp_pairs(self.st, int(self.recomp["pairs"]), self.np_random)
                offers = self.mgen.preview_recom(self.st, pr, int(self.recomp["k"]), int(self.recomp["polish"]),
                                                 rw, Jw, self.np_random)
                if offers:
                    Xr = self.F.recom_features(self.st, np.array([[o[0], o[1]] for o in offers]))
                    Xr[:, self.F.blocks["dphi"]] = [[o[3][n] - self.phi_now[n] for n in names] for o in offers]
                    parts.append(Xr); rows.append(np.zeros((len(offers), 2), np.int64))
                    self.cand_kind = np.concatenate([self.cand_kind, np.full(len(offers), 3, np.int8)])
                    self.cand_extra += [o[2] for o in offers]
            X = np.concatenate(parts); acts = np.concatenate(rows)
        if self.anneal and len(acts):                 # where the episode is in the schedule
            lam, band = self._phase()
            X[:, self.F.blocks["sched"]] = [self.t / max(self.horizon, 1), lam, band]
        self.cand = acts
        self.cand_reward = self.F.reward(X, self.reward_weights()) if len(acts) else np.zeros(0)
        if len(acts) and (self.cand_kind == 2).any():  # a ReCom redraw's reward is unknown until made:
            self.cand_reward[self.cand_kind == 2] = -np.inf   # no preview for greedy / polish
        self.cand_dphi = X[:, self.F.blocks["dphi"]]
        x = np.zeros((self.max_actions, self.F.dim), np.float32); x[:len(acts)] = X
        m = np.zeros(self.max_actions, np.int8); m[:len(acts)] = 1
        s = self.F.state_features(self.st, self.phi_now, self.t / self.horizon).astype(np.float32)
        ac = np.zeros((self.max_actions, 2), np.int32); ac[:len(acts)] = acts
        return {"x": x, "mask": m, "s": s, "a": self.st.a.astype(np.int16), "acts": ac,
                "dist": self.F.district_matrix(self.st).astype(np.float32)}

    def _info(self, invalid=False):
        _, fam = self.F.representation(self.st)
        r = self.st.sums[:, 0] / self.F.ideal - 1
        return {"J": self.J_now, "best_J": self.best_J, "step": self.t, "n_actions": len(self.cand),
                "max_dev": float(np.abs(r).max()), "within_tol": bool(np.abs(r).max() <= self.tol + 1e-12),
                "cracked": {f: v["groups_cracked"] for f, v in fam.items()},
                "invalid": invalid, "truncated_actions": self.truncated_actions,
                "move_counts": dict(self.move_counts)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "start" in options:
            a = np.asarray(options["start"])
        else:
            a = self.pool[self.np_random.integers(len(self.pool)) if "index" not in options else options["index"]]
        self.st = self.F.state(a); self.t = 0
        self.move_counts = {"flip": 0, "patch": 0, "recom": 0, "recom_fail": 0, "recomp": 0}
        self.start_assignment = self.st.a.copy()
        self.phi_now = self.F.phi(self.st)          # objective levels, updated by each move's dphi
        self.J_now = self.J(self.phi_now)
        self.best_J, self.best_assignment = (self.J_now, self.st.a.copy()) if self._within() \
            else (-np.inf, None)
        obs = self._observe()
        return obs, self._info()

    def step(self, action):
        action = int(action)
        if action >= len(self.cand):
            self.t += 1
            info = self._info(invalid=True)
            return self._obs_cache(), 0.0, False, self.t >= self.horizon, info
        i, t = map(int, self.cand[action])
        kind = int(self.cand_kind[action]) if getattr(self, "cand_kind", None) is not None else 0
        names = [n[2:] for n in self.F.names[self.F.blocks["dphi"]]]
        if kind == 2:                                  # ReCom: redraw two districts, re-score
            d1, d2 = self.cand_extra[action]
            a1 = self.mgen.recom(self.st, d1, d2, self.np_random)
            if a1 is None:
                reward, dphi = 0.0, {k: 0.0 for k in names}; self.move_counts["recom_fail"] += 1
            else:
                self.st = self.F.state(a1); phi1 = self.F.phi(self.st)
                dphi = {k: float(phi1[k] - self.phi_now[k]) for k in names}
                rw = self.reward_weights()
                reward = float(sum(w * (phi1[k] - self.phi_now[k]) for k, w in rw.items()))
            move = ("recom", d1, d2)
        elif kind == 3:                                # previewed ReCom: the redrawn, polished map
            a1 = self.cand_extra[action]; n_changed = int((a1 != self.st.a).sum())
            self.st = self.F.state(a1)
            reward = float(self.cand_reward[action])
            dphi = dict(zip(names, self.cand_dphi[action]))
            move = ("recomp", n_changed)
        else:
            reward = float(self.cand_reward[action])
            dphi = dict(zip(names, self.cand_dphi[action]))
            if kind == 1:                              # patch: its units one by one (dphi is exact)
                for m in self.cand_extra[action]:
                    self.st.apply(int(m), t)
                move = ("patch", len(self.cand_extra[action]), t)
            else:
                self.st.apply(i, t); move = (i, t)
        self.move_counts[("flip", "patch", "recom", "recomp")[kind]] += 1
        self.t += 1
        for k, v in dphi.items():
            self.phi_now[k] += float(v)
        if self.anneal:                                # rewards are paid in annealed weights
            self.J_now = self.J(self.phi_now)
        else:
            self.J_now += reward
        if self.J_now > self.best_J + 1e-12 and self._within():
            self.best_J, self.best_assignment = self.J_now, self.st.a.copy()
        obs = self._observe(); self._last_obs = obs
        terminated = len(self.cand) == 0
        truncated = self.t >= self.horizon
        info = self._info(); info.update(move=move, dphi=dphi, kind=("flip", "patch", "recom", "recomp")[kind])
        if terminated or truncated:
            info["final"] = self.evaluate(self.st.a)
            info["best"] = self.evaluate(self.best_assignment) if self.best_assignment is not None else None
        return obs, reward, terminated, truncated, info

    def _recomp_now(self):
        """Offer previewed ReCom at this step?  Every recomp['every'] steps while
        t < recomp['until'] * horizon."""
        e = int(self.recomp["every"])
        return bool(self.offer_recomp and e > 0 and self.t % e == 0
                    and self.t < float(self.recomp["until"]) * self.horizon)

    def _within(self):
        """Valid map: every district within tol, and (if valid_pp_min) none less compact than it."""
        ok = bool(np.abs(self.st.sums[:, 0] / self.F.ideal - 1).max() <= self.tol + 1e-12)
        if ok and self.valid_pp_min:
            ok = bool(self.F._pp(self.st.sums[:, 1], self.st.perim).min() >= self.valid_pp_min)
        return ok

    def _obs_cache(self):
        if getattr(self, "_last_obs", None) is None:
            self._last_obs = self._observe()
        return self._last_obs

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, assignment):
        """Objective components, J, constraint status and cracking table of a map."""
        st = self.F.state(assignment)
        phi = self.F.phi(st)
        if not self.F.pair:                          # score pair cohesion even when not rewarded
            from .pairs import build_pairs, cut_share
            if self._eval_pairs is None:
                self._eval_pairs = build_pairs(self.g, self.F.groups, self.F.high, self.F.families,
                                               *self._pair_args, gate=self.F.gate)
            cs = cut_share(self._eval_pairs, st.a)
            phi = {**phi, **{f"pair_{f}": -float(cs[k]) for k, f in enumerate(self.F.families)}}
        # two-mode term: total, its representation and cohesion parts, and plain success measures,
        # scored even when not rewarded (evaluation only)
        from .twomode import build_twomode, tm_parts, tm_stats
        tm = self.F.tm
        if tm is None:
            if self._eval_tm is None:
                F = self.F
                self._eval_tm = build_twomode(self.g, F.groups, F.high, F.families, F.C[:, F.ix_gnum],
                                              F.C[:, F.ix_gden], self.p, F.gate, **(self._tm_kw or {}))
            tm = self._eval_tm
        sh = self.F._shares(st.sums, self.F.ix_gnum, self.F.ix_gden).T
        tr, tc = tm_parts(tm, st.a, sh, self.p)
        phi = {**phi, **{f"tm_{f}": float(tr[k] + tc[k]) for k, f in enumerate(self.F.families)},
               **{f"tm_rep_{f}": float(tr[k]) for k, f in enumerate(self.F.families)},
               **{f"tm_coh_{f}": float(tc[k]) for k, f in enumerate(self.F.families)},
               **{f"tmstat_{k}": v for k, v in tm_stats(tm, st.a, sh, self.p, self.F.families, self.F.groups).items()}}
        phi = {**phi, **self.F.county_metrics(st.a)}          # county splits, rewarded or not
        if self.F.lid is not None:                            # locality splits, where a table exists
            phi = {**phi, **self.F.place_metrics(st.a)}
        rows, fam = self.F.representation(st)
        r = st.sums[:, 0] / self.F.ideal - 1
        pp = self.F._pp(st.sums[:, 1], st.perim)
        sh = self.F._shares(st.sums, self.F.ix_gnum, self.F.ix_gden).T           # (G, p)
        rep_pp = {}
        for f in self.F.families:                    # districts at tau for an attainable group
            ks = [k for k in self.F.fam_idx[f] if self.F.groups[k].N >= 1]
            ds = sorted({d for k in ks for d in np.flatnonzero(sh[k] >= self.F.groups[k].tau)})
            rep_pp[f] = float(np.mean(pp[ds])) if ds else None
        return {"phi": phi, "J": self.J(phi), "max_dev": float(np.abs(r).max()),
                "district_pp": pp.tolist(), "min_pp": float(pp.min()), "rep_pp": rep_pp,
                "within_tol": bool(np.abs(r).max() <= self.tol + 1e-12),
                "contiguous": all(_connected(np.flatnonzero(st.a == d), self.g.nbr) for d in range(self.p)),
                "families": fam, "groups": rows}


def _connected(nodes, nbr):
    nodes = set(nodes.tolist())
    if not nodes:
        return False
    s = next(iter(nodes)); seen = {s}; st = [s]
    while st:
        x = st.pop()
        for y in nbr[x]:
            if y in nodes and y not in seen:
                seen.add(y); st.append(y)
    return len(seen) == len(nodes)
