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
from .pool import build_pool, build_recom_pool


def default_weights(families, explore=False):
    w = {"compactness": 1.0, **{f: 1.0 for f in families}}
    if explore:
        w["excess"] = 1.0
    return w


class RedistrictingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, state="IA", level="congress", p=None, tol=None, weights=None,
                 explore_tol=None, horizon=None, pool=None, pool_size=32, pool_seed=0, strict_pool=True,
                 pool_strategy="mixed", pool_pp_min=0.05, valid_pp_min=None,
                 max_actions=None, families=None, alpha=0.25, tau=None, data_dir=None,
                 pool_dir=None, pair=None, pair_boost=0.7, pair_reach=5.0, d_gate="default",
                 tm=None, tm_kw=None, water="drop"):
        super().__init__()
        self.g, self.p, self.tol = load_state(state, level, p=p, tol=tol, data_dir=data_dir, water=water)
        self.state_abbr, self.level = state.upper(), level
        if pair is None:                              # on when the reward uses a pair_ term
            pair = any(k.startswith("pair_") for k in (weights or {}))
        gate_kw = {} if d_gate == "default" else {"d_gate": d_gate}      # None = no gate
        if tm is None:                                # on when the reward uses a tm_ term
            tm = any(k.startswith("tm_") for k in (weights or {}))
        gate_kw.update(tm=tm, tm_kw=tm_kw)
        self.F = FlipFeatures(self.g, self.p, tol=self.tol, alpha=alpha, tau=tau, families=families,
                              pair=pair, pair_boost=pair_boost, pair_reach=pair_reach,
                              explore_tol=explore_tol, **gate_kw)
        self.explore_tol = self.F.explore_tol
        self._pair_args, self._eval_pairs = (pair_boost, pair_reach), None
        self._eval_tm, self._tm_kw = None, tm_kw
        self.weights = dict(weights) if weights is not None else \
            default_weights(self.F.families, explore=self.explore_tol > self.tol)
        unknown = set(self.weights) - {n[2:] for n in self.F.names[self.F.blocks["dphi"]]}
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}")
        self.horizon = horizon or self.g.N
        self.pool_strategy, self.pool_pp_min, self.valid_pp_min = pool_strategy, pool_pp_min, valid_pp_min
        self.pool = np.asarray(pool) if pool is not None else self._pool(pool_size, pool_seed, strict_pool, pool_dir)

        if max_actions is None:                      # headroom over the pool's legal-move counts
            counts = [int(self.F.actions(self.F.state(a))[1].sum()) for a in self.pool[:8]]
            max_actions = min(len(self.F.du), max(64, int(2 * max(counts))))
        self.max_actions = int(max_actions)
        self.observation_space = spaces.Dict({
            "x": spaces.Box(-np.inf, np.inf, (self.max_actions, self.F.dim), np.float32),
            "mask": spaces.MultiBinary(self.max_actions),
            "s": spaces.Box(-np.inf, np.inf, (self.F.state_dim,), np.float32)})
        self.action_space = spaces.Discrete(self.max_actions)
        self.st = None

    # ---------------------------------------------------------------- pool
    def _pool(self, n, seed, strict, pool_dir):
        d = Path(pool_dir) if pool_dir else config.pool_dir()
        key = hashlib.md5(("".join(self.g.gid) + str(len(self.g.border))).encode()).hexdigest()[:8]
        tag = "strict" if strict else "loose"
        if self.pool_strategy == "recom":                 # ReCom pools: own cache name incl. the PP floor
            from .pool import RECOM_POOL_VERSION
            tag = f"recom{RECOM_POOL_VERSION}_pp{self.pool_pp_min or 0}"
        f = d / f"{self.state_abbr}_{self.level}_p{self.p}_tol{self.tol}_n{n}_s{seed}_{tag}_{key}.npz"
        if f.exists():
            return np.load(f)["pool"]
        if self.pool_strategy == "recom":
            P, names = build_recom_pool(self.F, n=n, seed=seed, pp_min=self.pool_pp_min)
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

    def _observe(self):
        acts, mask = self.F.actions(self.st)
        acts = acts[mask]
        self.truncated_actions = 0
        if len(acts) > self.max_actions:              # keep a random subset of the legal moves
            self.truncated_actions = len(acts) - self.max_actions
            acts = acts[self.np_random.choice(len(acts), self.max_actions, replace=False)]
        self.cand = acts
        X = self.F.features(self.st, acts) if len(acts) else np.zeros((0, self.F.dim))
        self.cand_reward = self.F.reward(X, self.weights) if len(acts) else np.zeros(0)
        self.cand_dphi = X[:, self.F.blocks["dphi"]]
        x = np.zeros((self.max_actions, self.F.dim), np.float32); x[:len(acts)] = X
        m = np.zeros(self.max_actions, np.int8); m[:len(acts)] = 1
        s = self.F.state_features(self.st, self.phi_now, self.t / self.horizon).astype(np.float32)
        return {"x": x, "mask": m, "s": s}

    def _info(self, invalid=False):
        _, fam = self.F.representation(self.st)
        r = self.st.sums[:, 0] / self.F.ideal - 1
        return {"J": self.J_now, "best_J": self.best_J, "step": self.t, "n_actions": len(self.cand),
                "max_dev": float(np.abs(r).max()), "within_tol": bool(np.abs(r).max() <= self.tol + 1e-12),
                "cracked": {f: v["groups_cracked"] for f, v in fam.items()},
                "invalid": invalid, "truncated_actions": self.truncated_actions}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "start" in options:
            a = np.asarray(options["start"])
        else:
            a = self.pool[self.np_random.integers(len(self.pool)) if "index" not in options else options["index"]]
        self.st = self.F.state(a); self.t = 0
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
        reward = float(self.cand_reward[action])
        dphi = dict(zip([n[2:] for n in self.F.names[self.F.blocks["dphi"]]], self.cand_dphi[action]))
        self.st.apply(i, t); self.t += 1
        self.J_now += reward
        for k, v in dphi.items():
            self.phi_now[k] += float(v)
        if self.J_now > self.best_J + 1e-12 and self._within():
            self.best_J, self.best_assignment = self.J_now, self.st.a.copy()
        obs = self._observe(); self._last_obs = obs
        terminated = len(self.cand) == 0
        truncated = self.t >= self.horizon
        info = self._info(); info.update(move=(i, t), dphi=dphi)
        if terminated or truncated:
            info["final"] = self.evaluate(self.st.a)
            info["best"] = self.evaluate(self.best_assignment) if self.best_assignment is not None else None
        return obs, reward, terminated, truncated, info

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
