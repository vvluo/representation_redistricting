"""Starter maps for environment resets.

Each map: an initialisation strategy (random, pop_greedy, kmeans, spectral, sweep, in
turn), the ReCom population balancer, then a flip repair that greedily takes the
valid flip most reducing sum_d r_d^2 (ties broken at random) until every district is
within tolerance.  Every kept map is contiguous and within tolerance; maps that do
not get there in the step budget are dropped.  Strategies are mixed so resets vary
in shape, and none is optimised for any objective beyond population.

    P = build_pool(F, n=50, seed=0)          # (n, N) int array, plus the strategy names

build_recom_pool (strategy "recom") instead samples plans from ReCom chains whose population
band is the final tolerance, so every plan is valid by construction, and keeps only plans whose
least compact district has Polsby-Popper >= pp_min.  Its starts are draws from the same kind of
distribution the evaluation compares maps against, and they avoid the ragged edges the flip
repair leaves; for big states it is also much faster.
"""
import random
import numpy as np
from ..inits import make_init
from ..inits.balance import balance

STRATEGIES = ("random", "pop_greedy", "kmeans", "spectral", "sweep")


def pop_repair(F, st, rng, max_steps=None):
    """Greedy flips on population until max |r_d| <= tol.  Returns True on success."""
    max_steps = max_steps or 4 * F.g.N
    for _ in range(max_steps):
        r = st.sums[:, 0] / F.ideal - 1
        if np.abs(r).max() <= F.tol:
            return True
        acts, mask = F.actions(st)
        if not mask.any():
            return False
        i, t = acts[:, 0], acts[:, 1]; s = st.a[i]; pi = F.g.pop[i]
        rs, rt = (st.sums[s, 0] - pi) / F.ideal - 1, (st.sums[t, 0] + pi) / F.ideal - 1
        d = rs ** 2 + rt ** 2 - r[s] ** 2 - r[t] ** 2
        d = np.where(mask, d, np.inf)
        best = d.min()
        if best >= 0:
            return False
        cand = np.flatnonzero(d <= best + 1e-12)
        k = cand[rng.integers(len(cand))]
        st.apply(int(acts[k, 0]), int(acts[k, 1]))
    return bool(np.abs(st.sums[:, 0] / F.ideal - 1).max() <= F.tol)


def district_pp(F, a):
    """Polsby-Popper of every district of assignment a."""
    st = F.state(np.asarray(a))
    return F._pp(st.sums[:, 1], st.perim)


RECOM_POOL_VERSION = 2      # in the cache name; v1 (burn 40 p, 4 chains) stayed too close to its seed maps


def build_recom_pool(F, n=50, seed=0, chains=8, n_seeds=4, burn=None, thin=None, pp_min=0.05,
                     max_steps=None, verbose=False, region=None):
    """n plans from `chains` ReCom chains (redistricting.mcmc.recom) at the final tolerance.
    Chains start from n_seeds seed maps (build_pool; chain c from seed c mod n_seeds, each with
    its own random stream), drop `burn` steps, then offer every `thin`-th plan; a plan is kept
    if it is new and its least compact district has PP >= pp_min.  Defaults scale with the
    number of districts p: burn = max(2000, 200 p), thin = max(20, 5 p).  The long burn-in
    matters: with 40 p, GA chains still carried their seed map's character (community-split
    medians 0.15-0.24 by chain against 0.195 for the long-run ReCom ensemble).
    region: (N,) county ids for county-aware chains (mcmc.recom.ReComChain)."""
    from ..mcmc.recom import ReComChain
    p = F.p
    burn = burn or max(2000, 200 * p); thin = thin or max(20, 5 * p)
    per = -(-n // chains)
    max_steps = max_steps or burn + 20 * per * thin
    seeds, _ = build_pool(F, n=min(n_seeds, chains), seed=seed)
    out, seen = [], set()
    for c in range(chains):
        ch = ReComChain(F.g, seeds[c % len(seeds)], p, F.tol, seed * 1000 + c, region=region)
        kept = 0
        for step in range(1, max_steps + 1):
            ch.step()
            if step <= burn or (step - burn) % thin:
                continue
            a = np.array(ch.a, dtype=np.int64)
            key = a.tobytes()
            if key in seen or np.abs(np.bincount(a, F.g.pop, p) / F.ideal - 1).max() > F.tol + 1e-12:
                continue
            if pp_min and district_pp(F, a).min() < pp_min:
                continue
            seen.add(key); out.append(a); kept += 1
            if kept >= per or len(out) >= n:
                break
        if verbose:
            print(f"chain {c}: {kept} plans in {step} steps ({ch.accepted} accepted)", flush=True)
        if len(out) >= n:
            break
    if not out:
        raise RuntimeError(f"no ReCom plan met pp_min={pp_min}")
    return np.array(out[:n]), ["recom"] * min(n, len(out))


def build_pool(F, n=50, seed=0, max_tries=None, strategies=STRATEGIES, strict=True, verbose=False):
    """strict=False keeps maps the repair could not bring within tolerance (when the
    units are too coarse, e.g. state houses on tracts); the env's mask still forbids
    any flip that moves an out-of-tolerance district further out."""
    g = F.g; out, names = [], []
    rng = np.random.default_rng(seed); tries = 0
    max_tries = max_tries or 6 * n
    while len(out) < n and tries < max_tries:
        name = strategies[tries % len(strategies)]; tries += 1
        r = random.Random(int(rng.integers(2 ** 31)))
        try:
            a = make_init(name, g, r)
            a, _, _ = balance(g, a, r, tol=F.tol, max_steps=4000, trees_per_step=6)
        except Exception:
            continue
        st = F.state(a)
        if pop_repair(F, st, rng) or not strict:
            out.append(st.a.copy()); names.append(name)
        if verbose:
            print(f"try {tries} {name}: kept {len(out)}/{n}", flush=True)
    if not out:
        raise RuntimeError("no starter map reached the tolerance")
    return np.array(out), names
