"""Population repair: bring a map back within the population tolerance with a few flips.

Rollouts may wander inside the exploration band (explore_tol > tol), and the evaluation keeps
only maps within tol.  A rollout that ends a few hundred people outside tol would otherwise be
scored at its best *visited* valid map, which can be the start.  repair() takes the final map
and greedily flips boundary tracts until every district is within tol:

  excess(a) = sum_d max(0, |P_d / ideal - 1| - tol)        (0 <=> within tol)

Each step considers every flip that keeps both districts non-empty and connected and lowers the
excess; among those that remove at least half of the largest possible reduction (so progress is
fast), it takes the one with the best objective change under the env's weights.  The excess falls
strictly every step, so the loop ends; it gives up (returns None) after max_moves, or if the
result breaks the env's other validity rule (valid_pp_min).
"""
import numpy as np


def _excess(P, ideal, tol):
    return np.maximum(0.0, np.abs(P / ideal - 1) - tol).sum()


def repair(env, a, max_moves=60):
    """-> (repaired assignment, number of flips) or (None, flips tried) if it fails.
    The env's state is not touched."""
    F, tol = env.F, env.tol
    st = F.state(np.asarray(a).copy())
    ideal = F.ideal; pop = env.g.pop
    for n in range(max_moves + 1):
        P = st.sums[:, 0]
        ex0 = _excess(P, ideal, tol)
        if ex0 <= 1e-12:
            if env.valid_pp_min and F._pp(st.sums[:, 1], st.perim).min() < env.valid_pp_min:
                return None, n
            return st.a.copy(), n
        if n == max_moves:
            break
        acts, _ = F.actions(st)
        i, t = acts[:, 0], acts[:, 1]; s = st.a[i]
        ok = (st.size[s] > 1) & ~st.is_art[i]
        pi = pop[i]
        # excess after the flip: only districts s and t change
        def part(x):
            return np.maximum(0.0, np.abs(x / ideal - 1) - tol)
        d_ex = (part(P[s] - pi) - part(P[s])) + (part(P[t] + pi) - part(P[t]))
        ok &= d_ex < -1e-15
        if not ok.any():
            break
        acts, d_ex = acts[ok], d_ex[ok]
        good = -d_ex >= 0.5 * (-d_ex).max()
        acts = acts[good]
        r = F.reward(F.features(st, acts), env.weights)
        k = int(np.argmax(r))
        st.apply(int(acts[k, 0]), int(acts[k, 1]))
    return None, n
