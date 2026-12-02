"""Random-start greedy control: does an agent + greedy polish beat greedy from random nearby starts?

    python -m experiments.polish_control outputs/sweeps/probe7 --state GA [--k 4] [--walk 400] [--coi-tag _representable]

Greedy is one local optimum, so any perturbed start finished by greedy may beat it by chance.
For every (heuristic, seed) of the state in the sweep (runs sharing them share the reward
weights), each held-out start gets --k random starts: --walk uniformly random legal moves from
it (the agent's move budget; legality keeps districts contiguous and within the exploration
band).  Each random start, and the start itself, is then run by greedy to convergence (no
improving move left) or --max-steps; the result is the best valid map visited (valid = within
tol and, if the run used it, no district below valid-pp-min).  Writes <sweep>/polish_control_<ST>.csv
with J, mean / min Polsby-Popper, greedy steps, whether greedy converged and, with --coi-tag,
community fragmentation F.  Compare with polish_<ST>.csv (experiments.polish).
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv, run_env_kw
from redistricting.states import water_for_maps
from experiments.polish import heuristic


def converge(env, a, max_steps):
    """Greedy from a to convergence; (best valid map or None, steps, converged)."""
    env.reset(options={"start": a}); steps = 0
    while steps < max_steps and len(env.cand) and env.cand_reward.max() > 1e-12:
        _, _, term, _, _ = env.step(int(np.argmax(env.cand_reward))); steps += 1
        if term:
            break
    done = not len(env.cand) or env.cand_reward.max() <= 1e-12
    return (None if env.best_assignment is None else env.best_assignment.copy()), steps, bool(done)


def random_walk(env, a, n, rng):
    obs, _ = env.reset(options={"start": a})
    for _ in range(n):
        legal = np.flatnonzero(obs["mask"])
        if not len(legal):
            break
        obs, _, term, _, _ = env.step(int(rng.choice(legal)))
        if term:
            break
    return env.st.a.copy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--state", required=True)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--walk", type=int, default=400)
    ap.add_argument("--max-steps", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coi-tag")
    ap.add_argument("--group", help="only this heuristic:seed, e.g. pair:1 (for split jobs)")
    ap.add_argument("--suffix", default="", help="output polish_control_<ST><suffix>.csv")
    A = ap.parse_args(argv)
    st = A.state.upper(); rows = []; coi = None; seen = set()
    for d in sorted(glob.glob(str(Path(A.sweep) / "runs" / f"{st}_*"))):
        if not Path(d, "maps.npz").exists():
            continue
        args = json.load(open(Path(d, "args.json"))); W = json.load(open(Path(d, "weights.json")))
        h = heuristic(json.loads(args["weights"])); key = (h, args["seed"])
        if key in seen or (A.group and A.group != f"{h}:{args['seed']}"):
            continue
        seen.add(key)
        Z = np.load(Path(d, "maps.npz")); lv = args.get("level", "congress")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = RedistrictingEnv(st, lv, tol=args.get("tol"), explore_tol=args.get("explore_tol"),
                                   weights=W.get("raw_weights") or json.loads(args["weights"]), horizon=10 ** 9,
                                   pool=Z["start"][:1], valid_pp_min=args.get("valid_pp_min"),
                                   **run_env_kw(args),
                                   water=args.get("water") or water_for_maps(st, lv, Z["start"].shape[1]))
        if A.coi_tag and coi is None:
            from redistricting import coi as C
            coi = C.load(env.g, st, A.coi_tag, p=env.p); coi.align(env.F)
        starts = {int(i): Z["start"][j].astype(np.int64) for j, i in enumerate(Z["start_idx"])}
        rng = np.random.default_rng([A.seed, int(args["seed"]), len(h)])
        for i, a0 in sorted(starts.items()):
            for r in range(-1, A.k):                    # r = -1: greedy from the start itself
                a = a0 if r < 0 else random_walk(env, a0, A.walk, rng)
                moved = int((a != a0).sum())
                best, steps, conv = converge(env, a, A.max_steps)
                row = {"heuristic": h, "seed": int(args["seed"]), "start": i, "rep": r,
                       "kind": "greedy" if r < 0 else "random+greedy", "tracts_moved": moved,
                       "greedy_steps": steps, "converged": conv, "valid": best is not None}
                if best is not None:
                    ev = env.evaluate(best)
                    row.update(J=ev["J"], mean_pp=float(np.mean(ev["district_pp"])), min_pp=ev["min_pp"])
                    if coi is not None:
                        row.update({k: float(v[0]) for k, v in coi.score_many(best[None], env.p).items()})
                rows.append(row)
        print(f"{h} seed {args['seed']}: {len(starts)} starts x (1 + {A.k}) greedy runs", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(Path(A.sweep) / f"polish_control_{st}{A.suffix}.csv", index=False)
    print(R.groupby(["heuristic", "kind"])[["J", "greedy_steps", "converged", "valid", "tracts_moved"]].median().to_string())
    return R


if __name__ == "__main__":
    main()
