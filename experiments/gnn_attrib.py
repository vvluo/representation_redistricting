"""How much does a GNN policy rely on its graph context?  (redistricting/rl/gnn.py)

    python -m experiments.gnn_attrib outputs/sweeps/probe10_gnn_ga --state GA [--match _ppo_gnn_] [--moves 400]

For every matched GNN run (model.pt with arch "gnn"), each held-out start is played by the
policy's top move for --moves moves, and at every visited state:
  agree      whether the top move survives when the graph context of every row is replaced by
             its mean over the state's rows (the context then cannot tell rows apart; the
             explicit features x(s, a) are untouched)
  attrib     gradient x input of the top move's logit, |sum| per input block: the explicit
             blocks of x (dphi, tract, src, dst, geo, community, consequence) and the graph
             parts (e_i, g_src, g_dst, ebar_src, ebar_dst), as shares of the total
A second pass replays the same starts with the context ablated throughout and reports the best
valid J reached by both, so "the context changes the top move" can be read as "and that matters
(or not) for the map".  Writes <sweep>/gnn_attrib_<ST>.csv (one row per run x start).
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redistricting.rl.env import RedistrictingEnv, run_env_kw
from redistricting.rl.gnn import build_ctx
from redistricting.rl.ppo import load_actor
from redistricting.states import water_for_maps
from experiments.polish import heuristic


def pieces(actor, obs):
    n = int(obs["mask"].sum())
    X = torch.as_tensor(obs["x"][:n])[None]
    ctx = build_ctx(actor.graph, [(obs["a"], obs["acts"][:n], obs["dist"])], n)
    return actor.norm(X), actor.context(ctx)


def head(actor, zx, zc, ablate):
    if ablate:
        zc = zc.mean(1, keepdim=True).expand_as(zc)
    return actor.head(torch.cat([zx, zc], -1)).squeeze(-1)[0]


def play(env, actor, a0, moves, ablate, stats=None):
    obs, _ = env.reset(options={"start": a0})
    H = actor.body.hid
    for _ in range(moves):
        if not int(obs["mask"].sum()):
            break
        with torch.no_grad():
            zx, zc = pieces(actor, obs)
            L = head(actor, zx, zc, ablate); k = int(L.argmax())
        if stats is not None:
            with torch.no_grad():
                stats["agree"].append(int(head(actor, zx, zc, True).argmax()) == k)
            zx_ = zx.clone().requires_grad_(True); zc_ = zc.clone().requires_grad_(True)
            head(actor, zx_, zc_, False)[k].backward()
            gx = (zx_.grad * zx_)[0, k].detach().numpy(); gc = (zc_.grad * zc_)[0, k].detach().numpy()
            for b, sl in env.F.blocks.items():
                stats.setdefault(b, []).append(abs(gx[sl].sum()))
            for j, name in enumerate(actor.parts):
                stats.setdefault(name, []).append(abs(gc[j * H:(j + 1) * H].sum()))
        obs, _, term, trunc, _ = env.step(k)
        if term:
            break
    return env.best_J


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweep"); ap.add_argument("--state", required=True)
    ap.add_argument("--match", default="_ppo_gnn_"); ap.add_argument("--moves", type=int, default=400)
    ap.add_argument("--starts", type=int, default=16)
    A = ap.parse_args(argv)
    st = A.state.upper(); rows = []
    for d in sorted(glob.glob(str(Path(A.sweep) / "runs" / f"{st}_*"))):
        if A.match not in Path(d).name or not Path(d, "model.pt").exists():
            continue
        ck = torch.load(Path(d, "model.pt"), weights_only=False)
        if ck.get("arch") != "gnn":
            continue
        args = json.load(open(Path(d, "args.json"))); W = json.load(open(Path(d, "weights.json")))
        Z = np.load(Path(d, "maps.npz")); lv = args.get("level", "congress")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = RedistrictingEnv(st, lv, tol=args.get("tol"), explore_tol=args.get("explore_tol"),
                                   weights=W.get("raw_weights") or json.loads(args["weights"]), horizon=10 ** 9,
                                   pool=Z["start"][:1], valid_pp_min=args.get("valid_pp_min"),
                                   **run_env_kw(args),
                                   water=args.get("water") or water_for_maps(st, lv, Z["start"].shape[1]))
        actor = load_actor(ck, env)
        starts = {int(i): Z["start"][j].astype(np.int64) for j, i in enumerate(Z["start_idx"])}
        for i, a0 in sorted(starts.items())[:A.starts]:
            stats = {"agree": []}
            J0 = env.evaluate(a0)["J"]
            J = play(env, actor, a0, A.moves, False, stats)
            Jab = play(env, actor, a0, A.moves, True)
            tot = sum(np.mean(v) for k, v in stats.items() if k != "agree")
            rows.append({"run": Path(d).name, "heuristic": heuristic(json.loads(args["weights"])), "seed": args["seed"],
                         "steps": args["total_timesteps"], "start": i, "J_start": J0, "J_top": J, "J_ablated": Jab,
                         "agree": float(np.mean(stats["agree"])),
                         **{f"share_{k}": float(np.mean(v) / tot) for k, v in stats.items() if k != "agree"}})
        print(f"{Path(d).name}: {min(len(starts), A.starts)} starts", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(Path(A.sweep) / f"gnn_attrib_{st}.csv", index=False)
    if len(R):
        R["gain_kept"] = (R.J_ablated - R.J_start) / (R.J_top - R.J_start)
        sh = [c for c in R if c.startswith("share_")]
        pd.set_option("display.width", 250)
        print(R.groupby(["heuristic", "steps"])[["agree", "gain_kept"] + sh].median().round(3).T.to_string())
    return R


if __name__ == "__main__":
    main()
