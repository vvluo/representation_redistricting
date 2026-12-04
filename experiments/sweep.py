"""Sweeps of train_dqn / train_ppo runs as Slurm job arrays (or locally).

    python -m experiments.sweep make  slurm/specs/smoke.json         # -> $REDISTRICTING_SWEEPS/<name>/
    python -m experiments.sweep prep  outputs/sweeps/<name> --task 0 # build state data + pools
    python -m experiments.sweep run   outputs/sweeps/<name> --task 0 # one (or --per-task k) runs
    python -m experiments.sweep status outputs/sweeps/<name>
    python -m experiments.sweep local outputs/sweeps/<name>          # everything, sequentially

--task defaults to $SLURM_ARRAY_TASK_ID, so the same command is the body of an array
job (slurm/submit.sh submits prep, then the runs once prep succeeds).

Spec (JSON):
  {"name": "s6", "level": "congress", "states": ["AL", "IA"] | "all", "exclude": ["NY"],
   "common": {"horizon": 400, "explore-tol": 0.03, "normalized-weights": true, ...},
   "algos":  {"ddqn": {"algo": "ddqn", "target-network-frequency": 100}, "ppo": {}},
   "grid":   {"weights": [{"compactness": 2, "poverty": 8}, ...], "seed": [1, 2]}}
Every algo x state x grid point is one task.  Values become CLI flags: true -> bare
flag, false/null -> omitted, dict/list -> JSON.  "all" = every state with >= 2 districts
at that level.  An algo's own keys override "common"; grid keys override both.

Layout of a sweep directory:
  spec.json  tasks.jsonl  prep.jsonl  runs/<run>/  done/<id>.json  failed/<id>.txt  logs/
A task whose done/<id>.json exists is skipped, so a re-submitted or requeued array
only does what is left.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, itertools, json, sys, time, traceback, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAINERS = {"ddqn": "experiments.train_dqn", "dqn": "experiments.train_dqn", "ppo": "experiments.train_ppo",
            "sac": "experiments.train_sac"}


def flags(d):
    out = []
    for k, v in d.items():
        if v is None or v is False:
            continue
        if v is True:
            out.append(f"--{k}")
        else:
            out += [f"--{k}", json.dumps(v) if isinstance(v, (dict, list)) else str(v)]
    return out


def all_states(level):
    from redistricting.states import PRESETS, districts
    return [s for s in PRESETS if districts(s, level) >= 2]


def make(spec_path, root=None):
    spec = json.load(open(spec_path))
    level = spec.get("level", "congress")
    states = all_states(level) if spec["states"] == "all" else [s.upper() for s in spec["states"]]
    states = [s for s in states if s not in {x.upper() for x in spec.get("exclude", [])}]
    from redistricting import config
    d = Path(root) if root else config.sweeps_dir() / spec["name"]
    if (d / "tasks.jsonl").exists():
        raise SystemExit(f"{d} already has tasks.jsonl; pick a new name or delete it")
    for sub in ("runs", "done", "failed", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    json.dump(spec, open(d / "spec.json", "w"), indent=1)
    grid = spec.get("grid", {})
    keys = list(grid)
    tasks = []
    for algo, extra in spec["algos"].items():
        trainer = extra.get("trainer", algo)
        if trainer not in TRAINERS:
            raise SystemExit(f"unknown algo {algo!r}: set \"trainer\" to one of {sorted(TRAINERS)}")
        for st in states:
            for vals in itertools.product(*(grid[k] for k in keys)):
                kw = {**spec.get("common", {}), **{k: v for k, v in extra.items() if k != "trainer"},
                      **dict(zip(keys, vals)), "state": st, "level": level, "out-dir": str(d / "runs")}
                tasks.append({"id": len(tasks), "algo": algo, "trainer": trainer, "state": st, "args": flags(kw)})
    with open(d / "tasks.jsonl", "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    # one prep task per distinct environment (state, level, tol, pools)
    seen, prep = set(), []
    for t in tasks:
        a = parse_args(t)
        key = (t["state"], a.level, a.tol, a.pool_size, a.eval_episodes, a.eval_pool_seed,
               getattr(a, "pool_strategy", "mixed"), getattr(a, "pool_pp_min", 0.05),
               getattr(a, "water", "drop"), getattr(a, "county_recom", False))
        if key not in seen:
            seen.add(key); prep.append({"id": len(prep), "state": t["state"], "args": t["args"],
                                        "trainer": t["trainer"]})
    with open(d / "prep.jsonl", "w") as f:
        for t in prep:
            f.write(json.dumps(t) + "\n")
    print(f"{d}: {len(tasks)} tasks, {len(prep)} prep tasks ({len(states)} states x "
          f"{len(spec['algos'])} algos x {len(tasks) // max(1, len(states) * len(spec['algos']))} grid points)")
    return d


def parse_args(t):
    import importlib
    return importlib.import_module(TRAINERS[t["trainer"]]).parse(t["args"])


def load(d, name):
    return [json.loads(l) for l in open(Path(d) / name)]


def task_ids(n, task, per_task):
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) if task is None else task
    return [i for i in range(task * per_task, (task + 1) * per_task) if i < n]


def prep(d, task=None, per_task=1):
    """Build the state's unit files (if missing) and both starter-map pools, so array
    tasks only read them."""
    from redistricting.rl.env import RedistrictingEnv
    P = load(d, "prep.jsonl")
    for i in task_ids(len(P), task, per_task):
        t = P[i]; a = parse_args(t); t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pk = dict(pool_strategy=getattr(a, "pool_strategy", "mixed"), pool_pp_min=getattr(a, "pool_pp_min", 0.05),
                      water=getattr(a, "water", "drop"), county_recom=getattr(a, "county_recom", False))
            e = RedistrictingEnv(a.state, a.level, tol=a.tol, explore_tol=a.explore_tol, pool_size=a.pool_size, **pk)
            ev = RedistrictingEnv(a.state, a.level, tol=a.tol, explore_tol=a.explore_tol,
                                  pool_size=a.eval_episodes, pool_seed=a.eval_pool_seed, **pk)
        print(f"prep {i} {a.state} {a.level}: N={e.g.N} p={e.p} F={e.F.dim} max_actions={e.max_actions} "
              f"pools {len(e.pool)}+{len(ev.pool)} in {time.time() - t0:.0f}s", flush=True)


def run(d, task=None, per_task=1):
    import importlib
    d = Path(d); T = load(d, "tasks.jsonl")
    for i in task_ids(len(T), task, per_task):
        t = T[i]; done = d / "done" / f"{i}.json"
        if done.exists():
            print(f"task {i} already done", flush=True); continue
        print(f"task {i}: {t['algo']} {t['state']} {' '.join(t['args'])}", flush=True)
        t0 = time.time()
        try:
            out = importlib.import_module(TRAINERS[t["trainer"]]).main(t["args"])
        except BaseException:
            (d / "failed" / f"{i}.txt").write_text(traceback.format_exc())
            traceback.print_exc(); continue
        (d / "failed" / f"{i}.txt").unlink(missing_ok=True)
        json.dump({"id": i, "algo": t["algo"], "state": t["state"], "out": str(out),
                   "seconds": round(time.time() - t0, 1), "host": os.uname().nodename}, open(done, "w"))


def todo(d, exclude=""):
    """Comma list of task ids with no done/<id>.json, minus `exclude` (comma list or a-b ranges);
    ranges are compressed (0-3,7,9-12) so it can go straight into sbatch --array."""
    d = Path(d); n = len(load(d, "tasks.jsonl"))
    skip = set()
    for x in filter(None, exclude.split(",")):
        a, _, b = x.partition("-"); skip |= set(range(int(a), int(b or a) + 1))
    ids = [i for i in range(n) if not (d / "done" / f"{i}.json").exists() and i not in skip]
    out, j = [], 0
    while j < len(ids):
        k = j
        while k + 1 < len(ids) and ids[k + 1] == ids[k] + 1:
            k += 1
        out.append(str(ids[j]) if k == j else f"{ids[j]}-{ids[k]}"); j = k + 1
    return ",".join(out)


def status(d):
    d = Path(d); T = load(d, "tasks.jsonl")
    done = {int(p.stem) for p in (d / "done").glob("*.json")}
    failed = sorted(int(p.stem) for p in (d / "failed").glob("*.txt"))
    secs = [json.load(open(p))["seconds"] for p in (d / "done").glob("*.json")]
    print(f"{d.name}: {len(done)}/{len(T)} done, {len(failed)} failed, {len(T) - len(done) - len(failed)} pending")
    if secs:
        print(f"run time: median {sorted(secs)[len(secs) // 2] / 60:.1f} min, max {max(secs) / 60:.1f} min")
    for i in failed[:10]:
        last = (d / "failed" / f"{i}.txt").read_text().strip().splitlines()[-1]
        print(f"  failed {i} ({T[i]['algo']} {T[i]['state']}): {last}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("spec"); m.add_argument("--root")
    for name in ("prep", "run"):
        s = sub.add_parser(name); s.add_argument("dir")
        s.add_argument("--task", type=int, default=None, help="default $SLURM_ARRAY_TASK_ID")
        s.add_argument("--per-task", type=int, default=1, help="consecutive tasks per array index")
    sub.add_parser("status").add_argument("dir")
    sub.add_parser("local").add_argument("dir")
    sub.add_parser("count").add_argument("dir")
    t = sub.add_parser("todo", help="array indices (PER_TASK=1) of tasks not done yet, for submit.sh ARRAY=")
    t.add_argument("dir"); t.add_argument("--exclude", default="", help="ids to leave out, e.g. ones still running")
    A = ap.parse_args(argv)
    if A.cmd == "make":
        make(A.spec, A.root)
    elif A.cmd == "prep":
        prep(A.dir, A.task, A.per_task)
    elif A.cmd == "run":
        run(A.dir, A.task, A.per_task)
    elif A.cmd == "status":
        status(A.dir)
    elif A.cmd == "count":                         # for submit.sh: "<tasks> <prep tasks>"
        print(len(load(A.dir, "tasks.jsonl")), len(load(A.dir, "prep.jsonl")))
    elif A.cmd == "todo":
        print(todo(A.dir, A.exclude))
    elif A.cmd == "local":
        for i in range(len(load(A.dir, "prep.jsonl"))):
            prep(A.dir, i)
        for i in range(len(load(A.dir, "tasks.jsonl"))):
            run(A.dir, i)
        status(A.dir)


if __name__ == "__main__":
    main()
