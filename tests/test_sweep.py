"""Sweep manifests: flag expansion, task grid, prep de-duplication, skip-when-done."""
import json
from experiments.sweep import flags, make, load, task_ids


def test_flags():
    assert flags({"a": 1, "b": True, "c": False, "d": None, "w": {"x": 1}}) == ["--a", "1", "--b", "--w", '{"x": 1}']


def test_make(tmp_path):
    spec = {"name": "t", "level": "congress", "states": ["AL", "IA", "NY"], "exclude": ["ny"],
            "common": {"horizon": 50, "pool-size": 4},
            "algos": {"ddqn": {"algo": "ddqn", "horizon": 60}, "ppo": {}},
            "grid": {"seed": [1, 2], "gamma": [0.3, 0.99]}}
    p = tmp_path / "spec.json"; p.write_text(json.dumps(spec))
    d = make(p, tmp_path / "sw")
    T, P = load(d, "tasks.jsonl"), load(d, "prep.jsonl")
    assert len(T) == 2 * 2 * 4 and [t["id"] for t in T] == list(range(16))
    assert {t["state"] for t in T} == {"AL", "IA"}
    a = T[0]["args"]
    assert a[a.index("--horizon") + 1] == "60"                    # algo overrides common
    assert len(P) == 2                                            # one prep per state
    assert task_ids(16, 3, 5) == [15] and task_ids(16, 0, 5) == [0, 1, 2, 3, 4]
