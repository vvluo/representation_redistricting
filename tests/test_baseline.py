"""--baseline expected (experiments/train_ppo.py): b(s) = sum_a pi(a|s) r(s, a) is exact because the
reward paid for every move kind the MLP actor uses equals the candidate's previewed reward."""
import glob, warnings
import numpy as np
import pandas as pd
import pytest
from redistricting.rl.env import RedistrictingEnv


@pytest.mark.parametrize("anneal", [None, "default"])
def test_paid_reward_equals_candidate_reward(anneal):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv("NM", "congress", pool_size=2, horizon=40, explore_tol=0.05, moves="flip,patch,recomp",
                             recomp={"every": 4, "until": 1.0}, anneal=anneal,
                             weights={"compactness": 1, "excess": 5, "pair_ethnicity": 4})
    obs, _ = e.reset(options={"index": 0}); rng = np.random.default_rng(0); kinds = set()
    for _ in range(40):
        n = int(obs["mask"].sum())
        recomp = np.flatnonzero(e.cand_kind[:n] == 3)
        k = int(recomp[0]) if len(recomp) and rng.random() < 0.5 else int(rng.integers(n))
        expect = float(e.cand_reward[k]); kinds.add(int(e.cand_kind[k]))
        obs, r, term, trunc, _ = e.step(k)
        assert np.isclose(r, expect, atol=1e-9)
        if term or trunc:
            break
    assert 3 in kinds and 0 in kinds


def test_training_smoke_expected_baseline(tmp_path):
    from experiments import train_ppo
    train_ppo.main(["--state", "NM", "--total-timesteps", "256", "--num-steps", "32", "--horizon", "30",
                    "--eval-horizon", "40", "--eval-episodes", "2", "--pool-size", "3", "--explore-tol", "0.05",
                    "--moves", "flip,patch,recomp", "--recomp-every", "5", "--anneal", "--baseline", "expected",
                    "--norm-steps", "60", "--out-dir", str(tmp_path)])
    run = glob.glob(str(tmp_path / "NM_congress_ppo_*"))[0]
    P = pd.read_csv(run + "/progress.csv")
    assert np.isfinite(P.explained_var).all() and np.isfinite(P.v_loss).all()
    assert len(pd.read_csv(run + "/eval.csv"))


def test_gnn_rejects_expected_baseline(tmp_path):
    from experiments import train_ppo
    with pytest.raises(SystemExit):
        train_ppo.main(["--state", "NM", "--arch", "gnn", "--baseline", "expected", "--out-dir", str(tmp_path)])
