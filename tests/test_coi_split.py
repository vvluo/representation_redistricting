"""Smooth community-splitting scores in redistricting.coi: entropy H and effective splits ESI."""
import numpy as np
import pandas as pd
from redistricting.coi import COI


def make(tracts, P, ideal):
    return COI([(np.asarray(t), np.asarray(w, float)) for t, w in tracts], P,
               pd.DataFrame({"support": np.ones(len(tracts))}), ideal)


def test_three_way_split_matches_published_formulas():
    # 72.88 / 17.94 / 9.18 % across three districts -> 1.094 bits, effective splits 0.749
    c = make([([0, 1, 2], [7288, 1794, 918])], [10000], ideal=1e6)
    s = c.score(np.array([0, 1, 2]), p=3)
    assert abs(s["H"] - 1.094) < 1e-3 and abs(s["ESI"] - 0.749) < 1e-3
    assert abs(s["F"] - (1 - 0.7288)) < 1e-9
    whole = c.score(np.array([1, 1, 1]), p=3)
    assert whole["H"] == 0 and whole["ESI"] == 0 and whole["F"] == 0


def test_unavoidable_split_of_a_large_community_is_free():
    # 400 people, districts of 200: two districts is the least splitting, and costs nothing
    c = make([([0, 1, 2, 3], [100] * 4)], [400], ideal=200)
    assert abs(c.Hmin[0] - 1) < 1e-12 and abs(c.D2min[0] - 2) < 1e-12
    s = c.score(np.array([0, 0, 1, 1]), p=4)
    assert s["H"] < 1e-12 and s["ESI"] < 1e-12 and s["F"] < 1e-12
    s4 = c.score(np.array([0, 1, 2, 3]), p=4)
    assert abs(s4["H"] - 1) < 1e-12 and abs(s4["ESI"] - 2) < 1e-12


def test_sliver_and_scatter():
    eps = 2e-4
    c = make([([0, 1], [1 - eps, eps])], [1], ideal=10)
    s = c.score(np.array([0, 1]), p=2)
    assert abs(s["F"] - eps) < 1e-12 and abs(s["ESI"] - 2 * eps) < 1e-6
    assert s["H"] > 10 * eps                                   # entropy punishes slivers hardest
    # same F, remainder in one district vs scattered over two: only H and ESI tell them apart
    c2 = make([([0, 1, 2], [0.7, 0.2, 0.1])], [1], ideal=10)
    one = c2.score(np.array([0, 1, 1]), p=3); two = c2.score(np.array([0, 1, 2]), p=3)
    assert abs(one["F"] - two["F"]) < 1e-12
    assert two["H"] > one["H"] and two["ESI"] > one["ESI"]
