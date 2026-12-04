"""County-aware ReCom (search.recom.tree_region / region_cut; env county_recom): trees and cuts
follow county lines, so one redraw splits at most one county piece of the merged pair."""
import random
import warnings
import numpy as np
import pytest
from redistricting.rl.env import RedistrictingEnv
from redistricting.search.recom import induced, tree_region
from redistricting.mcmc.recom import ReComChain

W = {"compactness": 2, "excess": 10, "pair_ethnicity": 8, "pair_poverty": 1}


def make(county_recom, state="UT", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = RedistrictingEnv(state, "congress", explore_tol=0.05, weights=W, pool_size=3, horizon=40,
                             moves="flip,patch,recom", county_recom=county_recom, **kw)
    e.reset(options={"index": 0})
    return e


def region_parts(g, nodes, region):
    """Connected pieces of each region inside `nodes` (edges only within one region)."""
    ns, lab, k = set(nodes), {}, 0
    for s in nodes:
        if s in lab: continue
        lab[s] = k; st = [s]
        while st:
            u = st.pop()
            for v in g.nbr[u]:
                if v in ns and v not in lab and region[v] == region[u]:
                    lab[v] = k; st.append(v)
        k += 1
    return lab, k


def test_tree_crosses_region_lines_minimally():
    e = make(True); g, cid = e.g, e.F.cid
    d1, d2 = map(int, e.mgen.pairs(e.st)[0])
    nodes = np.flatnonzero(np.isin(e.st.a, (d1, d2))).tolist()
    _, n_parts = region_parts(g, nodes, cid)
    for s in range(5):
        par = tree_region(g, induced(g, nodes), random.Random(s), cid.tolist())
        assert len(par) == len(nodes) and sum(q is None for q in par.values()) == 1
        assert all(q is None or q in g.nbr[v] for v, q in par.items())        # tree edges are graph edges
        crossing = sum(q is not None and cid[v] != cid[q] for v, q in par.items())
        assert crossing == n_parts - 1                                        # one link per extra piece


@pytest.mark.parametrize("state", ["UT", "NM"])
def test_redraw_splits_at_most_one_county_piece_and_is_valid(state):
    e = make(True, state); g, F, cid = e.g, e.F, e.F.cid
    rng = np.random.default_rng(0); n = 0
    lo, hi = F.ideal * (1 - F.explore_tol), F.ideal * (1 + F.explore_tol)
    for d1, d2 in e.mgen.pairs(e.st)[:6]:
        d1, d2 = int(d1), int(d2)
        nodes = np.flatnonzero(np.isin(e.st.a, (d1, d2))).tolist()
        lab, k = region_parts(g, nodes, cid)
        for _ in range(4):
            a1 = e.mgen.recom(e.st, d1, d2, rng)
            if a1 is None: continue
            n += 1
            split = sum(len({int(a1[u]) for u in nodes if lab[u] == j}) > 1 for j in range(k))
            assert split <= 1
            for d in (d1, d2):
                assert lo <= g.pop[a1 == d].sum() <= hi
                assert region_parts(g, np.flatnonzero(a1 == d).tolist(), np.zeros(g.N, int))[1] == 1   # contiguous
            assert np.array_equal(a1[~np.isin(e.st.a, (d1, d2))], e.st.a[~np.isin(e.st.a, (d1, d2))])
    assert n > 0


def test_chain_splits_fewer_counties_than_plain():
    e = make(False, "UT"); g, F = e.g, e.F
    def excess(region):
        ch = ReComChain(g, e.pool[0], e.p, 0.05, 7, region=region); out = []
        for t in range(400):
            ch.step()
            if t >= 100 and t % 20 == 0:
                out.append(-F.county_metrics(np.array(ch.a))["county_pieces"])
        return np.mean(out)
    assert excess(F.cid) < excess(None)


def test_off_by_default():
    e = make(False)
    assert e.mgen.region is None and not e.county_recom
