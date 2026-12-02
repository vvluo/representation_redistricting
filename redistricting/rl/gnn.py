"""Graph encoder for the PPO policy: GNN context next to the explicit flip features.

    graph = TractGraph(env.F)
    actor = GraphActor(env.F.dim, graph); critic = GraphCritic(cols, graph)
    ctx = build_ctx(graph, [(obs["a"], obs["acts"][:n], obs["dist"])], K=n)
    logits = actor.logits(X[None], M[None], ctx)

Factored so that the per-move cost stays small:

  tract encoder     e = GNN(u; tract graph), u the static tract inputs (FlipFeatures.
                    tract_matrix, standardised), L residual layers h <- h + tanh(W [h, A h])
                    with A the border-length-weighted mean over neighbours (island bridges,
                    length 0, get a small floor).  It does not depend on the map, so one pass
                    serves every state in a batch; receptive field L hops.
  district encoder  m_d = population-weighted mean of e over district d's tracts, joined with
                    the district descriptors (FlipFeatures.district_matrix), then Ld residual
                    layers over the district adjacency graph of the current map (weights =
                    shared border length, row-normalised): each district learns its
                    neighbours' make-up.
  actor head        logit(s, a) = MLP([norm x(s, a), e_i, g_src, g_dst, ebar_src, ebar_dst]),
                    the MLP actor's head (ReLU 120-84) on a wider input,
                    ebar_d = border-weighted mean of e over i's neighbours in district d.
                    x(s, a) is unchanged, so the head sees everything the MLP policy sees.
  critic            V(s) = MLP([norm x_state(s), mean_d g_d, max_d g_d]).

District ids enter only as indices (pooling, adjacency, gathers), so logits are invariant to
relabelling the districts.  Actor and critic have separate encoders, as the MLP actor and
critic have separate networks.
"""
import numpy as np
import torch
import torch.nn as nn
from .qnet import FeatureNorm

NEG = -1e8          # as ppo.NEG (not imported: ppo imports this module lazily)


def _mlp(d_in, hidden, d_out, out_std):
    """Critic MLP: tanh, orthogonal init (as ppo.Critic)."""
    layers, d = [], d_in
    for h in hidden:
        lin = nn.Linear(d, h); nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]; d = h
    out = nn.Linear(d, d_out); nn.init.orthogonal_(out.weight, out_std); nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


def _actor_mlp(d_in, hidden, head_std):
    """Actor head: ReLU, default init, orthogonal output layer (as ppo.Actor / QNetwork), so the
    GNN actor differs from the MLP actor only by the graph columns of its input."""
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]; d = h
    out = nn.Linear(d, 1); nn.init.orthogonal_(out.weight, head_std); nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class TractGraph:
    """Static tensors of one state's tract graph (not saved in checkpoints: rebuilt from env.F)."""

    def __init__(self, F):
        U = F.tract_matrix().astype(np.float32)
        sd = U.std(0); sd[sd < 1e-8] = 1.0
        self.U = torch.as_tensor((U - U.mean(0)) / sd)
        self.N, self.p, self.dt, self.dd = F.g.N, F.p, U.shape[1], F.district_dim
        pos = F.dl[F.dl > 0]
        w = np.maximum(F.dl, 0.05 * float(np.median(pos)) if len(pos) else 1.0).astype(np.float32)
        self.du_np, self.dv_np, self.w_np = F.du, F.dv, w
        self.e_ptr, self.e_order = F.e_ptr, F.e_order
        self.du, self.dv, self.w = torch.as_tensor(F.du), torch.as_tensor(F.dv), torch.as_tensor(w)
        rs = np.bincount(F.du, w, self.N)
        self.A = torch.sparse_coo_tensor(np.stack([F.du, F.dv]), (w / rs[F.du]).astype(np.float32),
                                         (self.N, self.N)).coalesce()
        self.pop_np = F.g.pop.astype(np.float32) + 1.0                  # +1: empty tracts still count a little
        self.pop = torch.as_tensor(self.pop_np)


def nb_lists(graph, a, acts):
    """Per-row neighbour lists of one state, for the border-weighted mean of e over row (i -> t)'s
    neighbours in src = a[i] and in dst = t.  Returns (count_src, v_src, w_src, count_dst, v_dst,
    w_dst): counts (n,), and the neighbours / normalised weights sorted by (row, neighbour) --
    the order of a coalesced sparse matrix, so build_ctx never has to coalesce."""
    a = np.asarray(a, np.int64); acts = np.asarray(acts, np.int64); n = len(acts)
    i, t = acts[:, 0], acts[:, 1]; s = a[i]
    deg = graph.e_ptr[i + 1] - graph.e_ptr[i]
    rep = np.repeat(np.arange(n), deg)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(deg) - deg, deg)
    eidx = graph.e_order[np.repeat(graph.e_ptr[i], deg) + off]
    v, w = graph.dv_np[eidx], graph.w_np[eidx]; av = a[v]
    out = []
    for target in (s, t):
        m = np.flatnonzero(av == target[rep]); m = m[np.lexsort((v[m], rep[m]))]; r = rep[m]
        z = np.bincount(r, w[m], n)
        out += [np.bincount(r, minlength=n), v[m], (w[m] / z[r]).astype(np.float32)]
    return tuple(out)


def district_adj(graph, a):
    """(p, p) district adjacency of one map: shared border length between districts (internal
    edges dropped), row-normalised."""
    a = np.asarray(a, np.int64); p = graph.p
    W = np.bincount(a[graph.du_np] * p + a[graph.dv_np], graph.w_np, p * p).reshape(p, p)
    np.fill_diagonal(W, 0.0)
    return (W / np.maximum(W.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def extras(graph, a, acts=None):
    """What build_ctx derives from one state, computed once (the rollout keeps it for the
    update): district adjacency, tracts ordered by district, and (given acts) nb_lists."""
    return {"W": district_adj(graph, a), "order": np.argsort(np.asarray(a), kind="stable").astype(np.int64),
            "nb": None if acts is None else nb_lists(graph, a, acts)}


def build_ctx(graph, items, K, neighbours=True):
    """Batch context for B states.  items: list of (assignment (N,), acts (n_b, 2), dist (p, dd)[,
    extras(...)]) -- pass the extras when already computed.  K = padded number of rows (>= every
    n_b).  Returns a dict of tensors: the batch's assignments, rows, district descriptors,
    district adjacency W (B, p, p) and the (B*p, N) population-mean pooling operator; with
    neighbours, also the (B*K, N) operators nb_src / nb_dst that average over each row's
    neighbours in src / dst, and the one-hot selections sel_i / sel_src / sel_dst of each row's
    tract and districts (sparse products: their backward is a sparse product too, where an
    index gather's is a slow scatter).  The sparse operators are built in coalesced order
    (tract edges are unique), so they are never coalesced."""
    B = len(items); K = max(1, K); N, p = graph.N, graph.p
    X = [it[3] if len(it) > 3 else extras(graph, it[0], it[1] if neighbours else None) for it in items]
    A = np.stack([np.asarray(it[0], np.int64) for it in items])
    acts = np.zeros((B, K, 2), np.int64)
    for b, it in enumerate(items):
        acts[b, :len(it[1])] = it[1]
    cols = np.concatenate([x["order"] for x in X])
    rows = (np.repeat(np.arange(B), N) * p + A.ravel()[np.repeat(np.arange(B), N) * N + cols])
    Z = np.bincount(rows, graph.pop_np[cols], B * p)
    ctx = {"a": torch.as_tensor(A), "acts": torch.as_tensor(acts),
           "dist": torch.as_tensor(np.stack([it[2] for it in items]).astype(np.float32)),
           "W": torch.as_tensor(np.stack([x["W"] for x in X])),
           "pool": torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols])),
                                           torch.as_tensor((graph.pop_np[cols] / np.maximum(Z[rows], 1e-12)).astype(np.float32)),
                                           (B * p, N), is_coalesced=True)}
    if neighbours:
        n_b = np.array([len(it[1]) for it in items]); bb = np.repeat(np.arange(B), n_b)
        kk = np.arange(n_b.sum()) - np.repeat(np.cumsum(n_b) - n_b, n_b); r = bb * K + kk
        i, t = acts[bb, kk, 0], acts[bb, kk, 1]; s = A[bb, i]
        one = torch.ones(len(r))
        for name, c, width in (("sel_i", i, N), ("sel_src", bb * p + s, B * p), ("sel_dst", bb * p + t, B * p)):
            ctx[name] = torch.sparse_coo_tensor(torch.as_tensor(np.stack([r, c])), one, (B * K, width), is_coalesced=True)
        L = [x["nb"] if x["nb"] is not None else nb_lists(graph, it[0], it[1]) for x, it in zip(X, items)]
        for j, name in ((0, "nb_src"), (3, "nb_dst")):
            cnt = np.zeros((B, K), np.int64)
            for b, l in enumerate(L):
                cnt[b, :len(l[j])] = l[j]
            r = np.repeat(np.arange(B * K), cnt.ravel())
            c = np.concatenate([l[j + 1] for l in L]).astype(np.int64)
            ctx[name] = torch.sparse_coo_tensor(torch.as_tensor(np.stack([r, c])),
                                                torch.as_tensor(np.concatenate([l[j + 2] for l in L])),
                                                (B * K, N), is_coalesced=True)
    return ctx


class GraphBody(nn.Module):
    """Tract encoder + district encoder."""

    def __init__(self, dt, dd, hid=32, layers=3, district_layers=2):
        super().__init__()
        self.hid = hid
        self.tin = nn.Linear(dt, hid)
        self.tl = nn.ModuleList([nn.Linear(2 * hid, hid) for _ in range(layers)])
        self.dnorm = FeatureNorm(dd)
        self.din = nn.Linear(hid + dd, hid)
        self.dl = nn.ModuleList([nn.Linear(2 * hid, hid) for _ in range(district_layers)])
        self._e = None

    def cache(self, g):
        """Freeze the tract embeddings while the parameters are fixed (rollouts, evaluation):
        tracts() then returns them without recomputing.  uncache() before any update."""
        self._e = None
        with torch.no_grad():
            self._e = self.tracts(g)

    def uncache(self):
        self._e = None

    def tracts(self, g):
        if self._e is not None:
            return self._e
        h = torch.tanh(self.tin(g.U))
        for lin in self.tl:
            h = h + torch.tanh(lin(torch.cat([h, torch.sparse.mm(g.A, h)], 1)))
        return h                                                           # (N, H)

    def districts(self, e, ctx):
        """e (N, H) -> g_d (B, p, H): population-mean pooling, district descriptors, then residual
        layers over the district adjacency (operators from build_ctx)."""
        B, p = ctx["W"].shape[:2]
        m = torch.sparse.mm(ctx["pool"], e).view(B, p, -1)
        x = torch.tanh(self.din(torch.cat([m, self.dnorm(ctx["dist"])], -1)))
        for lin in self.dl:
            x = x + torch.tanh(lin(torch.cat([x, ctx["W"] @ x], -1)))
        return x


class GraphActor(nn.Module):
    """pi(a | s) = softmax over legal rows of MLP([norm x(s, a), graph context of a]).

    logits() computes head[0] as W_x norm(x) + W_c context without materialising the
    (B, K, F + 5H) input, with flat index_select gathers (their backward is an index_add, not
    the sort-based scatter of advanced indexing).  Same values as the explicit path
    head(cat[norm x, context(ctx)]) (logits_explicit, kept for tests and diagnostics)."""

    READOUTS = {"full": ("e_i", "g_src", "g_dst", "ebar_src", "ebar_dst"), "endpoints": ("e_i", "g_src", "g_dst")}

    def __init__(self, dim, graph, hidden=(120, 84), gnn_hidden=32, gnn_layers=3, district_layers=2, head_std=0.01,
                 readout="full"):
        super().__init__()
        self.graph, self.dim = graph, dim
        self.readout, self.parts = readout, self.READOUTS[readout]
        self.norm = FeatureNorm(dim)
        self.body = GraphBody(graph.dt, graph.dd, gnn_hidden, gnn_layers, district_layers)
        self.head = _actor_mlp(dim + len(self.parts) * gnn_hidden, hidden, head_std)

    def cache(self):
        """Freeze the tract embeddings while parameters are fixed; uncache() before any update."""
        self.body.cache(self.graph)

    def uncache(self):
        self.body.uncache()

    def _context_flat(self, ctx):
        """(B*K, len(parts)*H); padding rows (beyond each state's n_b) are zero."""
        e = self.body.tracts(self.graph)
        G = self.body.districts(e, ctx).flatten(0, 1)
        mm = torch.sparse.mm
        out = [mm(ctx["sel_i"], e), mm(ctx["sel_src"], G), mm(ctx["sel_dst"], G)]
        if self.readout == "full":
            out += [mm(ctx["nb_src"], e), mm(ctx["nb_dst"], e)]
        return torch.cat(out, 1)

    def context(self, ctx):
        """(B, K, len(parts)*H) graph features of every row, in the order of self.parts:
        full = [e_i, g_src, g_dst, ebar_src, ebar_dst], endpoints = [e_i, g_src, g_dst]."""
        B, K = ctx["acts"].shape[:2]
        return self._context_flat(ctx).view(B, K, -1)

    def logits(self, X, M, ctx):
        """X (B, K, F) rows, M (B, K) legal mask, ctx from build_ctx -> masked logits (B, K)."""
        B, K = ctx["acts"].shape[:2]; lin = self.head[0]
        z = nn.functional.linear(self.norm(X), lin.weight[:, :self.dim], lin.bias)
        z = z + (self._context_flat(ctx) @ lin.weight[:, self.dim:].T).view(B, K, -1)
        return self.head[1:](z).squeeze(-1).masked_fill(~M, NEG)

    def logits_explicit(self, X, M, ctx):
        z = torch.cat([self.norm(X), self.context(ctx)], -1)
        return self.head(z).squeeze(-1).masked_fill(~M, NEG)

    def dist(self, X, M, ctx):
        return torch.distributions.Categorical(logits=self.logits(X, M, ctx))


class GraphCritic(nn.Module):
    """V(s) = MLP([norm x_state(s)[cols], mean_d g_d, max_d g_d])."""

    def __init__(self, cols, graph, hidden=(64, 64), gnn_hidden=32, gnn_layers=3, district_layers=2, readout=None):
        super().__init__()
        self.graph = graph
        self.register_buffer("cols", torch.as_tensor(np.asarray(cols), dtype=torch.long))
        self.norm = FeatureNorm(len(cols))
        self.body = GraphBody(graph.dt, graph.dd, gnn_hidden, gnn_layers, district_layers)
        self.mlp = _mlp(len(cols) + 2 * gnn_hidden, hidden, 1, 1.0)

    def select(self, s):
        return s[..., self.cols]

    def forward(self, s, ctx):
        """s (B, state_dim), ctx for the same B states -> V (B,)."""
        G = self.body.districts(self.body.tracts(self.graph), ctx)
        z = torch.cat([self.norm(self.select(s)), G.mean(1), G.amax(1)], -1)
        return self.mlp(z).squeeze(-1)
