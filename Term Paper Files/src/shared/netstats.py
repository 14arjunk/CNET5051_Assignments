"""Network statistics shared by the descriptive block (stage 10, step 13), the statistics
against the curveball null (stage 20, step 26) and the gravity-fit diagnostics (stage 30,
step 35). New (2026-12-14); definitions and rationale in docs/network_statistics.md.

M is the school x school co-application matrix (zero diagonal, M_ij = families listing
both i and j); pairs are unordered i < j (np.triu_indices order).

  ccdf_at, mc_ks                    CCDF on a grid and Monte Carlo KS (as stage 23)
  weighted_quantile                 lower weighted quantile of pair distances
  triangle_T                        T = sum w_ij w_ih w_jh / sum w_ij w_ih (j != h)
  TYPE3, type3_labels, mixing_matrix, assort_from_mixing
                                    3-class school type and Newman's categorical r
  weighted_pearson_ends             weighted Pearson correlation over edge ends
  binary_topology                   transitivity, local clustering, k-core, assortativity
  keff                              Hill-1 effective number of communities
  seed1_null_matrices               the stage-20/22/23 curveball ensemble (seed 1),
                                    rebuilt draw by draw and checked against the saved
                                    <spec>_w_null.npy on every observed edge
"""

import random

import igraph as ig
import numpy as np

from shared.nulls import check_margins, comatrix, curveball

# ---------------------------------------------------------------- distributions
def ccdf_at(values, grid) -> np.ndarray:
    """Share of values >= each grid point (stage 23 ccdf_points)."""
    v = np.sort(np.asarray(values))
    return 1 - np.searchsorted(v, grid, side="left") / len(v)


def mc_ks(obs, null):
    """Monte Carlo KS against the null mean curve (stage 23 mc_ks):
    D_obs = max |obs - mean null|, D_k = max |null_k - mean null|,
    p = (1 + #{D_k >= D_obs}) / (N + 1). Returns (D_obs, D_null array, p)."""
    m = null.mean(axis=0)
    d_obs = np.abs(obs - m).max()
    d_null = np.abs(null - m).max(axis=1)
    p = (1 + (d_null >= d_obs - 1e-12).sum()) / (len(d_null) + 1)
    return d_obs, d_null, p


def weighted_quantile(d_sorted, w_sorted, q) -> float:
    """Lower weighted q-quantile: the smallest d with cumulative weight >= q * total.
    d_sorted ascending, w_sorted the weights in the same order. With integer weights this
    is the ordinary quantile over family-level pairs (each pair counted M_ij times)."""
    cw = np.cumsum(w_sorted, dtype=np.float64)
    if len(cw) == 0 or cw[-1] <= 0:
        return np.nan
    idx = min(int(np.searchsorted(cw, q * cw[-1], side="left")), len(d_sorted) - 1)
    return float(d_sorted[idx])


# ---------------------------------------------------------------- triangles
def triangle_T(W) -> float:
    """T = sum_i sum_{j != h} w_ij w_ih w_jh / sum_i sum_{j != h} w_ij w_ih
    = trace(W^3) / sum_i (s_i^2 - sum_j w_ij^2): the mean weight of the closing edge over
    wedges j-i-h, each wedge weighted by w_ij w_ih (Zhang-Horvath numerator and
    denominator without the 1 / w_max scale; docs/statistics_review.md (a))."""
    W = np.asarray(W, float)
    s = W.sum(axis=1)
    den = (s ** 2).sum() - (W ** 2).sum()
    return float(((W @ W) * W.T).sum() / den) if den > 0 else np.nan


# ---------------------------------------------------------------- school type
TYPE3 = ["public", "ps_free", "ps_copay"]


def type3_labels(dependencia, copay) -> np.ndarray:
    """public = Municipal, SLEP or Corp. Adm. Delegada; ps_free = Particular Subvencionado
    without a copay course in the spec's grades; ps_copay = Particular Subvencionado with
    one (shared.networks.school_flags copay). Copay outside PS raises (never seen)."""
    dep = np.asarray(dependencia)
    cp = np.asarray(copay, float)
    ps = dep == "Particular Subvencionado"
    assert not np.isnan(cp).any(), "copay missing"
    assert not ((~ps) & (cp == 1)).any(), "copay school outside Particular Subvencionado"
    return np.where(~ps, "public", np.where(cp == 1, "ps_copay", "ps_free"))


def mixing_matrix(M, lab, cats) -> np.ndarray:
    """e_ab = sum_{i in a, j in b} M_ij / sum_ij M_ij over ordered pairs (symmetric, sums
    to 1; Newman 2003)."""
    lab = np.asarray(lab)
    H = np.stack([(lab == c).astype(float) for c in cats], axis=1)   # n x C indicator
    E = H.T @ np.asarray(M, float) @ H
    s = E.sum()
    return E / s if s > 0 else np.full_like(E, np.nan)


def assort_from_mixing(E) -> float:
    """Newman's categorical assortativity r = (tr e - sum a_c^2) / (1 - sum a_c^2)."""
    a = E.sum(axis=1)
    den = 1 - (a ** 2).sum()
    return float((np.trace(E) - (a ** 2).sum()) / den) if den > 0 else np.nan


def weighted_pearson_ends(M, x) -> float:
    """Pearson correlation of x_i and x_j over ordered edge ends, each end pair weighted by
    M_ij (stage 22 assort_num; used here for strength assortativity)."""
    x = np.asarray(x, float)
    w = np.asarray(M, float)
    W = w.sum()
    if W <= 0:
        return np.nan
    mu = (w.sum(axis=1) * x).sum() / W
    xc = x - mu
    var = (w.sum(axis=1) * xc ** 2).sum() / W
    cov = (xc @ w @ xc) / W
    return float(cov / var) if var > 0 else np.nan


# ---------------------------------------------------------------- binary topology
def binary_graph(M) -> ig.Graph:
    """Unweighted igraph Graph of the pairs with M_ij > 0 (vertex order = row order)."""
    iu = np.triu_indices(len(M), 1)
    m = np.asarray(M)[iu] > 0
    return ig.Graph(n=len(M), edges=list(zip(iu[0][m], iu[1][m])))


def binary_topology(M) -> dict:
    """Binary statistics of the graph M_ij > 0. Local clustering averages over schools with
    degree >= 2 (igraph mode='nan'); degeneracy = maximum core number; max_core_size =
    schools in that core; degree assortativity = Newman (2002), undirected."""
    g = binary_graph(M)
    core = np.array(g.coreness())
    kmax = int(core.max()) if len(core) else 0
    with np.errstate(invalid="ignore"):
        da = g.assortativity_degree(directed=False)
    return dict(transitivity=g.transitivity_undirected(),
                avg_local_clustering=g.transitivity_avglocal_undirected(mode="nan"),
                degeneracy=kmax, max_core_size=int((core == kmax).sum()),
                max_core_share=float((core == kmax).mean()) if len(core) else np.nan,
                degree_assortativity=float(da) if da is not None else np.nan,
                strength_assortativity=weighted_pearson_ends(M, np.asarray(M).sum(axis=1)))


# ---------------------------------------------------------------- communities
def keff(memb, listings) -> float:
    """Hill-1 effective number of communities exp(-sum_c p_c ln p_c), with p_c the
    community's share of listings (sum of its schools' popularity)."""
    memb = np.asarray(memb)
    listings = np.asarray(listings, float)
    tot = listings.sum()
    if tot <= 0:
        return np.nan
    p = np.array([listings[memb == c].sum() for c in np.unique(memb)]) / tot
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


# ---------------------------------------------------------------- the curveball ensemble
def seed1_null_matrices(by_grade, sidx, ei, ej, w_null, n_draws, tpf=10, seed=1):
    """Yield (k, M_k) for the first n_draws null networks of the saved stage-20 ensemble.

    The saved <spec>_w_null.npy holds each draw's weights on the observed edges only, so
    statistics that need the full null matrix (strength, unobserved pairs, triangles,
    communities) rebuild it: the same sequence as shared.nulls.null_stratified and stage
    22/23 (one random.Random(seed), a fresh curveball chain per draw, tpf x families trades
    per grade, grades in by_grade order). Every draw is asserted equal to the saved row
    w_null[k] on the observed edges ei, ej, so a mismatch stops the run."""
    rng = random.Random(seed)
    for k in range(n_draws):
        rows = []
        for _, orig in by_grade:
            new = curveball(orig, tpf * len(orig), rng)
            check_margins(orig, new)
            rows += new
        Mk = comatrix(rows, sidx)
        assert np.array_equal(Mk[ei, ej], w_null[k]), f"draw {k} differs from saved w_null"
        yield k, Mk
