"""Spatial-null modularity on a city network:
  - Singly constrained gravity null (Expert et al. 2011, PNAS): P_ij = k_i k_j f(d_ij)
  - Doubly constrained gravity null (Cazabet, Borgnat & Jensen 2017):
    P_ij = x_i x_j f(d_ij) = a_i a_j k_i k_j f(d_ij) with sum_{j != i} P_ij = k_i and
    distance-bin totals matched.

Diagonal convention (KNOWN_ISSUES S1, locked 2026-12-13):
  Self-pairs (i = j) are excluded everywhere: A_ii = 0, P_ii = 0, B_ii = 0, and
  off-diagonal Q_spa = (1/m) sum_{i<j, same community} B_ij. Because Newman Q from igraph
  includes the diagonal, off-diagonal Q_spa must never be compared numerically with it
  (Good, de Montjoye & Clauset 2010).

Optimisation: with a custom null some B_ij = A_ij - P_ij are negative, so leidenalg's
documented two-layer CPM recipe (resolution 0, positive layer +1, negative layer -1;
Traag & Bruggeman 2009; Traag, Van Dooren & Nesterov 2011) is used. One-layer signed CPM
at resolution 0 has exactly the same objective (sum over same-community pairs of B_ij;
checked 2026-12-14, independent review); its partitions differ (min ARI 0.435 in step 0)
only because the optimizer lands in different near-degenerate optima, and neither method
finds higher optima consistently (CCP prek: 1-layer higher; LSC k: 2-layer higher). The
2-layer recipe is kept for continuity with the replication baseline, not because it is
better. Step 0 also found that n_iterations=2 stops early on 9 of 30 networks in
LSC/VAP/CCP, so the doubly constrained primary run uses n_iterations=-1 while the singly
constrained replication keeps 2 (comparisons between the two nulls must therefore be made
at matched n_iterations: verification/compare_stage30_matched_niter.py).
"""

import itertools

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from shared.communities import SEEDS

# known issue, fix after migration: 20 equal-count bins (bin choice not examined)
N_BINS = 20

# Pre-specified smooth deterrence candidates (docs/stage30_redesign.md §2.4):
# four monotone non-increasing forms plus one non-monotone spline on the identical basis
# so 5-fold family CV measures the exact out-of-sample cost of monotonicity.
SMOOTH_FORMS = ("exp", "power", "exp_power", "monotone_spline", "spline_free")
MONOTONE_FORMS = ("exp", "power", "exp_power", "monotone_spline")
SPLINE_DEGREE = 2
SPLINE_QUANTILES = (0.2, 0.4, 0.6, 0.8)


def deterrence(A, k, D):
    """Binned f(d) over unordered pairs i<j; returns f per pair matrix and bin table.

    A: n x n weights; k: strengths (callers pass A.sum(axis=1)); D: n x n distances (km,
    shared.geo.distances_km). Bins: N_BINS quantile bins of the pair distances (duplicate
    edges merged). Returns F (n x n, f of each pair's bin, zero diagonal) and a table
    d_lo, d_hi, f, pairs. Old src/13_city_spatial_null.py deterrence (unchanged)."""
    # known issue, fix after migration: one decay curve for all families; the null built
    # from it, k_i k_j f(d_ij), is singly constrained (bin totals only, not strengths)
    iu = np.triu_indices(len(k), 1)
    d, a, kk = D[iu], A[iu], np.outer(k, k)[iu]
    edges = np.unique(np.quantile(d, np.linspace(0, 1, N_BINS + 1)))
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
    f_bin = np.array([a[b == i].sum() / kk[b == i].sum() for i in range(len(edges) - 1)])
    F = np.zeros_like(A)
    F[iu] = f_bin[b]
    F = F + F.T
    table = pd.DataFrame({"d_lo": edges[:-1], "d_hi": edges[1:], "f": f_bin,
                          "pairs": np.bincount(b, minlength=len(edges) - 1)})
    return F, table


def _build_layers(Bmat):
    """Positive and negative igraph layers for two-layer signed CPM."""
    n = len(Bmat)
    iu = np.triu_indices(n, 1)
    vals = Bmat[iu]
    gs = []
    for sign in (1, -1):
        m = vals * sign > 0
        g = ig.Graph(n=n, edges=list(zip(iu[0][m], iu[1][m])))
        g.es["weight"] = (vals[m] * sign).tolist()
        gs.append(g)
    return gs


def optimise(Bmat, seed, n_iterations: int = -1, _graphs=None):
    """Maximise sum_{i<j, same community} B_ij with Leiden (two-layer CPM, resolution 0).
    Old src/13_city_spatial_null.py optimise (identical to it at n_iterations=2, the old
    leidenalg default). Project default -1 = until no change (KNOWN_ISSUES P14); callers
    pass it explicitly."""
    gs = _build_layers(Bmat) if _graphs is None else _graphs
    layers = [la.CPMVertexPartition(g, weights="weight", resolution_parameter=0) for g in gs]
    opt = la.Optimiser()
    opt.set_rng_seed(seed)
    opt.optimise_partition_multiplex(layers, layer_weights=[1, -1], n_iterations=n_iterations)
    return layers[0].membership


def balance(k, F, tol: float = 1e-10, max_iter: int = 10000,
            include_diagonal: bool = False, x0=None):
    """Symmetric damped Sinkhorn-Knopp scaling (Knight 2008; Knight, Ruiz & Uçar 2014):
    find x >= 0 such that P = (x x^T) * F satisfies sum_j P_ij = k_i for every i with
    k_i > 0 (and x_i = 0 when k_i = 0).

    include_diagonal=False (default, production): zeroes F's diagonal before scaling so
    self-pairs are excluded (S1).
    include_diagonal=True: keeps F's diagonal (used for the exact Newman-limit test where
    F == 1 everywhere gives x_i = k_i / sqrt(2m) and P = k k^T / 2m).

    Returns (x, info) where info = dict(iters, max_row_err, converged, n_zero_k).
    """
    k = np.asarray(k, dtype=float)
    n = len(k)
    Fm = np.array(F, dtype=float, copy=True)
    if not include_diagonal:
        np.fill_diagonal(Fm, 0.0)
    ok = k > 0
    x = np.zeros(n, dtype=float)
    if not ok.any():
        return x, dict(iters=0, max_row_err=0.0, converged=True, n_zero_k=int(n))
    ko = k[ok]
    Fo = Fm[np.ix_(ok, ok)]
    if x0 is not None:
        xo = np.asarray(x0, dtype=float)[ok].copy()
        xo = np.where(xo > 0, xo, ko / np.sqrt(ko.sum()))
    else:
        xo = ko / np.sqrt(ko.sum())
    max_err = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        Fx = Fo @ xo
        # damped geometric-mean update avoids period-2 oscillation on symmetric matrices
        xo = np.sqrt(xo * ko / np.where(Fx > 0, Fx, 1.0))
        row_sum = xo * (Fo @ xo)
        max_err = float(np.max(np.abs(row_sum / ko - 1.0)))
        if max_err < tol:
            break
    x[ok] = xo
    return x, dict(iters=it, max_row_err=max_err, converged=bool(max_err < tol),
                   n_zero_k=int((~ok).sum()))


def _polish_poisson_mle(A, b, pos_bin, x_init, f_init, tol=1e-10):
    """L-BFGS-B polish on the concave Poisson log-likelihood in log-parameters.

    Used when alternating Sinkhorn-Knopp converges algebraically slowly on a Haberman (1974)
    boundary face (e.g. an outlier school whose entire strength equals its sole distance
    bin's total weight, so P* is unique and finite while individual log x_i -> +inf and
    log f_b -> -inf). Bounding log-parameters to [-50, 50] reaches machine-precision margins
    on P* in tens of quasi-Newton iterations while keeping P_ij = exp(eta_ij) exact.
    """
    n = len(A)
    k = A.sum(axis=1)
    ok = k > 0
    ok_idx = np.where(ok)[0]
    n_ok = len(ok_idx)
    node_map = np.full(n, -1, dtype=int)
    node_map[ok_idx] = np.arange(n_ok)

    iu = np.triu_indices(n, 1)
    a_w = A[iu]
    pos_idx = np.where(pos_bin)[0]
    b_map = np.full(len(pos_bin), -1, dtype=int)
    b_map[pos_idx] = np.arange(len(pos_idx))

    keep = ok[iu[0]] & ok[iu[1]] & pos_bin[b]
    i_u = node_map[iu[0][keep]]
    j_u = node_map[iu[1][keep]]
    b_u = b_map[b[keep]]
    a_u = a_w[keep]
    nb_p = len(pos_idx)

    # gauge-fix: pin median-initial-a node's log x to 0
    ref = int(np.argmin(np.abs(x_init[ok] / k[ok] - 1.0)))
    free_mask = np.ones(n_ok, dtype=bool)
    free_mask[ref] = False
    ref_lx = float(np.log(max(x_init[ok][ref], 1e-30)))

    lx0 = np.log(np.maximum(x_init[ok], 1e-30)) - ref_lx
    lf0 = np.log(np.maximum(f_init[pos_idx], 1e-30)) + 2.0 * ref_lx
    p0 = np.clip(np.r_[lx0[free_mask], lf0], -45.0, 45.0)
    bounds = [(-50.0, 50.0)] * len(p0)

    def nll_and_grad(params):
        lx = np.zeros(n_ok)
        lx[free_mask] = params[:n_ok - 1]
        lf = params[n_ok - 1:]
        eta = np.clip(lx[i_u] + lx[j_u] + lf[b_u], -100.0, 60.0)
        mu = np.exp(eta)
        nll = float(np.sum(mu - a_u * eta))
        diff = mu - a_u
        glx = np.zeros(n_ok)
        np.add.at(glx, i_u, diff)
        np.add.at(glx, j_u, diff)
        glf = np.bincount(b_u, weights=diff, minlength=nb_p)
        return nll, np.r_[glx[free_mask], glf]

    res = minimize(nll_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(ftol=0.0, gtol=1e-12, maxiter=5000, maxcor=20))
    lx = np.zeros(n_ok)
    lx[free_mask] = res.x[:n_ok - 1]
    lf = res.x[n_ok - 1:]
    # re-apply gauge: median(x_i / k_i) = 1 over k_i > 0
    log_a = lx - np.log(k[ok])
    shift = float(np.median(log_a))
    lx -= shift
    lf += 2.0 * shift

    x_out = np.zeros(n, dtype=float)
    x_out[ok] = np.exp(np.clip(lx, -100.0, 100.0))
    f_out = np.zeros(len(pos_bin), dtype=float)
    f_out[pos_idx] = np.exp(np.clip(lf, -100.0, 100.0))
    # compute P directly in log-space so boundary pairs exp(+40 - 40) stay exact without overflow
    P = np.zeros_like(A)
    eta = lx[i_u] + lx[j_u] + lf[b_u]
    P_vals = np.exp(np.clip(eta, -100.0, 60.0))
    P[iu[0][keep], iu[1][keep]] = P_vals
    P = P + P.T
    np.fill_diagonal(P, 0.0)
    return P, x_out, f_out, bool(np.any(np.abs(res.x) > 15.0)), int(res.nit)


def gravity_null(A, D, n_bins: int = N_BINS, constraint: str = "double",
                 tol: float = 1e-10, max_outer: int = 300, inner_steps: int = 10):
    """Gravity spatial null P on unordered school pairs i < j (zero diagonal, S1).

    constraint="single": Expert et al. (2011) P_ij = k_i k_j f(d_ij) via deterrence().
    constraint="double": Cazabet, Borgnat & Jensen (2017) degree-constrained gravity null
      P_ij = x_i x_j f(d_ij), alternating symmetric damped Sinkhorn-Knopp (x-step) and
      closed-form bin updates f_b = sum_b A_ij / sum_b (x_i x_j) (f-step) until both
      school strengths (sum_{j != i} P_ij = k_i) and distance-bin totals match observed A
      within tol. If alternating IPF hits slow algebraic convergence on a Haberman (1974)
      boundary face (e.g. an outlier school whose strength equals its bin's total weight),
      finishes via L-BFGS-B on the exact same concave Poisson log-likelihood so P* satisfies
      every margin to < tol and flags info["boundary_mle"] = True.
      Scale gauge: median(a_i) = 1 over k_i > 0, where a_i = x_i / k_i.

    Returns (P, table, x, a, info).
      table columns: d_lo, d_hi, f, pairs (plus obs_weight, exp_weight).
      a: balancing factors a_i = x_i / k_i (NaN for k_i = 0).
    """
    A = np.asarray(A, dtype=float)
    D = np.asarray(D, dtype=float)
    n = len(A)
    k = A.sum(axis=1)
    iu = np.triu_indices(n, 1)
    d, a_w = D[iu], A[iu]
    edges = np.unique(np.quantile(d, np.linspace(0, 1, n_bins + 1)))
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nb - 1)
    counts = np.bincount(b, minlength=nb)
    obs_bin = np.bincount(b, weights=a_w, minlength=nb)

    if constraint == "single":
        F, tab0 = deterrence(A, k, D) if n_bins == N_BINS else (None, None)
        if F is None:
            kk = np.outer(k, k)[iu]
            kk_bin = np.bincount(b, weights=kk, minlength=nb)
            f_bin = np.where(kk_bin > 0, obs_bin / np.where(kk_bin > 0, kk_bin, 1.0), 0.0)
            F = np.zeros_like(A)
            F[iu] = f_bin[b]
            F = F + F.T
            tab0 = pd.DataFrame({"d_lo": edges[:-1], "d_hi": edges[1:], "f": f_bin,
                                 "pairs": counts})
        P = np.outer(k, k) * F
        np.fill_diagonal(P, 0.0)
        exp_bin = np.bincount(b, weights=P[iu], minlength=nb)
        table = tab0.assign(obs_weight=obs_bin, exp_weight=exp_bin)
        ok = k > 0
        row_err = float(np.max(np.abs(P.sum(axis=1)[ok] / k[ok] - 1.0))) if ok.any() else 0.0
        a_fac = np.where(ok, 1.0, np.nan)
        info = dict(constraint="single", outer_iters=1, max_row_err=row_err,
                    max_bin_err=float(np.max(np.abs(exp_bin[obs_bin > 0] / obs_bin[obs_bin > 0] - 1.0))),
                    converged=True, boundary_mle=False, n_zero_k=int((~ok).sum()))
        return P, table, k.copy(), a_fac, info

    if constraint != "double":
        raise ValueError(f"constraint must be 'single' or 'double', not {constraint!r}")

    ok = k > 0
    x = np.where(ok, k / np.sqrt(k.sum()), 0.0)
    xx_bin = np.bincount(b, weights=np.outer(x, x)[iu], minlength=nb)
    f_bin = np.where(xx_bin > 0, obs_bin / np.where(xx_bin > 0, xx_bin, 1.0), 0.0)

    pos_bin = obs_bin > 0
    max_row_err = max_bin_err = np.inf
    outer = 0
    for outer in range(1, max_outer + 1):
        F = np.zeros_like(A)
        F[iu] = f_bin[b]
        F = F + F.T
        x, _ = balance(k, F, tol=tol * 0.1, max_iter=inner_steps, include_diagonal=False, x0=x)
        xx = np.outer(x, x)[iu]
        xx_bin = np.bincount(b, weights=xx, minlength=nb)
        f_bin = np.where(pos_bin & (xx_bin > 0), obs_bin / np.where(xx_bin > 0, xx_bin, 1.0), 0.0)
        a_tmp = x[ok] / k[ok]
        c = float(np.median(a_tmp))
        if c > 0 and np.isfinite(c):
            x[ok] /= c
            f_bin *= c * c
        F = np.zeros_like(A)
        F[iu] = f_bin[b]
        F = F + F.T
        P = np.outer(x, x) * F
        np.fill_diagonal(P, 0.0)
        max_row_err = float(np.max(np.abs(P.sum(axis=1)[ok] / k[ok] - 1.0))) if ok.any() else 0.0
        exp_bin = np.bincount(b, weights=P[iu], minlength=nb)
        max_bin_err = float(np.max(np.abs(exp_bin[pos_bin] / obs_bin[pos_bin] - 1.0)))
        if max_row_err < tol and max_bin_err < tol:
            break

    boundary_mle = False
    lbfgs_iters = 0
    if max_row_err >= tol or max_bin_err >= tol:
        P, x, f_bin, boundary_mle, lbfgs_iters = _polish_poisson_mle(A, b, pos_bin, x, f_bin, tol=tol)
        max_row_err = float(np.max(np.abs(P.sum(axis=1)[ok] / k[ok] - 1.0))) if ok.any() else 0.0
        exp_bin = np.bincount(b, weights=P[iu], minlength=nb)
        max_bin_err = float(np.max(np.abs(exp_bin[pos_bin] / obs_bin[pos_bin] - 1.0)))
        if boundary_mle and (max_row_err >= tol or max_bin_err >= tol):
            # Project onto the Haberman (1974) boundary face: pairs driven to 0 (P < 1e-7
            # with A == 0) are exact boundary zeros; on the remaining interior face,
            # alternating Sinkhorn-Knopp + bin updates converge geometrically to < tol.
            # Accept only if P_f agrees with the L-BFGS-B MLE and satisfies both margins.
            face = (P[iu] > 1e-7) | (a_w > 0)
            x_f = np.where(ok, k / np.sqrt(k.sum()), 0.0)
            xx_f = np.where(face, np.outer(x_f, x_f)[iu], 0.0)
            xx_bin = np.bincount(b, weights=xx_f, minlength=nb)
            f_f = np.where(pos_bin & (xx_bin > 0), obs_bin / np.where(xx_bin > 0, xx_bin, 1.0), 0.0)
            for _ in range(max_outer):
                F_f = np.zeros_like(A)
                F_f[iu] = np.where(face, f_f[b], 0.0)
                F_f = F_f + F_f.T
                x_f, _ = balance(k, F_f, tol=tol * 0.1, max_iter=inner_steps,
                                 include_diagonal=False, x0=x_f)
                xx_f = np.where(face, np.outer(x_f, x_f)[iu], 0.0)
                xx_bin = np.bincount(b, weights=xx_f, minlength=nb)
                f_f = np.where(pos_bin & (xx_bin > 0),
                               obs_bin / np.where(xx_bin > 0, xx_bin, 1.0), 0.0)
                c = float(np.median(x_f[ok] / k[ok]))
                if c > 0 and np.isfinite(c):
                    x_f[ok] /= c
                    f_f *= c * c
                F_f = np.zeros_like(A)
                F_f[iu] = np.where(face, f_f[b], 0.0)
                F_f = F_f + F_f.T
                P_f = np.outer(x_f, x_f) * F_f
                np.fill_diagonal(P_f, 0.0)
                r_e = float(np.max(np.abs(P_f.sum(axis=1)[ok] / k[ok] - 1.0)))
                eb = np.bincount(b, weights=P_f[iu], minlength=nb)
                b_e = float(np.max(np.abs(eb[pos_bin] / obs_bin[pos_bin] - 1.0)))
                if r_e < tol and b_e < tol and float(np.max(np.abs(P_f - P))) < 1e-3:
                    P, x, f_bin, max_row_err, max_bin_err, exp_bin = P_f, x_f, f_f, r_e, b_e, eb
                    break

    a_fac = np.where(ok, x / np.where(ok, k, 1.0), np.nan)
    table = pd.DataFrame({"d_lo": edges[:-1], "d_hi": edges[1:], "f": f_bin, "pairs": counts,
                          "obs_weight": obs_bin, "exp_weight": exp_bin})
    info = dict(constraint="double", outer_iters=outer, lbfgs_iters=lbfgs_iters,
                max_row_err=max_row_err, max_bin_err=max_bin_err,
                converged=bool(max_row_err < tol and max_bin_err < tol),
                boundary_mle=boundary_mle, n_zero_k=int((~ok).sum()))
    return P, table, x, a_fac, info


def q_of(Bmat, memb, m):
    """Off-diagonal Q_spa = (1/m) sum_{i<j, same community} B_ij (diagonal i = j excluded;
    KNOWN_ISSUES S1). Never compare numerically with igraph's Newman Q (which includes the
    diagonal)."""
    same = np.equal.outer(memb, memb)
    return float(np.triu(Bmat * same, 1).sum() / m)


def best_of_seeds(Bmat, m, out, label, n_iterations: int = -1, return_all: bool = False):
    """optimise() for every seed in SEEDS; appends one line (best off-diagonal Q_spa,
    communities per seed, mean pairwise ARI) to out and returns the best-Q partition (not
    renumbered; callers apply shared.communities.north_to_south). If return_all=True,
    returns (best, parts_array, best_idx)."""
    gs = _build_layers(Bmat)
    parts = [optimise(Bmat, s, n_iterations=n_iterations, _graphs=gs) for s in SEEDS]
    qs = np.array([q_of(Bmat, p, m) for p in parts])
    ncom = pd.Series([len(set(p)) for p in parts]).value_counts().sort_index()
    ari = np.mean([ig.compare_communities(parts[i], parts[j], method="adjusted_rand")
                   for i, j in itertools.combinations(range(len(parts)), 2)])
    out.append(f"  {label}: best off-diagonal Q_spa {qs.max():.4f}; communities per seed "
               f"{ncom.to_dict()}; stability ARI {ari:.3f}")
    idx = int(qs.argmax())
    if return_all:
        return parts[idx], np.asarray(parts, dtype=np.int32), idx
    return parts[idx]


# ---------------------------------------------------------------- smooth f(d) & joint beta (Step 2)
def spline_knots_for(d: np.ndarray, quantiles=SPLINE_QUANTILES) -> tuple[float, float, np.ndarray]:
    """Clamped boundary [0, d_max] and deduplicated interior knots from pair distances."""
    d = np.asarray(d, dtype=float)
    d_lo = 0.0
    d_hi = float(np.max(d))
    if d_hi <= d_lo:
        d_hi = 1.0
    qs = np.unique(np.quantile(d, quantiles))
    qs = qs[(qs > d_lo + 1e-9) & (qs < d_hi - 1e-9)]
    return d_lo, d_hi, qs


def ispline_basis(d: np.ndarray, d_lo: float, d_hi: float, interior_knots: np.ndarray,
                  degree: int = SPLINE_DEGREE) -> np.ndarray:
    """Ramsay (1988) I-spline basis matrix Phi(d) of shape (len(d), M) where
    I_m(d) = sum_{j=m}^{K-1} B_j(d) for clamped B-splines of `degree` on [d_lo, d_hi].

    Every column I_m(d) is C^(degree-1) smooth, non-decreasing from 0 at d_lo to 1 at d_hi.
    Hence log f(d) = -Phi(d) @ w is:
      - strictly monotone non-increasing everywhere on [d_lo, d_hi] iff w >= 0 (monotone_spline)
      - unconstrained smooth spline on the exact same basis if w in R^M (spline_free).
    """
    d_clip = np.clip(np.asarray(d, dtype=float), d_lo, d_hi)
    t = np.concatenate([
        np.full(degree + 1, d_lo, dtype=float),
        np.asarray(interior_knots, dtype=float),
        np.full(degree + 1, d_hi, dtype=float),
    ])
    B = BSpline.design_matrix(d_clip, t, degree).toarray()
    # Suffix sums from j = 1..K-1 give exact I-spline basis functions I_1..I_{K-1}
    # (columns of B sum to 1 everywhere, so I_m(d_lo)=0 and I_m(d_hi)=1).
    Phi = np.cumsum(B[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return Phi


def _log_f_and_jac(form: str, d: np.ndarray, theta: np.ndarray, phi=None):
    """Evaluate log f_0(d; theta) (pinned to 0 at d=0) and its Jacobian w.r.t. theta."""
    if form == "exp":
        alpha = theta[0]
        return -alpha * d, (-d)[:, None]
    if form == "power":
        gamma, u = theta[0], theta[1]
        d0 = np.exp(u)
        z = d / d0
        log1p = np.log1p(z)
        lf = -gamma * log1p
        jac = np.column_stack([-log1p, gamma * (d / (d + d0))])
        return lf, jac
    if form == "exp_power":
        gamma, u, alpha = theta[0], theta[1], theta[2]
        d0 = np.exp(u)
        z = d / d0
        log1p = np.log1p(z)
        lf = -gamma * log1p - alpha * d
        jac = np.column_stack([-log1p, gamma * (d / (d + d0)), -d])
        return lf, jac
    if form in ("monotone_spline", "spline_free"):
        lf = -(phi @ theta)
        return lf, -phi
    raise ValueError(f"unknown smooth form {form!r}")


def eval_smooth_f(d: np.ndarray, fit_info: dict) -> np.ndarray:
    """Evaluate gauge-normalized smooth f(d) = f_scale * exp(log f_0(d; theta)) at distances d."""
    d_arr = np.asarray(d, dtype=float)
    shape = d_arr.shape
    d_flat = d_arr.ravel()
    form = fit_info["form"]
    theta = np.asarray(fit_info["theta"], dtype=float)
    phi = None
    if form in ("monotone_spline", "spline_free"):
        phi = ispline_basis(d_flat, fit_info["d_lo"], fit_info["d_hi"],
                            fit_info["interior_knots"], fit_info.get("degree", SPLINE_DEGREE))
    lf, _ = _log_f_and_jac(form, d_flat, theta, phi=phi)
    vals = float(fit_info["f_scale"]) * np.exp(np.clip(lf, -80.0, 80.0))
    return vals.reshape(shape)


def _theta_spec(form: str, n_basis: int = 0):
    """Initializations (list for multi-start) and box bounds for theta."""
    if form == "exp":
        return [np.array([0.3])], [(0.0, 20.0)]
    if form == "power":
        u_lo, u_hi = float(np.log(0.05)), float(np.log(50.0))
        starts = [np.array([1.5, np.log(0.25)]),
                  np.array([1.5, np.log(1.0)]),
                  np.array([1.5, np.log(4.0)])]
        return starts, [(0.0, 20.0), (u_lo, u_hi)]
    if form == "exp_power":
        u_lo, u_hi = float(np.log(0.05)), float(np.log(50.0))
        starts = [np.array([1.0, np.log(0.25), 0.1]),
                  np.array([1.0, np.log(1.0), 0.1]),
                  np.array([1.0, np.log(4.0), 0.1])]
        return starts, [(0.0, 20.0), (u_lo, u_hi), (0.0, 20.0)]
    if form == "monotone_spline":
        return [np.full(n_basis, 0.5)], [(0.0, 30.0)] * n_basis
    if form == "spline_free":
        return [np.full(n_basis, 0.5)], [(-30.0, 30.0)] * n_basis
    raise ValueError(f"unknown smooth form {form!r}")


def fit_smooth_gravity(A, D, form: str = "monotone_spline", comuna=None,
                       include_beta: bool = False, pair_mask=None,
                       knots_spec=None, init_params=None, tol: float = 1e-9):
    """Doubly constrained smooth Poisson gravity model on unordered pairs i < j (zero diagonal):

        log mu_ij = log x_i + log x_j + log f(d_ij; theta) + beta * 1[comuna_i != comuna_j]

    Fitted by L-BFGS-B with exact analytical gradients on the scaled Poisson NLL
    (1 / m_eff) * sum_e (mu_e - A_e * eta_e). Because log f_0(0; theta) = 0 for every form,
    all school fixed effects log x_i (for k_i > 0) are strictly identifiable with no gauge
    degeneracy during optimization. After fitting, gauge is normalized to median(x_i / k_i) = 1
    over k_i > 0 and stored in info["f_scale"].

    Parameters
    ----------
    A : (n, n) symmetric zero-diagonal co-listing weight matrix
    D : (n, n) symmetric distance matrix (km)
    form : one of SMOOTH_FORMS
    comuna : length-n array of comuna codes (required if include_beta=True)
    include_beta : if True, estimate joint cross-comuna border parameter beta
    pair_mask : optional boolean mask over upper-triangle pairs i < j (for common-support fits)
    knots_spec : optional (d_lo, d_hi, interior_knots) to fix spline knots across folds/draws
    init_params : optional dict(lx_full, theta, beta) for warm-starting bootstrap/CV draws

    Returns (P, F, x, a_fac, info).
    """
    A = np.asarray(A, dtype=float)
    D = np.asarray(D, dtype=float)
    n = len(A)
    iu = np.triu_indices(n, 1)
    a_all = A[iu]
    d_all = D[iu]

    if pair_mask is not None:
        pm = np.asarray(pair_mask, dtype=bool)
        A_eff = np.zeros_like(A)
        A_eff[iu[0][pm], iu[1][pm]] = a_all[pm]
        A_eff = A_eff + A_eff.T
    else:
        pm = np.ones(len(a_all), dtype=bool)
        A_eff = A

    k = A_eff.sum(axis=1)
    ok = k > 0
    ok_idx = np.where(ok)[0]
    n_ok = len(ok_idx)
    if n_ok < 2 or float(k.sum()) <= 0:
        raise ValueError("insufficient active schools/weight for smooth gravity fit")
    node_map = np.full(n, -1, dtype=int)
    node_map[ok_idx] = np.arange(n_ok)

    keep = pm & ok[iu[0]] & ok[iu[1]]
    i_u = node_map[iu[0][keep]]
    j_u = node_map[iu[1][keep]]
    a_u = a_all[keep]
    d_u = d_all[keep]
    m_eff = float(a_u.sum())
    if m_eff <= 0:
        raise ValueError("zero active edge weight in smooth gravity fit")

    use_beta = False
    cross_u = None
    if include_beta:
        if comuna is None:
            raise ValueError("comuna array required when include_beta=True")
        com = np.asarray(comuna)
        cross_all = (com[:, None] != com[None, :])[iu]
        cross_u = cross_all[keep].astype(float)
        # beta is identified only if both within and cross pairs exist on the active support
        n_cross_w = float(a_u[cross_u > 0.5].sum())
        n_within_w = float(a_u[cross_u < 0.5].sum())
        if n_cross_w > 0 and n_within_w > 0:
            use_beta = True

    d_lo = d_hi = 0.0
    interior_knots = np.array([], dtype=float)
    phi_u = None
    n_basis = 0
    if form in ("monotone_spline", "spline_free"):
        if knots_spec is None:
            d_lo, d_hi, interior_knots = spline_knots_for(d_u)
        else:
            d_lo, d_hi, interior_knots = knots_spec
        phi_u = ispline_basis(d_u, d_lo, d_hi, interior_knots, SPLINE_DEGREE)
        n_basis = phi_u.shape[1]

    theta_starts, theta_bounds = _theta_spec(form, n_basis=n_basis)
    n_th = len(theta_bounds)

    # Default initial log x from Newman scale
    lx_default = np.log(np.maximum(k[ok] / np.sqrt(2.0 * m_eff), 1e-12))
    if init_params is not None and len(init_params["theta"]) == n_th:
        lx_ws = np.asarray(init_params["lx_full"], dtype=float)[ok]
        lx0 = np.where(np.isfinite(lx_ws), lx_ws, lx_default)
        th_starts = [np.clip(np.asarray(init_params["theta"], dtype=float),
                             [b[0] for b in theta_bounds], [b[1] for b in theta_bounds])]
        b0_init = float(init_params.get("beta", 0.0)) if np.isfinite(init_params.get("beta", 0.0)) else 0.0
    else:
        lx0 = lx_default
        th_starts = theta_starts
        b0_init = 0.0

    lx_bounds = [(-40.0, 40.0)] * n_ok
    bounds = lx_bounds + theta_bounds + ([(-20.0, 20.0)] if use_beta else [])

    def _make_obj(scale_div: float):
        def nll_and_grad(params):
            lx = params[:n_ok]
            th = params[n_ok:n_ok + n_th]
            lf, j_th = _log_f_and_jac(form, d_u, th, phi=phi_u)
            eta = lx[i_u] + lx[j_u] + lf
            if use_beta:
                beta = params[-1]
                eta = eta + beta * cross_u
            eta_c = np.clip(eta, -80.0, 60.0)
            mu = np.exp(eta_c)
            nll = float(np.sum(mu - a_u * eta_c)) / scale_div
            diff = (mu - a_u) / scale_div
            glx = np.zeros(n_ok, dtype=float)
            np.add.at(glx, i_u, diff)
            np.add.at(glx, j_u, diff)
            gth = j_th.T @ diff
            if use_beta:
                gb = float(np.dot(diff, cross_u))
                return nll, np.concatenate([glx, gth, [gb]])
            return nll, np.concatenate([glx, gth])
        return nll_and_grad

    obj_scaled = _make_obj(m_eff)
    best_res = None
    for th0 in th_starts:
        p0 = np.concatenate([lx0, th0, [b0_init]] if use_beta else [lx0, th0])
        res = minimize(obj_scaled, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(ftol=0.0, gtol=1e-13, maxiter=2000, maxcor=20))
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    # If small-k_i schools leave relative margin error >= tol under m_eff scaling, run an
    # unscaled L-BFGS-B polish directly on the raw Poisson NLL so |sum_j P_ij - k_i| < 1e-11.
    def _margin_errs(p_vec):
        lx_ = p_vec[:n_ok]
        th_ = p_vec[n_ok:n_ok + n_th]
        lf_, _ = _log_f_and_jac(form, d_u, th_, phi=phi_u)
        eta_ = lx_[i_u] + lx_[j_u] + lf_ + (p_vec[-1] * cross_u if use_beta else 0.0)
        mu_ = np.exp(np.clip(eta_, -80.0, 60.0))
        rs = np.zeros(n_ok, dtype=float)
        np.add.at(rs, i_u, mu_)
        np.add.at(rs, j_u, mu_)
        re = float(np.max(np.abs(rs / k[ok] - 1.0)))
        ce = (float(abs(mu_[cross_u > 0.5].sum() / a_u[cross_u > 0.5].sum() - 1.0))
              if use_beta else 0.0)
        return re, ce

    re0, ce0 = _margin_errs(best_res.x)
    total_nit = int(best_res.nit)
    params = best_res.x.copy()
    lx_fit = params[:n_ok].copy()
    theta = params[n_ok:n_ok + n_th].copy()
    beta = float(params[-1]) if use_beta else np.nan

    # Evaluate raw un-shifted log f on all pairs (using active knots)
    phi_all = (ispline_basis(d_all, d_lo, d_hi, interior_knots, SPLINE_DEGREE)
               if form in ("monotone_spline", "spline_free") else None)
    lf_all, _ = _log_f_and_jac(form, d_all, theta, phi=phi_all)

    # Exact Sinkhorn-Knopp (+ closed-form beta IPF) polish so row margins and cross-comuna
    # margin hit < tol (eliminating float64 line-search floor in L-BFGS-B).
    if re0 >= tol or ce0 >= tol:
        lf_u = lf_all[keep]
        x_p = np.exp(np.clip(lx_fit, -40.0, 40.0))
        ko = k[ok]
        obs_c = float(a_u[cross_u > 0.5].sum()) if use_beta else 0.0
        n_polish = 200 if use_beta else 1
        for _ in range(n_polish):
            K_ok = np.zeros((n_ok, n_ok), dtype=float)
            kv = np.exp(np.clip(lf_u + (beta * cross_u if use_beta else 0.0), -80.0, 60.0))
            K_ok[i_u, j_u] = kv
            K_ok = K_ok + K_ok.T
            x_p, binfo = balance(ko, K_ok, tol=tol * 0.1,
                                 max_iter=2000 if not use_beta else 25,
                                 include_diagonal=False, x0=x_p)
            if not use_beta:
                break
            exp_c = float(np.sum((x_p[i_u] * x_p[j_u] * kv)[cross_u > 0.5]))
            if exp_c > 0 and obs_c > 0:
                beta = float(np.clip(beta + np.log(obs_c / exp_c), -20.0, 20.0))
            kv2 = np.exp(np.clip(lf_u + beta * cross_u, -80.0, 60.0))
            mu2 = x_p[i_u] * x_p[j_u] * kv2
            rs2 = np.zeros(n_ok, dtype=float)
            np.add.at(rs2, i_u, mu2)
            np.add.at(rs2, j_u, mu2)
            re_p = float(np.max(np.abs(rs2 / ko - 1.0)))
            ce_p = float(abs(mu2[cross_u > 0.5].sum() / obs_c - 1.0))
            if re_p < tol and ce_p < tol:
                break
        lx_fit = np.log(np.maximum(x_p, 1e-300))

    # Check if any parameter is on a pathological bound (excluding active w=0 or alpha=0
    # or gamma=0 non-negativity constraints, which are valid boundary optima of monotone forms)
    n_on_bound = 0
    for val, (lo, hi) in zip(lx_fit, lx_bounds):
        if val <= lo + 1e-6 or val >= hi - 1e-6:
            n_on_bound += 1
    for idx_t, (val, (lo, hi)) in enumerate(zip(theta, theta_bounds)):
        is_monotone_zero = (lo == 0.0) and (val <= 1e-6)
        if (not is_monotone_zero and val <= lo + 1e-6) or val >= hi - 1e-6:
            n_on_bound += 1
    if use_beta and (beta <= -20.0 + 1e-6 or beta >= 20.0 - 1e-6):
        n_on_bound += 1

    # Gauge normalization: median(x_i / k_i) = 1 over active schools (k_i > 0)
    log_a = lx_fit - np.log(k[ok])
    shift = float(np.median(log_a))
    lx_norm = lx_fit - shift
    f_scale = float(np.exp(2.0 * shift))

    x_out = np.zeros(n, dtype=float)
    x_out[ok] = np.exp(np.clip(lx_norm, -80.0, 80.0))
    lx_full = np.full(n, np.nan, dtype=float)
    lx_full[ok] = lx_fit  # unshifted log x for warm-starting subsequent fits

    F = np.zeros_like(A)
    f_vals_all = f_scale * np.exp(np.clip(lf_all, -80.0, 80.0))
    F[iu] = f_vals_all
    F = F + F.T
    np.fill_diagonal(F, 0.0)

    # Build P on active support (exact in log-space)
    eta_u = lx_fit[i_u] + lx_fit[j_u] + lf_all[keep] + (beta * cross_u if use_beta else 0.0)
    P = np.zeros_like(A)
    P_u = np.exp(np.clip(eta_u, -80.0, 60.0))
    P[iu[0][keep], iu[1][keep]] = P_u
    P = P + P.T
    np.fill_diagonal(P, 0.0)

    row_sum = P.sum(axis=1)
    max_row_err = float(np.max(np.abs(row_sum[ok] / k[ok] - 1.0)))
    cross_err = 0.0
    if use_beta:
        obs_c = float(a_u[cross_u > 0.5].sum())
        exp_c = float(P_u[cross_u > 0.5].sum())
        cross_err = float(abs(exp_c / obs_c - 1.0))

    # Poisson deviance on active pairs: 2 * sum(a log(a / mu) - (a - mu))
    nz = a_u > 0
    dev = 2.0 * float(np.sum(np.where(nz, a_u * np.log(np.where(nz, a_u / np.maximum(P_u, 1e-300), 1.0)), 0.0)
                             - (a_u - P_u)))

    a_fac = np.where(ok, x_out / np.where(ok, k, 1.0), np.nan)
    info = dict(
        form=form,
        include_beta=bool(use_beta),
        beta=beta,
        exp_beta=float(np.exp(beta)) if np.isfinite(beta) else np.nan,
        theta=theta,
        f_scale=f_scale,
        d_lo=float(d_lo),
        d_hi=float(d_hi),
        interior_knots=interior_knots,
        degree=SPLINE_DEGREE,
        lx_full=lx_full,
        n_params=int(n_ok + n_th + (1 if use_beta else 0)),
        n_ok=int(n_ok),
        n_zero_k=int((~ok).sum()),
        n_pairs_active=int(keep.sum()),
        total_weight=m_eff,
        lbfgs_iters=int(total_nit),
        max_row_err=max_row_err,
        cross_err=cross_err,
        n_on_bound=int(n_on_bound),
        deviance=dev,
        converged=bool(max_row_err < tol and cross_err < tol),
    )
    return P, F, x_out, a_fac, info


def overlap_support(D, comuna, A=None):
    """Distance overlap range between within-comuna and cross-comuna school pairs.

    Returns dict with min/max and p05/p95 ranges for within and cross pairs,
    overlap [d_ov_lo, d_ov_hi], boolean pair_mask over triu_indices(n, 1), and
    pair/weight shares inside the overlap support.
    """
    D = np.asarray(D, dtype=float)
    com = np.asarray(comuna)
    n = len(com)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    cross = (com[:, None] != com[None, :])[iu]
    within = ~cross
    if not cross.any() or not within.any():
        return dict(applicable=False, pair_mask=np.zeros(len(d), dtype=bool))
    dw, dc = d[within], d[cross]
    d_ov_lo = float(max(dw.min(), dc.min()))
    d_ov_hi = float(min(dw.max(), dc.max()))
    d_ov_p05 = float(max(np.quantile(dw, 0.05), np.quantile(dc, 0.05)))
    d_ov_p95 = float(min(np.quantile(dw, 0.95), np.quantile(dc, 0.95)))
    pm = (d >= d_ov_lo) & (d <= d_ov_hi)
    out = dict(
        applicable=bool(d_ov_hi > d_ov_lo and pm.any()),
        within_min=float(dw.min()), within_max=float(dw.max()),
        within_p05=float(np.quantile(dw, 0.05)), within_p95=float(np.quantile(dw, 0.95)),
        cross_min=float(dc.min()), cross_max=float(dc.max()),
        cross_p05=float(np.quantile(dc, 0.05)), cross_p95=float(np.quantile(dc, 0.95)),
        d_ov_lo=d_ov_lo, d_ov_hi=d_ov_hi,
        d_ov_p05=d_ov_p05, d_ov_p95=d_ov_p95,
        pair_mask=pm,
        share_pairs_in_ov=float(pm.mean()),
        share_within_pairs_in_ov=float((pm & within).sum() / within.sum()),
        share_cross_pairs_in_ov=float((pm & cross).sum() / cross.sum()),
    )
    if A is not None:
        a = np.asarray(A, dtype=float)[iu]
        tot = float(a.sum())
        w_tot = float(a[within].sum())
        c_tot = float(a[cross].sum())
        out["share_weight_in_ov"] = float(a[pm].sum() / tot) if tot > 0 else np.nan
        out["share_within_weight_in_ov"] = float(a[pm & within].sum() / w_tot) if w_tot > 0 else np.nan
        out["share_cross_weight_in_ov"] = float(a[pm & cross].sum() / c_tot) if c_tot > 0 else np.nan
    return out


def project_from_incidence(B_csr, weights=None) -> np.ndarray:
    """Zero-diagonal co-listing weight matrix A = B^T diag(weights) B - diag."""
    if weights is None:
        M = (B_csr.T @ B_csr).toarray().astype(float)
    else:
        w = np.asarray(weights, dtype=float)
        M = (B_csr.T @ sparse.diags(w) @ B_csr).toarray().astype(float)
    np.fill_diagonal(M, 0.0)
    return M


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """2 * sum(y * log(y / mu) - (y - mu)); returns +inf if any y > 0 has mu <= 0."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if np.any((y > 0) & (mu <= 0)):
        return float(np.inf)
    nz = y > 0
    term = np.zeros_like(y)
    term[nz] = y[nz] * np.log(y[nz] / mu[nz])
    return 2.0 * float(np.sum(term - (y - mu)))


def cv_smooth_forms(B_csr, D, forms=SMOOTH_FORMS, n_folds: int = 5, seed: int = 202400,
                    include_binned: bool = True, clusters=None):
    """5-fold family-level cross-validation for f(d) candidates (docs/stage30_redesign.md §2.4).

    Fold unit (KNOWN_ISSUES S13): `clusters` = cluster id per row of B_csr (household ids
    from shared.households.household_ids) puts each household wholly in one fold (clusters
    split into `n_folds` near-equal groups); clusters=None splits applicants (rows), the
    pre-S13 rule, reproducing the old folds exactly.

    Splits all N families randomly into `n_folds` equal folds (fixed seed). For each fold:
      - Rebuilds A_train from the (n_folds - 1) training folds and A_test from the held-out fold.
      - Fits each candidate doubly constrained null on A_train.
      - Scales predicted pair expectations by the strictly out-of-sample fold-size ratio
        N_test / N_train.
      - Scores held-out Poisson deviance strictly on pairs (i < j) where BOTH schools have
        k_train > 0 (since schools absent from the training fold have x_i = 0); records the
        share of held-out weight excluded.

    Spline knots are fixed once from the network's school-pair distance matrix D (which does
    not depend on family folds). Returns DataFrame with one row per candidate form.
    """
    from shared.households import cluster_folds
    n_fam, n_sch = B_csr.shape
    rng = np.random.default_rng(seed)
    folds = cluster_folds(rng, n_fam, n_folds, clusters)

    iu = np.triu_indices(n_sch, 1)
    d_all = np.asarray(D, dtype=float)[iu]
    knots_spec = spline_knots_for(d_all)

    all_forms = list(forms) + (["binned_20"] if include_binned else [])
    dev_by_form = {f: [] for f in all_forms}
    zero_hits_by_form = {f: 0 for f in all_forms}
    excl_weights, tot_test_weights = [], []

    for f_idx in range(n_folds):
        test_idx = folds[f_idx]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
        scale = float(len(test_idx)) / float(len(train_idx))
        A_tr = project_from_incidence(B_csr[train_idx])
        A_te = project_from_incidence(B_csr[test_idx])
        k_tr = A_tr.sum(axis=1)
        ok_tr = k_tr > 0
        valid_pair = ok_tr[iu[0]] & ok_tr[iu[1]]
        y_te = A_te[iu]
        tot_w = float(y_te.sum())
        excl_w = float(y_te[~valid_pair].sum())
        excl_weights.append(excl_w)
        tot_test_weights.append(tot_w)
        y_val = y_te[valid_pair]

        for fm in forms:
            P_tr, _, _, _, info = fit_smooth_gravity(
                A_tr, D, form=fm, include_beta=False, knots_spec=knots_spec)
            mu_pred = (P_tr[iu][valid_pair]) * scale
            dev_by_form[fm].append(poisson_deviance(y_val, mu_pred))
            zero_hits_by_form[fm] += int(np.sum((y_val > 0) & (mu_pred <= 0)))

        if include_binned:
            P_b, _, _, _, _ = gravity_null(A_tr, D, n_bins=N_BINS, constraint="double")
            mu_b = (P_b[iu][valid_pair]) * scale
            dev_by_form["binned_20"].append(poisson_deviance(y_val, mu_b))
            zero_hits_by_form["binned_20"] += int(np.sum((y_val > 0) & (mu_b <= 0)))

    excl_share = float(sum(excl_weights) / sum(tot_test_weights)) if sum(tot_test_weights) > 0 else 0.0
    valid_weight = float(sum(tot_test_weights) - sum(excl_weights))
    rows = []
    for fm in all_forms:
        ds = np.asarray(dev_by_form[fm], dtype=float)
        tot_dev = float(np.sum(ds)) if np.all(np.isfinite(ds)) else float(np.inf)
        rows.append(dict(
            form=fm,
            monotone=(fm in MONOTONE_FORMS),
            cv_deviance_total=tot_dev,
            cv_deviance_per_weight=tot_dev / valid_weight if np.isfinite(tot_dev) and valid_weight > 0 else np.inf,
            cv_fold_mean=float(np.mean(ds)) if np.all(np.isfinite(ds)) else np.inf,
            cv_fold_sd=float(np.std(ds, ddof=1)) if np.all(np.isfinite(ds)) and n_folds > 1 else np.nan,
            zero_pred_hits=int(zero_hits_by_form[fm]),
            excl_weight_share=excl_share,
            valid_weight=valid_weight,
        ))
    return pd.DataFrame(rows)


def bootstrap_family_beta(B_csr, D, comuna, form: str, n_boot: int = 400, seed: int = 202401,
                          pair_mask=None, knots_spec=None, init_params=None, clusters=None):
    """Cluster bootstrap for exp(beta) (resample clusters with replacement, all members
    together, rebuild A^(b) = B^T diag(w^(b)) B, refit x, f, beta). Returns dict with draw
    arrays and percentile 95% CIs.

    Resampling unit (KNOWN_ISSUES S13): `clusters` = cluster id per row of B_csr (household
    ids from shared.households.household_ids); clusters=None resamples applicants (rows),
    the pre-S13 rule, with the same RNG stream (old CIs reproduce exactly)."""
    from shared.households import resample_weights
    n_fam = B_csr.shape[0]
    # Keep only multi-school families for sparse matmul (mathematically identical to
    # resampling all N_fam families because singleton rows contribute 0 off-diagonally).
    list_len = np.asarray(B_csr.sum(axis=1)).ravel()
    has2 = list_len >= 2
    B2 = B_csr[has2].tocsr()
    idx2 = np.where(has2)[0]
    rng = np.random.default_rng(seed)

    betas = np.full(n_boot, np.nan, dtype=float)
    converged = np.zeros(n_boot, dtype=bool)
    for b in range(n_boot):
        w_all = resample_weights(rng, n_fam, clusters)
        w2 = w_all[idx2]
        A_b = project_from_incidence(B2, w2)
        try:
            _, _, _, _, info = fit_smooth_gravity(
                A_b, D, form=form, comuna=comuna, include_beta=True,
                pair_mask=pair_mask, knots_spec=knots_spec, init_params=init_params,
                tol=1e-7)
            betas[b] = info["beta"]
            converged[b] = info["converged"]
        except ValueError:
            continue

    ok = np.isfinite(betas) & converged
    eb = np.exp(betas[ok])
    return dict(
        n_boot=int(n_boot),
        n_valid=int(ok.sum()),
        betas=betas,
        beta_ci_lo=float(np.quantile(betas[ok], 0.025)) if ok.sum() >= 20 else np.nan,
        beta_ci_hi=float(np.quantile(betas[ok], 0.975)) if ok.sum() >= 20 else np.nan,
        exp_beta_ci_lo=float(np.quantile(eb, 0.025)) if ok.sum() >= 20 else np.nan,
        exp_beta_ci_hi=float(np.quantile(eb, 0.975)) if ok.sum() >= 20 else np.nan,
        beta_sd=float(np.std(betas[ok], ddof=1)) if ok.sum() >= 2 else np.nan,
        n_clusters=int(n_fam if clusters is None else np.max(clusters) + 1),
    )
