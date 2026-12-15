"""Home-based gravity null (stage 40): conditional Poisson sampling of family lists and the
maximum-likelihood fit of school attractiveness A and distance decay g.

Model. Family f keeps its list length k_f (city schools only; families listing one city
school are left out of the null). Its list is a random k_f-subset S of its candidate
schools with P(S) proportional to prod_{s in S} w_fs, w_fs = A_s * g_G(f)(d_fs):
conditional Poisson sampling (Chen, Dempster & Liu 1994), with exact inclusion
probabilities pi_fs = w_fs e_{k-1}(w_f without s) / e_k(w_f) (e = elementary symmetric
polynomials).
  A_s:  attractiveness per (stratum = grade, school), fitted so that the expected number
        of null families listing s equals the observed number; normalized to max 1 per
        stratum.
  g_G:  decay per distance bin and family group G, fitted so that the expected number of
        (family, school) listings per bin equals the observed number; normalized to max 1
        per group. Families with effective group -1 have no decay (w = A_s).
  H9:   single-bin families (whose candidate schools all fall in a single distance bin)
        have g_G(b)^k_f cancel identically from P(S); effective_groups() sets their
        effective group to -1 so the model is unchanged while removing Haberman boundary
        stalls. Any resulting g = 0 bin is a structural zero for multi-bin families.
  fit:  L-BFGS-B on the exact strictly convex conditional-Poisson negative log-likelihood
        (using inclusion_fast()), followed by fast-IPF polish until the largest relative
        margin error is < TOL.
Candidates of a family = schools listed by >= 1 null family of its grade.
Bins: N_BINS equal-count bins of the candidate distances of the families with a decay,
outer edges set to 0 and infinity (not the same rule as shared.spatial.deterrence).
"""

import warnings

import numpy as np
from scipy.optimize import minimize

N_BINS = 20
R_FAR = 5.0                 # km: home farther than this from every school (drop5km rule)
TOL, MAXIT = 1e-6, 20000
BOUND = 30.0                # box bound on active log A, log g relative to reference
LBFGS_MAXITER = 500
POLISH_MAXIT = 2000


# ---------------------------------------------------------------- strata, bins, groups
def strata_candidates(nivel, B, niveles):
    """Strata (grades, in ascending cod_nivel order) and candidate schools.

    nivel: cod_nivel of each null family; B: null families x schools (bool);
    niveles: the spec's cod_nivel values. Returns (stratum index per family, sorted
    niveles, cand) with cand[f, s] = school s is listed by >= 1 family of f's stratum."""
    lev = sorted(niveles)
    st = np.asarray([{nv: i for i, nv in enumerate(lev)}[v] for v in nivel], dtype=int)
    listed = np.zeros((len(lev), B.shape[1]), bool)
    for i in range(len(lev)):
        listed[i] = B[st == i].any(axis=0)
    return st, lev, listed[st]


def bin_edges(d, n_bins=N_BINS):
    """Equal-count bin edges of the distances d (1-D), duplicates merged, outer edges set
    to 0 and infinity."""
    edges = np.unique(np.quantile(d, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = 0.0, np.inf
    return edges


def bin_index(edges, D):
    """Bin of every distance in D (any shape): last edge <= d, clipped to the first and
    last bin."""
    return np.clip(np.searchsorted(edges, D, side="right") - 1, 0, len(edges) - 2)


def rung_groups(rung, located, prio):
    """(group per family, number of groups) for a rung. home0: no decay (all -1);
    home1: one decay for the located families (0), none for the others (-1);
    home_ses: decay by prioritario (0 / 1) for the located families, -1 for the others."""
    located = np.asarray(located, bool)
    if rung == "home0":
        return np.full(len(located), -1), 0
    if rung == "home1":
        return np.where(located, 0, -1), 1
    if rung == "home_ses":
        return np.where(located, np.asarray(prio), -1), 2
    raise ValueError(f"unknown rung {rung!r}")


def effective_groups(group, cand, binidx):
    """Exclude single-bin families from distance decay (KNOWN_ISSUES H9).

    When every candidate school of a family lies in a single distance bin, g_G(b)^k_f
    cancels identically from P(S). Assigning those families effective group -1 leaves the
    model exact while eliminating Haberman boundary stalls where single-bin families supply
    all observed listings in a bin.

    Returns (group_eff, single_bin): effective group array and boolean mask of single-bin
    families among those with group >= 0."""
    group = np.asarray(group, dtype=int)
    single_bin = np.zeros(len(group), dtype=bool)
    loc_idx = np.where(group >= 0)[0]
    if len(loc_idx):
        b_loc = binidx[loc_idx]
        c_loc = cand[loc_idx]
        b_min = np.where(c_loc, b_loc, np.iinfo(b_loc.dtype).max).min(axis=1)
        b_max = np.where(c_loc, b_loc, np.iinfo(b_loc.dtype).min).max(axis=1)
        single_bin[loc_idx] = b_min == b_max
    group_eff = np.where(single_bin, -1, group)
    return group_eff, single_bin


# ---------------------------------------------------------------- conditional Poisson
def esp_tables(w, K):
    """P[:, i, j] = e_j(w[:, :i]), S[:, i, j] = e_j(w[:, i:]) (elementary symmetric)."""
    F, N = w.shape
    P = np.zeros((F, N + 1, K + 1))
    S = np.zeros((F, N + 1, K + 1))
    P[:, :, 0] = 1
    S[:, :, 0] = 1
    for i in range(N):
        P[:, i + 1, 1:] = P[:, i, 1:] + w[:, i, None] * P[:, i, :-1]
    for i in range(N - 1, -1, -1):
        S[:, i, 1:] = S[:, i + 1, 1:] + w[:, i, None] * S[:, i + 1, :-1]
    return P, S


def _norm(w):
    """Rows scaled to max 1 (P(S) is unchanged by scaling a family's weights)."""
    return w / w.max(axis=1, keepdims=True)


def inclusion(w, k):
    """Slow reference computation of exact inclusion probabilities pi_fs of conditional
    Poisson sampling (kept for tests and verification; fit() calls inclusion_fast())."""
    w = _norm(w)
    F, N = w.shape
    K = int(k.max())
    P, S = esp_tables(w, K)
    ar = np.arange(F)
    ek = P[ar, N, k]
    assert (ek > 0).all() and np.isfinite(ek).all()
    excl = np.zeros((F, N))
    cols = np.arange(1, N + 1)[None, :]
    for a in range(K):
        b = k - 1 - a
        ok = b >= 0
        excl += P[:, :N, a] * S[ar[:, None], cols, np.maximum(b, 0)[:, None]] * ok[:, None]
    pi = w * excl / ek[:, None]
    assert np.allclose(pi.sum(axis=1), k, rtol=1e-9, atol=1e-9)
    return pi


def inclusion_fast(w, k, return_log_ek=False):
    """Exact Chen-Dempster-Liu conditional Poisson inclusion probabilities pi_fs,
    mathematically identical to inclusion() but grouped by list length k_f with a
    streaming backward suffix pass (no 3D S tensor, zero subtraction cancellation).

    When return_log_ek=True, also returns log e_{k_f}(w_f) for the log-likelihood."""
    F, N = w.shape
    w_max = w.max(axis=1, keepdims=True)
    wn = w / np.where(w_max > 0, w_max, 1.0)
    pi = np.zeros((F, N), dtype=np.float64)
    log_ek = np.empty(F, dtype=np.float64) if return_log_ek else None

    for kv in np.unique(k):
        kv = int(kv)
        idx = np.where(k == kv)[0]
        wk = wn[idx]
        fk = len(idx)

        if kv == 1:
            ek = wk.sum(axis=1)
            pi[idx] = wk / np.where(ek[:, None] > 0, ek[:, None], 1.0)
            if return_log_ek:
                log_ek[idx] = np.where(ek > 0,
                                       np.log(np.where(ek > 0, ek, 1.0)) + np.log(w_max[idx, 0]),
                                       -np.inf)
            else:
                assert (ek > 0).all() and np.isfinite(ek).all()
            continue

        if kv == 2:
            # exact prefix + suffix sums (no subtraction -> zero cancellation)
            pref = np.zeros((fk, N), dtype=np.float64)
            np.cumsum(wk[:, :-1], axis=1, out=pref[:, 1:])
            suff = np.zeros((fk, N), dtype=np.float64)
            suff[:, :-1] = np.cumsum(wk[:, :0:-1], axis=1)[:, ::-1]
            num = wk * (pref + suff)
            ek = 0.5 * num.sum(axis=1)
            pi[idx] = num / np.where(ek[:, None] > 0, ek[:, None], 1.0)
            if return_log_ek:
                log_ek[idx] = np.where(ek > 0,
                                       np.log(np.where(ek > 0, ek, 1.0)) + 2.0 * np.log(w_max[idx, 0]),
                                       -np.inf)
            else:
                assert (ek > 0).all() and np.isfinite(ek).all()
            continue

        # kv >= 3: forward P of shape (fk, N, kv) [degrees 0..kv-1], scalar ek
        P = np.zeros((fk, N, kv), dtype=np.float64)
        p_cur = np.zeros((fk, kv), dtype=np.float64)
        p_cur[:, 0] = 1.0
        ek = np.zeros(fk, dtype=np.float64)
        for i in range(N):
            P[:, i, :] = p_cur
            wi = wk[:, i]
            ek += wi * p_cur[:, kv - 1]
            p_cur[:, 1:] += wi[:, None] * p_cur[:, :-1]

        # streaming backward pass: single (fk, kv) buffer s_cur [degrees 0..kv-1]
        excl = np.empty((fk, N), dtype=np.float64)
        s_cur = np.zeros((fk, kv), dtype=np.float64)
        s_cur[:, 0] = 1.0
        for i in range(N - 1, -1, -1):
            excl[:, i] = np.einsum("ij,ij->i", P[:, i, :], s_cur[:, ::-1])
            s_cur[:, 1:] += wk[:, i, None] * s_cur[:, :-1]

        pi[idx] = wk * excl / np.where(ek[:, None] > 0, ek[:, None], 1.0)
        if return_log_ek:
            log_ek[idx] = np.where(ek > 0,
                                   np.log(np.where(ek > 0, ek, 1.0)) + kv * np.log(w_max[idx, 0]),
                                   -np.inf)
        else:
            assert (ek > 0).all() and np.isfinite(ek).all()

    if return_log_ek:
        return pi, log_ek
    assert np.allclose(pi.sum(axis=1), k, rtol=1e-9, atol=1e-9)
    return pi


def sample_M(w, k, n, rng, iu, batch=50):
    """n null networks; returns co-listing per pair (n x pairs, int32) and the mean number
    of families listing each school. Sequential conditional Poisson draw, school columns in
    order, one rng.random((nb, F)) per column, batches of `batch` networks."""
    w = _norm(w)
    F, N = w.shape
    K = int(k.max())
    _, S = esp_tables(w, K)
    ar = np.arange(F)[None, :]
    out = np.empty((n, len(iu[0])), np.int32)
    deg = np.zeros(N)
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        r = np.tile(k, (nb, 1))
        Bs = np.zeros((nb, F, N), np.float32)
        for i in range(N):
            num = w[:, i][None, :] * S[ar, i + 1, np.maximum(r - 1, 0)]
            den = S[ar, i, r]
            p = np.where(r > 0, num / np.where(den > 0, den, 1), 0.0)
            inc = rng.random((nb, F)) < p
            Bs[:, :, i] = inc
            r = r - inc
        assert (r == 0).all(), "a sampled list has the wrong length"
        M = np.transpose(Bs, (0, 2, 1)) @ Bs
        out[b0:b0 + nb] = M[:, iu[0], iu[1]]
        deg += Bs.sum(axis=(0, 1))
    return out, deg / n


# ---------------------------------------------------------------- fit
def weights(A, g, st, group_eff, binidx, cand):
    """w_fs = A[stratum f, s] * g[group_eff f, bin fs] * cand_fs (g = 1 for group_eff -1).
    Takes the effective group explicitly (no silent single-bin recomputation)."""
    dec = np.ones(binidx.shape)
    loc = group_eff >= 0
    if loc.any():
        dec[loc] = g[group_eff[loc][:, None], binidx[loc]]
    return A[st] * dec * cand


def _norm_A(A):
    """Normalize A to max 1 within each stratum."""
    A = A.copy()
    for r in range(A.shape[0]):
        m = A[r].max()
        if m > 0:
            A[r] /= m
    return A


def _norm_g(g):
    """Normalize g to max 1 within each family group."""
    g = g.copy()
    for G in range(g.shape[0]):
        m = g[G].max()
        if m > 0:
            g[G] /= m
    return g


def _margins_and_err(pi, st, obs_s, g_masks, g_bins, obs_gb, n_st, N, n_groups, n_bins):
    exp_s = np.zeros((n_st, N))
    np.add.at(exp_s, st, pi)
    e1 = float(np.max(np.abs(exp_s - obs_s)[obs_s > 0] / obs_s[obs_s > 0]))
    exp_gb = np.zeros((n_groups, n_bins))
    e2 = 0.0
    if n_groups:
        for G in range(n_groups):
            if g_masks[G].any():
                exp_gb[G] = np.bincount(g_bins[G], weights=pi[g_masks[G]].ravel(),
                                        minlength=n_bins)
        if (obs_gb > 0).any():
            e2 = float(np.max(np.abs(exp_gb - obs_gb)[obs_gb > 0] / obs_gb[obs_gb > 0]))
    return exp_s, exp_gb, max(e1, e2)


def fit(B, k, cand, st, group, binidx, n_groups, n_bins, tol=TOL, maxit=POLISH_MAXIT,
        bound=BOUND):
    """Exact conditional-Poisson MLE of A (per stratum x school) and g (per group x bin).

    Applies H9 single-bin exclusion via effective_groups(), solves the strictly convex
    scaled negative log-likelihood via L-BFGS-B, then applies fast-IPF polish until the
    largest relative margin error is < tol.

    Returns dict: A, g, w, pi, obs_s, exp_s, obs_gb, exp_gb, lbfgs_iters, polish_iters,
    n_on_bound, err, converged, loc, group_eff, single_bin.
    Warns (does not stop) if err >= tol after polish."""
    n_st = int(st.max()) + 1
    N = B.shape[1]
    obs_s = np.zeros((n_st, N))
    np.add.at(obs_s, st, B)

    if n_groups:
        group_eff, single_bin = effective_groups(group, cand, binidx)
    else:
        group_eff = np.asarray(group, dtype=int)
        single_bin = np.zeros(len(group), dtype=bool)
    loc = group_eff >= 0

    g_masks = [group_eff == G for G in range(n_groups)]
    g_bins = [binidx[m].ravel() for m in g_masks]
    obs_gb = np.zeros((n_groups, n_bins))
    for G in range(n_groups):
        if g_masks[G].any():
            obs_gb[G] = np.bincount(binidx[g_masks[G]][B[g_masks[G]]], minlength=n_bins)

    # Parameter layout: active log A (one reference school = 0 per stratum) and
    # active log g (one reference bin = 0 per group)
    a_active = obs_s > 0
    a_free = a_active.copy()
    for r in range(n_st):
        if a_active[r].any():
            a_free[r, int(np.argmax(obs_s[r]))] = False
    g_active = obs_gb > 0
    g_free = g_active.copy()
    for G in range(n_groups):
        if g_active[G].any():
            g_free[G, int(np.argmax(obs_gb[G]))] = False

    n_a = int(a_free.sum())
    n_g = int(g_free.sum())
    obs_a_free = obs_s[a_free]
    obs_g_free = obs_gb[g_free]

    active_cand = cand & a_active[st]
    if n_groups and loc.any():
        dec_mask = np.ones(binidx.shape, dtype=bool)
        dec_mask[loc] = g_active[group_eff[loc][:, None], binidx[loc]]
        active_cand = active_cand & dec_mask

    scale = float(B.sum())

    def unpack(params):
        logA = np.zeros((n_st, N))
        if n_a:
            logA[a_free] = params[:n_a]
        logG = np.zeros((n_groups, n_bins))
        if n_g:
            logG[g_free] = params[n_a:]
        return logA, logG

    def nll_and_grad(params):
        logA, logG = unpack(params)
        eta = logA[st].copy()
        if n_groups and loc.any():
            eta[loc] += logG[group_eff[loc][:, None], binidx[loc]]
        eta_act = np.where(active_cand, eta, -np.inf)
        row_shift = eta_act.max(axis=1, keepdims=True)
        w_cur = np.where(active_cand, np.exp(eta_act - row_shift), 0.0)
        pi_cur, log_ek_shifted = inclusion_fast(w_cur, k, return_log_ek=True)
        if not np.all(np.isfinite(log_ek_shifted)):
            return 1e30, np.zeros_like(params)
        log_ek = log_ek_shifted + k * row_shift[:, 0]
        nll = float(log_ek.sum()
                    - (np.dot(obs_a_free, params[:n_a]) if n_a else 0.0)
                    - (np.dot(obs_g_free, params[n_a:]) if n_g else 0.0)) / scale
        exp_s = np.zeros((n_st, N))
        np.add.at(exp_s, st, pi_cur)
        grad_a = (exp_s - obs_s)[a_free] / scale if n_a else np.empty(0)
        if n_g:
            exp_gb = np.zeros((n_groups, n_bins))
            for G in range(n_groups):
                if g_masks[G].any():
                    exp_gb[G] = np.bincount(g_bins[G], weights=pi_cur[g_masks[G]].ravel(),
                                            minlength=n_bins)
            grad_g = (exp_gb - obs_gb)[g_free] / scale
            grad = np.r_[grad_a, grad_g]
        else:
            grad = grad_a
        return nll, grad

    if n_a + n_g > 0:
        p0 = np.zeros(n_a + n_g)
        bounds = [(-bound, bound)] * len(p0)
        res = minimize(nll_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(ftol=0.0, gtol=1e-12, maxiter=LBFGS_MAXITER, maxcor=25))
        lbfgs_iters = int(res.nit)
        n_on_bound = int((np.abs(res.x) >= bound - 1e-6).sum())
        logA, logG = unpack(res.x)
    else:
        lbfgs_iters, n_on_bound = 0, 0
        logA = np.zeros((n_st, N))
        logG = np.zeros((n_groups, n_bins))

    A = np.zeros((n_st, N))
    for r in range(n_st):
        if a_active[r].any():
            la = logA[r] - logA[r, a_active[r]].max()
            A[r] = np.where(a_active[r], np.exp(la), 0.0)
    A = _norm_A(A)

    g = np.zeros((n_groups, n_bins))
    for G in range(n_groups):
        if g_active[G].any():
            lg = logG[G] - logG[G, g_active[G]].max()
            g[G] = np.where(g_active[G], np.exp(lg), 0.0)
    g = _norm_g(g)

    # Phase 2: fast-IPF polish to guarantee strict relative margin convergence (< tol)
    w = weights(A, g, st, group_eff, binidx, cand)
    pi = inclusion_fast(w, k)
    exp_s, exp_gb, err = _margins_and_err(pi, st, obs_s, g_masks, g_bins, obs_gb,
                                          n_st, N, n_groups, n_bins)
    polish_iters = 0
    while err >= tol and polish_iters < maxit:
        polish_iters += 1
        A = np.where(obs_s > 0, A * obs_s / np.where(exp_s > 0, exp_s, 1.0), 0.0)
        A = _norm_A(A)
        if n_groups:
            pi = inclusion_fast(weights(A, g, st, group_eff, binidx, cand), k)
            exp_gb = np.zeros((n_groups, n_bins))
            for G in range(n_groups):
                if g_masks[G].any():
                    exp_gb[G] = np.bincount(g_bins[G], weights=pi[g_masks[G]].ravel(),
                                            minlength=n_bins)
            g = np.where(obs_gb > 0, g * obs_gb / np.where(exp_gb > 0, exp_gb, 1.0), 0.0)
            g = _norm_g(g)
        w = weights(A, g, st, group_eff, binidx, cand)
        pi = inclusion_fast(w, k)
        exp_s, exp_gb, err = _margins_and_err(pi, st, obs_s, g_masks, g_bins, obs_gb,
                                              n_st, N, n_groups, n_bins)

    assert ((w > 0).sum(axis=1) >= k).all()
    if err >= tol:
        warnings.warn(f"home-null fit did not reach tolerance after {lbfgs_iters} L-BFGS + "
                      f"{polish_iters} polish iterations: largest relative margin error "
                      f"{err:.2e} >= {tol:g}", RuntimeWarning, stacklevel=2)
    return dict(A=A, g=g, w=w, pi=pi, obs_s=obs_s, exp_s=exp_s, obs_gb=obs_gb, exp_gb=exp_gb,
                lbfgs_iters=lbfgs_iters, polish_iters=polish_iters, n_on_bound=n_on_bound,
                err=err, converged=err < tol, loc=loc, group_eff=group_eff,
                single_bin=single_bin)
