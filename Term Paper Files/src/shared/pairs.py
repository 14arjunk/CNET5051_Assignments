"""School-pair helpers for area-free type-market checks (stage 30; stage 40 reuses them
against the home null).

New (2026-12-13), not moved from the class repo. Definitions (docs/type_market_alternatives.md,
alternatives G and I, as pre-specified for stage 30 step 32):

  Pairs: unordered school pairs i < j of one grade network (all schools, rural included).
  Classes, from a binary school type c (copay): CC (both), CF (exactly one), FF (neither).
  Far-pair excess (I):    R_X(d) = sum_{i<j in X, D_ij in S(d)} A_ij / sum_{same pairs} P_ij,
                          for any null expectation P (P_ij for i < j).
  Co-assignment (G):      S_X(d) = share of the pairs i<j in X, D_ij in S(d), with
                          memb_i == memb_j (one partition).
  Distance sets S(d):     cumulative: D_ij >= d;  banded: d <= D_ij < d + width.
Sums over pairs, never ratios per pair (sparse cells: many pairs with A_ij = 0).
"""

import numpy as np
import pandas as pd

CLASSES = ["CC", "CF", "FF"]
# a cell is "sparse" below either count (pre-specified for stage 30 step 32)
MIN_PAIRS = 10
MIN_EXPECTED = 5.0


def upper(M):
    """Entries i < j of an n x n matrix, row-major (np.triu_indices order)."""
    return M[np.triu_indices(len(M), 1)]


def pair_classes(is_type) -> np.ndarray:
    """Class of every pair i < j (np.triu_indices order): 'CC', 'CF' or 'FF'.
    is_type: boolean array, one entry per school (True = copay)."""
    t = np.asarray(is_type, bool)
    iu = np.triu_indices(len(t), 1)
    n = t[iu[0]].astype(int) + t[iu[1]].astype(int)
    return np.array(["FF", "CF", "CC"])[n]


def newman_expected(k, tol: float = 1e-14, max_iter: int = 10_000) -> np.ndarray:
    """Strength-only null on the off-diagonal footing of the spatial nulls (KNOWN_ISSUES S1,
    S12): the zero-diagonal configuration expectation, as an n x n matrix (callers use
    pairs i < j only):

        P_ij = x_i x_j  for i != j,  P_ii = 0,  with  sum_{j != i} P_ij = k_i  for every i,

    so sum_{i<j} P_ij = m (k = row sums of A with zero diagonal, 2m = sum k). This is the
    doubly constrained spatial null with constant f(d), i.e. the spatial nulls with the
    distance term removed. It replaces the textbook Newman P_ij = k_i k_j / 2m, which puts
    sum_l k_l^2 / 4m of its mass on the diagonal: over pairs i < j that sums to
    m - sum k^2 / 4m (0.7-3.8% short of m in the 30 grade networks) and inflates obs/exp
    ratios (S12). A rescaled textbook form (k_i k_j / (2m - sum k^2 / 2m): total m, but row
    sums != k_i) was rejected: its class totals differ from this one by up to 4.6% in
    Antofagasta and Iquique. x solves x_i = k_i / (sum_l x_l - x_i) (damped fixed point, a
    few dozen iterations); needs 2 max k_i < 2m (no school with half the total strength)."""
    k = np.asarray(k, float)
    assert (k >= 0).all()
    two_m = k.sum()
    assert two_m > 0 and 2 * k.max() < two_m, "newman_expected: one school holds >= half of 2m"
    x = k / np.sqrt(two_m)
    for _ in range(max_iter):
        x_new = 0.5 * (x + k / (x.sum() - x))
        done = np.max(np.abs(x_new - x)) <= tol * np.max(x_new)
        x = x_new
        if done:
            break
    else:
        raise RuntimeError(f"newman_expected: no convergence in {max_iter} iterations")
    P = np.outer(x, x)
    np.fill_diagonal(P, 0.0)
    assert np.allclose(P.sum(axis=1), k, rtol=1e-9, atol=1e-9 * two_m), "row sums != k"
    return P


def f_from_table(table: pd.DataFrame, D) -> np.ndarray:
    """F_ij = f of the distance bin of pair (i, j), from a saved deterrence table
    (columns d_lo, d_hi, f; shared.spatial.deterrence). Same bin rule as deterrence():
    bin edges = d_lo of every bin plus the last d_hi; a pair goes to the last edge <= its
    distance, clipped to the first and last bin. Zero diagonal."""
    edges = np.r_[table.d_lo.to_numpy(), table.d_hi.to_numpy()[-1]]
    iu = np.triu_indices(len(D), 1)
    b = np.clip(np.searchsorted(edges, D[iu], side="right") - 1, 0, len(edges) - 2)
    F = np.zeros_like(D, dtype=float)
    F[iu] = table.f.to_numpy()[b]
    return F + F.T


def spatial_expected(k, F) -> np.ndarray:
    """Spatial null (Expert et al. 2011) P_ij = k_i k_j F_ij."""
    k = np.asarray(k, float)
    return np.outer(k, k) * F


def distance_sets(d_pairs, thresholds, kind: str, width: float = 2.0):
    """Yield (d, mask over pairs) for every threshold. kind: 'cumulative' (D >= d) or
    'banded' (d <= D < d + width)."""
    for d in thresholds:
        if kind == "cumulative":
            yield d, d_pairs >= d
        elif kind == "banded":
            yield d, (d_pairs >= d) & (d_pairs < d + width)
        else:
            raise ValueError(kind)


def far_pair_excess(A, P, D, classes, thresholds, kind="cumulative", width=2.0):
    """R_X(d) per class and threshold. A, P, D: n x n (pairs i < j used); classes from
    pair_classes(). Returns rows: class, d, pairs, observed, expected, value (NaN when the
    expected weight is 0), sparse (pairs < MIN_PAIRS or expected < MIN_EXPECTED)."""
    a, p, dd = upper(A), upper(P), upper(D)
    rows = []
    for d, inset in distance_sets(dd, thresholds, kind, width):
        for x in CLASSES:
            m = inset & (classes == x)
            o, e = float(a[m].sum()), float(p[m].sum())
            rows.append(dict(cls=x, d=float(d), pairs=int(m.sum()), observed=o, expected=e,
                             value=o / e if e > 0 else np.nan,
                             sparse=bool(m.sum() < MIN_PAIRS or e < MIN_EXPECTED)))
    return pd.DataFrame(rows)


def far_pair_coassignment(memb, D, classes, thresholds, kind="cumulative", width=2.0):
    """S_X(d): share of class-X pairs in the distance set that share a community, plus the
    contrasts CC-CF and CC-FF (value = difference of shares; pairs = CC pairs). Returns
    rows: class, d, pairs, observed (same-community pairs; NaN for contrasts), expected
    (NaN), value (NaN when no pairs), sparse (pairs < MIN_PAIRS; for a contrast, if either
    side is sparse)."""
    memb = np.asarray(memb)
    same = upper(np.equal.outer(memb, memb))
    dd = upper(D)
    rows = []
    for d, inset in distance_sets(dd, thresholds, kind, width):
        share, n = {}, {}
        for x in CLASSES:
            m = inset & (classes == x)
            n[x] = int(m.sum())
            s = int((m & same).sum())
            share[x] = s / n[x] if n[x] else np.nan
            rows.append(dict(cls=x, d=float(d), pairs=n[x], observed=float(s),
                             expected=np.nan, value=share[x], sparse=n[x] < MIN_PAIRS))
        for y in ("CF", "FF"):
            rows.append(dict(cls=f"CC-{y}", d=float(d), pairs=n["CC"], observed=np.nan,
                             expected=np.nan, value=share["CC"] - share[y],
                             sparse=min(n["CC"], n[y]) < MIN_PAIRS))
    return pd.DataFrame(rows)


def coassignment_matrix(seeds) -> np.ndarray:
    """Symmetric N x N co-assignment matrix C_ij = share of seeds placing schools i and j
    in the same community (diagonal = 1.0). seeds: integer array of shape (n_seeds, N)."""
    seeds = np.asarray(seeds)
    assert seeds.ndim == 2 and seeds.shape[0] >= 1, f"bad seeds shape {seeds.shape}"
    S, N = seeds.shape
    C = np.zeros((N, N), dtype=np.float64)
    for s in range(S):
        m = seeds[s]
        C += (m[:, None] == m[None, :])
    C /= float(S)
    return C


def far_pair_coassignment_matrix(C, D, classes, thresholds, kind="cumulative", width=2.0):
    """Seed-averaged S_X(d) from a co-assignment matrix C (entries in [0, 1]): mean C_ij
    over class-X pairs in the distance set (algebraically identical to averaging S_X(d)
    over all seed partitions), plus contrasts CC-CF and CC-FF."""
    c_up = upper(np.asarray(C, dtype=float))
    dd = upper(D)
    rows = []
    for d, inset in distance_sets(dd, thresholds, kind, width):
        share, n = {}, {}
        for x in CLASSES:
            m = inset & (classes == x)
            n[x] = int(m.sum())
            s = float(c_up[m].sum())
            share[x] = s / n[x] if n[x] else np.nan
            rows.append(dict(cls=x, d=float(d), pairs=n[x], observed=s,
                             expected=np.nan, value=share[x], sparse=n[x] < MIN_PAIRS))
        for y in ("CF", "FF"):
            rows.append(dict(cls=f"CC-{y}", d=float(d), pairs=n["CC"], observed=np.nan,
                             expected=np.nan, value=share["CC"] - share[y],
                             sparse=min(n["CC"], n[y]) < MIN_PAIRS))
    return pd.DataFrame(rows)
