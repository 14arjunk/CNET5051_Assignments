"""φ correlation, t-test and disparity filter on co-application networks.

Moved from the class repo (logic unchanged):
  phi_correlation, disparity_filter   old src/06_phi_backbone.py
  phi_matrix                          old src/14_city_shuffle_null.py

Candia, Encarnação & Pinheiro (2019), Eqs. (1)-(2). φ uses co-occurrence strengths:

    M_ij = co-occurrences of i and j            (edge weight, stage 10)
    M_i  = Σ_j M_ij                             (node co-occurrence strength)
    Z    = Σ_i M_i / 2                          (norm="candia", as printed in the paper)
    Z'   = Σ_i M_i = 2Z                         (norm="2z")

    φ_ij = (M_ij·Z − M_i·M_j) / sqrt(M_i·M_j·(Z−M_i)·(Z−M_j))

With "candia", φ = 0 sits at twice the configuration expectation M_i M_j / 2Z; with
"2z", φ = 0 sits at the configuration expectation (primary for the grade networks from
2026-12-09, old step 19). The defaults below are those of the old code ("candia"); pass
norm="2z" explicitly for the primary analysis.

t-test: t = φ·sqrt(D−2)/sqrt(1−φ²), D = max(M_i, M_j); two-sided p at D−2 dof.
"""

import numpy as np
import pandas as pd
from scipy import stats


def phi_correlation(edges: pd.DataFrame, norm: str = "candia") -> pd.DataFrame:
    """Add φ and the t-test to an edge table with columns rbd_i, rbd_j, weight.

    Returns a copy with columns phi, Mi, Mj, t, ttest_pass (two-sided p <= 0.05, φ > 0).

    norm="candia": Z = Σ M_i / 2 as printed in Candia et al. Eq. (1); φ = 0 then
    sits at twice the configuration expectation M_i M_j / 2Z.
    norm="2z": Z' = Σ M_i, so φ = 0 sits at the configuration expectation
    (primary for the grade pipeline from 2026-12-09; see old step 19).
    """
    assert norm in ("candia", "2z")
    strength = (pd.concat([
        edges[["rbd_i", "weight"]].rename(columns={"rbd_i": "rbd"}),
        edges[["rbd_j", "weight"]].rename(columns={"rbd_j": "rbd"})])
        .groupby("rbd").weight.sum())
    Z = strength.sum() / 2.0 if norm == "candia" else strength.sum()
    Mi = edges.rbd_i.map(strength).to_numpy(float)
    Mj = edges.rbd_j.map(strength).to_numpy(float)
    Mij = edges.weight.to_numpy(float)

    denom = np.sqrt(Mi * Mj * (Z - Mi) * (Z - Mj))
    phi = np.where(denom > 0, (Mij * Z - Mi * Mj) / denom, np.nan)
    phi = np.clip(phi, -1.0, 1.0)

    D = np.maximum(Mi, Mj)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = phi * np.sqrt(D - 2) / np.sqrt(1 - phi ** 2)
    # two-sided p at D-2 dof (matches the 2.06 critical value the paper prints)
    p = 2 * stats.t.sf(np.abs(t), df=np.clip(D - 2, 1, None))

    out = edges.copy()
    out["phi"] = phi
    out["Mi"] = Mi.astype(int)
    out["Mj"] = Mj.astype(int)
    out["t"] = t
    # KNOWN ISSUE (docs/migration_notes.md section 6; kept unchanged during the move):
    # `& np.isfinite(t)` drops edges with φ = 1 (t = inf), which are the most significant
    # ones, instead of passing them. To be fixed after the move, against this baseline.
    out["ttest_pass"] = (phi > 0) & (p <= 0.05) & np.isfinite(t)
    return out


def disparity_filter(edges: pd.DataFrame, weight="weight", alpha=0.05) -> pd.Series:
    """Serrano et al. (2009) disparity filter. An edge survives if it is
    significant from *either* endpoint's perspective. Undirected: use strength k
    (degree in the weighted sense) and normalized weight p_ij = w_ij / s_i.

    Returns a boolean Series aligned with edges.index (True = edge survives)."""
    strength = (pd.concat([
        edges[["rbd_i", weight]].rename(columns={"rbd_i": "rbd"}),
        edges[["rbd_j", weight]].rename(columns={"rbd_j": "rbd"})])
        .groupby("rbd")[weight].sum())
    degree = (pd.concat([edges.rbd_i, edges.rbd_j]).value_counts())

    def side(u, v):
        s = strength.loc[u].to_numpy(float)
        k = degree.loc[u].to_numpy(float)
        w = edges[weight].to_numpy(float)
        pij = np.divide(w, s, out=np.zeros_like(w), where=s > 0)
        # survival prob under null: (1-p)^(k-1); significant if < alpha
        alpha_ij = np.where(k > 1, (1 - pij) ** (k - 1), 1.0)
        return alpha_ij < alpha

    return pd.Series(side(edges.rbd_i, edges.rbd_j) | side(edges.rbd_j, edges.rbd_i),
                     index=edges.index)


def phi_matrix(M, norm="candia"):
    """Candia Eq. (1) on a whole co-occurrence matrix (same formula as phi_correlation).

    M: dense school x school array with zero diagonal (shared.nulls.comatrix).
    norm="2z" uses Z' = Σ M_i (zero at the configuration expectation).
    Returns the school x school φ array (diagonal and zero-strength rows not meaningful)."""
    assert norm in ("candia", "2z")
    s = M.sum(axis=1)
    Z = s.sum() / 2.0 if norm == "candia" else s.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (M * Z - np.outer(s, s)) / np.sqrt(np.outer(s, s) * np.outer(Z - s, Z - s))
    return np.clip(phi, -1.0, 1.0)


def ttest_pass_one_tailed(phi, t, Mi, Mj, alpha=0.05) -> np.ndarray:
    """One-tailed t-test on φ: φ > 0, upper-tail p <= alpha, and t finite.

    Old step 15's definition (moved from stage 20's one_tailed(), logic unchanged):
    D = max(M_i, M_j), p = P(T >= t) at D - 2 dof (clipped at 1).
    phi, t, Mi, Mj: aligned 1-D arrays or Series (an edge table's columns, e.g. the
    output of phi_correlation, with either normalisation).
    Returns a boolean array in the same order.

    KNOWN ISSUE, kept as in phi_correlation's ttest_pass: `& isfinite(t)` drops edges
    with φ = 1 (t = inf), the most significant ones, instead of passing them."""
    phi = np.asarray(phi, float)
    t = np.asarray(t, float)
    D = np.maximum(np.asarray(Mi), np.asarray(Mj)).astype(float)
    p1 = stats.t.sf(t, df=np.clip(D - 2, 1, None))
    return (phi > 0) & (p1 <= alpha) & np.isfinite(t)
