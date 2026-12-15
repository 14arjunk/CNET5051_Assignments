"""Candia's shuffle test (popularity null): curveball shuffle and its helpers.

Moved from the class repo (logic unchanged; the same seed gives the same random
sequence and the same null arrays):
  curveball, margins, check_margins, comatrix, p_upper, bh   old src/14_city_shuffle_null.py
  null_stratified                                            old src/15_city_grade_pipeline.py

Candia, Encarnação & Pinheiro (2019), p. 5: compare each observed φ_ij with φ̃_ij from
networks built by shuffling the families' choices while keeping each family's list
length and each school's number of families. The shuffle moves schools *between*
families (reordering ranks within a list would leave M = BᵀB unchanged). It is a
bipartite configuration model on B (families x schools), sampled with the curveball
algorithm (Strona et al. 2014):

  one trade = pick two families A, B at random;
              the schools both listed stay where they are;
              the schools only one of them listed are pooled, shuffled, and
              dealt back: A gets as many as it had, B the rest.

Shuffled families: those with >= 2 city schools (Candia; decided 2026-12-09).
Grade groups are stratified: families trade only with families applying to the same
grade, so each school keeps its popularity per grade.

Family lists come from shared.networks.family_lists(city_applications(...)), which
builds them exactly as old step 15 build() did (same families, same order).
"""

import random
import time
from collections import Counter

import numpy as np

from shared.phi import phi_matrix


# ---------------------------------------------------------------- the shuffle
def curveball(rows, n_trades, rng):
    """Run n_trades curveball trades on a copy of rows (list of sets of schools).

    rng is a random.Random. Returns the new list of sets; rows is not changed.
    """
    rows = [set(r) for r in rows]
    n = len(rows)
    for _ in range(n_trades):
        a = rng.randrange(n)
        b = rng.randrange(n - 1)
        b += b >= a                       # b != a, uniform over the others
        A, B = rows[a], rows[b]
        a_only, b_only = A - B, B - A
        if not a_only or not b_only:      # nothing to trade
            continue
        pool = list(a_only | b_only)
        rng.shuffle(pool)
        k = len(a_only)
        shared = A & B
        rows[a] = shared | set(pool[:k])
        rows[b] = shared | set(pool[k:])
    return rows


def margins(rows):
    """(list lengths, school counts): what the shuffle must hold fixed."""
    return [len(r) for r in rows], Counter(s for r in rows for s in r)


def check_margins(orig, new):
    """Assert that every family's list length and every school's count are unchanged."""
    lo, co = margins(orig)
    ln, cn = margins(new)
    assert lo == ln, "a family's list length changed"
    assert co == cn, "a school's number of families changed"


# ---------------------------------------------------------------- the test
def comatrix(rows, sidx):
    """M = BᵀB with zero diagonal, as a dense school x school array.
    sidx: rbd -> row index (node-table order)."""
    n = len(sidx)
    M = np.zeros((n, n))
    for r in rows:
        ix = [sidx[s] for s in r]
        M[np.ix_(ix, ix)] += 1
    np.fill_diagonal(M, 0)
    return M


def null_stratified(by_grade, sidx, ei, ej, n_shuffles, tpf, seed, norm="candia"):
    """Null φ̃ and null weights M̃ for the observed edges, shuffling within each grade.

    by_grade: [(cod_nivel, [set of rbd, ...]), ...] from shared.networks.family_lists.
    sidx: rbd -> index; ei, ej: index arrays of the observed edges.
    Each shuffle is a fresh curveball chain from the observed lists, tpf x (families)
    trades per grade, grades in by_grade order, one random.Random(seed) for the whole
    run; margins are asserted after every shuffle. For a single grade this is exactly
    old step 14's shuffle (same RNG sequence). The first k shuffles do not depend on
    n_shuffles. Default norm is the old code's ("candia"); the primary run uses "2z".

    Returns (phi, w): two n_shuffles x edges arrays.
    """
    rng = random.Random(seed)
    phi = np.empty((n_shuffles, len(ei)))
    w = np.empty((n_shuffles, len(ei)))
    t0 = time.time()
    for k in range(n_shuffles):
        rows = []
        for _, orig in by_grade:
            new = curveball(orig, tpf * len(orig), rng)
            check_margins(orig, new)
            rows += new
        M = comatrix(rows, sidx)
        phi[k] = phi_matrix(M, norm)[ei, ej]
        w[k] = M[ei, ej]
        if (k + 1) % 250 == 0:
            print(f"    seed {seed}: {k + 1}/{n_shuffles}, {time.time() - t0:.0f} s")
    assert np.isfinite(phi).all()
    return phi, w


def p_upper(phi_obs, phi_null):
    """(1 + #{φ̃ >= φ}) / (N + 1); 1e-12 tolerance so float ties count as >=."""
    n = phi_null.shape[0]
    return (1 + (phi_null >= phi_obs - 1e-12).sum(axis=0)) / (n + 1)


def bh(p, q=0.05):
    """Benjamini-Hochberg: True where rejected at FDR q."""
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    passed = np.zeros(len(p), bool)
    below = np.nonzero(ranked <= q)[0]
    if len(below):
        passed[order[:below.max() + 1]] = True
    return passed
