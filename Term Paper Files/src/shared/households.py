"""Household clusters of SAE applicants, the resampling unit of stage 30's bootstrap and CV
folds (src/KNOWN_ISSUES.md S13).

A grade network's rows are applicants (`mrun`, one row per applicant in
`shared.networks.family_incidence`). Siblings listed by the same guardian have near-identical
lists, so they are not independent draws. Households are built from the SAE relations file
F1 (`F1_Relaciones_entre_postulantes_etapa_regular_<year>_*.csv`, regular stage, matching the
C1 applications used by the networks; codebook ER_Admisión_F1_PUBL_<year>):

    mrun_1, mrun_2  : the two related applicants (older, younger)
    mismo_nivel     : 1 if both apply to the same grade
    es_hermano      : 1 if the relation is a sibling relation (hermandad consanguínea)
    postula_en_bloque: 1 if the guardian applied as a block

A household cluster is a connected component of the `es_hermano = 1` links among the
applicants of ONE network (links to applicants outside the network are ignored);
applicants without such a link are singleton clusters.

Cluster ids are aligned to the family order of `family_incidence` (sorted unique mrun) and
numbered 0..n_clusters-1 in order of each cluster's first member, so that for an all-
singleton partition they equal arange(n_families). With that, `resample_weights` draws the
same random stream as the old applicant-level bootstrap (`rng.integers(0, n, size=n)`), and
the old CIs are reproduced exactly by passing `clusters=None` (or arange).

Family-level data: caches go to data/processed/30_spatial_null/<city>_<year>/ only.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from shared.config import city_tag
from shared.paths import proc_dir, raw_dir

STAGE = "30_spatial_null"
UNITS = ("household", "applicant")


@lru_cache(maxsize=4)
def sibling_links(year: int = 2024, sibling_only: bool = True) -> pd.DataFrame:
    """F1 relations (regular stage) as a DataFrame of int64 columns mrun_1, mrun_2 (+ flags).
    sibling_only=True keeps es_hermano == 1."""
    [path] = raw_dir("sae_applications", year).rglob("F1_Relaciones_entre_postulantes_*.csv")
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.lower().str.strip()
    need = {"mrun_1", "mrun_2", "mismo_nivel", "es_hermano", "postula_en_bloque"}
    assert need <= set(df.columns), f"F1 columns changed: {list(df.columns)}"
    assert df[["mrun_1", "mrun_2"]].notna().all().all(), "F1 has missing mrun"
    df = df.astype({c: np.int64 for c in need})
    if sibling_only:
        df = df[df.es_hermano == 1]
    return df.reset_index(drop=True)


def household_clusters(families, links: pd.DataFrame) -> np.ndarray:
    """Cluster id per family (aligned to `families`), from connected components of `links`
    (columns mrun_1, mrun_2) restricted to pairs with both applicants in `families`.
    Ids are 0..n_clusters-1, numbered by first appearance in `families` order."""
    families = np.asarray(families, dtype=np.int64)
    n = len(families)
    pos = pd.Series(np.arange(n), index=families)
    assert pos.index.is_unique, "duplicate family ids"
    a = pos.reindex(links.mrun_1.to_numpy()).to_numpy()
    b = pos.reindex(links.mrun_2.to_numpy()).to_numpy()
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok].astype(np.int64), b[ok].astype(np.int64)
    G = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    _, lab = connected_components(G, directed=False)
    # renumber by first appearance (deterministic; all singletons -> arange(n))
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[inv].astype(np.int64)


def cache_path(city: str, year: int, spec: str):
    return proc_dir(STAGE, city_tag(city, year)) / f"household_{spec}.parquet"


def household_ids(city: str, year: int, spec: str, families, unit: str = "household",
                  use_cache: bool = True) -> np.ndarray:
    """Resampling-cluster id per family for one grade network, aligned to `families`
    (the second return value of shared.networks.family_incidence).

    unit = "household": F1 sibling components (cached in data/processed/30_spatial_null/
           <city>_<year>/household_<spec>.parquet; the cache is checked against `families`);
    unit = "applicant": arange(n_families) (the pre-S13 behaviour)."""
    assert unit in UNITS, unit
    families = np.asarray(families, dtype=np.int64)
    if unit == "applicant":
        return np.arange(len(families), dtype=np.int64)
    p = cache_path(city, year, spec)
    if use_cache and p.exists():
        c = pd.read_parquet(p)
        if np.array_equal(c.mrun.to_numpy(dtype=np.int64), families):
            return c.cluster.to_numpy(dtype=np.int64)
    cl = household_clusters(families, sibling_links(year))
    if use_cache:
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"mrun": families, "cluster": cl}).to_parquet(p, index=False)
    return cl


def cluster_sizes(clusters) -> np.ndarray:
    """Members per cluster (index = cluster id)."""
    return np.bincount(np.asarray(clusters, dtype=np.int64))


def resample_weights(rng: np.random.Generator, n_families: int, clusters=None) -> np.ndarray:
    """Bootstrap multiplicity per family: draw n_clusters clusters with replacement and give
    every member of a cluster that cluster's count. clusters=None (or arange) is the
    applicant-level draw np.bincount(rng.integers(0, n, size=n)) with the same RNG stream."""
    if clusters is None:
        return np.bincount(rng.integers(0, n_families, size=n_families), minlength=n_families)
    clusters = np.asarray(clusters, dtype=np.int64)
    assert len(clusters) == n_families
    n_cl = int(clusters.max()) + 1 if n_families else 0
    cw = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
    return cw[clusters]


def cluster_folds(rng: np.random.Generator, n_families: int, n_folds: int, clusters=None):
    """CV folds (list of family-index arrays) that keep each cluster in one fold: permute
    the clusters, split them into n_folds near-equal groups (np.array_split), and list each
    fold's families in permuted-cluster order. clusters=None (or arange) gives exactly
    np.array_split(rng.permutation(n_families), n_folds), the pre-S13 folds."""
    if clusters is None:
        return np.array_split(rng.permutation(n_families), n_folds)
    clusters = np.asarray(clusters, dtype=np.int64)
    assert len(clusters) == n_families
    n_cl = int(clusters.max()) + 1
    perm = rng.permutation(n_cl)
    rank = np.empty(n_cl, dtype=np.int64)
    rank[perm] = np.arange(n_cl)
    order = np.lexsort((np.arange(n_families), rank[clusters]))   # by cluster rank, then index
    r_sorted = rank[clusters][order]
    bounds = [len(g) for g in np.array_split(np.arange(n_cl), n_folds)]
    edges = np.concatenate([[0], np.cumsum(bounds)])
    cut = np.searchsorted(r_sorted, edges)
    return [order[cut[i]:cut[i + 1]] for i in range(n_folds)]
