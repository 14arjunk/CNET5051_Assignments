"""School x school co-application networks for one city (one builder for every spec).

Merges the two former builders: step 10 (pooled networks) and step 15 build()
(grade networks), which implemented the same projection.

City network = schools whose directory comuna is one of the city's comunas
(shared/config.py CITIES). Each family's list is restricted to those schools, giving the bipartite network families x city schools,
projected to schools:
    B (families x schools, binary) -> M = B^T B
    M_ij = families who listed both i and j; diag(M) = families listing i (popularity).
"""

import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse

from shared.config import CITIES, SPECS, city_tag
from shared.paths import PROC_DATA, proc_dir

STAGE = "10_networks"


def _spec_rows(app: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Application rows of the spec's grades, continuity rows dropped unless the spec keeps them."""
    cfg = SPECS[spec]
    if cfg["niveles"] is not None:
        app = app[app.cod_nivel.isin(cfg["niveles"])]
    if not cfg["keep_continuity"]:
        app = app[app.agregada_por_continuidad == 0]
    return app


def city_schools(city: str, diryear: int) -> set:
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
    return set(att.loc[att.cod_comuna.isin(CITIES[city]["comunas"]), "rbd"])


def city_applications(city: str, year: int, diryear: int, spec: str) -> pd.DataFrame:
    """SAE application rows for the city's schools, filtered as the spec says."""
    app = pd.read_parquet(PROC_DATA / f"sae_{year}_applications.parquet")
    return _spec_rows(app[app.rbd.isin(city_schools(city, diryear))], spec)


def outside_listings(city: str, year: int, diryear: int, spec: str, top: int = 3):
    """Families listing >= 1 city school: how many of their listings (family-school pairs)
    go to schools outside the city, and to which comunas. Measures whether the city's
    comunas capture its families' choice sets."""
    app = _spec_rows(pd.read_parquet(PROC_DATA / f"sae_{year}_applications.parquet"), spec)
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    inside = city_schools(city, diryear)
    fam = set(app.loc[app.rbd.isin(inside), "mrun"])
    pairs = app[app.mrun.isin(fam)].drop_duplicates(["mrun", "rbd"])
    out = pairs[~pairs.rbd.isin(inside)]
    by_comuna = att.comuna.reindex(out.rbd).value_counts()
    return dict(families=len(fam), listings=len(pairs), outside=len(out),
                families_outside=int(out.mrun.nunique()),
                top=[(c, int(n)) for c, n in by_comuna.head(top).items()])


def project(g: pd.DataFrame, year: int, diryear: int):
    """Project application rows onto schools. Returns (edges, nodes, info)."""
    apl = pd.read_parquet(PROC_DATA / f"sae_{year}_applicants.parquet")
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
    pref = g.groupby(["mrun", "rbd"], as_index=False).preferencia_postulante.min()
    schools = np.sort(pref.rbd.unique())
    sidx = {r: i for i, r in enumerate(schools)}
    families = pref.mrun.unique()
    fidx = {m: i for i, m in enumerate(families)}
    B = sparse.csr_matrix((np.ones(len(pref)),
                           (pref.mrun.map(fidx).to_numpy(), pref.rbd.map(sidx).to_numpy())),
                          shape=(len(families), len(schools)))
    M = (B.T @ B).tocoo()
    mask = M.row < M.col
    edges = pd.DataFrame({"rbd_i": schools[M.row[mask]], "rbd_j": schools[M.col[mask]],
                          "weight": M.data[mask].astype(int)})
    # demand-side SES: number of prioritario families listing each school
    prio = apl.set_index("mrun").prioritario
    n_prio = pref.assign(p=pref.mrun.map(prio)).groupby("rbd").p.sum()
    nodes = (pd.DataFrame({"rbd": schools, "popularity": M.diagonal().astype(int),
                           "n_prio": n_prio.reindex(schools).to_numpy()})
             .merge(att[["rbd", "nombre", "lat", "lon", "dependencia", "ive",
                         "sep_share_prio"]], on="rbd", how="left"))
    list_len = np.asarray(B.sum(axis=1)).ravel()
    info = dict(families=len(families), singletons=int((list_len == 1).sum()),
                mean_len=float(list_len.mean()),
                prio_missing=int(pref.mrun.map(prio).isna().sum()))
    return edges, nodes, info


def family_lists(g: pd.DataFrame):
    """Each family's set of listed schools, by grade, for families listing >= 2 schools.
    Returns [(cod_nivel, [set of rbd, ...]), ...]; used by the shuffle null (stage 20)."""
    assert g.groupby("mrun").cod_nivel.nunique().max() == 1, "a family spans grades"
    out = []
    for nv in sorted(g.cod_nivel.unique()):
        lists = (g[g.cod_nivel == nv].drop_duplicates(["mrun", "rbd"])
                 .groupby("mrun").rbd.apply(set))
        out.append((nv, list(lists[lists.map(len) >= 2])))
    return out


def family_incidence(city: str, year: int, diryear: int, spec: str, rbds):
    """Binary sparse family x school incidence matrix B aligned to `rbds` (one row per
    unique family `mrun` in city_applications). Off-diagonal (B^T B) equals the stage-10
    co-application adjacency matrix A identically. Returns (B, families)."""
    g = city_applications(city, year, diryear, spec)
    pairs = g[["mrun", "rbd"]].drop_duplicates()
    rbds = np.asarray(rbds, dtype=np.int64)
    sidx = {int(r): i for i, r in enumerate(rbds)}
    assert set(pairs.rbd.astype(np.int64)) <= set(sidx), "application rbd missing from nodes"
    families = np.sort(pairs.mrun.unique())
    fidx = {int(m): i for i, m in enumerate(families)}
    rows = pairs.mrun.astype(np.int64).map(fidx).to_numpy()
    cols = pairs.rbd.astype(np.int64).map(sidx).to_numpy()
    B = sparse.csr_matrix((np.ones(len(pairs), dtype=np.float64), (rows, cols)),
                          shape=(len(families), len(rbds)))
    return B, families


def network_paths(city: str, year: int, spec: str):
    d = proc_dir(STAGE, city_tag(city, year))
    return d / f"{spec}_edges.parquet", d / f"{spec}_nodes.parquet"


def load_network(city: str, year: int, spec: str):
    """(edges, nodes) as written by src/10_networks/10_build_networks.py."""
    pe, pn = network_paths(city, year, spec)
    return pd.read_parquet(pe), pd.read_parquet(pn)


def load_graph(city: str, year: int, spec: str):
    """Weighted igraph Graph (weight = M_ij) and its node table, in node-table order."""
    edges, nodes = load_network(city, year, spec)
    idx = {r: i for i, r in enumerate(nodes.rbd)}
    g = ig.Graph(n=len(nodes), edges=list(zip(edges.rbd_i.map(idx), edges.rbd_j.map(idx))))
    g.es["weight"] = edges.weight.astype(float).tolist()
    return g, nodes


def school_flags(year: int, diryear: int, spec: str, rbds) -> pd.DataFrame:
    """School characteristics from data fields, for exact group labels:
    copay       = any course of the spec's grades with con_copago == 1 (SAE offer file);
    ee_gratuito = SEP free school (1 free, 0 not free, NaN missing);
    tp_3medio   = offers a technical-professional course (cod_ense >= 410) in 3° medio."""
    niveles = SPECS[spec]["niveles"]
    off = pd.read_parquet(PROC_DATA / f"sae_{year}_offer.parquet")
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    o = off[off.rbd.isin(rbds)]
    og = o if niveles is None else o[o.cod_nivel.isin(niveles)]
    copay = og.groupby("rbd").con_copago.max()
    tp = set(o[(o.cod_nivel == 11) & (o.cod_ense >= 410)].rbd)
    return pd.DataFrame({"rbd": rbds,
                         "copay": copay.reindex(rbds).to_numpy(),
                         "ee_gratuito": att.ee_gratuito.reindex(rbds).to_numpy(),
                         "tp_3medio": [r in tp for r in rbds]})
