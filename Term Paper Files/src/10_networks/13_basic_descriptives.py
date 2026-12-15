"""Stage 10, step 13: basic descriptive statistics, per-school distributions, and raw
comuna agreement across all cities and specifications.

Produces three sets of descriptive (non-null-tested) outputs for SAE 2024:

  A. outputs/10_networks/basic_descriptives_<year>.{csv,txt}
     One row per city (5 cities) x spec (pooled, pooled_cortes, plus 6 grade specs):
       - schools, families, singletons, share_singletons, mean_list_len, total_weight,
         popularity_gini
       - edges, density, n_components, n_isolated, n_components_noniso, giant_share
       - degree (deg_mean, deg_median, deg_max) and strength (str_mean, str_median, str_max)
       - binary clustering: transitivity (global) and avg_local_clustering (degree >= 2)
       - assortativity: degree_assortativity (Newman binary) and strength_assortativity
         (weighted Pearson over ordered edge ends)
       - k-core: kcore_degeneracy (max coreness), top_core_size, top_core_share
       - BH primary backbone (grade specs only, from stage 20 shuffle_pass_bh; NaN for
         pooled): bh_schools_kept, bh_schools_kept_share, bh_edges, bh_n_components,
         bh_giant_size, bh_giant_share (of kept schools), bh_avg_path_len (unweighted on
         BH giant component), bh_diameter (unweighted on BH giant component).

  B. outputs/10_networks/<city>_<year>/school_descriptives_<CODE>_<year>.csv
     One row per grade spec x school:
       spec, rbd, nombre, cod_comuna, dependencia, copay, popularity, degree, strength,
       core_number, bh_in_backbone, bh_component_size, bh_degree, bh_betweenness,
       bh_eigenvector.
     - bh_betweenness: unweighted normalized undirected Freeman betweenness on the BH
       backbone h (non-isolated kept schools, 2 * B(v) / ((n_h - 1)(n_h - 2)) when n_h > 2);
       NaN if dropped from BH backbone.
     - bh_eigenvector: phi-weighted eigenvector centrality computed per connected component
       of h (scaled to max = 1 within each component, following igraph's convention for
       disconnected graphs such as IQQ's two-comuna BH backbone); NaN if dropped.

  C. outputs/10_networks/raw_comuna_agreement_<year>.{csv,txt}
     One row per city x spec (all 8 specs including pooled and pooled_cortes) x algo
     (louvain, leiden), from raw_membership_<CODE>_<year>.csv and directory cod_comuna:
       city, code, spec, algo, schools, n_comunas, ari_comuna, nmi_comuna, n_communities,
       n_communities_ge3, n_spanning_comunas, n_spanning_ge3, schools_in_spanning,
       share_schools_in_spanning.
     Cross-checked against outputs/10_networks/raw_comuna_ari_<year>.csv for exact equality
     of ari_comuna, n_communities, n_spanning_comunas, and schools_in_spanning.

Inputs : data/processed/00_data_preparation/ (sae_<year>_applications, school_attributes)
         data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/20_popularity_null/<city>_<year>/<spec>_edge_tests.parquet
         outputs/10_networks/<city>_<year>/raw_membership_<CODE>_<year>.csv
         outputs/10_networks/raw_comuna_ari_<year>.csv (cross-check)
Outputs: outputs/10_networks/basic_descriptives_<year>.{csv,txt}
         outputs/10_networks/<city>_<year>/school_descriptives_<CODE>_<year>.csv
         outputs/10_networks/raw_comuna_agreement_<year>.{csv,txt}

Usage:   python src/10_networks/13_basic_descriptives.py [--year 2024] [--diryear 2024] [--force]
"""

import argparse
import sys
import time
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.backbones import backbone_graph  # noqa: E402
from shared.config import CITIES, GRADES, POOLED, SPECS, city_tag, file_tag  # noqa: E402
from shared.networks import load_network, school_flags  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402

STAGE = "10_networks"
POP_STAGE = "20_popularity_null"
ALL_SPECS = POOLED + GRADES


def _gini(x: np.ndarray) -> float:
    """Population Gini coefficient (0 = equal, 1 = maximal concentration)."""
    v = np.sort(np.asarray(x, dtype=float))
    n = len(v)
    s = v.sum()
    if n == 0 or s <= 0:
        return float("nan")
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.dot(idx, v)) / (n * s) - (n + 1.0) / n)


def _weighted_pearson_ends(M: np.ndarray, x: np.ndarray) -> float:
    """Pearson correlation of x_i and x_j over ordered edge ends weighted by M_ij."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(M, dtype=float)
    W = float(w.sum())
    if W <= 0:
        return float("nan")
    s = w.sum(axis=1)
    mu = float(np.dot(s, x) / W)
    xc = x - mu
    var = float(np.dot(s, xc ** 2) / W)
    if var <= 0:
        return float("nan")
    cov = float((xc @ w @ xc) / W)
    return float(cov / var)


def _family_summary(app_city: pd.DataFrame, spec: str) -> dict:
    """Families, singleton lists, and mean city-list length for one city x spec."""
    cfg = SPECS[spec]
    g = app_city
    if cfg["niveles"] is not None:
        g = g[g.cod_nivel.isin(cfg["niveles"])]
    if not cfg["keep_continuity"]:
        g = g[g.agregada_por_continuidad == 0]
    pairs = g[["mrun", "rbd"]].drop_duplicates()
    lens = pairs.groupby("mrun").size().to_numpy()
    n_fam = int(len(lens))
    n_sing = int((lens == 1).sum())
    return dict(
        families=n_fam,
        singletons=n_sing,
        share_singletons=float(n_sing / n_fam) if n_fam > 0 else float("nan"),
        mean_list_len=float(lens.mean()) if n_fam > 0 else float("nan"),
    )


def _bh_backbone_stats(et_path: Path, nodes: pd.DataFrame):
    """Build BH primary backbone (shuffle_pass_bh, phi weights) and return network-level
    and per-school statistics (aligned to `nodes` row order)."""
    n = len(nodes)
    et = pd.read_parquet(et_path)
    g_bh = backbone_graph(et.assign(ttest_pass=et.shuffle_pass_bh), nodes, weight="phi")
    deg_all = np.array(g_bh.degree(), dtype=int)
    keep = [i for i, d in enumerate(deg_all) if d > 0]
    n_kept = len(keep)

    in_bb = deg_all > 0
    comp_size_all = np.zeros(n, dtype=int)
    bw_all = np.full(n, np.nan, dtype=float)
    ev_all = np.full(n, np.nan, dtype=float)

    if n_kept == 0:
        net = dict(
            bh_schools_kept=0, bh_schools_kept_share=0.0, bh_edges=0,
            bh_n_components=0, bh_giant_size=0, bh_giant_share=float("nan"),
            bh_avg_path_len=float("nan"), bh_diameter=float("nan"),
        )
        return net, dict(in_bb=in_bb, deg=deg_all, comp_size=comp_size_all,
                         bw=bw_all, ev=ev_all)

    h = g_bh.induced_subgraph(keep)
    comps = h.connected_components()
    sizes = comps.sizes()
    giant_idx = int(np.argmax(sizes))
    giant_size = int(sizes[giant_idx])
    gc = comps.subgraph(giant_idx)

    # Unweighted shortest-path statistics on the BH giant component
    if giant_size > 1:
        apl = float(gc.average_path_length(directed=False, unconn=False))
        diam = int(gc.diameter(directed=False, unconn=False))
    else:
        apl, diam = 0.0, 0

    # Unweighted normalized undirected Freeman betweenness on h (all kept schools)
    bw_h = np.asarray(h.betweenness(directed=False), dtype=float)
    if n_kept > 2:
        bw_h = 2.0 * bw_h / ((n_kept - 1.0) * (n_kept - 2.0))
    else:
        bw_h = np.zeros(n_kept, dtype=float)

    # phi-weighted eigenvector centrality per connected component of h (max = 1 in component)
    ev_h = np.full(n_kept, np.nan, dtype=float)
    comp_size_h = np.zeros(n_kept, dtype=int)
    for comp_nodes in comps:
        csz = len(comp_nodes)
        for v in comp_nodes:
            comp_size_h[v] = csz
        if csz == 1:
            ev_h[comp_nodes[0]] = 1.0
        else:
            sub = h.induced_subgraph(comp_nodes)
            ev_sub = np.asarray(sub.eigenvector_centrality(weights="weight"), dtype=float)
            ev_sub = np.maximum(ev_sub, 0.0)
            mx = float(ev_sub.max())
            if mx > 0:
                ev_sub = ev_sub / mx
            for local_i, orig_h in enumerate(comp_nodes):
                ev_h[orig_h] = ev_sub[local_i]

    for h_i, orig_i in enumerate(keep):
        comp_size_all[orig_i] = comp_size_h[h_i]
        bw_all[orig_i] = bw_h[h_i]
        ev_all[orig_i] = ev_h[h_i]

    net = dict(
        bh_schools_kept=int(n_kept),
        bh_schools_kept_share=float(n_kept / n) if n > 0 else float("nan"),
        bh_edges=int(h.ecount()),
        bh_n_components=int(len(comps)),
        bh_giant_size=int(giant_size),
        bh_giant_share=float(giant_size / n_kept),
        bh_avg_path_len=apl,
        bh_diameter=float(diam),
    )
    return net, dict(in_bb=in_bb, deg=deg_all, comp_size=comp_size_all,
                     bw=bw_all, ev=ev_all)


def compute_basic_and_school(year: int, diryear: int, force: bool):
    """Compute basic_descriptives_<year>.{csv,txt} and per-city school_descriptives."""
    f_csv = out_dir(STAGE) / f"basic_descriptives_{year}.csv"
    f_txt = out_dir(STAGE) / f"basic_descriptives_{year}.txt"
    if not force:
        assert not f_csv.exists(), f"{f_csv} exists; use --force to overwrite"

    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    app = pd.read_parquet(PROC_DATA / f"sae_{year}_applications.parquet")

    basic_rows = []
    school_files = []

    for city, ccfg in CITIES.items():
        tag, ft = city_tag(city, year), file_tag(city, year)
        city_rbds = set(att.index[att.cod_comuna.isin(ccfg["comunas"])])
        app_city = app[app.rbd.isin(city_rbds)]
        school_rows = []

        for spec in ALL_SPECS:
            edges, nodes = load_network(city, year, spec)
            n = len(nodes)
            sidx = {int(r): i for i, r in enumerate(nodes.rbd.to_numpy())}
            ei = edges.rbd_i.map(sidx).to_numpy()
            ej = edges.rbd_j.map(sidx).to_numpy()
            w = edges.weight.to_numpy(dtype=float)

            # Symmetric zero-diagonal adjacency matrix M
            M = np.zeros((n, n), dtype=float)
            M[ei, ej] = w
            M = M + M.T
            strength = M.sum(axis=1)

            g = ig.Graph(n=n, edges=list(zip(ei.tolist(), ej.tolist())))
            deg = np.asarray(g.degree(), dtype=int)
            comps = g.connected_components()
            comp_sizes = comps.sizes()
            n_iso = int((deg == 0).sum())
            n_comp_noniso = int(sum(sz > 1 for sz in comp_sizes))
            giant = int(max(comp_sizes)) if comp_sizes else 0

            core = np.asarray(g.coreness(), dtype=int)
            kmax = int(core.max()) if n > 0 else 0
            top_core_size = int((core == kmax).sum()) if n > 0 else 0

            with np.errstate(invalid="ignore"):
                deg_assort = g.assortativity_degree(directed=False)
            deg_assort = float(deg_assort) if deg_assort is not None else float("nan")
            str_assort = _weighted_pearson_ends(M, strength)

            finfo = _family_summary(app_city, spec)

            et_path = proc_dir(POP_STAGE, tag) / f"{spec}_edge_tests.parquet"
            if spec in GRADES and et_path.exists():
                bh_net, bh_sch = _bh_backbone_stats(et_path, nodes)
            else:
                bh_net = dict(
                    bh_schools_kept=np.nan, bh_schools_kept_share=np.nan,
                    bh_edges=np.nan, bh_n_components=np.nan,
                    bh_giant_size=np.nan, bh_giant_share=np.nan,
                    bh_avg_path_len=np.nan, bh_diameter=np.nan,
                )
                bh_sch = None

            basic_rows.append(dict(
                city=city, code=ccfg["code"], spec=spec,
                schools=n,
                families=finfo["families"],
                singletons=finfo["singletons"],
                share_singletons=finfo["share_singletons"],
                mean_list_len=finfo["mean_list_len"],
                total_weight=int(edges.weight.sum()),
                popularity_gini=_gini(nodes.popularity.to_numpy(dtype=float)),
                edges=int(len(edges)),
                density=float(2.0 * len(edges) / (n * (n - 1))) if n > 1 else float("nan"),
                n_components=int(len(comps)),
                n_isolated=n_iso,
                n_components_noniso=n_comp_noniso,
                giant_share=float(giant / n) if n > 0 else float("nan"),
                deg_mean=float(deg.mean()),
                deg_median=float(np.median(deg)),
                deg_max=int(deg.max()) if n > 0 else 0,
                str_mean=float(strength.mean()),
                str_median=float(np.median(strength)),
                str_max=int(round(strength.max())) if n > 0 else 0,
                transitivity=float(g.transitivity_undirected()),
                avg_local_clustering=float(g.transitivity_avglocal_undirected(mode="nan")),
                degree_assortativity=deg_assort,
                strength_assortativity=str_assort,
                kcore_degeneracy=kmax,
                top_core_size=top_core_size,
                top_core_share=float(top_core_size / n) if n > 0 else float("nan"),
                **bh_net,
            ))

            if spec in GRADES:
                flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy()).set_index("rbd")
                comunas = att.cod_comuna.reindex(nodes.rbd).to_numpy()
                assert pd.notna(comunas).all(), f"{city} {spec}: missing cod_comuna"
                cp = flags.copay.reindex(nodes.rbd).to_numpy()
                assert bh_sch is not None, f"{city} {spec}: missing BH edge_tests"
                df_s = pd.DataFrame(dict(
                    spec=spec,
                    rbd=nodes.rbd.to_numpy(dtype=np.int64),
                    nombre=nodes.nombre.to_numpy(),
                    cod_comuna=comunas.astype(np.int64),
                    dependencia=nodes.dependencia.to_numpy(),
                    copay=cp.astype(int),
                    popularity=nodes.popularity.to_numpy(dtype=int),
                    degree=deg,
                    strength=np.rint(strength).astype(int),
                    core_number=core,
                    bh_in_backbone=bh_sch["in_bb"].astype(bool),
                    bh_component_size=bh_sch["comp_size"],
                    bh_degree=bh_sch["deg"],
                    bh_betweenness=bh_sch["bw"],
                    bh_eigenvector=bh_sch["ev"],
                ))
                school_rows.append(df_s)

        f_sch = out_dir(STAGE, tag) / f"school_descriptives_{ft}.csv"
        if not force:
            assert not f_sch.exists(), f"{f_sch} exists; use --force to overwrite"
        df_city_sch = pd.concat(school_rows, ignore_index=True)
        df_city_sch.to_csv(f_sch, index=False, float_format="%.6g")
        school_files.append(f_sch)

    df_basic = pd.DataFrame(basic_rows)
    df_basic.to_csv(f_csv, index=False, float_format="%.6g")

    # Human-readable summary report
    lines = [
        f"Stage 10 descriptive network statistics, SAE {year} (all 5 areas x 8 specs)",
        "Script: src/10_networks/13_basic_descriptives.py",
        "",
        "Definitions:",
        "  - Full co-application network: schools with >= 1 listing in the spec; edge weight",
        "    M_ij = families listing both schools i and j (zero diagonal). Binary statistics",
        "    (density, components, degree, transitivity, avg_local_clustering, k-core,",
        "    degree_assortativity) are computed on M_ij > 0.",
        "  - avg_local_clustering averages over schools with degree >= 2 (igraph mode='nan').",
        "  - strength_assortativity is the weighted Pearson correlation of s_i, s_j over",
        "    ordered edge ends weighted by M_ij.",
        "  - BH primary backbone (grade specs only; NaN for pooled): stage-20 edges passing",
        "    shuffle_pass_bh (one-tailed curveball shuffle on 2Z phi, phi > 0, BH FDR q=0.05).",
        "    bh_schools_kept = schools with >= 1 BH edge; bh_giant_share = bh_giant_size /",
        "    bh_schools_kept; bh_avg_path_len and bh_diameter are unweighted shortest-path",
        "    measures on the giant component of the BH backbone.",
        "  - Per-school tables (school_descriptives_<CODE>_2024.csv, 6 grade specs each) add",
        "    unweighted normalized Freeman betweenness on the BH backbone and phi-weighted",
        "    eigenvector centrality computed per connected component of the BH backbone",
        "    (scaled to max = 1 within each component; NaN if dropped from BH backbone).",
        "",
        "== Core network structure ==",
        df_basic[["code", "spec", "schools", "families", "edges", "density",
                  "n_components", "n_isolated", "giant_share",
                  "deg_mean", "deg_median", "str_mean", "str_median"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "== Clustering, assortativity, k-core ==",
        df_basic[["code", "spec", "density", "transitivity", "avg_local_clustering",
                  "degree_assortativity", "strength_assortativity",
                  "kcore_degeneracy", "top_core_size", "top_core_share"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "== BH primary backbone (grade specs) ==",
        df_basic[df_basic.spec.isin(GRADES)][[
            "code", "spec", "schools", "bh_schools_kept", "bh_edges",
            "bh_n_components", "bh_giant_share", "bh_avg_path_len", "bh_diameter"
        ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
    ]
    f_txt.write_text("\n".join(lines))
    return df_basic, f_csv, f_txt, school_files


def compute_raw_comuna_agreement(year: int, diryear: int, force: bool):
    """Compute raw_comuna_agreement_<year>.{csv,txt} and cross-check vs step 12 ARI."""
    f_csv = out_dir(STAGE) / f"raw_comuna_agreement_{year}.csv"
    f_txt = out_dir(STAGE) / f"raw_comuna_agreement_{year}.txt"
    if not force:
        assert not f_csv.exists(), f"{f_csv} exists; use --force to overwrite"

    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    rows = []

    for city, ccfg in CITIES.items():
        tag, ft = city_tag(city, year), file_tag(city, year)
        m = pd.read_csv(out_dir(STAGE, tag) / f"raw_membership_{ft}.csv")
        m["cod_comuna"] = att.cod_comuna.reindex(m.rbd).to_numpy()
        assert m.cod_comuna.notna().all(), f"{city}: school without cod_comuna"

        for (spec, algo), g in m.groupby(["spec", "algo"], sort=False):
            n_sch = int(len(g))
            n_comunas = int(g.cod_comuna.nunique())
            com_ids = pd.factorize(g.cod_comuna)[0].tolist()
            comm_ids = g.community.astype(int).tolist()

            comm_sizes = g.groupby("community").size()
            comm_ncom = g.groupby("community").cod_comuna.nunique()
            n_comm = int(len(comm_sizes))
            n_comm_ge3 = int((comm_sizes >= 3).sum())
            spanning = comm_ncom[comm_ncom > 1].index
            spanning_ge3 = comm_ncom[(comm_ncom > 1) & (comm_sizes >= 3)].index
            schools_span = int(g.community.isin(spanning).sum())

            if n_comunas > 1:
                ari = float(ig.compare_communities(comm_ids, com_ids, method="adjusted_rand"))
                nmi = float(ig.compare_communities(comm_ids, com_ids, method="nmi"))
            else:
                ari = float("nan")
                nmi = float("nan")

            rows.append(dict(
                city=city, code=ccfg["code"], spec=spec, algo=algo,
                schools=n_sch, n_comunas=n_comunas,
                ari_comuna=ari, nmi_comuna=nmi,
                n_communities=n_comm,
                n_communities_ge3=n_comm_ge3,
                n_spanning_comunas=int(len(spanning)),
                n_spanning_ge3=int(len(spanning_ge3)),
                schools_in_spanning=schools_span,
                share_schools_in_spanning=float(schools_span / n_sch) if n_sch > 0 else float("nan"),
            ))

    df = pd.DataFrame(rows)

    # Exact cross-check against step 12 outputs/10_networks/raw_comuna_ari_<year>.csv
    ref_path = out_dir(STAGE) / f"raw_comuna_ari_{year}.csv"
    chk_msg = "step-12 reference file not found"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        merged = df.merge(ref, on=["city", "code", "spec", "algo"], suffixes=("_new", "_ref"))
        assert len(merged) == len(ref) == len(df), (
            f"row count mismatch vs {ref_path}: {len(df)} vs {len(ref)}")
        both_na = merged.ari_comuna_new.isna() & merged.ari_comuna_ref.isna()
        both_ok = merged.ari_comuna_new.notna() & merged.ari_comuna_ref.notna()
        assert (both_na | both_ok).all(), "NaN mismatch in ari_comuna vs step 12"
        max_ari_diff = float(np.abs(merged.loc[both_ok, "ari_comuna_new"]
                                    - merged.loc[both_ok, "ari_comuna_ref"]).max())
        assert max_ari_diff < 1e-5, f"ari_comuna differs from step 12 by {max_ari_diff}"
        assert (merged.n_communities == merged.communities).all(), "n_communities mismatch"
        assert (merged.n_spanning_comunas == merged.cross_communities).all(), "spanning mismatch"
        assert (merged.schools_in_spanning == merged.schools_in_cross).all(), "schools_in_spanning mismatch"
        chk_msg = (f"PASS vs {ref_path.name}: {len(merged)}/{len(ref)} rows matched; "
                   f"max |dARI| = {max_ari_diff:.2e} (step-12 CSV formatted %.6g); "
                   f"exact match on n_communities, n_spanning_comunas, schools_in_spanning")

    df.to_csv(f_csv, index=False, float_format="%.6g")

    leiden_df = df[df.algo == "leiden"]
    lines = [
        f"Raw co-application community agreement with directory comunas, SAE {year}",
        "Script: src/10_networks/13_basic_descriptives.py (outline_5050.md item 6)",
        "",
        "Definitions:",
        "  - Partitions: best-Q Louvain and Leiden partitions (100 seeds, n_iterations=-1)",
        "    from stage 10 step 11 (raw_membership_<CODE>_2024.csv), before any distance",
        "    or popularity control.",
        "  - ari_comuna, nmi_comuna: igraph adjusted Rand index and normalized mutual",
        "    information against school directory cod_comuna (NaN for single-comuna ANF).",
        "  - n_communities_ge3: communities with >= 3 schools.",
        "  - n_spanning_comunas (n_spanning_ge3): communities (with >= 3 schools) holding",
        "    schools from > 1 comuna.",
        "  - share_schools_in_spanning: share of all schools in a spanning community.",
        f"  - Cross-check: {chk_msg}.",
        "",
        "== Leiden (CSV also includes Louvain) ==",
        leiden_df[["code", "spec", "schools", "n_comunas", "ari_comuna", "nmi_comuna",
                   "n_communities", "n_communities_ge3", "n_spanning_comunas",
                   "n_spanning_ge3", "share_schools_in_spanning"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"),
        "",
    ]
    f_txt.write_text("\n".join(lines))
    return df, f_csv, f_txt, chk_msg


def main(year: int, diryear: int, force: bool) -> None:
    t0 = time.time()
    df_basic, f_bcsv, f_btxt, school_files = compute_basic_and_school(year, diryear, force)
    df_com, f_ccsv, f_ctxt, chk_msg = compute_raw_comuna_agreement(year, diryear, force)
    print(f"Wrote {f_bcsv} ({len(df_basic)} rows) and {f_btxt}")
    for p in school_files:
        print(f"Wrote {p}")
    print(f"Wrote {f_ccsv} ({len(df_com)} rows) and {f_ctxt}")
    print(f"Cross-check: {chk_msg}")
    print(f"Runtime: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    a = ap.parse_args()
    main(a.year, a.diryear, a.force)
