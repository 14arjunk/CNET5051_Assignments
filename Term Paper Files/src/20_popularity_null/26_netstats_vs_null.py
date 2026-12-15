"""Stage 20, step 26: new network statistics against the curveball (popularity) null.

New (2026-12-14, approved shortlist: docs/statistics_review.md §5, §6 and
docs/migration_notes.md §0.4b item 2; definitions in docs/network_statistics.md).
Per city and grade spec (shared.config.GRADES; the null exists for grades only):

  strength CCDF, observed vs null mean and 95% band, Monte Carlo KS    (outline item 1)
  degree CCDF, same format                                            (descriptive block)
  distance: share of co-listing weight below the null's weighted median distance,
    weighted median, p90 and mean co-listing distance, share < 2 km    (item 2)
  triangle lift T_obs / mean T_null                                   (item 3)
  K_eff (Hill-1 on community shares of listings), raw community count, communities with
    fewer than 3 schools, modularity Q                                (item 4)
  3-class school type (public / PS free / PS copay): r, 3 x 3 mixing matrix, class counts
                                                                       (item 5)
  binary transitivity, average local clustering, k-core degeneracy and top-core share,
    degree and strength assortativity                                 (descriptive block)

The null ensemble. Stage 20 saved each draw's weights on the OBSERVED edges only
(<spec>_w_null.npy, 1,000 x edges), so statistics that need the full null matrix (strength,
weight on pairs the families never co-listed, triangles, partitions) rebuild the same seed-1
draws (shared.netstats.seed1_null_matrices: the exact sequence of stage 20, 22 and 23), and
every draw is asserted equal to the saved row on every observed edge. No new shuffles are
drawn. As a second check, the per-draw values of mean co-listing distance, share < 2 km,
density and (2-class) dependency assortativity are compared with stage 22's saved
<spec>_null_statistics.parquet, and, for the Leiden draws, the community count and Q.
Leiden runs on the first N_LEIDEN_DRAWS = 200 draws only (stage 22 saved no null
partitions), 10 seeds (0..9) per network, n_iterations = -1, best quality kept, the same
on the observed network (stage 22's equal-seed rule, KNOWN_ISSUES P5, P14).

Inputs : data/processed/10_networks/<city>_2024/<spec>_{edges,nodes}.parquet
         data/processed/00_data_preparation/ (applications for the family lists, offer file
             for copay)
         data/processed/20_popularity_null/<city>_2024/<spec>_w_null.npy (stage 20)
         data/processed/20_popularity_null/<city>_2024/<spec>_null_statistics.parquet (stage 22,
             cross-check only)
Outputs (refuse to overwrite without --force):
         outputs/20_popularity_null/<city>_2024/
             ccdf_strength_<CODE>_2024.{csv,txt}     ccdf_degree_<CODE>_2024.{csv,txt}
             distance_stats_<CODE>_2024.{csv,txt}    triangle_lift_<CODE>_2024.{csv,txt}
             keff_vs_null_<CODE>_2024.{csv,txt}      type3_assort_<CODE>_2024.{csv,txt}
             topology_vs_null_<CODE>_2024.{csv,txt}
         data/processed/20_popularity_null/<city>_2024/<spec>_netstats_null.npz
             (per-draw strength, degree and scalar statistics, for reuse without rebuilding)

Usage (from the repository root):
    python src/20_popularity_null/26_netstats_vs_null.py                 # 5 cities x 6 grades
    python src/20_popularity_null/26_netstats_vs_null.py --cities gran_valparaiso --specs b1 --no-write
Runtime: about 2-4 min per grade network on one core (VAP and CCP largest); 6 workers.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared.communities import leiden, matrix_graph  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.netstats import (TYPE3, assort_from_mixing, binary_topology, ccdf_at,  # noqa: E402
                             keff, mc_ks, mixing_matrix, seed1_null_matrices, triangle_T,
                             type3_labels, weighted_quantile)
from shared.networks import city_applications, family_lists, load_network, school_flags  # noqa: E402
from shared.nulls import comatrix  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "20_popularity_null"
YEAR = DIRYEAR = 2024
N_DRAWS = 1000
N_LEIDEN_DRAWS = 200
N_LEIDEN_SEEDS = 10
N_ITERATIONS = -1
SMALL = 3            # communities with fewer schools are counted in a footnote column
TOPO = ["density", "transitivity", "avg_local_clustering", "degeneracy", "max_core_size",
        "max_core_share", "degree_assortativity", "strength_assortativity"]
DIST = ["share_below_null_median", "median_km", "p90_km", "mean_km", "share_lt_2km"]
CELLS = [(a, b) for i, a in enumerate(TYPE3) for b in TYPE3[i:]]
OUTPUTS = ["ccdf_strength", "ccdf_degree", "distance_stats", "triangle_lift", "keff_vs_null",
           "type3_assort", "topology_vs_null"]


def vs_null(obs, null) -> dict:
    """Observed against a null sample: mean, sd, 2.5/97.5 percentiles, ratio, empirical
    one-sided p values (1 + count) / (N + 1). NaN draws are dropped."""
    x = np.asarray(null, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0 or not np.isfinite(obs):
        return dict(observed=obs, null_mean=np.nan, null_sd=np.nan, null_lo=np.nan,
                    null_hi=np.nan, ratio_obs_null=np.nan, p_upper=np.nan, p_lower=np.nan,
                    n_null=n)
    m = x.mean()
    return dict(observed=float(obs), null_mean=m, null_sd=x.std(),
                null_lo=np.percentile(x, 2.5), null_hi=np.percentile(x, 97.5),
                ratio_obs_null=obs / m if m != 0 else np.nan,
                p_upper=(1 + (x >= obs - 1e-12).sum()) / (n + 1),
                p_lower=(1 + (x <= obs + 1e-12).sum()) / (n + 1), n_null=n)


def communities(M, listings):
    """Best of N_LEIDEN_SEEDS Leiden runs (modularity, gamma = 1, n_iterations = -1)."""
    g = matrix_graph(M)
    best, _ = leiden(g, 1.0, range(N_LEIDEN_SEEDS), n_iterations=N_ITERATIONS)
    memb = np.asarray(best.membership)
    sizes = np.bincount(memb)
    return dict(keff=keff(memb, listings), n_communities=len(sizes),
                n_communities_lt3=int((sizes < SMALL).sum()),
                modularity_q=g.modularity(best.membership, weights="weight"))


def run_one(task):
    city, spec, n_draws, n_leiden, write_npz, force = task
    t0 = time.time()
    edges, nodes = load_network(city, YEAR, spec)
    by_grade = family_lists(city_applications(city, YEAR, DIRYEAR, spec))
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    ei, ej = edges.rbd_i.map(sidx).to_numpy(), edges.rbd_j.map(sidx).to_numpy()
    M = comatrix([r for _, l in by_grade for r in l], sidx)
    assert (M[ei, ej] == edges.weight.to_numpy()).all()
    assert np.count_nonzero(np.triu(M, 1)) == len(edges)
    n = len(nodes)
    D = distances_km(nodes.lat.to_numpy(float), nodes.lon.to_numpy(float))
    iu = np.triu_indices(n, 1)
    order = np.argsort(D[iu], kind="stable")
    d_sorted = D[iu][order]
    W = M.sum() / 2
    flags = school_flags(YEAR, DIRYEAR, spec, nodes.rbd.to_numpy()).set_index("rbd")
    lab3 = type3_labels(nodes.dependencia.to_numpy(), flags.copay.reindex(nodes.rbd).to_numpy())
    ps = (nodes.dependencia == "Particular Subvencionado").to_numpy()
    listings = nodes.popularity.to_numpy(float)
    pdir = proc_dir(STAGE, city_tag(city, YEAR))
    w_null = np.load(pdir / f"{spec}_w_null.npy", mmap_mode="r")
    assert w_null.shape == (N_DRAWS, len(edges)) and n_draws <= N_DRAWS
    s22 = pd.read_parquet(pdir / f"{spec}_null_statistics.parquet")

    def scalars(Mk):
        E = mixing_matrix(Mk, lab3, TYPE3)
        out = dict(T=triangle_T(Mk), r_type3=assort_from_mixing(E),
                   r_ps=assort_from_mixing(mixing_matrix(Mk, ps, [False, True])),
                   **{f"e_{a}_{b}": E[TYPE3.index(a), TYPE3.index(b)] * (1 if a == b else 2)
                      for a, b in CELLS})
        out.update(binary_topology(Mk))
        out["density"] = (Mk > 0).sum() / (n * (n - 1))
        return out

    obs = scalars(M)
    obs.update(communities(M, listings))
    a_sorted = M[iu][order]
    obs.update(median_km=weighted_quantile(d_sorted, a_sorted, 0.5),
               p90_km=weighted_quantile(d_sorted, a_sorted, 0.9),
               mean_km=float((d_sorted * a_sorted).sum() / W),
               share_lt_2km=float(a_sorted[d_sorted < 2].sum() / W))
    s_obs, k_obs = M.sum(axis=1), (M > 0).sum(axis=1)

    S = np.empty((n_draws, n), np.int32)
    K = np.empty((n_draws, n), np.int16)
    Wn = np.empty((n_draws, len(d_sorted)), np.uint16)
    lt2 = d_sorted < 2
    rows = []
    for k, Mk in seed1_null_matrices(by_grade, sidx, ei, ej, w_null, n_draws):
        assert Mk.max() < 65535
        S[k], K[k] = Mk.sum(axis=1), (Mk > 0).sum(axis=1)
        wk = Mk[iu][order]
        Wn[k] = wk
        r = scalars(Mk)
        r["mean_km"] = float((wk @ d_sorted) / W)
        r["share_lt_2km"] = float(wk[lt2].sum() / W)
        r["median_km"] = weighted_quantile(d_sorted, wk, 0.5)
        r["p90_km"] = weighted_quantile(d_sorted, wk, 0.9)
        if k < n_leiden:
            r.update(communities(Mk, listings))
        rows.append(r)
    null = pd.DataFrame(rows)
    t_draws = time.time() - t0

    # distance statistics; d* = weighted median of the pooled null weights
    pooled = Wn.sum(axis=0, dtype=np.float64)
    d_star = weighted_quantile(d_sorted, pooled, 0.5)
    below = d_sorted < d_star
    null["share_below_null_median"] = Wn[:, below].sum(axis=1, dtype=np.float64) / W
    obs["share_below_null_median"] = float(a_sorted[below].sum() / W)
    del Wn

    # cross-checks against stage 22's saved per-draw statistics (same draws)
    chk = {}
    for mine, theirs in [("mean_km", "mean_colisting_km"), ("share_lt_2km", "share_weight_lt_2km"),
                         ("density", "density"), ("r_ps", "assort_dependency")]:
        ok = np.allclose(null[mine].to_numpy(), s22[theirs].to_numpy()[:n_draws], rtol=1e-9,
                         atol=1e-12)
        assert ok, f"{city} {spec}: {mine} differs from stage 22 {theirs}"
        chk[mine] = "equal"
    nl = min(n_leiden, n_draws)
    if nl > 0:
        chk["n_communities_mismatch"] = int((null.n_communities.to_numpy()[:nl]
                                            != s22.n_communities.to_numpy()[:nl]).sum())
        chk["q_max_abs_diff"] = float(np.abs(null.modularity_q.to_numpy()[:nl]
                                             - s22.modularity_q.to_numpy()[:nl]).max())
    else:
        chk["n_communities_mismatch"] = 0
        chk["q_max_abs_diff"] = 0.0

    # CCDFs (KS on the full integer grid; table on a reduced grid)
    res = dict(city=city, spec=spec, n=n, W=W, d_star=d_star, obs=obs, null=null, chk=chk,
               n_draws=n_draws, n_leiden=nl, counts={c: int((lab3 == c).sum()) for c in TYPE3})
    for name, xo, X in [("strength", s_obs, S), ("degree", k_obs, K)]:
        full = np.arange(0, int(max(xo.max(), X.max())) + 2)
        c_obs = ccdf_at(xo, full)
        c_null = np.stack([ccdf_at(x, full) for x in X])
        d_obs, d_null, p = mc_ks(c_obs, c_null)
        if name == "degree":
            pts = full[full <= n]
        else:
            pts = np.unique(np.r_[xo, np.round(np.quantile(X, np.linspace(0, 1, 101)))]).astype(int)
        idx = np.searchsorted(full, pts)
        res[name] = pd.DataFrame({
            "spec": spec, name: pts, "ccdf_obs": c_obs[idx],
            "ccdf_null_mean": c_null[:, idx].mean(axis=0),
            "ccdf_null_lo": np.percentile(c_null[:, idx], 2.5, axis=0),
            "ccdf_null_hi": np.percentile(c_null[:, idx], 97.5, axis=0),
            "ks_D_obs": d_obs, "ks_D_null_p95": np.percentile(d_null, 95),
            "ks_D_null_max": d_null.max(), "ks_p": p, "n_null": n_draws,
            f"mean_{name}_obs": xo.mean(), f"mean_{name}_null": X.mean(),
            f"max_{name}_obs": xo.max(), f"max_{name}_null_mean": X.max(axis=1).mean()})
    if write_npz:
        f = pdir / f"{spec}_netstats_null.npz"
        assert force or not f.exists(), f"{f} exists; use --force"
        np.savez_compressed(f, rbd=nodes.rbd.to_numpy(), strength=S, degree=K,
                            d_star=d_star, columns=np.array(null.columns),
                            scalars=null.to_numpy(float), n_leiden=nl)
    res["secs"] = time.time() - t0
    res["secs_draws"] = t_draws
    return res


# ---------------------------------------------------------------- tables
def long_rows(res, stats, extra=None):
    rows = []
    for st in stats:
        null = res["null"][st].to_numpy(float)
        if st in ("keff", "n_communities", "n_communities_lt3", "modularity_q"):
            null = null[:res["n_leiden"]]
        rows.append(dict(spec=res["spec"], statistic=st, **vs_null(res["obs"][st], null),
                         **(extra or {})))
    return rows


def tables(results):
    out = {}
    out["ccdf_strength"] = pd.concat([r["strength"] for r in results], ignore_index=True)
    out["ccdf_degree"] = pd.concat([r["degree"] for r in results], ignore_index=True)
    out["distance_stats"] = pd.DataFrame(
        [x for r in results for x in long_rows(r, DIST, dict(d_star_null_km=r["d_star"]))])
    tl = []
    for r in results:
        v = vs_null(r["obs"]["T"], r["null"]["T"])
        m = v["null_mean"]
        tl.append(dict(spec=r["spec"], T_obs=v["observed"], T_null_mean=m,
                       T_null_sd=v["null_sd"], T_null_lo=v["null_lo"], T_null_hi=v["null_hi"],
                       lift=v["ratio_obs_null"], lift_null_lo=v["null_lo"] / m if m else np.nan,
                       lift_null_hi=v["null_hi"] / m if m else np.nan, p_upper=v["p_upper"],
                       p_lower=v["p_lower"], n_null=v["n_null"]))
    out["triangle_lift"] = pd.DataFrame(tl)
    out["keff_vs_null"] = pd.DataFrame(
        [x for r in results for x in long_rows(
            r, ["keff", "n_communities", "n_communities_lt3", "modularity_q"],
            dict(n_leiden_seeds=N_LEIDEN_SEEDS, n_iterations=N_ITERATIONS))])
    out["type3_assort"] = pd.DataFrame(
        [x for r in results for x in long_rows(
            r, ["r_type3"] + [f"e_{a}_{b}" for a, b in CELLS],
            {f"n_{c}": r["counts"][c] for c in TYPE3})])
    out["topology_vs_null"] = pd.DataFrame([x for r in results for x in long_rows(r, TOPO)])
    return out


TXT = {
    "ccdf_strength": (
        "Strength CCDF vs the curveball null. strength s_i = sum_j M_ij (families co-listing i "
        "with any other city school, counted once per partner). ccdf = share of schools with "
        "s >= strength. Null: mean and 2.5-97.5% band of the CCDF over {N} seed-1 draws. "
        "Monte Carlo KS: D_obs = max |CCDF_obs - mean null CCDF| on every integer strength; "
        "ks_p = (1 + #{{D_null >= D_obs}}) / (N + 1). Rows: observed strength values plus 101 "
        "quantiles of the pooled null strengths. The null fixes popularity and list lengths, "
        "not strength."),
    "ccdf_degree": (
        "Binary degree CCDF vs the curveball null (degree = schools co-listed at least once "
        "with i). Same format as ccdf_strength; rows: every integer degree 0..n. Saturates on "
        "dense networks (ANF density 0.65-0.99)."),
    "distance_stats": (
        "Co-listing distance vs the curveball null (great-circle km between school "
        "coordinates; each pair counted M_ij times). share_below_null_median = share of "
        "co-listing weight at distance < d*, with d* (d_star_null_km) the weighted median "
        "distance of the pooled null ensemble, so the null mean is about 0.5. median_km, "
        "p90_km = lower weighted quantiles; mean_km and share_lt_2km as in stage 22 (checked "
        "equal per draw). ratio_obs_null = observed / null mean (compression ratio for the "
        "distances)."),
    "triangle_lift": (
        "Triangle lift. T = sum_i sum_(j != h) w_ij w_ih w_jh / sum_i sum_(j != h) w_ij w_ih, "
        "the wedge-weighted mean weight of the closing edge. lift = T_obs / mean T_null; "
        "lift_null_lo/hi = null 2.5/97.5% of T divided by its mean. The null keeps list "
        "lengths, so the C(k,3) triangles each list adds are in both."),
    "keff_vs_null": (
        "Communities vs the curveball null. Best of {S} Leiden seeds (modularity, gamma = 1, "
        "n_iterations = -1) on the observed network and on each of the first {L} null draws "
        "(no null partitions were saved by stage 22). keff = exp(-sum_c p_c ln p_c), p_c = "
        "community share of listings (sum of member schools' popularity, fixed by the null). "
        "n_communities = raw count; n_communities_lt3 = communities with fewer than 3 schools "
        "(isolated schools are their own community). modularity_q for reference (matches "
        "stage 22 on these draws)."),
    "type3_assort": (
        "3-class school type: public (Municipal, SLEP, Corp. Adm. Delegada), ps_free "
        "(Particular Subvencionado without a copay course in the grade), ps_copay (PS with "
        "one). r_type3 = Newman categorical assortativity, weighted by M_ij. e_a_b = share of "
        "co-listing weight between classes a and b (unordered: e_a_b + e_b_a for a != b; the "
        "six cells sum to 1); ratio_obs_null = observed / null mean of that share. n_* = "
        "class counts."),
    "topology_vs_null": (
        "Binary topology vs the curveball null (graph of pairs with M_ij > 0). transitivity = "
        "global clustering 3 x triangles / connected triples; avg_local_clustering over "
        "schools with degree >= 2; degeneracy = maximum k-core number; max_core_size/share = "
        "schools in that core; degree_assortativity = Newman (binary); strength_assortativity "
        "= Pearson correlation of s_i, s_j over edge ends, weighted by M_ij. All saturate on "
        "dense networks (ANF)."),
}


def write_city(city, results, force):
    tag, ft = city_tag(city, YEAR), file_tag(city, YEAR)
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    results = sorted(results, key=lambda r: GRADES.index(r["spec"]))
    t = tables(results)
    n_draws = results[0]["n_draws"]
    n_leiden = results[0]["n_leiden"]
    for name in OUTPUTS:
        f = od / f"{name}_{ft}.csv"
        assert force or not f.exists(), f"{f} exists; use --force"
        t[name].to_csv(f, index=False, float_format="%.6g")
        head = (f"{CITIES[city]['label']} ({ft}), SAE {YEAR}: {name}\n"
                f"Script: src/20_popularity_null/26_netstats_vs_null.py. Null: {n_draws} "
                "within-grade curveball draws (seed 1, 10 trades per family), the stage-20 "
                "ensemble rebuilt and checked edge by edge against <spec>_w_null.npy.\n\n"
                + TXT[name].format(N=n_draws, S=N_LEIDEN_SEEDS, L=n_leiden) + "\n\n")
        body = t[name]
        if name in ("ccdf_strength", "ccdf_degree"):
            body = body.drop_duplicates("spec")[["spec"] + [c for c in body.columns
                                                            if c.startswith(("ks_", "mean_", "max_"))]]
        lines = [head, body.to_string(index=False, float_format=lambda v: f"{v:.4g}")]
        if name == "keff_vs_null":
            lines.append("\nCross-checks vs stage 22 (first draws): " + "; ".join(
                f"{r['spec']} count mismatches {r['chk']['n_communities_mismatch']}, "
                f"max |dQ| {r['chk']['q_max_abs_diff']:.2e}" for r in results))
        (od / f"{name}_{ft}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {od}/<{','.join(OUTPUTS)}>_{ft}.{{csv,txt}}", flush=True)


def main(a):
    if not a.no_write:
        for city in a.cities:
            od, ft = out_dir(STAGE, city_tag(city, YEAR)), file_tag(city, YEAR)
            for name in OUTPUTS:
                f = od / f"{name}_{ft}.csv"
                assert a.force or not f.exists(), f"{f} exists; use --force"
    tasks = [(c, s, a.n_draws, a.n_leiden_draws, not a.no_write, a.force)
             for c in a.cities for s in a.specs]
    t0 = time.time()
    done = {c: [] for c in a.cities}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, tasks):
            o = r["obs"]
            print(f"[{CITIES[r['city']]['code']} {r['spec']}] {r['secs']:.0f} s "
                  f"(draws {r['secs_draws']:.0f} s): lift {o['T'] / r['null']['T'].mean():.3f}, "
                  f"keff {o['keff']:.2f} vs {r['null']['keff'].mean():.2f}, r3 {o['r_type3']:.3f}, "
                  f"share<d* {o['share_below_null_median']:.3f}; checks {r['chk']}", flush=True)
            done[r["city"]].append(r)
            if not a.no_write and len(done[r["city"]]) == len(a.specs):
                write_city(r["city"], done[r["city"]], a.force)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cities", nargs="+", default=list(CITIES), choices=list(CITIES))
    p.add_argument("--specs", nargs="+", default=GRADES, choices=GRADES)
    p.add_argument("--n-draws", type=int, default=N_DRAWS)
    p.add_argument("--n-leiden-draws", type=int, default=N_LEIDEN_DRAWS)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-write", action="store_true", help="compute and print only (timing)")
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    main(p.parse_args())
