"""Stage 20, step 22: network statistics vs the shuffle (popularity) null, per grade.

Moved from old src/17_city_grade_topology.py, part 1 only ("Network statistics vs
the shuffle ensemble"; logic unchanged). Part 2 of old step 17 (resolution sweep) goes
to stage 50, part 3 (distance decay f(d)) to stage 30.

For each grade spec (shared/config.py GRADES) the 1,000 within-grade curveball
shuffles of the edge test are regenerated (same seed 1, 10 trades per family, grades
in order, one random.Random for the run: shared.nulls), and each statistic is computed
on the real network and on every null network. The null fixes list lengths and school
popularity per grade, so a deviation means "beyond popularity". It does NOT hold
geography fixed: spatial structure counts as signal here.
Old step 17 asserted every shuffle's φ against the saved step 15 null array; here
that check is in verification/compare_stage20_statistics_class_repo.py (Antofagasta),
which regenerates the shuffles with shuffled_networks() below.

Statistics (weighted projection M, zero diagonal):
  total weight (sanity: fixed by the null), binary density, weighted clustering
  (Barrat, average), strength Gini, mean disparity Y, popularity assortativity
  (weighted Pearson over edge ends), IVE assortativity, categorical assortativity
  (Newman, weighted) for copay, dependency (Particular Subvencionado vs not) and TP
  (if present), mean co-listing distance and share of weight between schools < 2 km
  apart, modularity Q of the best Leiden partition at γ = 1 and its number of
  communities (best of N_LEIDEN_SEEDS = 10 seeds, the same on the observed and on every
  null network; KNOWN_ISSUES P5, was 20 / 3 until 2026-12-14).
Reported: observed, null mean and sd, z, empirical upper/lower p ((1 + count)/(N + 1)).
z is descriptive only (null distributions need not be normal).

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/00_data_preparation/ (applications, offer, school attributes)
Outputs: data/processed/20_popularity_null/<city>_<year>/<spec>_null_statistics.parquet
             (one row per null network, one column per statistic)
         outputs/20_popularity_null/<city>_<year>/statistics_vs_null_<CODE>_<year>.csv
             (one file, column `spec`; one row per grade spec x statistic)
         outputs/20_popularity_null/<city>_<year>/statistics_vs_null_<CODE>_<year>.txt

Usage:  python src/20_popularity_null/22_statistics_vs_null.py --city antofagasta --year 2024
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared.communities import PALETTE, leiden, matrix_graph  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, save  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.networks import city_applications, family_lists, load_network, school_flags  # noqa: E402
from shared.nulls import check_margins, comatrix, curveball  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "20_popularity_null"
N_ITERATIONS = -1   # leidenalg passes per Leiden run: until no change (KNOWN_ISSUES P14)
# Leiden restarts (seeds 0..N-1, best quality kept), the SAME on the observed network and on
# every null network (KNOWN_ISSUES P5, fixed 2026-12-14; was 20 observed / 3 null). 10 checked
# against 20 on the 30 observed networks: same Q (to 1e-4) and partition (ARI >= 0.99) in 29;
# LSC 2°-6° básico differs (best at seed 11; Q 0.4292 vs 0.4301, ARI 0.92, same count).
N_LEIDEN_SEEDS = 10

# Substantive non-saturated statistics for figures (Barrat clustering saturates on dense
# bipartite projections; see docs/findings.md §4.6 and outline_5051_termpaper.md §3.5).
PLOT_STATS = [
    ("modularity_q", "Modularity Q (Leiden)", False),
    ("mean_colisting_km", "Mean co-listing distance (km)", False),
    ("share_weight_lt_2km", "Share of weight < 2 km", False),
    ("mean_disparity", "Mean disparity Y", False),
    ("assort_copay", "Copay assortativity", True),
    ("assort_ive", "IVE assortativity", True),
    ("assort_dependency", "Dependency (PS) assortativity", True),
    ("assort_popularity", "Popularity assortativity", True),
]
CROSS_STATS = [
    ("modularity_q", "Modularity Q (Leiden)", False),
    ("mean_colisting_km", "Mean co-listing distance (km)", False),
    ("share_weight_lt_2km", "Share of weight < 2 km", False),
    ("assort_copay", "Copay assortativity", True),
    ("assort_ive", "IVE assortativity", True),
    ("assort_dependency", "Dependency (PS) assortativity", True),
]
CITY_ORDER = ["antofagasta", "iquique_alto_hospicio", "la_serena_coquimbo",
              "gran_valparaiso", "gran_concepcion"]


# ---------------------------------------------------------------- helpers (old step 17)
def assort_cat(M, lab):
    """Newman's categorical assortativity, weighted; schools with a missing label dropped."""
    lab = np.asarray(lab)
    ok = pd.notna(lab)
    M, lab = M[np.ix_(ok, ok)], lab[ok]
    cats = np.unique(lab)
    if len(cats) < 2:
        return np.nan
    E = np.array([[M[np.ix_(lab == a, lab == b)].sum() for b in cats] for a in cats])
    E = E / E.sum()
    a = E.sum(axis=1)
    return (np.trace(E) - (a ** 2).sum()) / (1 - (a ** 2).sum())


def assort_num(M, x):
    """Weighted Pearson correlation of x over edge ends; schools with missing x dropped."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    M, x = M[np.ix_(ok, ok)], x[ok]
    w = M.ravel()
    xi, xj = np.repeat(x, len(x)), np.tile(x, len(x))
    mi, mj = np.average(xi, weights=w), np.average(xj, weights=w)
    cov = np.average((xi - mi) * (xj - mj), weights=w)
    return cov / np.sqrt(np.average((xi - mi) ** 2, weights=w) * np.average((xj - mj) ** 2, weights=w))


def gini(v):
    v = np.sort(np.asarray(v, float))
    n = len(v)
    return (2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum())


def statistics(M, attrs, D, seeds, n_iterations):
    n = len(M)
    s = M.sum(axis=1)
    g = matrix_graph(M)
    best, _ = leiden(g, 1.0, seeds, n_iterations=n_iterations)
    with np.errstate(invalid="ignore", divide="ignore"):
        Y = np.nansum((M / s[:, None]) ** 2, axis=1)
    out = {
        "total_weight": M.sum() / 2,
        "density": (M > 0).sum() / (n * (n - 1)),
        # Barrat clustering: known issue, fix after migration (uninformative on these
        # dense networks; docs/migration_notes.md section 6). Kept as in old step 17.
        "clustering_barrat": g.transitivity_avglocal_undirected(weights="weight", mode="zero"),
        "strength_gini": gini(s),
        "mean_disparity": float(np.mean(Y[s > 0])),
        "assort_popularity": assort_num(M, attrs["popularity"]),
        "assort_ive": assort_num(M, attrs["ive"]),
        "assort_copay": assort_cat(M, attrs["copay"]),
        "assort_dependency": assort_cat(M, attrs["ps"]),
        "mean_colisting_km": (M * D).sum() / M.sum(),
        "share_weight_lt_2km": M[D < 2].sum() / M.sum(),
        "modularity_q": g.modularity(best.membership, weights="weight"),
        "n_communities": len(set(best.membership)),
    }
    if attrs["tp"].sum() > 0:
        out["assort_tp"] = assort_cat(M, attrs["tp"])
    return out


def shuffled_networks(by_grade, sidx, n_shuffles, tpf, seed):
    """Yield the n_shuffles null co-occurrence matrices M̃, in order: exactly the shuffles of
    shared.nulls.null_stratified (fresh curveball chain from the observed lists per shuffle,
    tpf x families trades per grade, grades in by_grade order, one random.Random(seed))."""
    rng = random.Random(seed)
    for _ in range(n_shuffles):
        lists = []
        for _, orig in by_grade:
            new = curveball(orig, tpf * len(orig), rng)
            check_margins(orig, new)          # does not touch the RNG
            lists += new
        yield comatrix(lists, sidx)


def observed(city, year, diryear, spec):
    """Observed matrix, attributes, distances and family lists for one spec."""
    edges, nodes = load_network(city, year, spec)
    by_grade = family_lists(city_applications(city, year, diryear, spec))
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    M = comatrix([r for _, l in by_grade for r in l], sidx)
    ei, ej = edges.rbd_i.map(sidx).to_numpy(), edges.rbd_j.map(sidx).to_numpy()
    assert (M[ei, ej] == edges.weight.to_numpy()).all()
    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
    flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy()).set_index("rbd")
    attrs = {"popularity": nodes.popularity.to_numpy(float), "ive": nodes.ive.to_numpy(float),
             "copay": flags.copay.reindex(nodes.rbd).to_numpy(),
             "ps": (nodes.dependencia == "Particular Subvencionado").to_numpy(),
             "tp": flags.tp_3medio.reindex(nodes.rbd).to_numpy(bool)}
    return dict(edges=edges, nodes=nodes, by_grade=by_grade, sidx=sidx, ei=ei, ej=ej, M=M, D=D,
                attrs=attrs)


def run_spec(city, year, diryear, spec, n_shuffles, tpf, seed):
    o = observed(city, year, diryear, spec)
    M, attrs, D = o["M"], o["attrs"], o["D"]
    # equal Leiden restarts on the real and the null networks (P5; old step 17 used 20 / 3)
    seeds = range(N_LEIDEN_SEEDS)
    obs = statistics(M, attrs, D, seeds=seeds, n_iterations=N_ITERATIONS)
    rows = []
    t0 = time.time()
    for k, Mk in enumerate(shuffled_networks(o["by_grade"], o["sidx"], n_shuffles, tpf, seed)):
        rows.append(statistics(Mk, attrs, D, seeds=seeds, n_iterations=N_ITERATIONS))
        if (k + 1) % 250 == 0:
            print(f"  [{spec}] {k + 1}/{n_shuffles} null networks, {time.time() - t0:.0f} s",
                  flush=True)
    null = pd.DataFrame(rows)
    N = len(null)
    top = []
    for st, v in obs.items():
        x = null[st].to_numpy(float)
        sd = x.std()
        top.append({"statistic": st, "observed": v, "null_mean": x.mean(), "null_sd": sd,
                    "z": (v - x.mean()) / sd if sd > 0 else np.nan,
                    "p_upper": (1 + (x >= v - 1e-12).sum()) / (N + 1),
                    "p_lower": (1 + (x <= v + 1e-12).sum()) / (N + 1)})
    top = pd.DataFrame(top)
    assert np.allclose(null.total_weight, obs["total_weight"]), "total weight not fixed by the null"
    n = len(o["nodes"])
    out = [f"[{spec}] {CITIES[city]['label']} (comunas {CITIES[city]['comunas']}), SAE {year}, "
           f"cod_nivel {SPECS[spec]['niveles']}: {n} schools, {len(o['edges']):,} edges",
           f"\n== statistics vs {N:,} shuffles (within-grade curveball, seed {seed}, "
           f"{tpf} trades per family; Leiden best of {N_LEIDEN_SEEDS} seeds on the observed "
           "and on every null network) ==",
           top.round(4).to_string(index=False)]
    return top, null, out, time.time() - t0


def _null_bounds(city: str, year: int, df: pd.DataFrame):
    """Exact 2.5–97.5% null intervals from saved <spec>_null_statistics.parquet when available,
    falling back to null_mean ± 2*null_sd from the CSV."""
    pdir = proc_dir(STAGE, city_tag(city, year))
    lo_map, hi_map = {}, {}
    for spec in GRADES:
        pq = pdir / f"{spec}_null_statistics.parquet"
        if pq.exists():
            nd = pd.read_parquet(pq)
            for col in nd.columns:
                vals = nd[col].dropna().to_numpy(float)
                if len(vals):
                    lo_map[(spec, col)], hi_map[(spec, col)] = np.percentile(vals, [2.5, 97.5])
    lo, hi = [], []
    for _, r in df.iterrows():
        k = (r["spec"], r["statistic"])
        if k in lo_map:
            lo.append(lo_map[k])
            hi.append(hi_map[k])
        else:
            sd = float(r["null_sd"]) if pd.notna(r["null_sd"]) else 0.0
            lo.append(float(r["null_mean"]) - 2.0 * sd)
            hi.append(float(r["null_mean"]) + 2.0 * sd)
    return df.assign(null_lo=lo, null_hi=hi)


def plot_city_stats(city: str, year: int, df: pd.DataFrame, path: Path) -> None:
    """Per-city observed vs popularity-null (1,000 curveball shuffles) summary across grades."""
    d = _null_bounds(city, year, df)
    y = np.arange(len(GRADES))[::-1]
    glabels = [SPECS[s].get("short", SPECS[s]["label"]) for s in GRADES]
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.2), sharey=True)
        for ax, (stat, title, has_zero) in zip(axes.flat, PLOT_STATS):
            sub = d[d.statistic == stat].set_index("spec").reindex(GRADES)
            if has_zero:
                ax.axvline(0.0, color="#b5b4ac", lw=0.85, ls="--", zorder=1)
            for yi, s in zip(y, GRADES):
                r = sub.loc[s]
                if pd.isna(r["observed"]):
                    continue
                ax.plot([r["null_mean"], r["observed"]], [yi, yi], color="#d6d5ce", lw=1.2, zorder=2)
                ax.plot([r["null_lo"], r["null_hi"]], [yi, yi], color="#7a7a75", lw=4.5,
                        solid_capstyle="round", alpha=0.65, zorder=3)
            ax.scatter(sub["null_mean"], y, s=26, color="#6b6b66", edgecolors="white",
                       linewidths=0.5, zorder=4, label="null mean (95% band)")
            ax.scatter(sub["observed"], y, s=46, color=PALETTE[0], edgecolors="white",
                       linewidths=0.7, zorder=5, label="observed network")
            ax.set_title(title, fontsize=8.5, color="#1f1f1d", loc="left")
            ax.set_yticks(y)
            ax.set_yticklabels(glabels)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.grid(axis="x", color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        handles = [
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE[0],
                             markeredgecolor="white", ms=6.5, label="observed network"),
            mpl.lines.Line2D([], [], marker="o", color="#7a7a75", lw=4.5, alpha=0.7,
                             markerfacecolor="#6b6b66", markeredgecolor="white", ms=5,
                             label="popularity null: mean and 95% interval (1,000 curveball shuffles)"),
        ]
        fig.legend(handles=handles, loc="lower left", ncol=2, fontsize=7.8,
                   bbox_to_anchor=(0.01, 0.035))
        fig.tight_layout(rect=(0, 0.09, 1, 0.93), w_pad=0.9, h_pad=1.2)
        fig.text(0.01, 0.005,
                 "Within-grade curveball null fixes list lengths and school popularity (not geography). "
                 "Barrat weighted clustering omitted because it saturates on dense projections.",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: network statistics vs. popularity null",
                  "Every grade departs strongly from popularity-only mixing across distance, modularity, and school attributes")
        save(fig, path, dpi=200)
        plt.close(fig)


def plot_cross_city_stats(year: int) -> Path:
    """5-city × 6-grade headline summary comparing observed statistics vs. popularity null."""
    frames = []
    for city in CITY_ORDER:
        tag, ft = city_tag(city, year), file_tag(city, year)
        csv_p = out_dir(STAGE, tag) / f"statistics_vs_null_{ft}.csv"
        if not csv_p.exists():
            continue
        df = _null_bounds(city, year, pd.read_csv(csv_p))
        df["city"] = city
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    y = np.arange(len(CITY_ORDER))[::-1]
    clabels = [f"{CITIES[c]['code']}\n{CITIES[c]['label']}" for c in CITY_ORDER]
    grade_offsets = np.linspace(0.22, -0.22, len(GRADES))
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.8), sharey=True)
        for ax, (stat, title, has_zero) in zip(axes.flat, CROSS_STATS):
            sub = all_df[all_df.statistic == stat]
            if has_zero:
                ax.axvline(0.0, color="#b5b4ac", lw=0.85, ls="--", zorder=1)
            for yi, city in zip(y, CITY_ORDER):
                cs = sub[sub.city == city].set_index("spec").reindex(GRADES)
                # Pooled null envelope across the 6 grades (bar) + per-grade observed points
                nlo = float(cs["null_lo"].min())
                nhi = float(cs["null_hi"].max())
                nmean = float(cs["null_mean"].mean())
                ax.fill_betweenx([yi - 0.26, yi + 0.26], nlo, nhi, color="#c8c7c0", alpha=0.45,
                                 lw=0, zorder=2)
                ax.plot([nmean, nmean], [yi - 0.26, yi + 0.26], color="#6b6b66", lw=1.4, zorder=3)
                for gi, spec in enumerate(GRADES):
                    ov = cs.loc[spec, "observed"]
                    if pd.notna(ov):
                        ax.scatter([ov], [yi + grade_offsets[gi]], s=28, color=PALETTE[gi],
                                   edgecolors="white", linewidths=0.45, zorder=5)
            ax.set_title(title, fontsize=8.8, color="#1f1f1d", loc="left")
            ax.set_yticks(y)
            ax.set_yticklabels(clabels, fontsize=7.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.grid(axis="x", color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        handles = [mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE[i],
                                    markeredgecolor="white", ms=5.5,
                                    label=SPECS[s].get("short", SPECS[s]["label"]))
                   for i, s in enumerate(GRADES)]
        handles.append(mpl.patches.Patch(facecolor="#c8c7c0", alpha=0.65,
                                         label="popularity null (95% range across grades; line = mean)"))
        fig.legend(handles=handles, loc="lower left", ncol=4, fontsize=7.5,
                   bbox_to_anchor=(0.01, 0.03))
        fig.tight_layout(rect=(0, 0.11, 1, 0.93), w_pad=0.9, h_pad=1.2)
        fig.text(0.01, 0.005,
                 "Each dot = observed grade network; gray band = min–max of 95% popularity-null intervals "
                 "(1,000 curveball shuffles per grade). Barrat clustering omitted (saturated).",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"Five Chilean urban areas, SAE {year}: observed statistics vs. popularity null",
                  "Geography and school-attribute sorting dominate raw co-listing far beyond popularity in all 30 grade networks")
        out_path = out_dir(STAGE) / f"fig_statistics_vs_null_cross_city_{year}.png"
        save(fig, out_path, dpi=200)
        plt.close(fig)
    return out_path


def main(a):
    if a.cross_city:
        p = plot_cross_city_stats(a.year)
        print(f"wrote {p}")
        if a.plots_only:
            return
    tag, ft = city_tag(a.city, a.year), file_tag(a.city, a.year)
    pdir, od = proc_dir(STAGE, tag), out_dir(STAGE, tag)
    pdir.mkdir(parents=True, exist_ok=True)
    od.mkdir(parents=True, exist_ok=True)
    if a.plots_only:
        df = pd.read_csv(od / f"statistics_vs_null_{ft}.csv")
        fig_p = od / f"fig_statistics_vs_null_{ft}.png"
        plot_city_stats(a.city, a.year, df, fig_p)
        print(f"wrote {fig_p} (--plots-only)")
        return

    tops, text = [], []
    for spec in a.specs:
        top, null, out, secs = run_spec(a.city, a.year, a.diryear, spec, a.n_shuffles, a.tpf,
                                        a.seed)
        null.to_parquet(pdir / f"{spec}_null_statistics.parquet", index=False)
        tops.append(top.assign(spec=spec)[["spec"] + list(top.columns)])
        text += out + [""]
        print("\n".join(out), flush=True)
        print(f"  [{spec}] {secs:.0f} s\n", flush=True)
    all_df = pd.concat(tops, ignore_index=True)
    all_df.to_csv(od / f"statistics_vs_null_{ft}.csv", index=False)
    (od / f"statistics_vs_null_{ft}.txt").write_text("\n".join(text))
    plot_city_stats(a.city, a.year, all_df, od / f"fig_statistics_vs_null_{ft}.png")
    print(f"wrote {od}/statistics_vs_null_{ft}.{{csv,txt}}, fig_statistics_vs_null_{ft}.png and "
          f"{pdir}/<spec>_null_statistics.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--specs", nargs="+", default=GRADES, choices=GRADES)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-shuffles", type=int, default=1000)
    p.add_argument("--tpf", type=int, default=10)
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--cross-city", action="store_true")
    main(p.parse_args())
