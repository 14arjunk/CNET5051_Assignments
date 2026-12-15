"""Stage 20, step 23: CCDFs against the shuffle null, with 95% bands and a Monte Carlo KS test.

Moved from the class repo's src/20_ccdf_null.py (logic unchanged; inputs now come from
the new pipeline and any city in shared/config.py CITIES works).

For each grade spec of a city network (shared.config.GRADES), using the same 1,000
within-grade curveball shuffles as the edge tests (seed 1, 10 trades per family;
shared.nulls, regenerated from the seed):

  1. lift per school pair: r_ij = M_ij / (M_i M_j / 2Z), observed co-applications over
     the configuration expectation (strengths M_i and Z from the same network). All
     n(n-1)/2 pairs are included (pairs never co-listed have r = 0).
     r = 1 is where φ with 2Z is 0; r = 2 is where Candia's φ is 0.
  2. distance of co-applications: CCDF(d) = share of all co-applications between
     schools at least d km apart (pairs weighted by M_ij; great-circle km between the
     schools' directory coordinates).
  3. family list length (number of city schools listed; continuity rows dropped;
     all families, including those listing one school). Data description, no null.

The shuffle ensemble is the null distribution; the test statistic is the distance
between curves. For each CCDF: the null band is the pointwise 2.5-97.5 percentile of
the 1,000 null curves; the Monte Carlo KS test compares D_obs = max |CCDF_obs - mean
null| with D_k = max |CCDF_k - mean null| for each null network k (on a fixed grid),
p = (1 + #{D_k >= D_obs}) / (N + 1). Unlike the textbook two-sample KS test, this needs
no independence between pairs (pairs share schools) and does not depend on pooling
1,000 networks into one huge sample.

Distance figure, x axis (display only; rule adopted 2026-12-13, see
docs/distance_cut_proposal.md; shared.figures.axis_cut): the axis ends at the
smallest whole km beyond which the real curve, the null mean and the null band's upper
edge (97.5th percentile) all stay below 1% in every grade of the city. One cut per city:
the six grade panels share the x axis. The figure states the cut, the full range and the
largest share of real and null-mean co-applications beyond the cut in any grade (upper
bounds, read from the stored curves at the largest grid point <= the cut). The stored
curves, the KS tests and every number use the full distance range.

The old step asserted each shuffle's φ (2Z) against its saved null array; that check is
now in verification/compare_stage20_ccdf_class_repo.py (against the class repo's arrays,
using shuffled_matrices() below). Here each shuffle's margins are asserted instead
(shared.nulls.check_margins; uses no random numbers, so the sequence is unchanged).

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/00_data_preparation/ (SAE applications, school attributes)
Outputs (refuse to overwrite):
  data/processed/20_popularity_null/<city>_<year>/
      <spec>_ccdf_curves.npz    grids, observed curves, null curves, D values, list lengths
      <spec>_ccdf_summary.csv   one row per spec
  outputs/20_popularity_null/<city>_<year>/   (--figures; CODE = shared.config.file_tag)
      fig_ccdf_lift_<CODE>_<year>.png, fig_ccdf_distance_<CODE>_<year>.png,
      fig_ccdf_list_length_<CODE>_<year>.png, ccdf_summary_<CODE>_<year>.csv,
      ccdf_report_<CODE>_<year>.txt

Usage:  python src/20_popularity_null/23_ccdf_null.py --city antofagasta --year 2024 [--spec prek k]
        python src/20_popularity_null/23_ccdf_null.py --city antofagasta --year 2024 --figures
"""

import argparse
import random
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, axis_cut, save  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.networks import city_applications, family_lists, load_network  # noqa: E402
from shared.nulls import check_margins, comatrix, curveball  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "20_popularity_null"
LIFT_GRID = np.geomspace(0.01, 100, 241)


def curves_path(city, year, spec):
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_ccdf_curves.npz"


def summary_path(city, year, spec):
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_ccdf_summary.csv"


def lift_values(M):
    """r_ij for all pairs i < j."""
    s = M.sum(axis=1)
    twoZ = s.sum()
    iu = np.triu_indices(len(M), 1)
    exp = np.outer(s, s)[iu] / twoZ
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(exp > 0, M[iu] / exp, 0.0)


def ccdf_points(values, grid):
    """Share of values >= each grid point."""
    v = np.sort(values)
    return 1 - np.searchsorted(v, grid, side="left") / len(v)


def ccdf_weighted(d, w, grid):
    """Share of total weight w at distance >= each grid point."""
    order = np.argsort(d)
    d, w = d[order], w[order]
    tail = np.r_[np.cumsum(w[::-1])[::-1], 0.0]
    return tail[np.searchsorted(d, grid, side="left")] / w.sum()


def mc_ks(obs, null):
    m = null.mean(axis=0)
    d_obs = np.abs(obs - m).max()
    d_null = np.abs(null - m).max(axis=1)
    p = (1 + (d_null >= d_obs - 1e-12).sum()) / (len(d_null) + 1)
    return d_obs, d_null, p


def shuffled_matrices(by_grade, sidx, n_shuffles, tpf, seed):
    """Yield the co-occurrence matrix of each shuffled network, in order.

    Same random sequence as old step 20's loop and shared.nulls.null_stratified: one
    random.Random(seed); per shuffle a fresh curveball chain from the observed lists,
    tpf x (families) trades per grade, grades in by_grade order."""
    rng = random.Random(seed)
    for _ in range(n_shuffles):
        rows = []
        for _, orig in by_grade:
            new = curveball(orig, tpf * len(orig), rng)
            check_margins(orig, new)
            rows += new
        yield comatrix(rows, sidx)


def inputs(city, year, diryear, spec):
    """Stage-10 network, family lists and index arrays for one spec (with consistency checks)."""
    edges, nodes = load_network(city, year, spec)
    g = city_applications(city, year, diryear, spec)
    by_grade = family_lists(g)
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    ei, ej = edges.rbd_i.map(sidx).to_numpy(), edges.rbd_j.map(sidx).to_numpy()
    M = comatrix([r for _, l in by_grade for r in l], sidx)
    assert (M[ei, ej] == edges.weight.to_numpy()).all()
    assert np.count_nonzero(np.triu(M, 1)) == len(edges), "co-listed pairs differ from the edge table"
    return edges, nodes, g, by_grade, sidx, ei, ej, M


def run(city, year, diryear, spec, n_shuffles=1000, tpf=10, seed=1):
    out = curves_path(city, year, spec)
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    t0 = time.time()
    edges, nodes, g, by_grade, sidx, ei, ej, M = inputs(city, year, diryear, spec)
    lat, lon = nodes.lat.to_numpy(float), nodes.lon.to_numpy(float)
    assert np.isfinite(lat).all() and np.isfinite(lon).all(), "a school has no coordinates"
    D = distances_km(lat, lon)
    iu = np.triu_indices(len(M), 1)
    dist_grid = np.linspace(0, np.ceil(D.max()), 241)

    obs_lift = ccdf_points(lift_values(M), LIFT_GRID)
    obs_dist = ccdf_weighted(D[iu], M[iu], dist_grid)
    null_lift = np.empty((n_shuffles, len(LIFT_GRID)))
    null_dist = np.empty((n_shuffles, len(dist_grid)))
    share = np.empty((n_shuffles, 2))
    for k, Mk in enumerate(shuffled_matrices(by_grade, sidx, n_shuffles, tpf, seed)):
        lk = lift_values(Mk)
        null_lift[k] = ccdf_points(lk, LIFT_GRID)
        null_dist[k] = ccdf_weighted(D[iu], Mk[iu], dist_grid)
        share[k] = [(lk >= 1).mean(), (lk >= 2).mean()]
        if (k + 1) % 250 == 0:
            print(f"  [{spec}] {k + 1}/{n_shuffles} shuffles, {time.time() - t0:.0f} s", flush=True)
    lo_ = lift_values(M)
    d1, dn1, p1 = mc_ks(obs_lift, null_lift)
    d2, dn2, p2 = mc_ks(obs_dist, null_dist)

    # family list lengths (all families, continuity rows dropped), from the same rows as
    # the stage-10 network: their total equals the network's total popularity
    k_len = g.drop_duplicates(["mrun", "rbd"]).groupby("mrun").size().to_numpy()
    assert k_len.sum() == nodes.popularity.sum()

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lift_grid=LIFT_GRID, dist_grid=dist_grid, obs_lift=obs_lift,
                        obs_dist=obs_dist, null_lift=null_lift, null_dist=null_dist,
                        d_null_lift=dn1, d_null_dist=dn2, null_share=share, list_len=k_len)
    pd.DataFrame([{
        "spec": spec, "pairs": len(lo_), "share_lift_ge1_obs": (lo_ >= 1).mean(),
        "share_lift_ge1_null_mean": share[:, 0].mean(),
        "share_lift_ge1_null_p025": np.percentile(share[:, 0], 2.5),
        "share_lift_ge1_null_p975": np.percentile(share[:, 0], 97.5),
        "share_lift_ge2_obs": (lo_ >= 2).mean(), "share_lift_ge2_null_mean": share[:, 1].mean(),
        "share_lift_ge2_null_p975": np.percentile(share[:, 1], 97.5),
        "ks_lift_D_obs": d1, "ks_lift_D_null_max": dn1.max(), "ks_lift_p": p1,
        "ks_dist_D_obs": d2, "ks_dist_D_null_max": dn2.max(), "ks_dist_p": p2,
        "families": len(k_len), "list_len_mean": k_len.mean(), "list_len_median": np.median(k_len),
        "list_len_max": k_len.max(), "share_len1": (k_len == 1).mean(),
        "share_len_ge5": (k_len >= 5).mean()}]).to_csv(summary_path(city, year, spec), index=False)
    print(f"[{spec}] done in {time.time() - t0:.0f} s: KS lift D {d1:.3f} (null max {dn1.max():.3f}), "
          f"p {p1:.4f}; KS distance D {d2:.3f} (null max {dn2.max():.3f}), p {p2:.4f}")


# ---------------------------------------------------------------- figures
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY, INK, INK2, GRID = "#9a9a94", "#1f1f1d", "#6b6b66", "#ecebe5"


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def figures(city, year):
    mpl.rcParams["font.family"] = FONT          # as the old figstyle import did
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#d6d5ce", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "axes.titlesize": 9, "legend.frameon": False})
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    names = {q: od / f"{q}_{ft}.{ext}" for q, ext in
             [("fig_ccdf_lift", "png"), ("fig_ccdf_distance", "png"), ("fig_ccdf_list_length", "png"),
              ("ccdf_summary", "csv"), ("ccdf_report", "txt")]}
    for p in names.values():
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    od.mkdir(parents=True, exist_ok=True)
    S = pd.concat([pd.read_csv(summary_path(city, year, s)) for s in GRADES])
    C = {s: np.load(curves_path(city, year, s)) for s in GRADES}
    where = f"{CITIES[city]['label']}, SAE {year}"

    for key, fname, xlab, ylab, title in [
            ("lift", "fig_ccdf_lift", "lift r = observed / configuration expectation (log scale)",
             "share of school pairs with lift ≥ r",
             f"Co-application lift per school pair, {where}: real vs. 1,000 shuffled networks, by grade"),
            ("dist", "fig_ccdf_distance", "distance between the two schools (km)",
             "share of co-applications at ≥ d km",
             f"Distance between co-listed schools, {where}: real vs. 1,000 shuffled networks, by grade")]:
        # slide size (backup); x shared in both figures (distance: one cut per city)
        fig, axes = plt.subplots(2, 3, figsize=(8, 3.6), sharey=True, sharex=True)
        width = 0.0
        for ax, s in zip(axes.ravel(), GRADES):
            c = C[s]
            x = c[f"{key}_grid"]
            nl = c[f"null_{key}"]
            lo, hi = np.percentile(nl, [2.5, 97.5], axis=0)
            width = max(width, float((hi - lo).max()))
            ax.fill_between(x, lo, hi, color=GRAY, alpha=0.35, lw=0, label="null, 95% band")
            ax.plot(x, nl.mean(axis=0), color=GRAY, lw=1.4, label="null, mean")
            ax.plot(x, c[f"obs_{key}"], color=SLOT[0], lw=2, label="real network")
            r = S.set_index("spec").loc[s]
            p = r[f"ks_{key}_p"]
            ax.set_title(SPECS[s]["label"])
            ptxt = "p < 0.001 (floor)" if p <= 1 / 1001 + 1e-12 else f"p = {p:.3f}"
            # D and the null max on separate lines (narrower than the old one-line version,
            # whose text ran into the r = 1 line), on a white backing
            ax.text(0.97, 0.95, f"Monte Carlo KS\nD = {r[f'ks_{key}_D_obs']:.2f}\n"
                    f"(null max {r[f'ks_{key}_D_null_max']:.2f})\n{ptxt}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color=INK2, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
            if key == "lift":
                ax.set_xscale("log")
                for v, ls, lab in [(1, "--", "r = 1: φ (2Z) = 0"), (2, "-", "r = 2: Candia's φ = 0")]:
                    ax.axvline(v, color=INK2 if v == 1 else INK, lw=0.9, ls=ls, label=lab)
            style(ax)
        # one shared axis label per direction (per-panel labels overlapped in the old figure)
        h, l = axes[0, 0].get_legend_handles_labels()
        if key == "lift":
            fig.legend(h, l, loc="lower center", ncol=len(h))
            fig.tight_layout(rect=(0.02, 0.1, 1, 1))
            fig.supxlabel(xlab, y=0.065, fontsize=8, color=INK2)
            fig.supylabel(ylab, x=0.0, fontsize=8, color=INK2)
            # the band's width is measured, not asserted (it can be wide in sparse networks)
            add_title(fig, title, f"The null's pointwise 95% band is drawn in gray; its maximum "
                                  f"width in any grade is {width:.2f}")
        else:
            # x axis cut (display only; see the docstring): one cut for all grades
            cut, beyond = axis_cut([C[s]["dist_grid"] for s in GRADES],
                                   [C[s]["obs_dist"] for s in GRADES],
                                   [C[s]["null_dist"] for s in GRADES], threshold=0.01)
            full = max(float(C[s]["dist_grid"][-1]) for s in GRADES)
            axes[0, 0].set_xlim(0, cut)
            # legend raised clear of the two-line footnote; x label and panels moved up to
            # match (2026-12-13; the legend used to touch the footnote)
            fig.legend(h, l, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, 0.06))
            fig.tight_layout(rect=(0.02, 0.16, 1, 1))
            fig.supxlabel(xlab, y=0.13, fontsize=8, color=INK2)
            fig.supylabel(ylab, x=0.0, fontsize=8, color=INK2)
            fig.text(0.5, 0.0, f"x axis cut at {cut:g} km (full range {full:g} km): the smallest "
                     f"whole km beyond which the real curve, the null mean and the band's upper "
                     f"edge stay below 1% in every grade.\nShares beyond the cut are upper bounds "
                     f"read from the stored curves. The KS tests use the full range.",
                     ha="center", va="bottom", fontsize=7, color=INK2)
            add_title(fig, title, f"Gray: the null's 95% band (max width {width:.2f}). Cut at "
                                  f"{cut:g} km: beyond it lie ≤ {100 * beyond[:, 0].max():.2f}% of "
                                  f"real and ≤ {100 * beyond[:, 1].max():.2f}% of null-mean "
                                  f"co-applications in any grade.")
            print(f"distance figure: x axis cut at {cut:g} km (full range {full:g} km); beyond it "
                  f"<= {100 * beyond[:, 0].max():.2f}% real, <= {100 * beyond[:, 1].max():.2f}% "
                  f"null mean (max over grades)")
        save(fig, names[fname], dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, s in enumerate(GRADES):
        k = C[s]["list_len"]
        x = np.arange(1, k.max() + 1)
        ax.plot(x, ccdf_points(k, x), color=SLOT[i], lw=2, marker="o", ms=3,
                label=f"{SPECS[s]['label']} (mean {k.mean():.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("schools listed in the city (k)")
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))   # k is a count
    ax.set_ylabel("share of families listing ≥ k schools (log)")
    ax.legend()
    style(ax)
    fig.tight_layout()
    add_title(fig, f"Number of city schools each family lists, by grade ({where})")
    save(fig, names["fig_ccdf_list_length"], dpi=200)
    plt.close(fig)

    S.to_csv(names["ccdf_summary"], index=False)
    head = (f"{CITIES[city]['label']} (comunas {CITIES[city]['comunas']}), SAE {year}: CCDFs vs. "
            "1,000 within-grade curveball shuffles (seed 1, 10 trades per family)\n")
    # grades as columns; object dtype keeps the integer rows (pairs, families) as integers
    # (indexing by spec drops the stray row of 0s the concatenated summaries' index printed)
    table = S.set_index("spec").round(4).astype(object).T.to_string()
    names["ccdf_report"].write_text(head + table + "\n")
    print(head + table)
    print(f"wrote {od}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    ap.add_argument("--spec", nargs="+", default=GRADES, choices=GRADES)
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    if a.figures:
        figures(a.city, a.year)
    else:
        for s in a.spec:
            run(a.city, a.year, a.diryear, s)
