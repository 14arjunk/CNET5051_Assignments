"""Stage 20, step 27: school strength per listing, s_i / p_i, against the rung-1 curveball null.

For each grade network of a city (shared.config.GRADES):

  strength    s_i = sum_j M_ij, M = B^T B with zero diagonal (B = family x school incidence),
              so s_i = sum_f B_fi (k_f - 1).
  popularity  p_i = sum_f B_fi: all families listing school i, including one-school lists
              (nodes.popularity). The curveball null shuffles only families with >= 2 city
              schools and leaves one-school families in place, so p_i is the same in every
              null draw.
  s_i / p_i   listing-weighted mean number of other city schools on the lists that include
              school i; a one-school list counts as 0 (the paper's definition, draft_5051 §2.1).
              Schools with p_i = 0 would be dropped and counted (none in SAE 2024).
  robustness  the same test with p_i = popularity_ge2 (families listing i among >= 2 city
              schools, src/KNOWN_ISSUES.md P8), also fixed by the null; schools with
              popularity_ge2 = 0 are dropped there. Reported in the *_ge2 columns.

The null strengths are read from step 26
(data/processed/20_popularity_null/<city>_2024/<spec>_netstats_null.npz, key strength,
1,000 seed-1 draws x schools, columns in node-table order, key rbd). Nothing is resampled.

Test: the Monte Carlo KS design of step 23 (mc_ks, ccdf_points imported from there). The
CCDF of s/p over schools is evaluated on a fixed grid (every observed value plus 1,001
quantiles of the pooled null values). D0 = max |CCDF_obs - mean null CCDF|, D_b likewise
for each null draw, p = (1 + #{D_b >= D0}) / (N + 1). No textbook KS p values.

Also reported per grade: observed median, mean and standard deviation of s/p across
schools, and the null mean and 2.5-97.5% band of the same statistic over draws (the null
fixes total strength and every p_i but not these), with one-sided empirical p values for
the standard deviation.

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/00_data_preparation/ (SAE applications, offer file)
         data/processed/20_popularity_null/<city>_<year>/<spec>_netstats_null.npz
Outputs: outputs/20_popularity_null/<city>_<year>/
             strength_per_listing_<CODE>_<year>.{csv,txt}
             fig_ccdf_strength_per_listing_<CODE>_<year>.png        (--figures)
             fig_map_strength_per_listing_ANF_<year>.png            (--figures, Antofagasta)
         outputs/20_popularity_null/strength_per_listing_summary_<year>.csv   (--all)

The map uses Esri tiles through contextily (shared.figures.basemap); without contextily
or internet it falls back to a plain longitude/latitude plot and says so in the figure.

Usage:  python src/20_popularity_null/27_strength_per_listing.py --city antofagasta --year 2024 [--figures]
        python src/20_popularity_null/27_strength_per_listing.py --all --year 2024 [--figures]
        python src/20_popularity_null/27_strength_per_listing.py --city antofagasta --spec medio1 --no-write
"""

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import (COPAY_EDGE, FONT, FREE_EDGE, MUTED, add_title,  # noqa: E402
                            basemap, map_window, save)
from shared.networks import (city_applications, family_incidence, family_lists,  # noqa: E402
                             load_network, school_flags)
from shared.nulls import comatrix  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402

# step 23's file name starts with a digit, so load it by path (its main block does not run)
_spec23 = importlib.util.spec_from_file_location("ccdf_null_23", HERE / "23_ccdf_null.py")
_m23 = importlib.util.module_from_spec(_spec23)
_spec23.loader.exec_module(_m23)
mc_ks, ccdf_points = _m23.mc_ks, _m23.ccdf_points

STAGE = "20_popularity_null"
DIRYEAR = 2024
N_DRAWS = 1000
GRAY, INK, INK2, GRID, BLUE = "#9a9a94", "#1f1f1d", "#6b6b66", "#ecebe5", "#257de0"


def null_path(city, year, spec):
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_netstats_null.npz"


def observed(city, year, spec):
    """Node table, observed strength, all-family popularity, popularity_ge2 and the stage-10
    edge table, with checks."""
    edges, nodes = load_network(city, year, spec)
    g = city_applications(city, year, DIRYEAR, spec)
    by_grade = family_lists(g)
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    lists = [r for _, l in by_grade for r in l]
    M = comatrix(lists, sidx)
    ei, ej = edges.rbd_i.map(sidx).to_numpy(), edges.rbd_j.map(sidx).to_numpy()
    assert (M[ei, ej] == edges.weight.to_numpy()).all(), "M differs from the edge table"
    assert np.count_nonzero(np.triu(M, 1)) == len(edges)
    s = M.sum(axis=1)
    # s_i = sum_f B_fi (k_f - 1) over all families (one-school lists add 0)
    B, _ = family_incidence(city, year, DIRYEAR, spec, nodes.rbd.to_numpy())
    k = np.asarray(B.sum(axis=1)).ravel()
    s_B = np.asarray(B.T @ (k - 1)).ravel()
    assert np.allclose(s, s_B), "strength from M differs from sum_f B_fi (k_f - 1)"
    # strength from the edge table (stage-10 network)
    s_E = np.bincount(ei, edges.weight, len(nodes)) + np.bincount(ej, edges.weight, len(nodes))
    assert np.allclose(s, s_E), "strength differs from the edge table"
    p = np.zeros(len(nodes), int)
    for r in lists:
        for x in r:
            p[sidx[x]] += 1
    p_B = np.asarray(B[k >= 2].sum(axis=0)).ravel()
    assert (p == p_B).all(), "popularity_ge2 differs between family lists and B"
    p_all = np.asarray(B.sum(axis=0)).ravel()
    assert (p_all == nodes.popularity.to_numpy()).all(), "all-family popularity differs from nodes"
    assert (p <= p_all).all()
    return nodes, edges, s, p_all, p


def run_one(task):
    city, year, spec = task
    t0 = time.time()
    nodes, edges, s, p, p_ge2 = observed(city, year, spec)
    z = np.load(null_path(city, year, spec))
    assert (z["rbd"] == nodes.rbd.to_numpy()).all(), "npz rbd order differs from the node table"
    S = z["strength"].astype(float)
    assert S.shape == (N_DRAWS, len(nodes))
    assert np.allclose(S.sum(axis=1), s.sum()), "a null draw changes total strength"

    def ks(pop):
        keep = pop > 0
        assert (s[~keep] == 0).all() and (S[:, ~keep] == 0).all(), "a p = 0 school has strength"
        r_obs, R = s[keep] / pop[keep], S[:, keep] / pop[keep]
        grid = np.unique(np.r_[r_obs, np.quantile(R, np.linspace(0, 1, 1001))])
        c_obs = ccdf_points(r_obs, grid)
        c_null = np.stack([ccdf_points(x, grid) for x in R])
        return keep, r_obs, R, grid, c_obs, c_null, *mc_ks(c_obs, c_null)

    keep, r_obs, R, grid, c_obs, c_null, d0, d_null, p_ks = ks(p)
    keep2, r_obs2, R2, _, _, _, d0_2, d_null_2, p_ks_2 = ks(p_ge2)

    def band(x):
        return x.mean(), np.percentile(x, 2.5), np.percentile(x, 97.5)

    med_n, mean_n, sd_n = np.median(R, axis=1), R.mean(axis=1), R.std(axis=1)
    sd_obs = r_obs.std()
    row = dict(city=city, code=CITIES[city]["code"], spec=spec, n_schools=len(nodes),
               n_dropped_p0=int((~keep).sum()), n_used=int(keep.sum()),
               median_obs=np.median(r_obs), **dict(zip(
                   ["median_null_mean", "median_null_lo", "median_null_hi"], band(med_n))),
               mean_obs=r_obs.mean(), **dict(zip(
                   ["mean_null_mean", "mean_null_lo", "mean_null_hi"], band(mean_n))),
               sd_obs=sd_obs, **dict(zip(["sd_null_mean", "sd_null_lo", "sd_null_hi"], band(sd_n))),
               sd_p_upper=(1 + (sd_n >= sd_obs - 1e-12).sum()) / (N_DRAWS + 1),
               sd_p_lower=(1 + (sd_n <= sd_obs + 1e-12).sum()) / (N_DRAWS + 1),
               ks_D0=d0, ks_D_null_p95=np.percentile(d_null, 95), ks_D_null_max=d_null.max(),
               ks_p=p_ks, n_null=N_DRAWS,
               n_dropped_ge2=int((~keep2).sum()), median_obs_ge2=np.median(r_obs2),
               median_null_mean_ge2=np.median(R2, axis=1).mean(), ks_D0_ge2=d0_2,
               ks_D_null_max_ge2=d_null_2.max(), ks_p_ge2=p_ks_2)
    curves = dict(grid=grid, obs=c_obs, mean=c_null.mean(axis=0),
                  lo=np.percentile(c_null, 2.5, axis=0), hi=np.percentile(c_null, 97.5, axis=0),
                  xmax=max(r_obs.max(), np.quantile(R, 0.999)))
    return dict(row=row, curves=curves, nodes=nodes, edges=edges, s=s, p=p,
                secs=time.time() - t0)


# ---------------------------------------------------------------- tables
TXT = ("Strength per listing s_i / p_i against the rung-1 curveball null. s_i = sum_j M_ij "
       "(M = B^T B, zero diagonal). p_i = all families listing school i, including one-school "
       "lists, which the null leaves in place, so p_i is fixed. s_i / p_i is the listing-weighted "
       "mean number of other city schools on the lists that include school i (a one-school list "
       "counts as 0). Schools with p_i = 0 would be dropped (n_dropped_p0). Robustness columns "
       "*_ge2 repeat the test with p_i = families listing i among at least two city schools "
       "(also fixed by the null; schools with no such family dropped, n_dropped_ge2). "
       "Null: {N} seed-1 draws from step 26 "
       "(<spec>_netstats_null.npz). For median, mean and sd of s/p across schools: observed, "
       "null mean and 2.5-97.5% band over draws. sd_p_upper and sd_p_lower are one-sided "
       "empirical p values (1 + count) / (N + 1). Monte Carlo KS: D0 = max |CCDF_obs - mean "
       "null CCDF| on a grid of every observed value plus 1,001 pooled-null quantiles, D_b "
       "likewise per draw, ks_p = (1 + #{{D_b >= D0}}) / (N + 1); the floor is 1/(N + 1).")


def write_city(city, year, results, force):
    od, ft = out_dir(STAGE, city_tag(city, year)), file_tag(city, year)
    od.mkdir(parents=True, exist_ok=True)
    T = pd.DataFrame([r["row"] for r in results])
    f = od / f"strength_per_listing_{ft}.csv"
    assert force or not f.exists(), f"{f} exists; use --force"
    T.to_csv(f, index=False, float_format="%.6g")
    show = T[["spec", "n_schools", "n_dropped_p0", "median_obs", "median_null_mean",
              "median_null_lo", "median_null_hi", "sd_obs", "sd_null_mean", "sd_null_lo",
              "sd_null_hi", "ks_D0", "ks_D_null_max", "ks_p"]]
    n_sig = int((T.ks_p <= 0.05).sum())
    n_sig2 = int((T.ks_p_ge2 <= 0.05).sum())
    wider = int((T.sd_obs > T.sd_null_hi).sum())
    head = (f"{CITIES[city]['label']} ({ft}), SAE {year}: strength per listing\n"
            f"Script: src/20_popularity_null/27_strength_per_listing.py.\n\n"
            + TXT.format(N=N_DRAWS) + "\n\n"
            f"Summary: {n_sig} of {len(T)} grades have KS p <= 0.05. In {wider} of {len(T)} "
            "grades the observed spread of s/p (sd) is above the null's 97.5th percentile. "
            f"Robustness (popularity_ge2 denominator): {n_sig2} of {len(T)} grades have KS "
            "p <= 0.05.\n\n")
    (od / f"strength_per_listing_{ft}.txt").write_text(
        head + show.to_string(index=False, float_format=lambda v: f"{v:.4g}") + "\n")
    print(f"wrote {f} (+ .txt)", flush=True)
    return T


# ---------------------------------------------------------------- figures

def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def rc():
    return {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
            "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
            "axes.titlecolor": INK, "axes.titlesize": 9, "legend.frameon": False}


def fig_ccdf(city, year, results, force):
    od, ft = out_dir(STAGE, city_tag(city, year)), file_tag(city, year)
    f = od / f"fig_ccdf_strength_per_listing_{ft}.png"
    assert force or not f.exists(), f"{f} exists; use --force"
    with mpl.rc_context(rc()):
        fig, axes = plt.subplots(2, 3, figsize=(8, 3.8), sharey=True)
        for ax, r in zip(axes.ravel(), results):
            c, row = r["curves"], r["row"]
            ax.fill_between(c["grid"], c["lo"], c["hi"], step="post", color=GRAY, alpha=0.35,
                            lw=0, label="null, 95% band")
            ax.step(c["grid"], c["mean"], where="post", color=GRAY, lw=1.4, label="null, mean")
            ax.step(c["grid"], c["obs"], where="post", color=BLUE, lw=1.8, label="real network")
            p = row["ks_p"]
            ptxt = ("KS p < 0.001 (floor)" if p <= 1 / (N_DRAWS + 1) + 1e-12
                    else f"KS p = {p:.3f}")
            ax.text(0.97, 0.95, f"Monte Carlo KS\nD = {row['ks_D0']:.2f}\n(null max "
                    f"{row['ks_D_null_max']:.2f})\n{ptxt}", transform=ax.transAxes, ha="right",
                    va="top", fontsize=7, color=INK2, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
            drop = f", {row['n_dropped_p0']} dropped" if row["n_dropped_p0"] else ""
            ax.set_title(f"{SPECS[row['spec']]['label']} (n = {row['n_used']}{drop})")
            ax.set_ylim(0, 1.02)
            ax.set_xlim(right=c["xmax"] * 1.03)
            style(ax)
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3)
        fig.tight_layout(rect=(0.02, 0.09, 1, 1))
        fig.supxlabel("strength per listing s/p (mean number of other city schools on the "
                      "lists that include the school)", y=0.055, fontsize=8, color=INK2)
        fig.supylabel("share of schools with s/p ≥ x", x=0.0, fontsize=8, color=INK2)
        add_title(fig, f"Strength per listing, {CITIES[city]['label']}, SAE {year}: real vs. "
                       f"{N_DRAWS:,} shuffled networks, by grade",
                  "p = all families listing the school, including one-school lists (fixed by "
                  "the null); s/p counts a one-school list as 0 other schools")
        save(fig, f, dpi=200)
        plt.close(fig)
    print(f"wrote {f}", flush=True)


def fig_map(city, year, results, force):
    """Small multiples, one map per grade: size = all-family popularity, color = observed s/p."""
    od, ft = out_dir(STAGE, city_tag(city, year)), file_tag(city, year)
    f = od / f"fig_map_strength_per_listing_{ft}.png"
    assert force or not f.exists(), f"{f} exists; use --force"
    alln = pd.concat([r["nodes"] for r in results]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{DIRYEAR}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    (x0, x1), (y0, y1) = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                                    core=(rural == 0).to_numpy())
    vals = np.concatenate([r["s"][r["p"] > 0] / r["p"][r["p"] > 0] for r in results])
    norm = mpl.colors.Normalize(np.floor(10 * np.percentile(vals, 1)) / 10,
                                np.ceil(10 * np.percentile(vals, 99)) / 10)
    cmap = mpl.colormaps["viridis_r"]
    pmax = max(r["p"].max() for r in results)
    shape = (x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)) / (y1 - y0)
    pw = float(np.clip(6 * shape, 1.6, 9))
    tiles = True
    with mpl.rc_context(rc()):
        fig, axes = plt.subplots(1, 6, figsize=(pw * 6 + 1.2, 6.4), sharex=True, sharey=True)
        n_off = 0
        for ax, r in zip(axes, results):
            nodes, edges, s, p = r["nodes"], r["edges"], r["s"], r["p"]
            lon, lat = nodes.lon.to_numpy(float), nodes.lat.to_numpy(float)
            idx = {x: i for i, x in enumerate(nodes.rbd)}
            ei, ej = edges.rbd_i.map(idx).to_numpy(), edges.rbd_j.map(idx).to_numpy()
            w = edges.weight.to_numpy(float)
            segs = np.stack([np.c_[lon[ei], lat[ei]], np.c_[lon[ej], lat[ej]]], axis=1)
            ax.add_collection(mpl.collections.LineCollection(
                segs, colors="#555555", linewidths=0.15 + 1.2 * w / w.max(), alpha=0.12,
                zorder=1))
            off = (lon < x0) | (lon > x1) | (lat < y0) | (lat > y1)
            n_off = max(n_off, int(off.sum()))
            cx = np.clip(lon, x0 + 0.01 * (x1 - x0), x1 - 0.01 * (x1 - x0))
            cy = np.clip(lat, y0 + 0.01 * (y1 - y0), y1 - 0.01 * (y1 - y0))
            copay = (school_flags(year, DIRYEAR, r["row"]["spec"], nodes.rbd.to_numpy())
                     .copay.to_numpy() == 1)
            size = 12 + 220 * p / pmax
            col = np.where((p > 0)[:, None], cmap(norm(np.where(p > 0, s / np.maximum(p, 1), 0))),
                           mpl.colors.to_rgba("#cccccc"))
            order = np.argsort(-p)       # big markers first, small ones on top
            for mask, mk, ec, lw, sc in [(~copay & ~off, "o", FREE_EDGE, 0.75, 1.0),
                                         (copay & ~off, "D", COPAY_EDGE, 0.95, 0.72),
                                         (~copay & off, "^", FREE_EDGE, 0.75, 1.0),
                                         (copay & off, "^", COPAY_EDGE, 0.95, 1.0)]:
                o = order[mask[order]]
                ax.scatter(cx[o], cy[o], s=size[o] * sc, c=col[o], marker=mk, edgecolors=ec,
                           linewidths=lw, zorder=3)
            row = r["row"]
            ax.set_title(f"{SPECS[row['spec']]['label']}\nmedian s/p {row['median_obs']:.2f} "
                         f"(null {row['median_null_mean']:.2f})")
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
            ax.tick_params(labelsize=6)
            ax.set_xticks([])
            ax.set_yticks([])
        if tiles:
            try:
                for ax in axes:
                    basemap(ax)
            except Exception as e:          # no contextily or no internet: plain lon/lat plot
                tiles = False
                print(f"basemap failed ({type(e).__name__}: {e}); plain lon/lat plot", flush=True)
        fig.subplots_adjust(left=0.01, right=0.93, top=0.86, bottom=0.12, wspace=0.04)
        cax = fig.add_axes([0.945, 0.2, 0.01, 0.6])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, extend="both")
        cb.set_label("observed s/p (other city schools per listing)", color=INK2)
        hs = [plt.scatter([], [], s=12 + 220 * v / pmax, c="#bbbbbb", marker="o",
                          edgecolors="#888888", linewidths=0.5)
              for v in [10, 50, 200] if v <= pmax] + [
              plt.scatter([], [], s=60 * 0.72, c="#bbbbbb", marker="D", edgecolors=COPAY_EDGE,
                          linewidths=0.95),
              plt.scatter([], [], s=40, c="#cccccc", marker="o", edgecolors="#888888"),
              plt.scatter([], [], s=40, c="#bbbbbb", marker="^", edgecolors="#888888")]
        labs = [f"p = {v}" for v in [10, 50, 200] if v <= pmax] + [
            "copay school (diamond)", "gray: p = 0 (no ratio)", "school outside the window"]
        if not any((r["p"] == 0).any() for r in results):      # drop the unused gray entry
            hs, labs = hs[:-2] + hs[-1:], labs[:-2] + labs[-1:]
        fig.legend(hs, labs, loc="lower center", ncol=len(hs), fontsize=7)
        sub = ("Size = p (all families listing the school); color "
               "= observed s/p, one scale for all grades; faint lines = co-application edges")
        if not tiles:
            sub += ". Basemap tiles unavailable: plain longitude/latitude plot"
        add_title(fig, f"Strength per listing by school, {CITIES[city]['label']}, SAE {year}, "
                       "by grade", sub)
        save(fig, f, dpi=200)
        plt.close(fig)
    print(f"wrote {f} (basemap tiles: {'yes' if tiles else 'no'}; at most {n_off} schools "
          f"outside the window per grade)", flush=True)


# ---------------------------------------------------------------- main

def main(a):
    cities = list(CITIES) if a.all else [a.city]
    tasks = [(c, a.year, s) for c in cities for s in a.spec]
    t0 = time.time()
    done = {c: [] for c in cities}
    with ProcessPoolExecutor(max_workers=min(a.workers, 4)) as ex:
        for r in ex.map(run_one, tasks):
            row = r["row"]
            print(f"[{row['code']} {row['spec']}] {r['secs']:.2f} s: n {row['n_used']} "
                  f"(dropped {row['n_dropped_p0']}), median {row['median_obs']:.3f} vs "
                  f"{row['median_null_mean']:.3f}, sd {row['sd_obs']:.3f} vs "
                  f"{row['sd_null_mean']:.3f} [{row['sd_null_lo']:.3f}, {row['sd_null_hi']:.3f}], "
                  f"D0 {row['ks_D0']:.3f} (null max {row['ks_D_null_max']:.3f}), "
                  f"p {row['ks_p']:.4f}", flush=True)
            done[row["city"]].append(r)
    print(f"compute {time.time() - t0:.1f} s", flush=True)
    if a.no_write:
        return
    tabs = []
    for c in cities:
        res = sorted(done[c], key=lambda r: GRADES.index(r["row"]["spec"]))
        tabs.append(write_city(c, a.year, res, a.force))
        if a.figures and len(res) == len(GRADES):
            fig_ccdf(c, a.year, res, a.force)
            if c == "antofagasta":
                fig_map(c, a.year, res, a.force)
    if a.all and len(a.spec) == len(GRADES):
        f = out_dir(STAGE) / f"strength_per_listing_summary_{a.year}.csv"
        assert a.force or not f.exists(), f"{f} exists; use --force"
        pd.concat(tabs, ignore_index=True).to_csv(f, index=False, float_format="%.6g")
        print(f"wrote {f}")
    print(f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    ap.add_argument("--all", action="store_true", help="all cities, plus the cross-city summary")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--spec", nargs="+", default=GRADES, choices=GRADES)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="processes (at most 4)")
    ap.add_argument("--no-write", action="store_true", help="compute and print only (timing)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    main(ap.parse_args())
