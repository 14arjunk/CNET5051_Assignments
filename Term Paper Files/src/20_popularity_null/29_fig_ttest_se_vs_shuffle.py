"""Stage 20, step 29: t-test standard error vs the curveball-null SD of φ (paper 5051, F8).

For every school pair in the edge table (pairs co-listed at least once) of the 30 grade
networks (5 areas x 6 grades), compares
  the analytic SE of Candia et al.'s t-test, 1 / sqrt(D − 2), D = max(M_i, M_j)
  (t = φ sqrt(D − 2) / sqrt(1 − φ²)), with
  the empirical SD of the 2Z φ over the 1,000 seed-1 curveball shuffles (phi_null_sd of
  step 20's <spec>_edge_tests.parquet; step 20 computes it from the 2Z φ, the primary
  normalization).
Pairs with D > 2 and SD > 0 are kept, as in step 25. The per-network median, min and max of
SE / SD are checked against se_ratio_median/min/max of step 25's
phi_normalization_summary_2024.csv (asserted to 1e-4 relative). School-pair level only.

Inputs : data/processed/20_popularity_null/<city>_2024/<spec>_edge_tests.parquet (step 20)
         outputs/20_popularity_null/phi_normalization_summary_2024.csv (step 25, check only)
Outputs: outputs/20_popularity_null/fig_ttest_se_vs_shuffle_cross_city_2024.png
         outputs/20_popularity_null/ttest_se_vs_shuffle_2024.csv (one row per network)
         Both are overwritten on each run (figure step; no simulation).

Usage:  python src/20_popularity_null/29_fig_ttest_se_vs_shuffle.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES, SPECS, city_tag  # noqa: E402
from shared.figures import FONT, MUTED, add_title, save  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "20_popularity_null"
# categorical slots in fixed order, one per grade
GRADE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, GRID = "#191919", "#ecebe5"


def pairs(city, year, spec):
    e = pd.read_parquet(proc_dir(STAGE, city_tag(city, year)) / f"{spec}_edge_tests.parquet",
                        columns=["Mi", "Mj", "phi_null_sd"])
    D = np.maximum(e.Mi, e.Mj).to_numpy(float)
    sd = e.phi_null_sd.to_numpy(float)
    ok = (D > 2) & (sd > 0)
    return sd[ok], 1 / np.sqrt(D[ok] - 2)


def main(year):
    t0 = time.time()
    ref = pd.read_csv(out_dir(STAGE) / f"phi_normalization_summary_{year}.csv")
    rows, data = [], {}
    for city in CITIES:
        for spec in GRADES:
            sd, se = pairs(city, year, spec)
            ratio = se / sd
            data[city, spec] = (sd, se)
            rows.append(dict(city=city, code=CITIES[city]["code"], grade=spec, pairs=len(sd),
                             se_ratio_median=np.median(ratio), se_ratio_min=ratio.min(),
                             se_ratio_max=ratio.max(),
                             share_ratio_gt_1=(ratio > 1).mean()))
    T = pd.DataFrame(rows)
    m = T.merge(ref[["city", "grade", "se_ratio_median", "se_ratio_min", "se_ratio_max"]],
                on=["city", "grade"], suffixes=("", "_ref"), how="left")
    assert len(m) == len(T) and m.se_ratio_median_ref.notna().all(), "network missing in step 25"
    bad = []
    for c in ["se_ratio_median", "se_ratio_min", "se_ratio_max"]:
        diff = ~np.isclose(m[c], m[f"{c}_ref"], rtol=1e-4)
        bad += [f"{r.code} {r.grade} {c}: {r[c]:.5g} vs {r[c + '_ref']:.5g}"
                for _, r in m[diff].iterrows()]
    assert not bad, "ratios differ from step 25:\n" + "\n".join(bad)
    print(f"ratio check: all 30 networks match step 25 (median, min, max; rtol 1e-4)")
    T.to_csv(out_dir(STAGE) / f"ttest_se_vs_shuffle_{year}.csv", index=False, float_format="%.6g")

    mpl.rcParams["font.family"] = FONT
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#d6d5ce", "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "axes.titlesize": 9, "legend.frameon": False})
    allsd = np.concatenate([v[0] for v in data.values()])
    allse = np.concatenate([v[1] for v in data.values()])
    # axes fitted to the points, extended so both reference lines cross the panel
    xlo, xhi = 0.8 * allsd.min(), 10 ** np.ceil(np.log10(allsd.max()))
    ylo, yhi = min(0.5 * allse.min(), xhi / 100), 1.25 * allse.max()
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, city in zip(axes, CITIES):
        for spec, col in zip(GRADES, GRADE_COLORS):
            sd, se = data[city, spec]
            ax.scatter(sd, se, s=2.5, color=col, alpha=0.35, lw=0, rasterized=True,
                       label=SPECS[spec]["label"])
        xx = np.array([xlo, xhi])
        ax.plot(xx, xx, color=INK, lw=0.8, zorder=3)
        ax.plot(xx, 10 * xx, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        for xt, k, lab in [(xhi / 1.3, 1, "SE = SD"), (yhi / 20, 10, "SE = 10 SD")]:
            ax.text(xt, k * xt * 1.15, lab, fontsize=6.5, color=INK, ha="right", va="bottom",
                    zorder=4)
        sub = T[T.city == city]
        ax.text(0.97, 0.03, f"median SE / SD\n{sub.se_ratio_median.min():.1f} to "
                f"{sub.se_ratio_median.max():.1f}\n{sub.pairs.sum():,} pairs",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK, zorder=2,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_title(CITIES[city]["label"])
        ax.set_xlabel("SD of φ over 1,000 shuffles")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("t-test SE, 1 / sqrt(D − 2)")
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02),
                     fontsize=7.5, markerscale=4, handletextpad=0.3)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    add_title(fig, f"The t-test standard error is several times the shuffle-null SD of φ, "
              f"SAE {year}",
              "One point per co-listed school pair, 30 grade networks. Points lie well above "
              "SE = SD, so passing the t-test requires φ to sit many null SDs above zero.")
    f = out_dir(STAGE) / f"fig_ttest_se_vs_shuffle_cross_city_{year}.png"
    save(fig, f, dpi=200)
    plt.close(fig)
    print(T.groupby("code", sort=False).se_ratio_median.agg(["min", "max"]).round(2).to_string())
    print(f"wrote {f} ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    main(ap.parse_args().year)
