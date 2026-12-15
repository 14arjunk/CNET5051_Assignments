"""Stage 20, step 25: citable summary of the φ normalization and t-test diagnostics.

Reads the saved edge tables of steps 20 and 24 and writes one row per city x grade with
the numbers the papers cite about Z vs 2Z and about the t-test vs the shuffle test. Runs no
shuffles and fits nothing, so it takes seconds.

Definitions (all pairs in the edge table, i.e. school pairs co-listed at least once):
  Z vs 2Z (step 24's <spec>_z_vs_2z_edges.parquet; "Z" = Candia's Z = Σ M_i / 2,
  "2Z" = Σ M_i, the primary normalization):
    null_phi_mean_z      mean of all seed-1 null φ under Z (<spec>_candia_phi_null.npy),
                         the value plotted in fig_phi_z_vs_2z_cross_city_2024.png
    null_phi_mean_2z     mean over pairs of the seed-1 null mean φ under 2Z
    n_cross_p05          pairs whose shuffle p-value is on different sides of 0.05 under
                         Z and 2Z: (p_Z <= 0.05) != (p_2Z <= 0.05)
    n_cross_p05_pos      the same for the shuffle-pass rule with φ > 0:
                         (p_Z <= 0.05 & φ_Z > 0) != (p_2Z <= 0.05 & φ_2Z > 0)
    median_abs_dp, max_abs_dp   median and largest |p_Z − p_2Z|
    shuffle_z, shuffle_2z, ttest2_z, ttest2_2z   edges passing the shuffle test (φ > 0,
                         p <= 0.05) and the two-tailed t-test under each normalization
  t-test vs shuffle (step 20's <spec>_edge_tests.parquet, 2Z):
    se_ratio_median/min/max   t-test SE 1/sqrt(D − 2), D = max(M_i, M_j), divided by the
                         SD of φ over the 1,000 seed-1 shuffles (pairs with D > 2 and SD > 0)
    sds_to_pass_1tail_median  median over pairs of (φ_crit − null mean) / null SD, where
                         φ_crit is the smallest φ that passes the one-tailed t-test at
                         α = 0.05 (t = φ sqrt(D − 2) / sqrt(1 − φ²) = t_{0.95, D−2})
    ttest1_pass, ttest2_pass  one- and two-tailed t-test edges
    ttest1_fail_shuffle, ttest2_fail_shuffle  t-test edges that fail the shuffle test
    shuffle_seed1, shuffle_seed2, seed_change   shuffle-pass edges per seed and edges
                         whose status differs between the two seeds
    shuffle_bh, bh_share      shuffle edges kept by BH-FDR (q = 0.05) and their share of
                         seed-1 shuffle edges
    median_wnull_ratio   median over pairs of E_curveball[M_ij] / (M_i M_j / 2Z), with
                         2Z = Σ_i M_i (the "null mean weight" ratio in edge_tests_*.txt)

Inputs : data/processed/20_popularity_null/<city>_2024/<spec>_edge_tests.parquet (step 20)
         data/processed/20_popularity_null/<city>_2024/<spec>_z_vs_2z_edges.parquet (step 24)
         data/processed/20_popularity_null/<city>_2024/<spec>_candia_phi_null.npy (step 24)
Outputs: outputs/20_popularity_null/phi_normalization_summary_2024.csv (30 rows)
         outputs/20_popularity_null/phi_normalization_summary_2024.txt (definitions, ranges)
         Both refuse to overwrite; delete them first to rerun.

Usage:  python src/20_popularity_null/25_phi_normalization_summary.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES, city_tag  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "20_popularity_null"


def summarize(city: str, year: int, spec: str) -> dict:
    d = proc_dir(STAGE, city_tag(city, year))
    e = pd.read_parquet(d / f"{spec}_edge_tests.parquet")
    z = pd.read_parquet(d / f"{spec}_z_vs_2z_edges.parquet")
    assert (z.rbd_i.to_numpy() == e.rbd_i.to_numpy()).all()
    assert (z.rbd_j.to_numpy() == e.rbd_j.to_numpy()).all()
    null_z = np.load(d / f"{spec}_candia_phi_null.npy")

    # t-test SE vs shuffle SD (2Z, primary)
    D = np.maximum(e.Mi, e.Mj).to_numpy(float)
    sd = e.phi_null_sd.to_numpy(float)
    ok = (D > 2) & (sd > 0)
    ratio = (1 / np.sqrt(D[ok] - 2)) / sd[ok]
    tc = stats.t.isf(0.05, D[ok] - 2)
    phi_crit = tc / np.sqrt(D[ok] - 2 + tc ** 2)
    sds_needed = (phi_crit - e.phi_null_mean.to_numpy(float)[ok]) / sd[ok]

    two_z = 2 * e.weight.sum()                      # Σ_i M_i over the full network
    wratio = e.w_null_mean / (e.Mi * e.Mj / two_z)

    pz, p2 = z.p_shuffle.to_numpy(), z.p2_shuffle.to_numpy()
    sz = (pz <= 0.05) & (z.phi > 0)
    s2 = (p2 <= 0.05) & (z.phi2 > 0)
    assert (s2 == z.shuffle2_pass).all() and (sz == z.shuffle_pass).all()
    n_seed1 = int(e.shuffle_pass.sum())
    return dict(
        city=city, code=CITIES[city]["code"], grade=spec, pairs=len(e),
        null_phi_mean_z=float(null_z.mean()),
        null_phi_mean_2z=float(z.phi2_null_mean.mean()),
        n_cross_p05=int(((pz <= 0.05) != (p2 <= 0.05)).sum()),
        n_cross_p05_pos=int((sz != s2).sum()),
        median_abs_dp=float(np.median(np.abs(pz - p2))),
        max_abs_dp=float(np.max(np.abs(pz - p2))),
        shuffle_z=int(sz.sum()), shuffle_2z=int(s2.sum()),
        ttest2_z=int(z.ttest_pass.sum()), ttest2_2z=int(z.ttest2_pass.sum()),
        se_ratio_median=float(np.median(ratio)), se_ratio_min=float(ratio.min()),
        se_ratio_max=float(ratio.max()),
        sds_to_pass_1tail_median=float(np.median(sds_needed)),
        ttest1_pass=int(e.ttest_pass_1tail.sum()), ttest2_pass=int(e.ttest_pass.sum()),
        ttest1_fail_shuffle=int((e.ttest_pass_1tail & ~e.shuffle_pass).sum()),
        ttest2_fail_shuffle=int((e.ttest_pass & ~e.shuffle_pass).sum()),
        shuffle_seed1=n_seed1, shuffle_seed2=int(e.shuffle_pass_seed2.sum()),
        seed_change=int((e.shuffle_pass != e.shuffle_pass_seed2).sum()),
        shuffle_bh=int(e.shuffle_pass_bh.sum()),
        bh_share=float(e.shuffle_pass_bh.sum() / n_seed1),
        median_wnull_ratio=float(np.median(wratio)),
    )


def rng(s: pd.Series, fmt: str) -> str:
    return f"{s.min():{fmt}} to {s.max():{fmt}}"


def main(year: int) -> None:
    t0 = time.time()
    od = out_dir(STAGE)
    csv = od / f"phi_normalization_summary_{year}.csv"
    txt = od / f"phi_normalization_summary_{year}.txt"
    for p in (csv, txt):
        assert not p.exists(), f"{p} exists; delete it to rerun"
    df = pd.DataFrame([summarize(c, year, s) for c in CITIES for s in GRADES])
    df.to_csv(csv, index=False, float_format="%.6g")

    lines = [
        f"φ normalization and t-test diagnostics, SAE {year}, 5 areas x 6 grades "
        f"({len(df)} networks)",
        f"Written by src/20_popularity_null/25_phi_normalization_summary.py; one row per "
        f"network in {csv.name}. Column definitions are in the script's docstring.",
        "",
        "Ranges by area (min to max over the six grades):",
    ]
    cols = [("n_cross_p05", "d", "pairs crossing p = 0.05, Z vs 2Z"),
            ("n_cross_p05_pos", "d", "same, shuffle-pass rule with φ > 0"),
            ("null_phi_mean_z", "+.4f", "mean null φ under Z"),
            ("null_phi_mean_2z", "+.4f", "mean null φ under 2Z"),
            ("se_ratio_median", ".1f", "median t-test SE / shuffle SD"),
            ("sds_to_pass_1tail_median", ".1f", "median null SDs for a one-tailed pass"),
            ("ttest1_fail_shuffle", "d", "one-tailed t-test edges failing the shuffle"),
            ("ttest2_fail_shuffle", "d", "two-tailed t-test edges failing the shuffle"),
            ("seed_change", "d", "edges changing status between seeds"),
            ("bh_share", ".3f", "BH share of seed-1 shuffle edges"),
            ("median_wnull_ratio", ".2f", "median E_curveball[M_ij] / (M_i M_j / 2Z)")]
    for col, fmt, label in cols:
        lines.append(f"  {label} ({col}):")
        for code, g in df.groupby("code", sort=False):
            lines.append(f"    {code}: {rng(g[col], fmt)}")
        lines.append(f"    all 30: {rng(df[col], fmt)}")
    lines += ["",
              f"Networks with mean null φ < 0 under Z: {int((df.null_phi_mean_z < 0).sum())}"
              f" of {len(df)}."]
    txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {csv}\n      {txt}\nRuntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    main(ap.parse_args().year)
