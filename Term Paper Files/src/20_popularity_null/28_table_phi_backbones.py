"""CNET 5051 Table T3: phi normalization (Z vs 2Z) and backbone filters, all 30 networks.

Reads saved outputs only:
  outputs/20_popularity_null/phi_normalization_summary_2024.csv   (step 25)
  outputs/20_popularity_null/<city>_2024/backbone_membership_<CODE>_2024.csv  (step 21)
Writes
  outputs/20_popularity_null/table_phi_backbones_2024.csv  (one row per network)
  outputs/20_popularity_null/table_phi_backbones_2024.md   (area summary, ranges over grades)

Usage: python src/20_popularity_null/28_table_phi_backbones.py [--year 2024]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["ANF", "IQQ", "LSC", "VAP", "CCP"]


def school_coverage(city, code, year):
    m = pd.read_csv(ROOT / f"outputs/20_popularity_null/{city}_{year}/backbone_membership_{code}_{year}.csv")
    g = m.groupby("spec")
    return pd.DataFrame({"schools": g.size(), "schools_bh": g.bh.count(),
                         "schools_ttest1": g.ttest1.count()}).reset_index().rename(columns={"spec": "grade"})


def rng(s, fmt):
    lo, hi = (fmt.format(v).replace("-", "−") for v in (s.min(), s.max()))
    return lo if lo == hi else (f"{lo} to {hi}" if "−" in lo + hi else f"{lo}–{hi}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    s = pd.read_csv(ROOT / f"outputs/20_popularity_null/phi_normalization_summary_{y}.csv")
    cov = pd.concat([school_coverage(c, code, y).assign(code=code)
                     for c, code in s[["city", "code"]].drop_duplicates().itertuples(index=False)])
    t = s.merge(cov, on=["code", "grade"], how="left")
    cols = ["city", "code", "grade", "pairs", "null_phi_mean_z", "null_phi_mean_2z",
            "shuffle_z", "shuffle_2z", "shuffle_bh", "bh_share", "ttest1_pass", "ttest2_pass",
            "ttest1_fail_shuffle", "se_ratio_median", "sds_to_pass_1tail_median", "seed_change",
            "n_cross_p05", "n_cross_p05_pos", "schools", "schools_bh", "schools_ttest1"]
    t = t[cols]
    t.to_csv(ROOT / f"outputs/20_popularity_null/table_phi_backbones_{y}.csv", index=False)

    t["cov_bh"] = 100 * t.schools_bh / t.schools
    t["cov_tt"] = 100 * t.schools_ttest1 / t.schools
    lines = ["| Area | Mean null φ, Z | Mean null φ, 2Z | Shuffle edges, Z → 2Z | BH edges (share of shuffle) "
             "| t-test SE / shuffle SD (median) | One-tailed t-test edges | Schools kept, BH | Schools kept, t-test |",
             "|---|---|---|---|---|---|---|---|---|"]
    for code in ORDER:
        a = t[t.code == code]
        lines.append(
            f"| {code} | {rng(a.null_phi_mean_z, '{:.4f}')} | {rng(a.null_phi_mean_2z, '{:.4f}')} "
            f"| {rng(a.shuffle_z, '{:.0f}')} → {rng(a.shuffle_2z, '{:.0f}')} "
            f"| {rng(a.shuffle_bh, '{:.0f}')} ({rng(100 * a.bh_share, '{:.0f}')}%) "
            f"| {rng(a.se_ratio_median, '{:.1f}')} | {rng(a.ttest1_pass, '{:.0f}')} "
            f"| {rng(a.cov_bh, '{:.0f}')}% | {rng(a.cov_tt, '{:.0f}')}% |")
    lines += ["", f"*Ranges over the six grade networks of each area. Source: `phi_normalization_summary_{y}.csv`, "
              f"`backbone_membership_<CODE>_{y}.csv`; per-network values in `table_phi_backbones_{y}.csv`. "
              f"Edges retained by a t-test that fail the shuffle test: {int(t.ttest1_fail_shuffle.sum())} "
              "in all 30 networks.*"]
    md = "\n".join(lines) + "\n"
    (ROOT / f"outputs/20_popularity_null/table_phi_backbones_{y}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
