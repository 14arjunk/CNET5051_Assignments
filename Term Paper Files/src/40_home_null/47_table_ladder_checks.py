"""CNET 5051 Section 5.4: two cross-city summaries of saved step-43 outputs.

Reads saved outputs only (no null is redrawn):
  outputs/40_home_null/<city>_<year>/rung2_strength_check_<CODE>_<year>.csv
      per grade and rung-2 variant: n_schools, n_schools_zero_strength, n_abs_z_gt_1_96
  outputs/40_home_null/<city>_<year>/distributions_by_rung_<CODE>_<year>.csv
      rows distribution == "distance": obs_summary, null_mean_summary (weighted median
      co-listing distance, km) and the network each null is compared with
Writes
  outputs/40_home_null/rung2_strength_check_summary_2024.csv
      solver check: per-school z_i = (mean draw strength - s_i) / sqrt(s_i / 1000) for schools
      with s_i > 0; count and share of |z_i| > 1.96, per rung-2 variant and in total
      (about 5% is expected if the gravity solver matches strength exactly)
  outputs/40_home_null/median_distance_gap_2024.csv
      per city, grade and null: observed and null-mean weighted median co-listing distance,
      the gap null - observed (km) and the gap as a share of the observed median
  outputs/40_home_null/ladder_checks_2024.txt

Usage: python src/40_home_null/47_table_ladder_checks.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, city_tag, file_tag  # noqa: E402
from shared.paths import out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    od = out_dir("40_home_null")
    chk, dist = [], []
    for city in CITIES:
        cd = out_dir("40_home_null", city_tag(city, y))
        chk.append(pd.read_csv(cd / f"rung2_strength_check_{file_tag(city, y)}.csv"))
        d = pd.read_csv(cd / f"distributions_by_rung_{file_tag(city, y)}.csv")
        dist.append(d[d.distribution == "distance"])
    c = pd.concat(chk, ignore_index=True)
    c["n_cases"] = c.n_schools - c.n_schools_zero_strength
    g = c.groupby("null")[["n_cases", "n_abs_z_gt_1_96"]].sum().reset_index()
    g = pd.concat([g, pd.DataFrame([dict(null="all rung-2 variants", n_cases=g.n_cases.sum(),
                                         n_abs_z_gt_1_96=g.n_abs_z_gt_1_96.sum())])], ignore_index=True)
    g["share_abs_z_gt_1_96"] = g.n_abs_z_gt_1_96 / g.n_cases
    g.to_csv(od / f"rung2_strength_check_summary_{y}.csv", index=False)

    m = pd.concat(dist, ignore_index=True)[["city", "spec", "grade", "null", "network",
                                            "obs_summary", "null_mean_summary"]]
    m = m.rename(columns={"obs_summary": "obs_median_km", "null_mean_summary": "null_median_km"})
    m["gap_km"] = m.null_median_km - m.obs_median_km
    m["gap_share_of_obs"] = m.gap_km / m.obs_median_km
    m.to_csv(od / f"median_distance_gap_{y}.csv", index=False)

    lines = [f"Ladder checks, SAE {y}. Script: src/40_home_null/47_table_ladder_checks.py", "",
             "Rung-2 strength solver check (|z| > 1.96 among schools with s_i > 0):",
             g.to_string(index=False), "",
             "Antofagasta weighted median co-listing distance (km), null minus observed:"]
    a = m[m.city == "ANF"]
    lines.append(a.round(3).to_string(index=False))
    for null in ["curveball", "spatial", "home_ses"]:
        s = a[a.null == null]
        lines.append(f"ANF {null}: null median {s.null_median_km.min():.2f}-{s.null_median_km.max():.2f} km; "
                     f"gap {s.gap_km.min():.2f}-{s.gap_km.max():.2f} km "
                     f"({100 * s.gap_share_of_obs.min():.0f}%-{100 * s.gap_share_of_obs.max():.0f}%); "
                     f"max |gap| {s.gap_km.abs().max():.3f} km")
    txt = "\n".join(lines) + "\n"
    (od / f"ladder_checks_{y}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
