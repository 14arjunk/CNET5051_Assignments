"""CNET 5051 Figure F11 caption: rank correlation of the gravity balancing factors with school remoteness.

Reads saved stage-30 outputs only (no refit):
  outputs/30_spatial_null/<city>_<year>/spatial_balancing_<CODE>_<year>.csv
      per school and grade: log10_a_rel (log10 of a_i = x_i / s_i relative to the grade median)
      and mean_dist_km (mean distance from the school to the other schools of the grade)
Writes
  outputs/30_spatial_null/balancing_distance_corr_2024.csv
  outputs/30_spatial_null/balancing_distance_corr_2024.txt

For each city and grade: Spearman rank correlation between log10_a_rel and mean_dist_km over
the schools of the doubly constrained (no border term) fit, with the number of schools.
A smooth positive correlation is the pattern expected of a well-specified doubly constrained
fit, where peripheral schools need larger balancing factors. Only the primary fit is read;
the `_single` files (singly constrained replication) are not used.

Usage: python src/30_spatial_null/36_table_balancing_distance_corr.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.paths import out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    rows = []
    for city, cfg in CITIES.items():
        f = out_dir("30_spatial_null", city_tag(city, y)) / f"spatial_balancing_{file_tag(city, y)}.csv"
        b = pd.read_csv(f)
        for spec in GRADES:
            g = b[b.spec == spec].dropna(subset=["log10_a_rel", "mean_dist_km"])
            rho, p = spearmanr(g.log10_a_rel, g.mean_dist_km)
            rows.append(dict(city=cfg["code"], spec=spec, grade=SPECS[spec]["label"],
                             n_schools=len(g), spearman_rho=rho, spearman_p=p))
    d = pd.DataFrame(rows)
    od = out_dir("30_spatial_null")
    d.to_csv(od / f"balancing_distance_corr_{y}.csv", index=False)
    lines = [f"Spearman correlation of log10 relative balancing factor with mean distance, SAE {y}",
             "Script: src/30_spatial_null/36_table_balancing_distance_corr.py "
             "(reads spatial_balancing_<CODE>_<year>.csv).", ""]
    for c, g in d.groupby("city", sort=False):
        lines.append(f"{c}: rho {g.spearman_rho.min():.2f} to {g.spearman_rho.max():.2f} over six grades")
    lines += ["", d.round(3).to_string(index=False)]
    txt = "\n".join(lines) + "\n"
    (od / f"balancing_distance_corr_{y}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
