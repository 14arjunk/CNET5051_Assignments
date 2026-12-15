"""CNET 5051 Section 3: mean strength per listing s_i / p_i for copay and free schools, by grade.

Uses step 27's observed-network loader (src/20_popularity_null/27_strength_per_listing.py,
function `observed`), so the definitions are exactly those of step 27:
  s_i         = sum_j M_ij (M = B^T B, zero diagonal) = sum_f B_fi (k_f - 1);
  p_i         = all families listing school i, including one-school lists (primary);
  p_i (ge2)   = families listing i among at least two city schools (robustness).
Copay status from shared.networks.school_flags (any course of the grade with con_copago == 1).
Schools with p_i = 0 are dropped from the ratio (none in SAE 2024).

Reads (via step 27; nothing is resampled and no null is read):
  data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
  data/processed/00_data_preparation/ (SAE applications and offer file)
Writes (school-group means only; no family-level field)
  outputs/20_popularity_null/copay_strength_per_listing_2024.csv
  outputs/20_popularity_null/copay_strength_per_listing_2024.txt

Usage: python src/20_popularity_null/30_table_copay_strength_per_listing.py [--year 2024]
       [--city antofagasta ...]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS  # noqa: E402
from shared.networks import school_flags  # noqa: E402
from shared.paths import out_dir  # noqa: E402

_spec27 = importlib.util.spec_from_file_location("spl_27", HERE / "27_strength_per_listing.py")
_m27 = importlib.util.module_from_spec(_spec27)
_spec27.loader.exec_module(_m27)
DIRYEAR = _m27.DIRYEAR


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--city", nargs="+", default=list(CITIES), choices=sorted(CITIES))
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for city in a.city:
        for spec in GRADES:
            nodes, _, s, p_all, p_ge2 = _m27.observed(city, a.year, spec)
            copay = school_flags(a.year, DIRYEAR, spec, nodes.rbd.to_numpy()).copay.to_numpy() == 1
            row = dict(city=CITIES[city]["code"], spec=spec, grade=SPECS[spec]["label"],
                       n_copay=int(copay.sum()), n_free=int((~copay).sum()))
            for lab, p in [("all", p_all), ("ge2", p_ge2)]:
                keep = p > 0
                r = np.full(len(p), np.nan)
                r[keep] = s[keep] / p[keep]
                row[f"mean_sp_copay_{lab}"] = np.nanmean(r[copay]) if copay.any() else np.nan
                row[f"mean_sp_free_{lab}"] = np.nanmean(r[~copay])
                row[f"copay_higher_{lab}"] = bool(row[f"mean_sp_copay_{lab}"] > row[f"mean_sp_free_{lab}"])
            rows.append(row)
    d = pd.DataFrame(rows)
    od = out_dir("20_popularity_null")
    d.to_csv(od / f"copay_strength_per_listing_{a.year}.csv", index=False, float_format="%.6g")
    lines = [f"Mean strength per listing s_i / p_i, copay vs free schools, SAE {a.year}",
             "Script: src/20_popularity_null/30_table_copay_strength_per_listing.py "
             "(definitions of step 27; p = all-family popularity, ge2 = robustness).", ""]
    for c, g in d.groupby("city", sort=False):
        lines.append(f"{c}: copay mean above free in {int(g.copay_higher_all.sum())} of {len(g)} grades "
                     f"(all-family p); {int(g.copay_higher_ge2.sum())} of {len(g)} (ge2 p)")
    lines += ["", d.round(3).to_string(index=False), "", f"run time {time.time() - t0:.1f} s"]
    txt = "\n".join(lines) + "\n"
    (od / f"copay_strength_per_listing_{a.year}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
