"""CNET 5050 Table T3: cross-city summary of topology against the curveball (popularity) null.

Reads saved stage-20 outputs only (no new shuffles, no Leiden runs):
  outputs/20_popularity_null/<city>_<year>/distance_stats_<CODE>_<year>.csv
      statistic = share_below_null_median (share of co-listing weight below the null's
      weighted median distance d*), median_km
  outputs/20_popularity_null/<city>_<year>/triangle_lift_<CODE>_<year>.csv   (lift, p_upper)
  outputs/20_popularity_null/<city>_<year>/type3_assort_<CODE>_<year>.csv    (statistic = r_type3)
  outputs/20_popularity_null/<city>_<year>/statistics_vs_null_<CODE>_<year>.csv
      (statistic = modularity_q)
  outputs/20_popularity_null/<city>_<year>/keff_vs_null_<CODE>_<year>.csv    (statistic = keff)
Writes
  outputs/20_popularity_null/table_topology_summary_<year>.csv   (one row per network, tidy)
  outputs/20_popularity_null/table_topology_summary_<year>.md    (ranges by area)
  outputs/20_popularity_null/table_topology_summary_<year>.txt   (same, with counts)

For each statistic: the observed value, the null mean, and the Monte Carlo p-values as saved.
"Above" counts networks with p_upper <= 0.05, "below" networks with p_lower <= 0.05.

Usage: python src/20_popularity_null/31_table_topology_summary.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.paths import out_dir  # noqa: E402

# (output name, file stem, statistic filter or None, observed column, null column)
STATS = [
    ("share_below_dstar", "distance_stats", "share_below_null_median", "observed", "null_mean"),
    ("median_km", "distance_stats", "median_km", "observed", "null_mean"),
    ("triangle_lift", "triangle_lift", None, "lift", None),
    ("r_type3", "type3_assort", "r_type3", "observed", "null_mean"),
    ("modularity_q", "statistics_vs_null", "modularity_q", "observed", "null_mean"),
    ("keff", "keff_vs_null", "keff", "observed", "null_mean"),
]


def rng(s, nd):
    return f"{s.min():.{nd}f}–{s.max():.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    rows = []
    for city, cfg in CITIES.items():
        d = out_dir("20_popularity_null", city_tag(city, y))
        cache = {}
        for name, stem, stat, ocol, ncol in STATS:
            if stem not in cache:
                cache[stem] = pd.read_csv(d / f"{stem}_{file_tag(city, y)}.csv")
            t = cache[stem]
            if stat is not None:
                t = t[t.statistic == stat]
            for spec in GRADES:
                r = t[t.spec == spec]
                assert len(r) == 1, (city, stem, stat, spec)
                r = r.iloc[0]
                rows.append(dict(city=cfg["code"], spec=spec, grade=SPECS[spec]["label"],
                                 statistic=name, observed=r[ocol],
                                 null_mean=(1.0 if ncol is None else r[ncol]),
                                 p_upper=r["p_upper"], p_lower=r["p_lower"]))
    d = pd.DataFrame(rows)
    od = out_dir("20_popularity_null")
    d.to_csv(od / f"table_topology_summary_{y}.csv", index=False)

    def cell(g, name, nd, show_null=True):
        x = g[g.statistic == name]
        s = rng(x.observed, nd)
        if show_null:
            s += f" ({rng(x.null_mean, nd)})"
        return s

    hdr = ("| Area | Share of weight below d* (null) | Weighted median km (null) | Triangle lift "
           "| r_type3 (null) | Leiden Q (null) | K_eff (null) |")
    md = [hdr, "|---|---|---|---|---|---|---|"]
    order = [c["code"] for c in CITIES.values()] + ["All"]
    for code in order:
        g = d if code == "All" else d[d.city == code]
        md.append(f"| {code} | {cell(g, 'share_below_dstar', 3)} | {cell(g, 'median_km', 2)} | "
                  f"{cell(g, 'triangle_lift', 2, False)} | {cell(g, 'r_type3', 3)} | "
                  f"{cell(g, 'modularity_q', 2)} | {cell(g, 'keff', 2)} |")
    counts = []
    for name in [s[0] for s in STATS]:
        x = d[d.statistic == name]
        counts.append(f"{name}: p_upper <= 0.05 in {(x.p_upper <= 0.05).sum()}/30, "
                      f"p_lower <= 0.05 in {(x.p_lower <= 0.05).sum()}/30")
        for code in [c["code"] for c in CITIES.values()]:
            xc = x[x.city == code]
            counts.append(f"    {code}: above {(xc.p_upper <= 0.05).sum()}/6, "
                          f"below {(xc.p_lower <= 0.05).sum()}/6")
    note = ("Ranges over the six grade networks of each area; null means in parentheses "
            "(1,000 seed-1 curveball draws; K_eff on 200 draws with 10 Leiden seeds). "
            "Triangle lift is T_obs / mean T_null, so its null value is 1.")
    mdtxt = "\n".join(md) + "\n\n" + note + "\n"
    (od / f"table_topology_summary_{y}.md").write_text(mdtxt, encoding="utf-8")
    txt = "\n".join([f"Topology against the curveball null, SAE {y}",
                     "Script: src/20_popularity_null/31_table_topology_summary.py", "",
                     mdtxt, *counts, "", d.round(4).to_string(index=False)]) + "\n"
    (od / f"table_topology_summary_{y}.txt").write_text(txt, encoding="utf-8")
    print("\n".join([mdtxt, *counts]))


if __name__ == "__main__":
    main()
