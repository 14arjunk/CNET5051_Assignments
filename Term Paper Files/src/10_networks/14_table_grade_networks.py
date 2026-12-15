"""CNET 5050 Table T2: the 30 grade networks summarized by area.

Reads the saved stage-10 descriptives only (no network rebuild):
  outputs/10_networks/basic_descriptives_<year>.csv
      one row per city x spec: schools, families, mean_list_len, share_singletons, density
Writes
  outputs/10_networks/table_grade_networks_<year>.csv   (grade rows only, tidy)
  outputs/10_networks/table_grade_networks_<year>.md    (ranges over the six grades by area)
  outputs/10_networks/table_grade_networks_<year>.txt

School-level and network-level counts only; no family-level fields are read or written.

Usage: python src/10_networks/14_table_grade_networks.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS  # noqa: E402
from shared.paths import out_dir  # noqa: E402

COLS = ["schools", "families", "mean_list_len", "share_singletons", "density"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    od = out_dir("10_networks")
    bd = pd.read_csv(od / f"basic_descriptives_{y}.csv")
    g = bd[bd.spec.isin(GRADES)][["code", "spec"] + COLS].copy()
    assert len(g) == 30, len(g)
    g.insert(2, "grade", g.spec.map(lambda s: SPECS[s]["label"]))
    g.to_csv(od / f"table_grade_networks_{y}.csv", index=False)

    def r(x, fmt):
        return f"{fmt.format(x.min())}–{fmt.format(x.max())}"

    md = ["| Area | Schools per grade | Families per grade | Mean list length | One-school lists "
          "| Binary density |", "|---|---|---|---|---|---|"]
    for code in [c["code"] for c in CITIES.values()] + ["All"]:
        x = g if code == "All" else g[g.code == code]
        md.append(f"| {code} | {r(x.schools, '{:,.0f}')} | {r(x.families, '{:,.0f}')} | "
                  f"{r(x.mean_list_len, '{:.2f}')} | {r(100 * x.share_singletons, '{:.1f}')}% | "
                  f"{r(x.density, '{:.2f}')} |")
    note = ("Ranges over the six grade networks (Pre-K, Kinder, 1° básico, 2°–6°, 7°–8°, 1° medio). "
            "List length counts schools inside the area. One-school lists add popularity but no edge.")
    mdtxt = "\n".join(md) + "\n\n" + note + "\n"
    (od / f"table_grade_networks_{y}.md").write_text(mdtxt, encoding="utf-8")
    ext = []
    for col in ["density", "mean_list_len", "share_singletons"]:
        lo, hi = g.loc[g[col].idxmin()], g.loc[g[col].idxmax()]
        ext.append(f"{col}: min {lo[col]:.4f} ({lo.code} {lo.spec}), max {hi[col]:.4f} ({hi.code} {hi.spec})")
    txt = "\n".join([f"Grade networks by area, SAE {y}",
                     "Script: src/10_networks/14_table_grade_networks.py (reads basic_descriptives_<year>.csv)",
                     "", mdtxt, *ext, "", g.round(4).to_string(index=False)]) + "\n"
    (od / f"table_grade_networks_{y}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
