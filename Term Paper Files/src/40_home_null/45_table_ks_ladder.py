"""CNET 5051 Table T4: network-level Monte Carlo KS results for every distribution and null.

Reads saved outputs only:
  outputs/40_home_null/distributions_by_rung_summary_2024.csv   (step 43: lift, distance, strength)
  outputs/20_popularity_null/strength_per_listing_summary_2024.csv (step 27: s_i / p_i, rung 1)
Writes
  outputs/40_home_null/table_ks_ladder_2024.csv
  outputs/40_home_null/table_ks_ladder_2024.md

Each cell gives the number of the 30 networks with Monte Carlo p <= 0.05 and the range of
D0 / max D_b (the observed KS distance over the largest null-draw distance; > 1 means the
observed curve lies outside every null draw). List length is fixed exactly by rungs 1 and 3,
so it is a margin check and is not tested.

Usage: python src/40_home_null/45_table_ks_ladder.py [--year 2024]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NULLS = [("curveball", "Rung 1, curveball"), ("spatial", "Rung 2, gravity"),
         ("spatial_beta", "Rung 2 + border β"), ("home0", "home0, flat decay"),
         ("home1", "Rung 3, home1"), ("home_ses", "Rung 3, home_ses")]
DISTS = [("lift", "Pair lift"), ("distance", "Co-listing distance"), ("strength", "Raw strength"),
         ("s_over_p", "Strength per listing")]


def fmt(lo, hi):
    return f"{lo:.2f}" if abs(lo - hi) < 5e-3 else f"{lo:.2f}–{hi:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    d = pd.read_csv(ROOT / f"outputs/40_home_null/distributions_by_rung_summary_{y}.csv")
    g = (d.groupby(["distribution", "null"])
         .agg(networks=("grades", "sum"), sig=("grades_p_le_0_05", "sum"),
              ratio_min=("ratio_min", "min"), ratio_max=("ratio_max", "max")).reset_index())

    sp = pd.read_csv(ROOT / f"outputs/20_popularity_null/strength_per_listing_summary_{y}.csv")
    pcol = next(c for c in sp.columns if c.lower() in ("p", "p_mc", "mc_p", "p_upper", "ks_p"))
    d0 = next(c for c in sp.columns if c.lower() in ("d0", "ks_d0"))
    dmax = next(c for c in sp.columns if "max" in c.lower() and "d" in c.lower())
    r = sp[d0] / sp[dmax]
    g = pd.concat([g, pd.DataFrame([dict(distribution="s_over_p", null="curveball", networks=len(sp),
                                         sig=int((sp[pcol] <= 0.05).sum()),
                                         ratio_min=r.min(), ratio_max=r.max())])], ignore_index=True)
    g.to_csv(ROOT / f"outputs/40_home_null/table_ks_ladder_{y}.csv", index=False)

    head = "| Distribution | " + " | ".join(lbl for _, lbl in NULLS) + " |"
    lines = [head, "|---" * (len(NULLS) + 1) + "|"]
    for dist, dlabel in DISTS:
        cells = []
        for null, _ in NULLS:
            row = g[(g.distribution == dist) & (g.null == null)]
            if row.empty:
                cells.append("not defined" if dist == "s_over_p" and null.startswith("spatial") else "—")
                continue
            row = row.iloc[0]
            cells.append(f"{int(row.sig)}/{int(row.networks)}; {fmt(row.ratio_min, row.ratio_max)}")
        lines.append(f"| {dlabel} | " + " | ".join(cells) + " |")
    lines += ["", "*Each cell: networks with Monte Carlo p ≤ 0.05 out of those tested, then the range of "
              "D0 / max D_b. Rung 2 + border β applies only to the 24 multi-comuna networks. Raw strength "
              "under rung 2 matches in expectation, so that row is a solver check. Strength per listing "
              "is not defined under rung 2 (no family layer) and was not computed under rung 3, whose "
              "saved draws hold pair counts only. Rungs 1 and 2 are compared with the all-family network, "
              "rung 3 and home0 with the network without code-4 homes. List length is fixed exactly by rungs 1 and 3 and is not tested. "
              f"Sources: `distributions_by_rung_summary_{y}.csv`, `strength_per_listing_summary_{y}.csv`.*"]
    md = "\n".join(lines) + "\n"
    (ROOT / f"outputs/40_home_null/table_ks_ladder_{y}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
