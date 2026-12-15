"""CNET 5051 Section 5.4: share of school pairs that receive any co-listing, observed and under each null.

Reads saved step-43 curves only (no null is redrawn):
  data/processed/40_home_null/<city>_<year>/<spec>_distributions_by_rung.npz
      lift_grid, obs_all_lift, obs_no4_lift, <null>_lift_null (1,000 draws x grid)
Writes
  outputs/40_home_null/lift_pairs_colisted_2024.csv
  outputs/40_home_null/lift_pairs_colisted_2024.txt

The lift CCDF of step 43 gives, at each grid point x, the share of ALL school pairs i < j with
r_ij >= x. Its lowest grid point is x = 0.01 (LIFT_GRID = geomspace(0.01, 100, 241) of step 23),
so the CCDF there is the share of pairs with lift >= 0.01. Every co-listed pair has M_ij >= 1
and r_ij = 2Z M_ij / (M_i M_j) >= 2Z / (M_i M_j); this column is therefore the share of pairs
that are co-listed at all, except for any co-listed pair whose lift is below 0.01.
Rungs 1 and 2 are read against the all-family observed curve (obs_all_lift), the home nulls
(home0, home1, home_ses) against the network without municipality-centroid homes (obs_no4_lift),
as in step 43. Also reported: the null 2.5th and 97.5th percentiles over the 1,000 draws, and
whether the observed share is below the null mean. For the upper tail, the same columns at the
grid point nearest lift 2 (10**0.3 = 1.995): the share of pairs with lift >= 1.995, observed
and null mean, and whether the observed share is above the null mean. School- and pair-level only.

Usage: python src/40_home_null/46_table_lift_coverage.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

NULLS = [("curveball", "all-family"), ("spatial", "all-family"), ("spatial_beta", "all-family"),
         ("home0", "code-4-free"), ("home1", "code-4-free"), ("home_ses", "code-4-free")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    rows = []
    for city, cfg in CITIES.items():
        for spec in GRADES:
            f = proc_dir("40_home_null", city_tag(city, y)) / f"{spec}_distributions_by_rung.npz"
            z = np.load(f)
            assert np.isclose(z["lift_grid"][0], 0.01)
            i2 = int(np.argmin(np.abs(z["lift_grid"] - 2)))
            for null, net in NULLS:
                key = f"{null}_lift_null"
                if key not in z.files:
                    continue   # spatial_beta exists only for multi-comuna areas
                o = z["obs_all_lift"] if net == "all-family" else z["obs_no4_lift"]
                obs, obs2 = float(o[0]), float(o[i2])
                col = z[key][:, 0].astype(float)
                col2 = z[key][:, i2].astype(float)
                rows.append(dict(city=cfg["code"], spec=spec, grade=SPECS[spec]["label"], null=null,
                                 network=net, lift_threshold=float(z["lift_grid"][0]),
                                 obs_share_colisted=obs, null_mean_share_colisted=col.mean(),
                                 null_lo_share_colisted=np.quantile(col, 0.025),
                                 null_hi_share_colisted=np.quantile(col, 0.975),
                                 obs_below_null_mean=obs < col.mean(),
                                 high_lift_threshold=float(z["lift_grid"][i2]),
                                 obs_share_high_lift=obs2, null_mean_share_high_lift=col2.mean(),
                                 null_hi_share_high_lift=np.quantile(col2, 0.975),
                                 obs_above_null_high_lift=obs2 > col2.mean(), n_draws=len(col)))
    d = pd.DataFrame(rows)
    od = out_dir("40_home_null")
    d.to_csv(od / f"lift_pairs_colisted_{y}.csv", index=False)

    n_below = int(d.obs_below_null_mean.sum())
    exc = d[~d.obs_below_null_mean]
    lines = [f"Share of school pairs co-listed (lift >= 0.01), observed vs null mean, SAE {y}",
             "Script: src/40_home_null/46_table_lift_coverage.py (reads step-43 saved curves).",
             f"Network x null cells: {len(d)}; observed below the null mean in {n_below}.",
             "Exceptions (observed >= null mean):"]
    lines += [f"  {r.city} {r.grade} {r.null}: obs {r.obs_share_colisted:.3f}, "
              f"null {r.null_mean_share_colisted:.3f}" for r in exc.itertuples()] or ["  none"]
    n_hi = int(d.obs_above_null_high_lift.sum())
    lines += [f"High lift (>= {d.high_lift_threshold.iloc[0]:.3f}): observed above the null mean in "
              f"{n_hi} of {len(d)} cells; above the null 97.5th percentile in "
              f"{int((d.obs_share_high_lift > d.null_hi_share_high_lift).sum())}."]
    lines += [f"  below: {r.city} {r.grade} {r.null}" for r in d[~d.obs_above_null_high_lift].itertuples()]
    lines += ["", "Antofagasta, observed / null mean share co-listed:"]
    a = d[d.city == "ANF"].pivot(index="spec", columns="null",
                                 values="null_mean_share_colisted").reindex(GRADES)
    o = d[(d.city == "ANF") & (d.null == "curveball")].set_index("spec").obs_share_colisted
    o4 = d[(d.city == "ANF") & (d.null == "home_ses")].set_index("spec").obs_share_colisted
    a.insert(0, "obs_no4", o4)
    a.insert(0, "obs_all", o)
    lines.append(a.round(3).to_string())
    txt = "\n".join(lines) + "\n"
    (od / f"lift_pairs_colisted_{y}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
