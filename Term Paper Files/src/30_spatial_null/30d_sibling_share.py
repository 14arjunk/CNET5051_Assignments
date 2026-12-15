"""Stage 30, step 30d: share of applicants with a sibling in the same grade network (S13).

KNOWN_ISSUES S13: the family bootstrap and the CV folds of stage 30 resample applicants,
but siblings listed by the same guardian are not independent draws. This step counts, per
city x grade, how many applicants share a household cluster with another applicant of the
same network, so the S13 shares can be cited from outputs/.

A household cluster is a connected component of the F1 sibling links (`es_hermano = 1`)
among the applicants of one network (shared.households). The clusters are read from the
cache that stage 30 writes (data/processed/30_spatial_null/<city>_2024/household_<spec>.parquet)
and checked against the network's applicants (shared.networks.family_incidence). Only
counts are written; no applicant ids leave data/processed.

Columns: applicants, households (clusters), applicants_with_sibling (in a cluster of size
>= 2), share_with_sibling, households_multi (clusters of size >= 2), max_cluster_size.

Inputs : data/processed/30_spatial_null/<city>_2024/household_<spec>.parquet
         data/processed/00_data_preparation/ (SAE applications, via family_incidence)
         data/processed/10_networks/<city>_2024/ (node tables)
Outputs (refuse to overwrite; delete to rerun):
         outputs/30_spatial_null/sibling_share_2024.csv

Usage:  python src/30_spatial_null/30d_sibling_share.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES  # noqa: E402
from shared.households import cache_path  # noqa: E402
from shared.networks import family_incidence, load_network  # noqa: E402
from shared.paths import out_dir  # noqa: E402

STAGE = "30_spatial_null"


def main(year: int, diryear: int) -> None:
    t0 = time.time()
    f_out = out_dir(STAGE) / f"sibling_share_{year}.csv"
    assert not f_out.exists(), f"{f_out} exists; delete it to rerun"
    rows = []
    for city in CITIES:
        for spec in GRADES:
            nodes = load_network(city, year, spec)[1]
            _, families = family_incidence(city, year, diryear, spec, nodes.rbd.to_numpy())
            p = cache_path(city, year, spec)
            assert p.exists(), f"{p} missing: run stage 30 (household clusters) first"
            c = pd.read_parquet(p)
            assert np.array_equal(c.mrun.to_numpy(dtype=np.int64),
                                  np.asarray(families, dtype=np.int64)), f"{p} is stale"
            size = np.bincount(c.cluster.to_numpy(dtype=np.int64))
            per_app = size[c.cluster.to_numpy(dtype=np.int64)]
            rows.append(dict(city=city, code=CITIES[city]["code"], grade=spec,
                             applicants=len(c), households=len(size),
                             applicants_with_sibling=int((per_app > 1).sum()),
                             share_with_sibling=float((per_app > 1).mean()),
                             households_multi=int((size > 1).sum()),
                             max_cluster_size=int(size.max())))
    df = pd.DataFrame(rows)
    df.to_csv(f_out, index=False, float_format="%.6g")
    print(df.to_string(index=False))
    b26 = df[df.grade == "b2_6"]
    rest = df[df.grade != "b2_6"]
    print(f"\n2°–6°: {b26.share_with_sibling.min():.1%}–{b26.share_with_sibling.max():.1%}; "
          f"other grades {rest.share_with_sibling.min():.1%}–{rest.share_with_sibling.max():.1%}")
    print(f"Wrote {f_out}\nRuntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    a = ap.parse_args()
    main(a.year, a.diryear)
