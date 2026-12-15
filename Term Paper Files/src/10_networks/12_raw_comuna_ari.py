"""Stage 10, step 12: agreement between the raw co-application communities and comunas.

For each city and network spec (pooled and the six grades), the adjusted Rand index between
the best raw partition of step 11 (`raw_membership_<CODE>_2024.csv`) and the schools'
directory comuna. This is the descriptive starting point for RQ1 (docs/findings.md §2.1),
before any distance control.

Columns: city, code, spec, algo, schools, communities, comunas, ari_comuna (adjusted Rand
index), cross_communities (communities with schools in more than one comuna),
schools_in_cross (schools in those communities). ANF is one comuna, so its ARI is not
defined and left empty (NaN).

Inputs : outputs/10_networks/<city>_2024/raw_membership_<CODE>_2024.csv (step 11)
         data/processed/00_data_preparation/school_attributes_2024.parquet (cod_comuna)
Outputs (refuses to overwrite; delete to rerun):
         outputs/10_networks/raw_comuna_ari_2024.csv

Usage:  python src/10_networks/12_raw_comuna_ari.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import igraph as ig
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, city_tag, file_tag  # noqa: E402
from shared.paths import PROC_DATA, out_dir  # noqa: E402

STAGE = "10_networks"


def main(year: int, diryear: int) -> None:
    t0 = time.time()
    f_out = out_dir(STAGE) / f"raw_comuna_ari_{year}.csv"
    assert not f_out.exists(), f"{f_out} exists; delete it to rerun"
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    rows = []
    for city in CITIES:
        m = pd.read_csv(out_dir(STAGE, city_tag(city, year))
                        / f"raw_membership_{file_tag(city, year)}.csv")
        m["cod_comuna"] = att.cod_comuna.reindex(m.rbd).to_numpy()
        assert m.cod_comuna.notna().all(), f"{city}: school without comuna"
        for (spec, algo), g in m.groupby(["spec", "algo"], sort=False):
            com = pd.factorize(g.cod_comuna)[0].tolist()
            ncom = g.groupby("community").cod_comuna.nunique()
            cross = ncom[ncom > 1].index
            ari = (ig.compare_communities(g.community.tolist(), com, method="adjusted_rand")
                   if len(set(com)) > 1 else float("nan"))
            rows.append(dict(city=city, code=CITIES[city]["code"], spec=spec, algo=algo,
                             schools=len(g), communities=g.community.nunique(),
                             comunas=g.cod_comuna.nunique(), ari_comuna=ari,
                             cross_communities=len(cross),
                             schools_in_cross=int(g.community.isin(cross).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(f_out, index=False, float_format="%.6g")
    print(df[df.algo == "leiden"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Wrote {f_out}\nRuntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    a = ap.parse_args()
    main(a.year, a.diryear)
