"""Stage 30, step 30c: school strength under the singly constrained spatial null (S9).

The singly constrained null of Expert et al. (2011), P_ij = k_i k_j f(d_ij) with f fitted
in 20 equal-count distance bins, matches the distance-bin totals but not each school's
strength. This step measures the mismatch from the saved `_single` null of step 30 and
writes it to outputs/, so the numbers in docs/findings.md §4.2 and KNOWN_ISSUES S9 can be
cited from there (they were first computed in verification/check_spatial_strength.py,
which this step reproduces without its assertions on the deterrence table).

Per city x grade (k_i = observed strength Σ_j M_ij from the stage 10 network; e_i =
Σ_{j≠i} P_ij, the expected strength under the saved null; r_i = e_i / k_i for k_i > 0):
  misassigned       Σ_i |e_i − k_i| / (2 Σ_i k_i), the share of strength the null puts at
                    the wrong school (0 for a null that matches strength). Each misplaced
                    unit is counted once at the over- and once at the under-predicted school,
                    hence the factor 2
  abs_dev_over_k    Σ_i |e_i − k_i| / Σ_i k_i = 2 x misassigned (the same quantity without
                    the factor 2)
  n_off20, share_off20, n_off50, share_off50   schools with |r_i − 1| > 0.2 and > 0.5
  median_abs_dev    median |r_i − 1|; r_min, r_max
  spearman_r_dist   Spearman correlation of r_i with the school's mean distance (km) to the
                    other schools of the network (negative: central schools over-predicted)
  misassigned_double  the same share under the doubly constrained null (`<spec>_null.npz`),
                    a check that it matches strength (expected ~0)
By comuna (directory cod_comuna): sum_e / sum_k, mean r and n_off20 per grade, and pooled
over the six grades ("all": sums over school-grade rows).

Inputs : data/processed/30_spatial_null/<city>_2024/<spec>_null_single.npz (P, rbd, k)
         data/processed/30_spatial_null/<city>_2024/<spec>_null.npz (doubly constrained P)
         data/processed/10_networks/<city>_2024/ (stage 10 network, via shared.networks)
         data/processed/00_data_preparation/school_attributes_2024.parquet (comuna, rural)
Outputs (refuse to overwrite; delete to rerun):
  outputs/30_spatial_null/single_null_strength_2024.csv            one row per city x grade
  outputs/30_spatial_null/single_null_strength_by_comuna_2024.csv  city x grade x comuna
  outputs/30_spatial_null/single_null_strength_2024.txt            definitions and ranges
  outputs/30_spatial_null/<city>_2024/single_null_strength_per_school_<CODE>_2024.csv

Usage:  python src/30_spatial_null/30c_single_null_strength.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES, city_tag, file_tag  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.networks import load_graph  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402

STAGE = "30_spatial_null"


def one(city: str, year: int, spec: str, att: pd.DataFrame):
    pdir = proc_dir(STAGE, city_tag(city, year))
    z = np.load(pdir / f"{spec}_null_single.npz")
    zd = np.load(pdir / f"{spec}_null.npz")
    g, nodes = load_graph(city, year, spec)
    assert (z["rbd"] == nodes.rbd.to_numpy()).all() and (zd["rbd"] == z["rbd"]).all()
    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    k = A.sum(axis=1)
    assert np.allclose(k, z["k"])
    P, Pd = z["P"], zd["P"]
    assert np.allclose(np.diag(P), 0) and np.allclose(P, P.T)
    e, ed = P.sum(axis=1), Pd.sum(axis=1)
    assert np.isclose(e.sum(), k.sum())

    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
    np.fill_diagonal(D, np.nan)
    mean_d = np.nanmean(D, axis=1)
    ok = k > 0
    r = np.where(ok, e / np.where(ok, k, 1), np.nan)
    dev = np.abs(r[ok] - 1)
    cod = att.cod_comuna.reindex(nodes.rbd).to_numpy()
    com = att.comuna.reindex(nodes.rbd).to_numpy()
    rural = att.rural.reindex(nodes.rbd).to_numpy()
    code = CITIES[city]["code"]
    row = dict(city=city, code=code, grade=spec, schools=len(k), schools_k0=int((~ok).sum()),
               misassigned=float(np.abs(e - k).sum() / (2 * k.sum())),
               abs_dev_over_k=float(np.abs(e - k).sum() / k.sum()),
               n_off20=int((dev > 0.2).sum()), share_off20=float((dev > 0.2).mean()),
               n_off50=int((dev > 0.5).sum()), share_off50=float((dev > 0.5).mean()),
               median_abs_dev=float(np.median(dev)), r_min=float(r[ok].min()),
               r_max=float(r[ok].max()),
               spearman_r_dist=float(spearmanr(r[ok], mean_d[ok]).statistic),
               misassigned_double=float(np.abs(ed - k).sum() / (2 * k.sum())))
    school = pd.DataFrame({"city": city, "code": code, "grade": spec,
                           "rbd": nodes.rbd.to_numpy(), "cod_comuna": cod, "comuna": com,
                           "rural": rural, "k": k, "e_single": e, "r_single": r,
                           "e_double": ed, "mean_dist_km": mean_d})
    return row, school


def by_comuna(school: pd.DataFrame) -> pd.DataFrame:
    s = school[school.k > 0].assign(off20=lambda x: (x.r_single - 1).abs() > 0.2)
    rows = []
    for (city, code, grade), gp in list(s.groupby(["city", "code", "grade"], sort=False)) + \
            [((c, cd, "all"), gp) for (c, cd), gp in s.groupby(["city", "code"], sort=False)]:
        for (cc, cn), x in gp.groupby(["cod_comuna", "comuna"]):
            rows.append(dict(city=city, code=code, grade=grade, cod_comuna=int(cc), comuna=cn,
                             school_rows=len(x), sum_e_over_sum_k=x.e_single.sum() / x.k.sum(),
                             mean_r=x.r_single.mean(), n_off20=int(x.off20.sum())))
    return pd.DataFrame(rows)


def main(year: int) -> None:
    t0 = time.time()
    od = out_dir(STAGE)
    f_sum = od / f"single_null_strength_{year}.csv"
    f_com = od / f"single_null_strength_by_comuna_{year}.csv"
    f_txt = od / f"single_null_strength_{year}.txt"
    f_school = {c: out_dir(STAGE, city_tag(c, year))
                / f"single_null_strength_per_school_{file_tag(c, year)}.csv" for c in CITIES}
    for p in [f_sum, f_com, f_txt, *f_school.values()]:
        assert not p.exists(), f"{p} exists; delete it to rerun"

    att = pd.read_parquet(PROC_DATA / f"school_attributes_{year}.parquet").set_index("rbd")
    rows, schools = [], []
    for city in CITIES:
        for spec in GRADES:
            r, s = one(city, year, spec, att)
            rows.append(r)
            schools.append(s)
    res = pd.DataFrame(rows)
    sch = pd.concat(schools, ignore_index=True)
    com = by_comuna(sch)
    res.to_csv(f_sum, index=False, float_format="%.6g")
    com.to_csv(f_com, index=False, float_format="%.6g")
    for city, p in f_school.items():
        sch[sch.city == city].to_csv(p, index=False, float_format="%.6g")

    lines = [f"School strength under the singly constrained spatial null (KNOWN_ISSUES S9), "
             f"SAE {year}",
             "Written by src/30_spatial_null/30c_single_null_strength.py from the saved "
             "`_single` nulls; definitions in its docstring.",
             "misassigned = Σ|e_i − k_i| / (2 Σ k_i); r_i = e_i / k_i; off20 = |r_i − 1| > 0.2.",
             "", "Ranges over the six grades, by area:"]
    for code, g in res.groupby("code", sort=False):
        lines.append(f"  {code}: misassigned {g.misassigned.min():.1%}–{g.misassigned.max():.1%}; "
                     f"schools off > 20% {g.n_off20.min()}–{g.n_off20.max()} "
                     f"({g.share_off20.min():.0%}–{g.share_off20.max():.0%}); "
                     f"Spearman(r, mean distance) {g.spearman_r_dist.min():+.2f} to "
                     f"{g.spearman_r_dist.max():+.2f}; doubly constrained misassigned "
                     f"max {g.misassigned_double.max():.1e}")
    lines += ["", "Σe / Σk by comuna, range over the six grades (pooled over grades):"]
    for (code, cn), g in com.groupby(["code", "comuna"], sort=False):
        gr, al = g[g.grade != "all"], g[g.grade == "all"]
        lines.append(f"  {code} {cn}: {gr.sum_e_over_sum_k.min():.2f}–"
                     f"{gr.sum_e_over_sum_k.max():.2f} ({al.sum_e_over_sum_k.iloc[0]:.2f})")
    f_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nRuntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    main(ap.parse_args().year)
