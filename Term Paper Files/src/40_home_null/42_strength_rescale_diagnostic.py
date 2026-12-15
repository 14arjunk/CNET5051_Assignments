"""Stage 40, step 42: how much of the home-null copay excess is strength mismatch? (H1)

The home null fixes each family's list length and each school's listings (popularity), but not
a school's co-listing strength s_i = Σ_j M_ij. Families with longer lists add more weight, so if
copay schools are listed by families with longer lists, their observed strength exceeds the
null's and copay-copay pair ratios are inflated (KNOWN_ISSUES H1). This step measures that from
the saved stage 40 expected matrices, for all five areas. It replaces the class-repo diagnostic
(ANF only, docs/findings.md §3.5).

1. Strength by class: for copay and free schools of each grade network, Σ s_obs / Σ s_exp,
   with s_obs from the code-4-free observed counts (`observed`) and s_exp from the rung's
   expected counts (`E_<rung>`), summed over all school pairs.
2. Diagnostic rescaling (not a null; no p-values): the expected matrix E is rescaled by
   symmetric IPF, E'_ij = E_ij y_i y_j, so that every school's expected strength equals its
   observed strength (Σ_j E'_ij = s_obs_i; schools with s_obs = 0 get y = 0). The pair-set
   ratios observed / expected of stage 40 (`home_pair_tests_<CODE>_2024.csv`) are then
   recomputed with E': copay-copay, copay-free and free-free pairs, among all pairs
   (pairs_by = all), far pairs (d_ij >= the grade's median school-pair distance) in every
   area, and North x South pairs in ANF. For far and North x South pairs the un-rescaled
   ratios are asserted to equal the `ratio` column of home_pair_tests.

Rungs: home1 and home_ses (primary variant, code-4 homes dropped).

Inputs : data/processed/40_home_null/<city>_2024/<spec>_expected.parquet (stage 40)
         outputs/40_home_null/<city>_2024/home_pair_tests_<CODE>_2024.csv (check only)
Outputs (refuse to overwrite; delete to rerun):
  outputs/40_home_null/strength_rescale_diagnostic_2024.csv
      city, code, grade, rung, pairs_by, set, pairs, observed, expected, ratio,
      expected_rescaled, ratio_rescaled
  outputs/40_home_null/strength_by_copay_home_null_2024.csv
      city, code, grade, rung, class, schools, strength_observed, strength_expected, ratio
  outputs/40_home_null/strength_rescale_diagnostic_2024.txt (ranges)

Usage:  python src/40_home_null/42_strength_rescale_diagnostic.py [--year 2024]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES, city_tag, file_tag  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402

STAGE = "40_home_null"
RUNGS = ["home1", "home_ses"]
LABEL = {"copay-copay": "CC", "copay-free": "CF", "free-free": "FF"}


def to_matrix(t: pd.DataFrame, col: str, idx: dict, n: int) -> np.ndarray:
    X = np.zeros((n, n))
    i, j = t.rbd_i.map(idx).to_numpy(), t.rbd_j.map(idx).to_numpy()
    X[i, j] = t[col].to_numpy(float)
    return X + X.T


def symmetric_ipf(E: np.ndarray, s: np.ndarray, tol=1e-12, max_iter=100000):
    """y with Σ_j E_ij y_i y_j = s_i (E symmetric, zero diagonal); y_i = 0 where s_i = 0."""
    y = np.where(s > 0, 1.0, 0.0)
    for _ in range(max_iter):
        r = (E * np.outer(y, y)).sum(axis=1)
        ok = s > 0
        err = np.max(np.abs(r[ok] / s[ok] - 1))
        if err < tol:
            return y, err
        y[ok] *= np.sqrt(s[ok] / r[ok])
    raise RuntimeError(f"symmetric IPF did not converge (max rel err {err:.2e})")


def one(city: str, year: int, spec: str, tests: pd.DataFrame):
    t = pd.read_parquet(proc_dir(STAGE, city_tag(city, year)) / f"{spec}_expected.parquet")
    schools = np.unique(np.r_[t.rbd_i, t.rbd_j])
    n = len(schools)
    assert len(t) == n * (n - 1) // 2, "expected table is not all school pairs"
    idx = {r: k for k, r in enumerate(schools)}
    copay = np.zeros(n, int)
    copay[t.rbd_i.map(idx)] = t.copay_i
    copay[t.rbd_j.map(idx)] = t.copay_j
    iu = (t.rbd_i.map(idx).to_numpy(), t.rbd_j.map(idx).to_numpy())

    # pair sets, aligned to the table rows
    ci, cj = t.copay_i.to_numpy(), t.copay_j.to_numpy()
    cls = {"copay-copay": (ci == 1) & (cj == 1), "free-free": (ci == 0) & (cj == 0),
           "copay-free": ci != cj}
    families = {"all": np.ones(len(t), bool),
                "far_median": t.d_km.to_numpy() >= np.median(t.d_km.to_numpy())}
    if "end_i" in t.columns:
        ei, ej = t.end_i.to_numpy(), t.end_j.to_numpy()
        families["north_south"] = ((ei == "North") & (ej == "South")) | \
                                  ((ei == "South") & (ej == "North"))

    A = to_matrix(t, "observed", idx, n)
    s_obs = A.sum(axis=1)
    pair_rows, str_rows = [], []
    for rung in RUNGS:
        E = to_matrix(t, f"E_{rung}", idx, n)
        s_exp = E.sum(axis=1)
        for c, lab in [(1, "copay"), (0, "free")]:
            sel = copay == c
            str_rows.append(dict(city=city, code=CITIES[city]["code"], grade=spec, rung=rung,
                                 **{"class": lab}, schools=int(sel.sum()),
                                 strength_observed=s_obs[sel].sum(),
                                 strength_expected=s_exp[sel].sum(),
                                 ratio=s_obs[sel].sum() / s_exp[sel].sum()))
        y, err = symmetric_ipf(E, s_obs)
        Er = (E * np.outer(y, y))[iu]
        Eu = E[iu]
        obs = A[iu]
        for pb, fmask in families.items():
            for name, cmask in cls.items():
                s = fmask & cmask
                o, e, er = obs[s].sum(), Eu[s].sum(), Er[s].sum()
                ref = tests[(tests.spec == spec) & (tests.rung == rung)
                            & (tests.pairs_by == pb) & (tests.set == name)]
                if pb != "all":                    # stage 40 tests no all-pairs sets
                    assert len(ref) == 1 and ref.pairs.iloc[0] == s.sum() \
                        and ref.observed.iloc[0] == o \
                        and np.isclose(ref.ratio.iloc[0], o / e, rtol=1e-6), \
                        f"{city} {spec} {rung} {pb} {name}: does not match home_pair_tests"
                pair_rows.append(dict(city=city, code=CITIES[city]["code"], grade=spec,
                                      rung=rung, pairs_by=pb, set=name, pairs=int(s.sum()),
                                      observed=int(o), expected=e, ratio=o / e,
                                      expected_rescaled=er,
                                      ratio_rescaled=o / er if er > 0 else np.nan,
                                      ipf_max_rel_err=err))
    return pair_rows, str_rows


def main(year: int) -> None:
    t0 = time.time()
    od = out_dir(STAGE)
    f_pairs = od / f"strength_rescale_diagnostic_{year}.csv"
    f_str = od / f"strength_by_copay_home_null_{year}.csv"
    f_txt = od / f"strength_rescale_diagnostic_{year}.txt"
    for p in (f_pairs, f_str, f_txt):
        assert not p.exists(), f"{p} exists; delete it to rerun"
    pairs, strs = [], []
    for city in CITIES:
        tests = pd.read_csv(out_dir(STAGE, city_tag(city, year))
                            / f"home_pair_tests_{file_tag(city, year)}.csv")
        for spec in GRADES:
            tc = time.time()
            p, s = one(city, year, spec, tests)
            pairs += p
            strs += s
            print(f"{CITIES[city]['code']} {spec}: {time.time() - tc:.1f} s", flush=True)
    P, S = pd.DataFrame(pairs), pd.DataFrame(strs)
    P.to_csv(f_pairs, index=False, float_format="%.6g")
    S.to_csv(f_str, index=False, float_format="%.6g")

    lines = [f"Home-null strength mismatch and diagnostic rescaling (KNOWN_ISSUES H1), SAE {year}",
             "Written by src/40_home_null/42_strength_rescale_diagnostic.py; definitions in "
             "its docstring. Rescaled ratios are diagnostics, not tests.", ""]
    for rung in RUNGS:
        lines.append(f"[{rung}] strength observed / expected, range over the six grades:")
        for code, g in S[S.rung == rung].groupby("code", sort=False):
            c, f = g[g["class"] == "copay"].ratio, g[g["class"] == "free"].ratio
            lines.append(f"  {code}: copay {c.min():.3f}-{c.max():.3f}, free "
                         f"{f.min():.3f}-{f.max():.3f}")
        lines.append(f"[{rung}] pair-set ratio, before -> after rescaling, by grade "
                     f"({', '.join(GRADES)}):")
        for (code, pb, name), g in P[P.rung == rung].groupby(["code", "pairs_by", "set"],
                                                              sort=False):
            g = g.set_index("grade").reindex(GRADES)
            lines.append(f"  {code} {pb:11} {name:11} "
                         + ", ".join(f"{a:.2f}->{b:.2f}" for a, b in
                                     zip(g.ratio, g.ratio_rescaled)))
        lines.append("")
    f_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"max IPF rel err {P.ipf_max_rel_err.max():.1e}\nRuntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2024)
    main(ap.parse_args().year)
