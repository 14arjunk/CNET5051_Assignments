"""Stage 30, step 30a (Step 2 pre-result model selection): 5-fold household-level cross-validation (S13: F1 sibling clusters kept in one fold)
of smooth deterrence f(d) candidates across all 5 active areas x 6 grades (30 networks).

Pre-specified candidates (docs/stage30_redesign.md §2.4):
  - exp             : 1 param,  log f(d) = -alpha * d                         (monotone)
  - power           : 2 params, log f(d) = -gamma * log(1 + d / d0)           (monotone)
  - exp_power       : 3 params, log f(d) = -gamma * log(1 + d / d0) - alpha*d (monotone)
  - monotone_spline : 6 params, quadratic Ramsay I-spline (w >= 0)            (monotone)
  - spline_free     : 6 params, identical spline basis (unconstrained w)      (non-monotone)
  - binned_20       : 20 equal-count bins (Step 1b baseline reference)        (non-monotone)

Scoring rule (fixed in advance): split all N families randomly into 5 folds (seed 202400).
Fit each candidate doubly constrained null on 4 folds (rebuilding A_train), scale predicted
expectations by N_test / N_train (strictly out-of-sample), and evaluate held-out Poisson
deviance strictly on unordered school pairs where BOTH schools have k_train > 0. Report the
share of held-out weight excluded.

Outputs:
  outputs/30_spatial_null/cv_f_selection_<year>.{csv,txt}

Usage:
  python src/30_spatial_null/30a_cv_select_f.py --year 2024 --workers 6
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.households import UNITS, household_ids  # noqa: E402
from shared.networks import family_incidence, load_graph  # noqa: E402
from shared.paths import out_dir  # noqa: E402
from shared.spatial import (MONOTONE_FORMS, SMOOTH_FORMS, cv_smooth_forms,  # noqa: E402
                            project_from_incidence)

STAGE = "30_spatial_null"


def _run_one(task):
    city, year, diryear, spec, n_folds, seed, unit = task
    t0 = time.perf_counter()
    g, nodes = load_graph(city, year, spec)
    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    np.fill_diagonal(A, 0.0)
    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
    rbds = nodes.rbd.to_numpy(dtype=np.int64)
    B, fams = family_incidence(city, year, diryear, spec, rbds)
    A_check = project_from_incidence(B)
    assert np.array_equal(A_check, A), f"{city} {spec}: B^T B != A"

    hh = household_ids(city, year, spec, fams, unit=unit)   # fold unit (KNOWN_ISSUES S13)
    df = cv_smooth_forms(B, D, forms=SMOOTH_FORMS, n_folds=n_folds, seed=seed, include_binned=True,
                         clusters=hh)
    df.insert(0, "spec", spec)
    df.insert(0, "code", CITIES[city]["code"])
    df.insert(0, "city", city)
    df["n_schools"] = len(rbds)
    df["n_families"] = len(fams)
    df["total_weight"] = float(np.triu(A, 1).sum())
    df["elapsed_s"] = time.perf_counter() - t0
    return df


def main(year: int = 2024, diryear: int = 2024, n_folds: int = 5, seed: int = 202400,
         workers: int = 6, unit: str = "household") -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.perf_counter()
    city_order = ["antofagasta", "iquique_alto_hospicio", "la_serena_coquimbo",
                  "gran_valparaiso", "gran_concepcion"]
    tasks = [(c, year, diryear, s, n_folds, seed, unit) for c in city_order for s in GRADES]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_run_one, tasks))
    else:
        parts = [_run_one(t) for t in tasks]

    df = pd.concat(parts, ignore_index=True)

    # Rank monotone forms and all forms per network
    mono_df = df[df.form.isin(MONOTONE_FORMS)].copy()
    best_mono = mono_df.loc[mono_df.groupby(["city", "spec"]).cv_deviance_total.idxmin()]
    mono_wins = best_mono.form.value_counts().reindex(MONOTONE_FORMS, fill_value=0)

    smooth_df = df[df.form.isin(SMOOTH_FORMS)].copy()
    best_smooth = smooth_df.loc[smooth_df.groupby(["city", "spec"]).cv_deviance_total.idxmin()]
    smooth_wins = best_smooth.form.value_counts().reindex(SMOOTH_FORMS, fill_value=0)

    # Aggregate across all 30 networks
    summary_rows = []
    # Pairwise comparison vs monotone_spline for exact monotonicity cost
    ms = df[df.form == "monotone_spline"].set_index(["city", "spec"])["cv_deviance_total"]
    for fm in list(SMOOTH_FORMS) + ["binned_20"]:
        sub = df[df.form == fm].set_index(["city", "spec"])
        finite = np.isfinite(sub.cv_deviance_total)
        tot_dev = float(sub.cv_deviance_total.sum()) if finite.all() else float("inf")
        tot_w = float(sub.valid_weight.sum())
        rel_vs_ms = ((sub.cv_deviance_total - ms) / ms * 100.0).replace([np.inf, -np.inf], np.nan)
        summary_rows.append(dict(
            form=fm,
            monotone=(fm in MONOTONE_FORMS),
            n_finite=int(finite.sum()),
            zero_pred_hits_total=int(sub.zero_pred_hits.sum()),
            total_cv_deviance=tot_dev,
            weighted_dev_per_weight=tot_dev / tot_w if np.isfinite(tot_dev) else np.inf,
            mean_dev_per_weight=float(sub.cv_deviance_per_weight[finite].mean()) if finite.any() else np.inf,
            median_pct_diff_vs_monotone_spline=float(rel_vs_ms.median()) if rel_vs_ms.notna().any() else np.nan,
            mono_wins=int(mono_wins.get(fm, 0)),
            smooth_wins=int(smooth_wins.get(fm, 0)),
        ))
    sum_df = pd.DataFrame(summary_rows)

    lines = [
        f"Stage 30 Step 2 pre-result model selection: {n_folds}-fold household-level CV (SAE {year})",
        f"  30 grade networks (5 active areas x 6 grades); seed = {seed}; elapsed = {time.perf_counter()-t0:.1f}s",
        "  Held-out Poisson deviance scored strictly on pairs where both schools have k_train > 0,",
        "  with strictly out-of-sample fold scaling N_test / N_train.",
        f"  Share of held-out weight excluded (k_train == 0): "
        f"min {df.excl_weight_share.min():.4%}, med {df.excl_weight_share.median():.4%}, "
        f"max {df.excl_weight_share.max():.4%}",
        "",
        "=== Overall summary across all 30 networks ===",
        sum_df.to_string(index=False),
        "",
        "=== Per-city mean CV deviance per held-out weight (lower is better) ===",
    ]
    piv_city = (df.groupby(["code", "form"], sort=False)
                  .apply(lambda g: (g.cv_deviance_total.sum() / g.valid_weight.sum())
                         if np.all(np.isfinite(g.cv_deviance_total)) else np.inf,
                         include_groups=False)
                  .unstack("form")[list(SMOOTH_FORMS) + ["binned_20"]])
    lines.append(piv_city.to_string(float_format=lambda v: f"{v:.4f}" if np.isfinite(v) else "inf"))
    lines.append("")
    lines.append("=== Cost of monotonicity: (monotone_spline - spline_free) / spline_free (%) ===")
    sf = df[df.form == "spline_free"].set_index(["city", "spec"])["cv_deviance_total"]
    cost = ((ms - sf) / sf * 100.0).unstack("spec")[GRADES]
    lines.append(cost.to_string(float_format=lambda v: f"{v:+.3f}%"))
    lines.append("")
    lines.append("=== Winner per network among monotone forms ===")
    win_piv = best_mono.set_index(["code", "spec"])["form"].unstack("spec")[GRADES]
    lines.append(win_piv.to_string())
    lines.append("")

    od = out_dir(STAGE)
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / f"cv_f_selection_{year}.csv", index=False)
    text = "\n".join(lines)
    (od / f"cv_f_selection_{year}.txt").write_text(text + "\n")
    print(text)
    print(f"wrote {od}/cv_f_selection_{year}.{{csv,txt}}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=202400)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--unit", default="household", choices=UNITS,
                   help="fold unit: household (F1 sibling clusters, S13) or applicant (pre-S13)")
    a = p.parse_args()
    main(a.year, a.diryear, a.folds, a.seed, a.workers, a.unit)
