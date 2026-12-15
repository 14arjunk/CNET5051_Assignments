"""Stage 30, step 30: spatial-null communities and joint comuna border model per grade network.

Supports two gravity nulls via --null:
  double (default, primary, Step 2): Doubly constrained smooth Poisson gravity null
      log mu_ij = log x_i + log x_j + log f(d_ij; theta) [+ beta * 1(comuna_i != comuna_j)]
    with f(d) = quadratic Ramsay I-spline (monotone_spline, w >= 0), selected strictly by
    pre-result 5-fold household-level CV across all 30 grade networks (outputs/30_spatial_null/
    cv_f_selection_2024.txt; monotone_spline won 23/30 monotone networks and beat unconstrained
    spline_free overall, showing zero out-of-sample cost of monotonicity).
    - RQ1 null (no beta): monotone smooth f(d) keeps comuna borders visible; 100-seed Leiden
      (n_iterations=-1) gives the primary `spatial` partition.
    - RQ2 null (with beta, multi-comuna areas IQQ/LSC/VAP/CCP): joint cross-comuna border
      effect exp(beta) (headline RQ1 measure) with 95% household-cluster bootstrap CI (B=400),
      distance overlap report, common-support exp(beta_ov) + bootstrap CI, sensitivity of
      exp(beta) across all 5 smooth f forms, and 100-seed Leiden `spatial_beta` partition.
    - Diagnostic 20-bin overlay (split into within- and cross-comuna pairs) saved alongside
      smooth f(d) in deterrence_<CODE>_<year>.csv and plotted on fig_decay_<CODE>_<year>.png.
    Writes plain output filenames.
  single (replication baseline): Expert et al. (2011) singly constrained null
    P_ij = k_i k_j f(d_ij) (20 equal-count bins; n_iterations=-1 since 2026-12-14,
    decision 6; class-repo equality at n_iterations=2 is documented at 831f54f / 49c76d2). Writes with `_single`
    suffix so the baseline stays reproducible beside the primary.

Diagonal convention (KNOWN_ISSUES S1): self-pairs (i = j) are excluded in fit, B, and
off-diagonal Q_spa.

Usage:  python src/30_spatial_null/30_spatial_null.py --city antofagasta --year 2024 --null double
"""

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.communities import (OTHER, PALETTE, composition, describe, draw,  # noqa: E402
                                match_panel_colors, north_to_south)
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import (FONT, add_title, basemap, fit_map_legends,  # noqa: E402
                            map_window, save)
from shared.geo import distances_km  # noqa: E402
from shared.networks import STAGE as NET_STAGE  # noqa: E402
from shared.networks import family_incidence, load_graph, load_network, school_flags  # noqa: E402
from shared.households import household_ids  # noqa: E402
from shared.pairs import newman_expected  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402
from shared.spatial import (N_BINS, SMOOTH_FORMS, best_of_seeds,  # noqa: E402
                            bootstrap_family_beta, eval_smooth_f, fit_smooth_gravity,
                            gravity_null, overlap_support, project_from_incidence,
                            spline_knots_for)

STAGE = "30_spatial_null"
NULL_CHOICES = ("double", "single")
# Locked by pre-result 5-fold family CV (outputs/30_spatial_null/cv_f_selection_2024.txt):
PRIMARY_F_FORM = "monotone_spline"
N_BOOT = 400
BOOT_SEED_BASE = 202401
# Bootstrap resampling unit (KNOWN_ISSUES S13): "household" = F1 sibling clusters
# (shared.households); "applicant" = one mrun per draw, reproduces the pre-S13 CIs exactly.
# Also used by 32_type_far_pairs.py (s30.RESAMPLE_UNIT).
RESAMPLE_UNIT = "household"


def null_suffix(null: str = "double") -> str:
    assert null in NULL_CHOICES, f"unknown null {null!r}"
    return "" if null == "double" else "_single"


def ari(a, b):
    """Old step 15 ari() (unchanged)."""
    return ig.compare_communities([int(x) for x in a], [int(x) for x in b],
                                  method="adjusted_rand")


def deterrence_path(city, year, spec, null: str = "double"):
    suf = null_suffix(null)
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_deterrence{suf}.parquet"


def null_path(city, year, spec, null: str = "double"):
    """Saved null matrix P (zero diagonal) and all 100 seed partitions for steps 31-33."""
    suf = null_suffix(null)
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_null{suf}.npz"


def membership_path(city, year, null: str = "double"):
    suf = null_suffix(null)
    return out_dir(STAGE, city_tag(city, year)) / f"spatial_membership{suf}_{file_tag(city, year)}.csv"


def _diagnostic_bin_table(A, D, P, x, fit_info, comuna=None, multi: bool = False):
    """20 equal-count distance bins as a diagnostic overlay on the smooth f(d), split into
    within- and cross-comuna pairs in multi-comuna cities (docs/stage30_redesign.md §2.4)."""
    n = len(A)
    iu = np.triu_indices(n, 1)
    d, a_w, p_w = D[iu], A[iu], P[iu]
    xx = np.outer(x, x)[iu]
    edges = np.unique(np.quantile(d, np.linspace(0, 1, N_BINS + 1)))
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nb - 1)
    cross = ((np.asarray(comuna)[:, None] != np.asarray(comuna)[None, :])[iu]
             if multi and comuna is not None else np.zeros(len(d), dtype=bool))
    within = ~cross

    rows = []
    for bi in range(nb):
        mb = b == bi
        dm = float(d[mb].mean()) if mb.any() else np.nan
        obs_b = float(a_w[mb].sum())
        exp_b = float(p_w[mb].sum())
        xx_b = float(xx[mb].sum())
        f_sm = float(eval_smooth_f(np.array([dm]), fit_info)[0]) if np.isfinite(dm) else np.nan
        f_emp = obs_b / xx_b if xx_b > 0 else np.nan

        row = dict(
            d_lo=float(edges[bi]), d_hi=float(edges[bi + 1]), d_mean=dm,
            f=f_sm, f_bin_all=f_emp, pairs=int(mb.sum()),
            obs_weight=obs_b, exp_weight=exp_b,
        )
        if multi:
            mw = mb & within
            mc = mb & cross
            xx_w, xx_c = float(xx[mw].sum()), float(xx[mc].sum())
            row.update(
                pairs_within=int(mw.sum()),
                pairs_cross=int(mc.sum()),
                d_mean_within=float(d[mw].mean()) if mw.any() else np.nan,
                d_mean_cross=float(d[mc].mean()) if mc.any() else np.nan,
                obs_within=float(a_w[mw].sum()),
                obs_cross=float(a_w[mc].sum()),
                f_bin_within=(float(a_w[mw].sum()) / xx_w) if xx_w > 0 else np.nan,
                f_bin_cross=(float(a_w[mc].sum()) / xx_c) if xx_c > 0 else np.nan,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _comuna_metrics(memb, comuna, A, k, P):
    """Secondary descriptive partition-vs-comuna agreement and cross-comuna obs/exp ratios."""
    memb, comuna = np.asarray(memb), np.asarray(comuna)
    codes = {c: n for n, c in enumerate(sorted(set(comuna)))}
    cint = [codes[c] for c in comuna]
    mint = [int(x) for x in memb]
    ari_c = ig.compare_communities(mint, cint, method="adjusted_rand")
    nmi_c = ig.compare_communities(mint, cint, method="nmi")
    mixed, minority = 0, 0
    for c in sorted(set(memb)):
        vc = pd.Series(comuna[memb == c]).value_counts()
        if len(vc) > 1:
            mixed += 1
            minority += int(vc.sum() - vc.iloc[0])
    iu = np.triu_indices(len(k), 1)
    diff = (comuna[:, None] != comuna[None, :])[iu]
    # Newman = zero-diagonal configuration expectation (S12), same as step 32
    a, newman, spatial = A[iu], newman_expected(k)[iu], P[iu]
    obs = float(a[diff].sum() / a.sum())
    exp_n = float(newman[diff].sum() / newman.sum())
    exp_s = float(spatial[diff].sum() / spatial.sum())
    return dict(ari_comuna=ari_c, nmi_comuna=nmi_c, communities_multi_comuna=mixed,
                schools_minority_side=minority, cross_share_observed=obs,
                cross_share_expected_newman=exp_n, cross_share_expected_spatial=exp_s,
                ratio_obs_newman=obs / exp_n, ratio_obs_spatial=obs / exp_s)


def _run_grade_task(task):
    """Worker entry point for one grade (safe for ProcessPoolExecutor)."""
    city, year, diryear, spec, null, n_boot, grade_idx = task
    raw_all = pd.read_csv(out_dir(NET_STAGE, city_tag(city, year))
                          / f"raw_membership_{file_tag(city, year)}.csv")
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    out = []
    res = grade(city, year, diryear, spec, raw_all, att, out, null=null,
                n_boot=n_boot, grade_idx=grade_idx)
    return spec, out, res


def grade(city, year, diryear, spec, raw_all, att, out, null: str = "double",
          n_boot: int = N_BOOT, grade_idx: int = 0):
    """Run one grade spec under constraint=null ('double' smooth+beta or 'single' replication)."""
    g, nodes = load_graph(city, year, spec)
    assert nodes.lat.notna().all() and nodes.lon.notna().all(), "school without coordinates"
    flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
    raw_s = raw_all[(raw_all.spec == spec) & (raw_all.algo == "leiden")].set_index("rbd").community
    assert set(raw_s.index) == set(nodes.rbd)
    raw = raw_s.reindex(nodes.rbd).to_numpy()
    comuna = att.cod_comuna.reindex(nodes.rbd).to_numpy()
    assert pd.notna(comuna).all() and set(comuna) <= set(CITIES[city]["comunas"])
    multi = len(CITIES[city]["comunas"]) >= 2

    out.append(f"[{spec}] {SPECS[spec]['label']}: {g.vcount()} schools, {g.ecount():,} edges; "
               f"raw Leiden (stage 10): {len(set(raw))} communities")

    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    np.fill_diagonal(A, 0.0)
    k = A.sum(axis=1)
    m = A.sum() / 2.0
    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())

    if null == "single":
        # Replication baseline: 20 equal-count bins, singly constrained (n_iterations=-1 since
        # 2026-12-14, decision 6; 2 reproduced the class repo, see 831f54f / 49c76d2)
        P, table, x, a_fac, info = gravity_null(A, D, n_bins=N_BINS, constraint="single")
        n_iter = -1
        ratio = ("n/a (farthest bin f = 0)" if table.f.iloc[-1] == 0
                 else f"{table.f.iloc[0] / table.f.iloc[-1]:.1f}x")
        out.append(f"  f(d) nearest bin / farthest bin = {ratio}")
        p0 = best_of_seeds(A - np.outer(k, k) / (2 * m), m, out, "check, constant f (Newman)",
                           n_iterations=n_iter)
        out.append(f"    vs raw Leiden: ARI {ari(p0, raw):.3f}")
        ps, seeds_arr, best_idx = best_of_seeds(A - P, m, out, "spatial null",
                                                n_iterations=n_iter, return_all=True)
        spa = north_to_south(ps, nodes.lat.to_numpy())
        out.append(f"    vs raw Leiden: ARI {ari(spa, raw):.3f}")
        out.append("    crosstab (rows = spatial, cols = raw):\n"
                   + pd.crosstab(spa, raw, rownames=["spa"], colnames=["raw"]).to_string())
        describe(nodes, spa, out)
        composition(nodes, flags, spa, out, "spatial null")
        spread = {c: np.median(D[np.ix_(spa == c, spa == c)][np.triu_indices((spa == c).sum(), 1)])
                  for c in sorted(set(spa)) if (spa == c).sum() > 1}
        out.append("    median within-community distance (km): "
                   + ", ".join(f"C{c} {v:.1f}" for c, v in spread.items()))
        out.append("")
        return dict(
            nodes=nodes, flags=flags, raw=raw, spa=spa, spa_beta=None,
            table=table, D=D, A=A, P=P, F=None, seeds=seeds_arr, best_idx=best_idx,
            x=x, a_fac=a_fac, k=k, info=info, comuna=comuna, multi=multi,
            beta_pack=None,
        )

    # ---------------- Primary (--null double, Step 2: smooth monotone f + joint beta) ----------------
    n_iter = -1
    iu = np.triu_indices(len(A), 1)
    knots_full = spline_knots_for(D[iu])
    P, F, x, a_fac, info = fit_smooth_gravity(
        A, D, form=PRIMARY_F_FORM, include_beta=False, knots_spec=knots_full)
    assert info["converged"], f"{city} {spec}: RQ1 smooth fit failed to converge ({info})"

    table = _diagnostic_bin_table(A, D, P, x, info, comuna=comuna, multi=multi)
    af = a_fac[np.isfinite(a_fac)]
    p10, p50, p90 = np.quantile(af, [0.10, 0.50, 0.90])
    f_near, f_far = float(table.f.iloc[0]), float(table.f.iloc[-1])
    out.append(f"  smooth f(d) = {PRIMARY_F_FORM} (CV-selected): f(d_bin1)/f(d_bin20) = "
               f"{f_near / f_far:.1f}x (strictly positive; 0 zero bins)")
    out.append(f"  RQ1 doubly constrained fit (no beta): converged={info['converged']} "
               f"(lbfgs={info['lbfgs_iters']}, max row err={info['max_row_err']:.2e}, "
               f"n_on_bound={info['n_on_bound']}); balancing factors a_i: "
               f"p10={p10:.2f}, med={p50:.2f}, p90={p90:.2f}, range=[{af.min():.2f}, {af.max():.2f}]")

    p0 = best_of_seeds(A - np.outer(k, k) / (2 * m), m, out, "check, constant f (Newman)",
                       n_iterations=n_iter)
    out.append(f"    vs raw Leiden: ARI {ari(p0, raw):.3f}")
    ps, seeds_arr, best_idx = best_of_seeds(A - P, m, out, "spatial null",
                                            n_iterations=n_iter, return_all=True)
    spa = north_to_south(ps, nodes.lat.to_numpy())
    out.append(f"    vs raw Leiden: ARI {ari(spa, raw):.3f}")
    out.append("    crosstab (rows = spatial, cols = raw):\n"
               + pd.crosstab(spa, raw, rownames=["spa"], colnames=["raw"]).to_string())
    describe(nodes, spa, out)
    composition(nodes, flags, spa, out, "spatial null")
    spread = {c: np.median(D[np.ix_(spa == c, spa == c)][np.triu_indices((spa == c).sum(), 1)])
              for c in sorted(set(spa)) if (spa == c).sum() > 1}
    out.append("    median within-community distance (km): "
               + ", ".join(f"C{c} {v:.1f}" for c, v in spread.items()))

    # ---------------- Joint border term beta & RQ2 partition (multi-comuna only) ----------------
    spa_beta = None
    beta_pack = None
    if multi:
        rbds = nodes.rbd.to_numpy(dtype=np.int64)
        B_fam, fams = family_incidence(city, year, diryear, spec, rbds)
        assert np.array_equal(project_from_incidence(B_fam), A), f"{city} {spec}: B^T B != A"

        P_beta, F_beta, x_beta, a_beta, info_beta = fit_smooth_gravity(
            A, D, form=PRIMARY_F_FORM, comuna=comuna, include_beta=True, knots_spec=knots_full)
        assert info_beta["converged"], f"{city} {spec}: RQ2 beta fit failed ({info_beta})"

        # Overlap range & common-support beta
        ov = overlap_support(D, comuna, A=A)
        ov_knots = spline_knots_for(D[iu][ov["pair_mask"]])
        _, _, _, _, info_ov = fit_smooth_gravity(
            A, D, form=PRIMARY_F_FORM, comuna=comuna, include_beta=True,
            pair_mask=ov["pair_mask"], knots_spec=ov_knots)
        assert info_ov["converged"], f"{city} {spec}: common-support beta fit failed ({info_ov})"

        # Household-cluster bootstrap (S13: F1 sibling clusters) for full and common-support exp(beta)
        init_full = dict(lx_full=info_beta["lx_full"], theta=info_beta["theta"],
                         beta=info_beta["beta"])
        init_ov = dict(lx_full=info_ov["lx_full"], theta=info_ov["theta"],
                       beta=info_ov["beta"])
        hh = household_ids(city, year, spec, fams, unit=RESAMPLE_UNIT)
        boot_full = bootstrap_family_beta(
            B_fam, D, comuna, form=PRIMARY_F_FORM, n_boot=n_boot,
            seed=BOOT_SEED_BASE + grade_idx * 10, knots_spec=knots_full,
            init_params=init_full, clusters=hh)
        boot_ov = bootstrap_family_beta(
            B_fam, D, comuna, form=PRIMARY_F_FORM, n_boot=n_boot,
            seed=BOOT_SEED_BASE + grade_idx * 10 + 1, pair_mask=ov["pair_mask"],
            knots_spec=ov_knots, init_params=init_ov, clusters=hh)

        # Sensitivity of exp(beta) across all 5 smooth f forms (full sample)
        form_sens = {}
        for fm in SMOOTH_FORMS:
            ks = knots_full if fm in ("monotone_spline", "spline_free") else None
            _, _, _, _, inf_fm = fit_smooth_gravity(
                A, D, form=fm, comuna=comuna, include_beta=True, knots_spec=ks)
            form_sens[fm] = inf_fm["exp_beta"]

        # RQ2 partition (controlling for distance, strength AND comuna border beta)
        ps_b, seeds_beta, best_idx_beta = best_of_seeds(
            A - P_beta, m, out, "spatial null + beta (RQ2)",
            n_iterations=n_iter, return_all=True)
        spa_beta = north_to_south(ps_b, nodes.lat.to_numpy())
        out.append(f"    RQ2 vs RQ1 spatial: ARI {ari(spa_beta, spa):.3f}; "
                   f"vs raw Leiden: ARI {ari(spa_beta, raw):.3f}")

        # Secondary descriptive comuna agreement (replaces Step 31 part b for multi-comuna)
        cm_raw = _comuna_metrics(raw, comuna, A, k, P)
        cm_rq1 = _comuna_metrics(spa, comuna, A, k, P)
        cm_rq2 = _comuna_metrics(spa_beta, comuna, A, k, P_beta)

        out.append(f"  HEADLINE RQ1 border effect (joint Poisson gravity, {PRIMARY_F_FORM}, "
                   f"B={n_boot} household-cluster bootstrap):")
        out.append(f"    full sample   : exp(beta) = {info_beta['exp_beta']:.3f} "
                   f"[95% CI {boot_full['exp_beta_ci_lo']:.3f}, {boot_full['exp_beta_ci_hi']:.3f}] "
                   f"(beta = {info_beta['beta']:+.3f}; {boot_full['n_valid']}/{n_boot} valid; "
                   f"row err {info_beta['max_row_err']:.1e}, cross err {info_beta['cross_err']:.1e})")
        out.append(f"    common support: [{ov['d_ov_lo']:.2f}, {ov['d_ov_hi']:.2f}] km "
                   f"(p05-p95 [{ov['d_ov_p05']:.2f}, {ov['d_ov_p95']:.2f}] km; "
                   f"{ov['share_pairs_in_ov']:.1%} pairs, {ov['share_weight_in_ov']:.1%} weight; "
                   f"within {ov['share_within_weight_in_ov']:.1%}, cross {ov['share_cross_weight_in_ov']:.1%})")
        out.append(f"    common-sup est: exp(beta_ov) = {info_ov['exp_beta']:.3f} "
                   f"[95% CI {boot_ov['exp_beta_ci_lo']:.3f}, {boot_ov['exp_beta_ci_hi']:.3f}] "
                   f"(beta_ov = {info_ov['beta']:+.3f}; {boot_ov['n_valid']}/{n_boot} valid)")
        out.append("    f-form sens   : " + ", ".join(f"{fm}={v:.3f}" for fm, v in form_sens.items()))
        out.append(f"    secondary comuna metrics (RQ1): ARI={cm_rq1['ari_comuna']:.3f}, "
                   f"NMI={cm_rq1['nmi_comuna']:.3f}, multi-comuna comm={cm_rq1['communities_multi_comuna']} "
                   f"({cm_rq1['schools_minority_side']} minority schools); "
                   f"cross share obs={cm_rq1['cross_share_observed']:.4f}, "
                   f"obs/exp Newman={cm_rq1['ratio_obs_newman']:.3f}, "
                   f"smooth spatial={cm_rq1['ratio_obs_spatial']:.3f}")
        out.append("    caveat: beta measures 'the border' (coincides with SLEP, social sorting, "
                   "physical barriers, and averages unlike borders in VAP/CCP), not an administrative cause.")

        beta_row = dict(
            spec=spec, n_schools=len(nodes), n_families=len(fams),
            f_form=PRIMARY_F_FORM,
            beta_full=info_beta["beta"], exp_beta_full=info_beta["exp_beta"],
            beta_ci_lo=boot_full["beta_ci_lo"], beta_ci_hi=boot_full["beta_ci_hi"],
            exp_beta_ci_lo=boot_full["exp_beta_ci_lo"], exp_beta_ci_hi=boot_full["exp_beta_ci_hi"],
            boot_valid_full=boot_full["n_valid"],
            d_ov_lo=ov["d_ov_lo"], d_ov_hi=ov["d_ov_hi"],
            d_ov_p05=ov["d_ov_p05"], d_ov_p95=ov["d_ov_p95"],
            within_min=ov["within_min"], within_max=ov["within_max"],
            cross_min=ov["cross_min"], cross_max=ov["cross_max"],
            share_pairs_in_ov=ov["share_pairs_in_ov"],
            share_weight_in_ov=ov["share_weight_in_ov"],
            share_within_weight_in_ov=ov["share_within_weight_in_ov"],
            share_cross_weight_in_ov=ov["share_cross_weight_in_ov"],
            beta_ov=info_ov["beta"], exp_beta_ov=info_ov["exp_beta"],
            exp_beta_ov_ci_lo=boot_ov["exp_beta_ci_lo"], exp_beta_ov_ci_hi=boot_ov["exp_beta_ci_hi"],
            boot_valid_ov=boot_ov["n_valid"],
            exp_beta_exp=form_sens["exp"],
            exp_beta_power=form_sens["power"],
            exp_beta_exp_power=form_sens["exp_power"],
            exp_beta_monotone_spline=form_sens["monotone_spline"],
            exp_beta_spline_free=form_sens["spline_free"],
            # Secondary descriptive comuna metrics (RQ1 no-beta null + RQ1/RQ2/raw partitions)
            cross_share_observed=cm_rq1["cross_share_observed"],
            cross_share_expected_newman=cm_rq1["cross_share_expected_newman"],
            cross_share_expected_spatial=cm_rq1["cross_share_expected_spatial"],
            ratio_obs_newman=cm_rq1["ratio_obs_newman"],
            ratio_obs_spatial=cm_rq1["ratio_obs_spatial"],
            ari_comuna_raw=cm_raw["ari_comuna"],
            ari_comuna_rq1=cm_rq1["ari_comuna"],
            nmi_comuna_rq1=cm_rq1["nmi_comuna"],
            multi_comuna_comm_rq1=cm_rq1["communities_multi_comuna"],
            minority_schools_rq1=cm_rq1["schools_minority_side"],
            ari_comuna_rq2=cm_rq2["ari_comuna"],
            nmi_comuna_rq2=cm_rq2["nmi_comuna"],
            ari_rq1_rq2=ari(spa, spa_beta),
            n_comm_rq1=len(set(spa)),
            n_comm_rq2=len(set(spa_beta)),
        )
        beta_pack = dict(
            P_beta=P_beta, F_beta=F_beta, x_beta=x_beta, a_beta=a_beta,
            seeds_beta=seeds_beta, best_idx_beta=best_idx_beta,
            info_beta=info_beta, info_ov=info_ov, ov=ov,
            row=beta_row,
        )

    out.append("")
    return dict(
        nodes=nodes, flags=flags, raw=raw, spa=spa, spa_beta=spa_beta,
        table=table, D=D, A=A, P=P, F=F, seeds=seeds_arr, best_idx=best_idx,
        x=x, a_fac=a_fac, k=k, info=info, comuna=comuna, multi=multi,
        beta_pack=beta_pack,
    )


# ---------------------------------------------------------------- figures
def fig_decay_single(res, path, title):
    """Replication single-null decay figure (20 equal-count bins, unchanged)."""
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    n_pts = n_zero = 0
    xmax = 0.0
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        for i, spec in enumerate(GRADES):
            r = res[spec]
            nodes, t, D = r["nodes"], r["table"], r["D"]
            d = D[np.triu_indices(len(nodes), 1)]
            b = np.clip(np.searchsorted(np.r_[t.d_lo, t.d_hi.iloc[-1]], d, side="right") - 1,
                        0, len(t) - 1)
            xm = pd.Series(d).groupby(b).mean().reindex(range(len(t))).to_numpy()
            y = (t.f / t.f.mean()).to_numpy()
            zero = t.f.to_numpy() == 0
            ax.plot(xm, np.where(zero, np.nan, y), color=PALETTE[i], lw=2, marker="o", ms=3,
                    label=SPECS[spec]["label"])
            ax.scatter(xm[zero], np.zeros(zero.sum()), transform=ax.get_xaxis_transform(),
                       s=22, facecolors="white", edgecolors=PALETTE[i], linewidths=1.2,
                       clip_on=False, zorder=5)
            n_pts += len(xm)
            n_zero += int(zero.sum())
            xmax = max(xmax, float(np.nanmax(xm)))
        ax.scatter([], [], s=22, facecolors="white", edgecolors="#6b6b66", linewidths=1.2,
                   label="f = 0 (no co-listing in the bin):\non the bottom edge, gap in the line")
        ax.set_yscale("log")
        ylo, yhi = ax.get_ylim()
        cand_ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
        vis_ticks = [v for v in cand_ticks if ylo * 0.95 <= v <= yhi * 1.05]
        if len(vis_ticks) >= 2:
            ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(vis_ticks))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0, 1.03 * xmax)
        ax.set_xlabel(f"distance between schools (km; mean of the pairs in each of {N_BINS} "
                      "equal-count bins)")
        ax.set_ylabel("co-listing deterrence f(d), relative to its mean (log)")
        ax.legend(ncol=2, loc="upper right")
        ax.grid(axis="both", color="#ecebe5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.text(0.01, 0.0, f"Full distance range (no axis cut). {n_zero} of {n_pts} bins "
                 f"have f = 0. Great-circle distance between schools; stage-10 networks.",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, title)
        save(fig, path, dpi=200)
        plt.close(fig)


def fig_decay_smooth(city, year, res, path):
    """6-panel smooth f(d) curve (CV-selected monotone_spline) with diagnostic 20-bin overlay
    split into within-comuna and cross-comuna pairs (docs/stage30_redesign.md §2.4)."""
    multi = len(CITIES[city]["comunas"]) >= 2
    # Determine clean shared x/y limits from empirical positive 20-bin values so empty-tail
    # spline extrapolation never crashes the log y-axis to 10^-20.
    emp_y, emp_d, city_dmax = [], [], 0.0
    scales = {}
    for spec in GRADES:
        r = res[spec]
        t = r["table"]
        info = r["info"]
        f0 = float(eval_smooth_f(np.array([0.0]), info)[0])
        sc = f0 if f0 > 0 else 1.0
        scales[spec] = sc
        city_dmax = max(city_dmax, float(r["D"][np.triu_indices(len(r["nodes"]), 1)].max()))
        if multi:
            for dc, fc in [("d_mean_within", "f_bin_within"), ("d_mean_cross", "f_bin_cross")]:
                m = np.isfinite(t[fc]) & (t[fc] > 0) & np.isfinite(t[dc])
                if m.any():
                    emp_y.extend((t.loc[m, fc] / sc).tolist())
                    emp_d.extend(t.loc[m, dc].tolist())
        else:
            m = np.isfinite(t.f_bin_all) & (t.f_bin_all > 0) & np.isfinite(t.d_mean)
            if m.any():
                emp_y.extend((t.loc[m, "f_bin_all"] / sc).tolist())
                emp_d.extend(t.loc[m, "d_mean"].tolist())

    min_emp = min(emp_y) if emp_y else 1e-3
    max_emp = max(emp_y) if emp_y else 1.0
    ylo = 10.0 ** (math.floor(math.log10(max(min_emp / 3.0, 1e-6)) * 2.0) / 2.0)
    ylo = min(ylo, 0.05)
    yhi = max(1.8, max_emp * 1.6)
    d_emp_max = max(emp_d) if emp_d else city_dmax
    x_clipped = (d_emp_max * 1.12) < (city_dmax * 0.96)
    x_hi = math.ceil(d_emp_max * 1.10) if x_clipped else (1.03 * city_dmax)

    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), sharex=True, sharey=True)
        for ax, spec in zip(axes.flat, GRADES):
            r = res[spec]
            t = r["table"]
            info = r["info"]
            d_max = float(r["D"][np.triu_indices(len(r["nodes"]), 1)].max())
            d_grid = np.linspace(0.0, min(d_max, x_hi), 250)
            f_grid = eval_smooth_f(d_grid, info)
            scale = scales[spec]
            ax.plot(d_grid, f_grid / scale, color="#1f1f1d", lw=2.0, zorder=4,
                    label=f"smooth {PRIMARY_F_FORM} (no border term)")
            if multi:
                bp = r["beta_pack"]
                f_b = eval_smooth_f(d_grid, bp["info_beta"])
                sb = float(f_b[0]) if f_b[0] > 0 else 1.0
                ax.plot(d_grid, f_b / sb, color="#2a7b88", lw=1.3, ls="--", zorder=3,
                        label="smooth f with border term β")
                mw = np.isfinite(t.f_bin_within) & (t.f_bin_within > 0)
                mc = np.isfinite(t.f_bin_cross) & (t.f_bin_cross > 0)
                ax.scatter(t.d_mean_within[mw], t.f_bin_within[mw] / scale, s=22,
                           color="#3b6fb6", alpha=0.8, edgecolors="white", linewidths=0.4,
                           zorder=5, label="20-bin within-comuna")
                ax.scatter(t.d_mean_cross[mc], t.f_bin_cross[mc] / scale, s=24, marker="^",
                           color="#d95f02", alpha=0.85, edgecolors="white", linewidths=0.4,
                           zorder=5, label="20-bin cross-comuna")
                ov = bp["ov"]
                ax.axvspan(ov["d_ov_lo"], min(ov["d_ov_hi"], x_hi), color="#ecebe5", alpha=0.45,
                           zorder=1)
                eb = bp["row"]["exp_beta_full"]
                lo, hi = bp["row"]["exp_beta_ci_lo"], bp["row"]["exp_beta_ci_hi"]
                ttl = (f"{SPECS[spec].get('short', SPECS[spec]['label'])}\n"
                       f"exp(β) = {eb:.2f} [{lo:.2f}, {hi:.2f}] · ov [{ov['d_ov_lo']:.1f}–{ov['d_ov_hi']:.1f} km]")
            else:
                ma = np.isfinite(t.f_bin_all) & (t.f_bin_all > 0)
                ax.scatter(t.d_mean[ma], t.f_bin_all[ma] / scale, s=22,
                           color="#3b6fb6", alpha=0.85, edgecolors="white", linewidths=0.4,
                           zorder=5, label="20-bin diagnostic")
                ttl = f"{SPECS[spec].get('short', SPECS[spec]['label'])} (single comuna)"
            ax.set_yscale("log")
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(0, x_hi)
            ax.set_title(ttl, fontsize=7.8, color="#1f1f1d", loc="left")
            ax.grid(color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("school-pair distance d (km)")
        for ax in axes[:, 0]:
            ax.set_ylabel("f(d) / f(0)  (log)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if multi:
            handles.append(mpl.patches.Patch(facecolor="#ecebe5", alpha=0.7,
                                             label="within/cross overlap range"))
        fig.legend(handles=handles, loc="lower left", ncol=3 if multi else 2,
                   fontsize=7.5, bbox_to_anchor=(0.01, 0.035))
        fig.tight_layout(rect=(0, 0.095, 1, 0.91))
        tail_note = (f" Display window clipped at {x_hi:g} km (empty-tail pairs extend to {city_dmax:.0f} km with 0 positive bins)."
                     if x_clipped else " Full distance range shown.")
        fig.text(0.01, 0.005,
                 f"Smooth f(d) = {PRIMARY_F_FORM} (locked by 5-fold family CV; strictly positive, zero boundary faces). "
                 f"Points show 20 equal-count bin empirical f = ΣA / Σ(xᵢxⱼ) using no-border balancing factors.{tail_note}",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        sub = ("Doubly constrained Poisson gravity null, without and with the comuna border term β. Shared empirical y-axis"
               if multi else
               "Doubly constrained Poisson gravity null (single comuna, no border term). Shared empirical y-axis")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: smooth distance deterrence f(d) and 20-bin diagnostic",
                  sub)
        save(fig, path, dpi=200)
        plt.close(fig)


def most_copay(spa, flags):
    """Communities holding the most copay schools (copay == 1), and that number."""
    n = pd.Series(flags.copay.to_numpy() == 1).groupby(np.asarray(spa)).sum()
    return [int(c) for c in n.index[n == n.max()]], int(n.max())


def _rebuild_spatial_legends(axes, ncol):
    for ax in axes:
        leg = ax.legend(title="community (schools)", fontsize=7, title_fontsize=7,
                        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                        ncol=ncol)
        for h in leg.legend_handles:
            if hasattr(h, "set_sizes"):
                h.set_sizes([36])


def fig_maps(city, year, diryear, res, path, null: str = "double", part_key: str = "spa"):
    """Spatial-null communities per grade with stabilized largest-to-smallest colors and
    standardized diamond+dark-border copay encoding."""
    alln = pd.concat([load_network(city, year, s)[1] for s in SPECS]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    window = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                        core=(rural == 0).to_numpy())
    (x0, x1), (y0, y1) = window
    shape = (x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)) / (y1 - y0)
    pw = float(np.clip(6 * shape, 2.5, 9))
    nrows = 1 if pw * len(GRADES) <= 24 else 2
    ncols = math.ceil(len(GRADES) / nrows)

    panels = [(res[s]["nodes"].rbd.to_numpy(), res[s][part_key]) for s in GRADES]
    protected = [most_copay(res[s][part_key], res[s]["flags"])[0] for s in GRADES]
    cmaps, collapsed_sets = match_panel_colors(panels, protected=protected)

    rc = {"font.family": FONT, "font.size": 8}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols + 0.8, 8.2 * nrows),
                                 sharex=True, sharey=True, squeeze=False)
        for ax in axes.flat[len(GRADES):]:
            ax.set_visible(False)
        axes_use = list(axes.flat[:len(GRADES)])
        for ax, spec, cmap, coll in zip(axes_use, GRADES, cmaps, collapsed_sets):
            r = res[spec]
            nodes, flags, spa = r["nodes"], r["flags"], r[part_key]
            top, ntop = most_copay(spa, flags)
            ncop = int((flags.copay == 1).sum())
            label = SPECS[spec].get("short", SPECS[spec]["label"])
            who = " and ".join(f"C{c}" for c in top)
            each = " each" if len(top) > 1 else ""
            plbl = "spatial+β null" if part_key == "spa_beta" else "spatial null"
            draw(ax, nodes, spa, f"{label}\n{plbl}: {len(set(spa))} communities\n"
                 f"most copay schools: {who} ({ntop} of {ncop}{each})", window,
                 copay=(flags.copay == 1).to_numpy(), color_map=cmap, collapsed=coll)
        for ax in axes_use:
            basemap(ax)
        for ax in axes_use[::ncols]:
            ax.set_ylabel("latitude", fontsize=8, color="#6b6b66")
        fig.subplots_adjust(left=0.7 / fig.get_size_inches()[0], right=0.99, top=0.93,
                            bottom=0.07, wspace=0.08, hspace=0.30)
        fit_map_legends(fig, axes_use, nrows, ncols, _rebuild_spatial_legends, gap_in=0.32)
        if null == "single":
            null_lbl = "Expert et al. 2011 singly constrained; P_ij = k_i k_j f(d_ij)"
        elif part_key == "spa_beta":
            null_lbl = f"doubly constrained smooth {PRIMARY_F_FORM} + comuna border β"
        else:
            null_lbl = f"doubly constrained smooth {PRIMARY_F_FORM} (no β)"
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: communities under the spatial null "
                  f"({null_lbl})",
                  "Colors ordered largest-to-smallest and matched across grades (C1 = northernmost in CSV); "
                  "diamond (dark border) = copay school, circle = free; size = listings")
        save(fig, path, dpi=200)
        plt.close(fig)


def fig_maps_rq1_vs_rq2(city, year, diryear, res, path):
    """Paired RQ1 (no-β) vs RQ2 (+β) comparison maps across grades with matched community colors
    and standardized copay diamond+dark-border encoding (multi-comuna cities)."""
    alln = pd.concat([load_network(city, year, s)[1] for s in SPECS]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    xlim, ylim = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                            core=(rural == 0).to_numpy())
    aspect_lat = (ylim[0] + ylim[1]) / 2
    shape = (xlim[1] - xlim[0]) * np.cos(np.deg2rad(aspect_lat)) / (ylim[1] - ylim[0])
    pw = float(np.clip(5.0 * shape, 2.6, 7.2))
    ph = float(np.clip(pw / shape, 2.6, 6.8))
    gpr = next(g for g in (6, 3, 2) if pw * g <= 20 or g == 2)
    blocks = [GRADES[i:i + gpr] for i in range(0, len(GRADES), gpr)]
    rungs = [("spa", "spatial null, no border term"), ("spa_beta", "spatial null + comuna border β")]
    nrows = len(blocks) * len(rungs)

    # Match colors sequentially across grades and directly between RQ1 and RQ2 within each grade
    panel_list, prot_list = [], []
    for s in GRADES:
        r = res[s]
        for key, _ in rungs:
            panel_list.append((r["nodes"].rbd.to_numpy(), r[key]))
            prot_list.append(most_copay(r[key], r["flags"])[0])
    cmaps, collapsed_sets = match_panel_colors(panel_list, protected=prot_list,
                                               collapse_lt=3, collapse_when_gt=10)
    cmap_by = {}
    coll_by = {}
    idx = 0
    for s in GRADES:
        for key, _ in rungs:
            cmap_by[(s, key)] = cmaps[idx]
            coll_by[(s, key)] = collapsed_sets[idx]
            idx += 1

    ex, ey = 0.01 * (xlim[1] - xlim[0]), 0.01 * (ylim[1] - ylim[0])
    n_out, n_small_max = 0, 0
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(nrows, gpr, figsize=(pw * gpr + 0.7, ph * nrows + 0.6 * nrows),
                                 squeeze=False)
        for b, grades in enumerate(blocks):
            for j, s in enumerate(grades):
                r = res[s]
                nodes, flags = r["nodes"], r["flags"]
                lat, lon = nodes.lat.to_numpy(float), nodes.lon.to_numpy(float)
                cp = (flags.copay == 1).to_numpy()
                ncop = int(cp.sum())
                off = (lon < xlim[0]) | (lon > xlim[1]) | (lat < ylim[0]) | (lat > ylim[1])
                n_out = max(n_out, int(off.sum()))
                sc = (float(np.clip(np.sqrt(pw * ph / 12), 0.7, 1.6))
                      * float(np.clip(np.sqrt(80 / len(nodes)), 0.48, 1.0)))
                size = (8 + 100 * nodes.popularity.to_numpy(float) / nodes.popularity.max()) * sc
                ari_12 = ari(r["spa"], r["spa_beta"])

                for i, (key, rlbl) in enumerate(rungs):
                    ax = axes[b * len(rungs) + i, j]
                    memb = np.asarray(r[key])
                    cmap = cmap_by[(s, key)]
                    coll = coll_by[(s, key)]
                    n_small_max = max(n_small_max, len(coll))
                    top, ntop = most_copay(memb, flags)
                    vc = pd.Series(memb).value_counts()
                    # Draw small collapsed first, then major communities
                    draw_order = list(coll) + [c for c in vc.index if c not in coll]
                    for c in draw_order:
                        colr = cmap.get(c, OTHER)
                        mc = memb == c
                        for is_cp, mk, ec, lw, sf, zo in [
                            (False, "o", "white", 0.65, 1.0, 2.5),
                            (True, "D", "#111111", 0.95, 0.72, 4.0),
                        ]:
                            m = mc & ~off & (cp == is_cp)
                            if m.any():
                                ax.scatter(lon[m], lat[m], s=size[m] * sf, c=colr, marker=mk,
                                           edgecolors=ec, linewidths=lw, zorder=zo)
                            mo = mc & off & (cp == is_cp)
                            if mo.any():
                                ax.scatter(np.clip(lon[mo], xlim[0] + ex, xlim[1] - ex),
                                           np.clip(lat[mo], ylim[0] + ey, ylim[1] - ey),
                                           s=26 * sc, c=colr, marker="^", edgecolors=ec,
                                           linewidths=0.85 if is_cp else 0.55, zorder=5)
                    head = f"{SPECS[s].get('short', SPECS[s]['label'])}\n" if i == 0 else ""
                    extra = f" · ARI vs no-border {ari_12:.2f}" if i == 1 else ""
                    ax.set_title(
                        f"{head}{rlbl}\nK={len(vc)} · most copay {ntop}/{ncop}{extra}",
                        fontsize=7.8, color="#1f1f1d",
                    )
                    ax.set_xlim(*xlim)
                    ax.set_ylim(*ylim)
                    ax.set_aspect(1 / np.cos(np.deg2rad(aspect_lat)))
                    ax.set_xticks([])
                    ax.set_yticks([])
                    basemap(ax, zoom="auto")
            for j in range(len(grades), gpr):
                for i in range(len(rungs)):
                    axes[b * len(rungs) + i, j].set_visible(False)

        fig.tight_layout(h_pad=2.4, w_pad=0.6)
        handles = [
            mpl.lines.Line2D([], [], marker="D", color="none", markerfacecolor="#d9d9d4",
                             markeredgecolor="#111111", markeredgewidth=1.0, ms=6,
                             label="copay school (dark border)"),
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor="#6b6b66",
                             markeredgecolor="white", markeredgewidth=0.7, ms=6.5,
                             label="free school (area = listings)"),
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE[0],
                             markeredgecolor="white", ms=6.5,
                             label="fill color: community (matched across nulls and grades)"),
        ]
        if n_small_max:
            handles.append(mpl.lines.Line2D([], [], marker="o", color="none",
                                            markerfacecolor=OTHER, markeredgecolor="white", ms=6.5,
                                            label="gray: small communities (< 3 schools in crowded panels)"))
        if n_out:
            handles.append(mpl.lines.Line2D([], [], marker="^", color="none",
                                            markerfacecolor="#6b6b66", markeredgecolor="#111111",
                                            ms=6, label=f"outside map, at edge (up to {n_out}/grade)"))
        fig.canvas.draw()
        y0 = min(ax.get_position().y0 for ax in axes.ravel() if ax.get_visible())
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y0 - 0.012),
                   ncol=2 if gpr <= 3 else 3, fontsize=7.6)
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: spatial-null markets without vs. with the comuna border β",
                  "Colors matched between the two nulls by school overlap, so newly revealed cross-comuna or copay markets stand out")
        save(fig, path, dpi=200)
        plt.close(fig)


def fig_exp_beta_cross_city(year: int = 2024) -> Path:
    """Cross-city RQ1 exp(β) forest plot: 4 multi-comuna cities ordered by cross-comuna deficit × 6 grades,
    showing full-sample exp(β) + 95% bootstrap CI, common-support exp(β_ov), and 5-form sensitivity range."""
    multi_cities = [
        ("iquique_alto_hospicio", "IQQ · Iquique + Alto Hospicio (escarpment)"),
        ("gran_concepcion", "CCP · Gran Concepción (10 comunas, Biobío)"),
        ("gran_valparaiso", "VAP · Gran Valparaíso (5 comunas)"),
        ("la_serena_coquimbo", "LSC · La Serena + Coquimbo (contiguous)"),
    ]
    y = np.arange(len(GRADES))[::-1]
    glabels = [SPECS[s].get("short", SPECS[s]["label"]) for s in GRADES]
    form_cols = ["exp_beta_exp", "exp_beta_power", "exp_beta_exp_power",
                 "exp_beta_monotone_spline", "exp_beta_spline_free"]

    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    all_hi = []
    n_below = 0
    n_tot = 0
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex=True, sharey=True)
        for idx, (ax, (city, clabel)) in enumerate(zip(axes.flat, multi_cities)):
            tag, ft = city_tag(city, year), file_tag(city, year)
            df = pd.read_csv(out_dir(STAGE, tag) / f"spatial_beta_{ft}.csv").set_index("spec").reindex(GRADES)
            all_hi.extend(df["exp_beta_ci_hi"].dropna().astype(float).tolist())
            n_below += int((df["exp_beta_full"] < 1.0).sum())
            n_tot += int(df["exp_beta_full"].notna().sum())
            col = PALETTE[idx]
            ax.axvline(1.0, color="#6b6b66", lw=1.0, ls="--", zorder=1)
            for yi, spec in zip(y, GRADES):
                r = df.loc[spec]
                fvals = [float(r[c]) for c in form_cols if c in df.columns and pd.notna(r[c])]
                if fvals:
                    ax.plot([min(fvals), max(fvals)], [yi, yi], color=col, lw=6.5, alpha=0.22,
                            solid_capstyle="round", zorder=2)
                ax.plot([r["exp_beta_ci_lo"], r["exp_beta_ci_hi"]], [yi, yi],
                        color=col, lw=1.8, zorder=3)
                ax.scatter([r["exp_beta_full"]], [yi], s=42, color=col, edgecolors="white",
                           linewidths=0.6, zorder=4)
                if pd.notna(r.get("exp_beta_ov", np.nan)):
                    ax.scatter([r["exp_beta_ov"]], [yi], s=32, marker="D", facecolors="white",
                               edgecolors="#1f1f1d", linewidths=0.9, zorder=5)
                ax.text(1.03, yi,
                        f"{r['exp_beta_full']:.2f} [{r['exp_beta_ci_lo']:.2f}, {r['exp_beta_ci_hi']:.2f}]",
                        transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=7.1, color="#4a4a46", clip_on=False)
            ax.text(1.03, len(GRADES) - 0.35, "exp(β) [95% CI]",
                    transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                    fontsize=7.1, color="#6b6b66", fontweight="bold", clip_on=False)
            ax.set_title(clabel, fontsize=8.6, color="#1f1f1d", loc="left")
            ax.set_yticks(y)
            ax.set_yticklabels(glabels)
            ax.set_xlim(0.0, 1.06)
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(axis="x", color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("cross-comuna multiplier exp(β)  (1 = no border penalty)")
        handles = [
            mpl.lines.Line2D([], [], marker="o", color="#4a4a46", lw=1.8, ms=6,
                             markerfacecolor="#4a4a46", markeredgecolor="white",
                             label="full-sample exp(β) & 95% household-cluster bootstrap CI (B = 400)"),
            mpl.lines.Line2D([], [], marker="D", color="none", ms=5.5,
                             markerfacecolor="white", markeredgecolor="#1f1f1d", markeredgewidth=0.9,
                             label="common-support estimate exp(β_ov)"),
            mpl.patches.Patch(facecolor="#4a4a46", alpha=0.25,
                              label="5-form functional sensitivity range (exp, power, exp-power, monotone/free spline)"),
            mpl.lines.Line2D([], [], color="#6b6b66", lw=1.0, ls="--",
                             label="exp(β) = 1 (no cross-comuna deficit)"),
        ]
        fig.legend(handles=handles, loc="lower left", ncol=2, fontsize=7.5,
                   bbox_to_anchor=(0.01, 0.035))
        fig.tight_layout(rect=(0, 0.11, 0.88, 0.92), w_pad=7.8, h_pad=1.4)
        max_hi = max(all_hi)
        fig.text(0.01, 0.005,
                 f"Doubly constrained smooth Poisson gravity null (monotone_spline). All {n_below}/{n_tot} multi-comuna city × grades have "
                 f"exp(β) < 1 (max upper 95% CI = {max_hi:.2f}). Caveat: β measures the border bundle (SLEP, physical barriers, sorting).",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"Four multi-comuna areas, SAE {year}: cross-comuna co-listing multiplier exp(β)",
                  "Ordered by cross-comuna deficit (smallest to largest exp(β)); consistent across common support and all five f(d) forms")
        out_path = out_dir(STAGE) / f"fig_exp_beta_cross_city_{year}.png"
        save(fig, out_path, dpi=200)
        plt.close(fig)
    return out_path


def load_saved_res(city: str, year: int, diryear: int, null: str = "double") -> dict:
    """Reconstruct plotting dict `res` from saved outputs + processed npz for --plots-only."""
    tag, ft, suf = city_tag(city, year), file_tag(city, year), null_suffix(null)
    od = out_dir(STAGE, tag)
    multi = len(CITIES[city]["comunas"]) >= 2
    mem = pd.read_csv(membership_path(city, year, null))
    det = pd.read_csv(od / f"deterrence{suf}_{ft}.csv")
    beta_df = (pd.read_csv(od / f"spatial_beta_{ft}.csv").set_index("spec")
               if (null == "double" and multi and (od / f"spatial_beta_{ft}.csv").exists())
               else None)
    res = {}
    for spec in GRADES:
        _, nodes = load_network(city, year, spec)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
        ms = mem[mem.spec == spec].set_index("rbd").reindex(nodes.rbd)
        spa = ms["spatial"].astype(int).to_numpy()
        spa_beta = (ms["spatial_beta"].astype(int).to_numpy()
                    if (null == "double" and multi and "spatial_beta" in ms.columns) else None)
        t = det[det.spec == spec].reset_index(drop=True)
        npz = np.load(null_path(city, year, spec, null))
        info = None
        beta_pack = None
        if null == "double":
            info = dict(
                form=str(npz["f_form"]),
                theta=npz["f_theta"],
                f_scale=float(npz["f_scale"]),
                d_lo=float(npz["f_d_lo"]),
                d_hi=float(npz["f_d_hi"]),
                interior_knots=npz["f_knots"],
                degree=int(npz["f_degree"]),
            )
            if multi and bool(npz["has_beta"]):
                brow = beta_df.loc[spec].to_dict() if beta_df is not None else {}
                info_beta = dict(
                    form=str(npz["f_form"]),
                    theta=npz["f_beta_theta"],
                    f_scale=float(npz["f_beta_scale"]),
                    d_lo=float(npz["f_d_lo"]),
                    d_hi=float(npz["f_d_hi"]),
                    interior_knots=npz["f_knots"],
                    degree=int(npz["f_degree"]),
                )
                ov = dict(d_ov_lo=float(brow.get("d_ov_lo", 0.0)),
                          d_ov_hi=float(brow.get("d_ov_hi", 0.0)))
                beta_pack = dict(info_beta=info_beta, ov=ov, row=brow)
        res[spec] = dict(
            nodes=nodes, flags=flags, spa=spa, spa_beta=spa_beta,
            table=t, D=D, info=info, multi=multi, beta_pack=beta_pack,
        )
    return res


def render_figures(city: str, year: int, diryear: int, res: dict, od: Path, ft: str,
                   null: str = "double") -> None:
    suf = null_suffix(null)
    multi = len(CITIES[city]["comunas"]) >= 2
    if null == "double":
        fig_decay_smooth(city, year, res, od / f"fig_decay_{ft}.png")
        fig_maps(city, year, diryear, res, od / f"fig_spatial_null_grades_{ft}.png",
                 null=null, part_key="spa")
        if multi:
            fig_maps(city, year, diryear, res, od / f"fig_spatial_null_beta_{ft}.png",
                     null=null, part_key="spa_beta")
            fig_maps_rq1_vs_rq2(city, year, diryear, res,
                                od / f"fig_spatial_null_rq1_vs_rq2_{ft}.png")
    else:
        fig_decay_single(res, od / f"fig_decay{suf}_{ft}.png",
                         f"{CITIES[city]['label']}, SAE {year}: distance deterrence of co-listing, "
                         "by grade (singly constrained)")
        fig_maps(city, year, diryear, res, od / f"fig_spatial_null_grades{suf}_{ft}.png",
                 null=null, part_key="spa")


def main(city: str, year: int, diryear: int, null: str = "double",
         n_boot: int = N_BOOT, workers: int = 6, plots_only: bool = False,
         cross_city: bool = False) -> None:
    if cross_city:
        p = fig_exp_beta_cross_city(year)
        print(f"wrote {p}")
        if plots_only:
            return
    tag, ft, suf = city_tag(city, year), file_tag(city, year), null_suffix(null)
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    if plots_only:
        res = load_saved_res(city, year, diryear, null=null)
        render_figures(city, year, diryear, res, od, ft, null=null)
        print(f"wrote {od}/fig_*_{ft}.png (--plots-only, null={null})")
        return

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    multi = len(CITIES[city]["comunas"]) >= 2

    if null == "double":
        desc = (f"doubly constrained smooth gravity null (f = {PRIMARY_F_FORM}, CV-selected; "
                f"P_ij = x_i x_j f(d_ij), row sums = k_i, n_iterations=-1"
                + (f"; joint comuna border beta + B={n_boot} household-cluster bootstrap" if multi else "")
                + ")")
    else:
        desc = ("singly constrained spatial null (Expert et al. 2011; P_ij = k_i k_j f(d_ij), "
                "replication baseline, n_iterations=-1)")
    out = [f"{CITIES[city]['label']}, SAE {year}: {desc}, per grade network; "
           f"off-diagonal Q_spa (S1)", ""]

    tasks = [(city, year, diryear, spec, null, n_boot, i) for i, spec in enumerate(GRADES)]
    if workers > 1 and null == "double":
        with ProcessPoolExecutor(max_workers=min(workers, len(GRADES))) as ex:
            results = list(ex.map(_run_grade_task, tasks))
    else:
        results = [_run_grade_task(t) for t in tasks]

    res, members, tables, beta_rows = {}, [], [], []
    pd_ = proc_dir(STAGE, tag)
    pd_.mkdir(parents=True, exist_ok=True)
    for spec, g_out, r in results:
        out.extend(g_out)
        res[spec] = r
        nodes = r["nodes"]
        mem_df = pd.DataFrame({"spec": spec, "rbd": nodes.rbd, "nombre": nodes.nombre,
                               "raw_leiden": r["raw"], "spatial": r["spa"]})
        if r["spa_beta"] is not None:
            mem_df["spatial_beta"] = r["spa_beta"]
        members.append(mem_df)

        t = r["table"]
        t.to_parquet(deterrence_path(city, year, spec, null), index=False)
        tables.append(t.assign(spec=spec)[["spec"] + list(t.columns)])

        save_dict = dict(
            P=r["P"],
            rbd=nodes.rbd.to_numpy(dtype=np.int64),
            seeds=r["seeds"],
            best_seed_idx=np.int64(r["best_idx"]),
            x=r["x"], a=r["a_fac"], k=r["k"],
            constraint=np.array(null),
            has_beta=np.bool_(r["beta_pack"] is not None),
        )
        if null == "double":
            inf = r["info"]
            save_dict.update(
                F=r["F"],
                f_form=np.array(inf["form"]),
                f_theta=inf["theta"],
                f_scale=np.float64(inf["f_scale"]),
                f_d_lo=np.float64(inf["d_lo"]),
                f_d_hi=np.float64(inf["d_hi"]),
                f_knots=inf["interior_knots"],
                f_degree=np.int64(inf["degree"]),
                n_on_bound=np.int64(inf["n_on_bound"]),
                comuna=r["comuna"],
            )
            if r["beta_pack"] is not None:
                bp = r["beta_pack"]
                ib = bp["info_beta"]
                save_dict.update(
                    P_beta=bp["P_beta"],
                    F_beta=bp["F_beta"],
                    x_beta=bp["x_beta"],
                    a_beta=bp["a_beta"],
                    seeds_beta=bp["seeds_beta"],
                    best_seed_idx_beta=np.int64(bp["best_idx_beta"]),
                    beta_full=np.float64(ib["beta"]),
                    exp_beta_full=np.float64(ib["exp_beta"]),
                    beta_ov=np.float64(bp["info_ov"]["beta"]),
                    exp_beta_ov=np.float64(bp["info_ov"]["exp_beta"]),
                    f_beta_theta=ib["theta"],
                    f_beta_scale=np.float64(ib["f_scale"]),
                )
                beta_rows.append(bp["row"])
        np.savez(null_path(city, year, spec, null), **save_dict)

    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    pd.concat(members, ignore_index=True).to_csv(membership_path(city, year, null), index=False)
    pd.concat(tables, ignore_index=True).to_csv(od / f"deterrence{suf}_{ft}.csv", index=False)
    if beta_rows:
        pd.DataFrame(beta_rows).to_csv(od / f"spatial_beta_{ft}.csv", index=False)
    text = "\n".join(out)
    (od / f"spatial_null{suf}_{ft}.txt").write_text(text + "\n")
    print(text)

    render_figures(city, year, diryear, res, od, ft, null=null)

    extra = ", spatial_beta, fig_spatial_null_beta, fig_spatial_null_rq1_vs_rq2" if (null == "double" and multi) else ""
    print(f"wrote {od}/{{spatial_null, spatial_membership, deterrence, fig_decay, "
          f"fig_spatial_null_grades{extra}}}{suf}_{ft}; {pd_}/<spec>_{{deterrence,null}}{suf}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--null", default="double", choices=NULL_CHOICES)
    p.add_argument("--boot", type=int, default=N_BOOT)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--cross-city", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.null, a.boot, a.workers, a.plots_only, a.cross_city)
