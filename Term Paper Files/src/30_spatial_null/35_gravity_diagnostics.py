"""Stage 30, step 35: gravity-model fit diagnostics (outline_5050.md items 9, 10, 11).

Computes three diagnostic blocks matching stage 30's exact Poisson gravity definitions
(src/30_spatial_null/30_spatial_null.py, src/shared/spatial.py, src/shared/pairs.py,
src/shared/households.py):

  Item 9  — outputs/30_spatial_null/gravity_fit_deviance_<year>.{csv,txt}
            All 5 cities x 6 grades (30 networks). In-sample Poisson deviance on unordered
            pairs i < j (zero diagonal, S1):
              D0 : strength-only zero-diagonal configuration null P0 (shared.pairs.newman_expected,
                   sum_{j != i} P0_ij = k_i to < 1e-9; constant f(d))
              D1 : saved RQ1 smooth monotone_spline spatial null P_spa (no beta)
              D2 : saved RQ2 smooth monotone_spline spatial + border null P_spa_beta (multi-comuna
                   cities only; NaN for single-comuna ANF)
            Shares: dev_expl_f = (D0 - D1) / D0, dev_expl_beta = (D1 - D2) / D0,
            dev_expl_total = (D0 - D2) / D0, beta_over_f_gain = (D1 - D2) / (D0 - D1),
            beta_share_of_explained = (D1 - D2) / (D0 - D2).

  Item 10 — outputs/30_spatial_null/<city>_<year>/beta_residual_bins_<CODE>_<year>.{csv,txt}
            All 4 multi-comuna cities (IQQ, LSC, VAP, CCP) x 6 grades. Observed weight,
            expected weight under saved RQ2 P_spa_beta, obs/exp, residual weight, Pearson
            residual, and pair counts across stage 30's exact 20 equal-pair-count distance
            bins, split into within_comuna and cross_comuna pairs.

  Item 11 — outputs/30_spatial_null/<city>_<year>/spatial_beta_trimmed_<CODE>_<year>.{csv,txt}
            All 4 multi-comuna cities x 6 grades (24 networks). Smooth monotone_spline + beta
            refitted on pairs in the trimmed common-support window [d_ov_p05, d_ov_p95]
            (where d_ov_p05 = max(q05 within, q05 cross) and d_ov_p95 = min(q95 within,
            q95 cross), matching shared.spatial.overlap_support and spatial_beta_<CODE>_<year>.csv),
            with B = 400 household-cluster bootstrap 95% CIs (F1 sibling clusters, S13) and
            side-by-side comparison to full-sample and common-support exp(beta). Flags
            underidentified windows (n_pairs_active <= n_params, e.g. CCP medio1 where
            within_p95 = 5.93 km barely exceeds cross_p05 = 5.79 km).

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/30_spatial_null/<city>_<year>/<spec>_null.npz
         data/processed/30_spatial_null/<city>_<year>/household_<spec>.parquet (cache)
         outputs/30_spatial_null/<city>_<year>/deterrence_<CODE>_<year>.csv (cross-check)
         outputs/30_spatial_null/<city>_<year>/spatial_beta_<CODE>_<year>.csv (comparison)
Outputs: outputs/30_spatial_null/gravity_fit_deviance_<year>.{csv,txt}
         outputs/30_spatial_null/<city>_<year>/beta_residual_bins_<CODE>_<year>.{csv,txt}
         outputs/30_spatial_null/<city>_<year>/spatial_beta_trimmed_<CODE>_<year>.{csv,txt}

Usage:   python src/30_spatial_null/35_gravity_diagnostics.py [--year 2024] [--workers 4] [--force]
         python src/30_spatial_null/35_gravity_diagnostics.py --cities iquique_alto_hospicio --specs prek --no-write
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CITIES, GRADES, city_tag, file_tag  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.households import household_ids  # noqa: E402
from shared.networks import family_incidence, load_network  # noqa: E402
from shared.pairs import newman_expected  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402
from shared.spatial import (N_BINS, bootstrap_family_beta, fit_smooth_gravity,  # noqa: E402
                            overlap_support, poisson_deviance, project_from_incidence,
                            spline_knots_for)

STAGE = "30_spatial_null"
PRIMARY_F_FORM = "monotone_spline"
N_BOOT = 400
BOOT_SEED_BASE = 202401
RESAMPLE_UNIT = "household"


def _load_A_D_npz(city: str, year: int, spec: str):
    """Load network A, D, nodes, and saved stage-30 smooth null npz with alignment asserts."""
    tag = city_tag(city, year)
    edges, nodes = load_network(city, year, spec)
    n = len(nodes)
    rbds = nodes.rbd.to_numpy(dtype=np.int64)
    sidx = {int(r): i for i, r in enumerate(rbds)}
    ei = edges.rbd_i.map(sidx).to_numpy()
    ej = edges.rbd_j.map(sidx).to_numpy()
    A = np.zeros((n, n), dtype=float)
    A[ei, ej] = edges.weight.to_numpy(dtype=float)
    A = A + A.T
    np.fill_diagonal(A, 0.0)
    k = A.sum(axis=1)
    D = distances_km(nodes.lat.to_numpy(dtype=float), nodes.lon.to_numpy(dtype=float))

    npz = np.load(proc_dir(STAGE, tag) / f"{spec}_null.npz")
    assert np.array_equal(npz["rbd"], rbds), f"{city} {spec}: npz rbd mismatch"
    assert np.allclose(npz["k"], k, rtol=1e-12, atol=1e-12), f"{city} {spec}: npz k mismatch"
    return A, k, D, nodes, npz


def _max_row_err(P: np.ndarray, k: np.ndarray) -> float:
    ok = k > 0
    return float(np.max(np.abs(P.sum(axis=1)[ok] / k[ok] - 1.0))) if ok.any() else 0.0


def compute_deviance_and_bins(cities, specs, year: int):
    """Items 9 and 10: Poisson deviance table (all cities) and 20-bin +beta residuals (multi-comuna)."""
    dev_rows = []
    bins_by_city = {}

    for city in cities:
        tag, ft = city_tag(city, year), file_tag(city, year)
        multi = len(CITIES[city]["comunas"]) >= 2
        det_ref = pd.read_csv(out_dir(STAGE, tag) / f"deterrence_{ft}.csv")
        city_bin_rows = []

        for spec in specs:
            A, k, D, nodes, npz = _load_A_D_npz(city, year, spec)
            n = len(nodes)
            iu = np.triu_indices(n, 1)
            a_u = A[iu]
            d_u = D[iu]
            ok = k > 0

            # D0: strength-only zero-diagonal configuration null (S12)
            P0 = newman_expected(k)
            err0 = _max_row_err(P0, k)
            assert err0 < 1e-9, f"{city} {spec}: D0 row err {err0}"
            D0 = poisson_deviance(a_u, P0[iu])

            # D1: saved RQ1 smooth spatial null (no beta)
            P1 = npz["P"]
            err1 = _max_row_err(P1, k)
            assert err1 < 1e-9, f"{city} {spec}: D1 row err {err1}"
            D1 = poisson_deviance(a_u, P1[iu])
            assert D1 <= D0 + 1e-6, f"{city} {spec}: D1 ({D1}) > D0 ({D0})"

            dev_expl_f = (D0 - D1) / D0 if D0 > 0 else float("nan")

            if multi:
                assert bool(npz["has_beta"]), f"{city} {spec}: missing P_beta in npz"
                P2 = npz["P_beta"]
                comuna = npz["comuna"]
                cross = (comuna[:, None] != comuna[None, :])[iu]
                err2 = _max_row_err(P2, k)
                assert err2 < 1e-9, f"{city} {spec}: D2 row err {err2}"
                obs_c = float(a_u[cross].sum())
                exp_c = float(P2[iu][cross].sum())
                cross_err2 = float(abs(exp_c / obs_c - 1.0)) if obs_c > 0 else 0.0
                assert cross_err2 < 1e-9, f"{city} {spec}: D2 cross err {cross_err2}"

                D2 = poisson_deviance(a_u, P2[iu])
                assert D2 <= D1 + 1e-6, f"{city} {spec}: D2 ({D2}) > D1 ({D1})"
                dev_expl_beta = (D1 - D2) / D0 if D0 > 0 else float("nan")
                dev_expl_total = (D0 - D2) / D0 if D0 > 0 else float("nan")
                beta_over_f = (D1 - D2) / (D0 - D1) if (D0 - D1) > 0 else float("nan")
                beta_share_expl = (D1 - D2) / (D0 - D2) if (D0 - D2) > 0 else float("nan")

                # Item 10: 20 equal-count distance bins split into within_comuna / cross_comuna
                edges = np.unique(np.quantile(d_u, np.linspace(0, 1, N_BINS + 1)))
                nb = len(edges) - 1
                b_idx = np.clip(np.searchsorted(edges, d_u, side="right") - 1, 0, nb - 1)
                p2_u = P2[iu]
                within = ~cross

                # Cross-check bin edges and observed weights against saved deterrence_<CODE>.csv
                dsub = det_ref[det_ref.spec == spec].reset_index(drop=True)
                assert len(dsub) == nb, f"{city} {spec}: bin count {nb} vs deterrence {len(dsub)}"
                assert np.allclose(edges[:-1], dsub.d_lo.to_numpy(), rtol=1e-9, atol=1e-9)
                assert np.allclose(edges[1:], dsub.d_hi.to_numpy(), rtol=1e-9, atol=1e-9)

                for bi in range(nb):
                    mb = b_idx == bi
                    d_lo = float(edges[bi])
                    d_hi = float(edges[bi + 1])
                    d_mid = 0.5 * (d_lo + d_hi)
                    for ptype, pmask in [("within_comuna", mb & within),
                                         ("cross_comuna", mb & cross)]:
                        npairs = int(pmask.sum())
                        obs_w = float(a_u[pmask].sum())
                        exp_w = float(p2_u[pmask].sum())
                        d_mean = float(d_u[pmask].mean()) if npairs > 0 else float("nan")
                        ratio = obs_w / exp_w if exp_w > 0 else float("nan")
                        resid = obs_w - exp_w
                        pearson = resid / np.sqrt(exp_w) if exp_w > 0 else float("nan")
                        city_bin_rows.append(dict(
                            spec=spec, bin=bi, pair_type=ptype,
                            d_lo_km=d_lo, d_hi_km=d_hi, d_mid_km=d_mid, d_mean_km=d_mean,
                            n_pairs=npairs, obs_weight=obs_w, exp_weight=exp_w,
                            obs_over_exp=ratio, resid_weight=resid, pearson_resid=pearson,
                        ))

                # Assert total within and cross weights match P_beta across all 20 bins
                bdf_spec = pd.DataFrame(city_bin_rows[-2 * nb:])
                for ptype in ("within_comuna", "cross_comuna"):
                    psub = bdf_spec[bdf_spec.pair_type == ptype]
                    assert np.isclose(psub.obs_weight.sum(), psub.exp_weight.sum(),
                                      rtol=1e-8, atol=1e-8), (
                        f"{city} {spec} {ptype}: obs != exp sum under P_beta")
                # Assert exact bin-level match to deterrence_<CODE>.csv
                w_sub = bdf_spec[bdf_spec.pair_type == "within_comuna"].reset_index(drop=True)
                c_sub = bdf_spec[bdf_spec.pair_type == "cross_comuna"].reset_index(drop=True)
                assert np.array_equal(w_sub.n_pairs.to_numpy(), dsub.pairs_within.to_numpy(int))
                assert np.array_equal(c_sub.n_pairs.to_numpy(), dsub.pairs_cross.to_numpy(int))
                assert np.allclose(w_sub.obs_weight.to_numpy(), dsub.obs_within.to_numpy())
                assert np.allclose(c_sub.obs_weight.to_numpy(), dsub.obs_cross.to_numpy())
            else:
                D2 = float("nan")
                err2 = float("nan")
                cross_err2 = float("nan")
                dev_expl_beta = float("nan")
                dev_expl_total = float("nan")
                beta_over_f = float("nan")
                beta_share_expl = float("nan")

            dev_rows.append(dict(
                city=city, code=CITIES[city]["code"], spec=spec,
                schools=n, active_schools=int(ok.sum()),
                pairs=int(len(a_u)), total_weight=float(a_u.sum()),
                multi_comuna=bool(multi),
                D0=D0, D1=D1, D2=D2,
                dev_expl_f=dev_expl_f,
                dev_expl_beta=dev_expl_beta,
                dev_expl_total=dev_expl_total,
                beta_over_f_gain=beta_over_f,
                beta_share_of_explained=beta_share_expl,
                max_row_err_d0=err0,
                max_row_err_d1=err1,
                max_row_err_d2=err2,
                cross_err_d2=cross_err2,
            ))

        if multi:
            bins_by_city[city] = pd.DataFrame(city_bin_rows)

    return pd.DataFrame(dev_rows), bins_by_city


def _run_trimmed_task(task):
    """Worker entry point for Item 11: trimmed [d_ov_p05, d_ov_p95] exp(beta) + B=400 bootstrap."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    city, spec, grade_idx, year, diryear, n_boot = task
    t0 = time.time()
    tag, ft = city_tag(city, year), file_tag(city, year)
    A, k, D, nodes, npz = _load_A_D_npz(city, year, spec)
    n = len(nodes)
    rbds = nodes.rbd.to_numpy(dtype=np.int64)
    comuna = npz["comuna"]
    iu = np.triu_indices(n, 1)
    d_u = D[iu]
    a_u = A[iu]
    cross = (comuna[:, None] != comuna[None, :])[iu]

    sb = pd.read_csv(out_dir(STAGE, tag) / f"spatial_beta_{ft}.csv").set_index("spec").loc[spec]
    ov = overlap_support(D, comuna, A=A)
    assert np.isclose(ov["d_ov_p05"], float(sb["d_ov_p05"]), rtol=1e-9, atol=1e-9)
    assert np.isclose(ov["d_ov_p95"], float(sb["d_ov_p95"]), rtol=1e-9, atol=1e-9)

    d_p05 = float(ov["d_ov_p05"])
    d_p95 = float(ov["d_ov_p95"])
    pm_trim = (d_u >= d_p05) & (d_u <= d_p95)
    knots_trim = spline_knots_for(d_u[pm_trim])

    # Count connected components of the active mask graph among active schools
    A_eff = np.zeros_like(A)
    A_eff[iu[0][pm_trim], iu[1][pm_trim]] = a_u[pm_trim]
    A_eff = A_eff + A_eff.T
    ok = A_eff.sum(axis=1) > 0
    ok_idx = np.where(ok)[0]
    keep = pm_trim & ok[iu[0]] & ok[iu[1]]
    node_map = {int(v): i for i, v in enumerate(ok_idx)}
    g_mask = ig.Graph(n=len(ok_idx),
                      edges=[(node_map[int(i)], node_map[int(j)])
                             for i, j in zip(iu[0][keep], iu[1][keep])])
    n_mask_comps = int(len(g_mask.connected_components()))

    _, _, _, _, info_t = fit_smooth_gravity(
        A, D, form=PRIMARY_F_FORM, comuna=comuna, include_beta=True,
        pair_mask=pm_trim, knots_spec=knots_trim)

    underidentified = bool(info_t["n_pairs_active"] <= info_t["n_params"])

    B_fam, fams = family_incidence(city, year, diryear, spec, rbds)
    assert np.array_equal(project_from_incidence(B_fam), A), f"{city} {spec}: B^T B != A"
    hh = household_ids(city, year, spec, fams, unit=RESAMPLE_UNIT)

    init_trim = dict(lx_full=info_t["lx_full"], theta=info_t["theta"], beta=info_t["beta"])
    boot_t = bootstrap_family_beta(
        B_fam, D, comuna, form=PRIMARY_F_FORM, n_boot=n_boot,
        seed=BOOT_SEED_BASE + grade_idx * 10 + 2, pair_mask=pm_trim,
        knots_spec=knots_trim, init_params=init_trim, clusters=hh)

    tot_w = float(a_u.sum())
    trim_w = float(a_u[pm_trim].sum())
    w_within_t = float(a_u[pm_trim & ~cross].sum())
    w_cross_t = float(a_u[pm_trim & cross].sum())

    row = dict(
        city=city, code=CITIES[city]["code"], spec=spec,
        n_schools=n, n_ok_trimmed=int(info_t["n_ok"]),
        n_params_trimmed=int(info_t["n_params"]),
        n_mask_components=n_mask_comps,
        d_ov_lo_km=float(ov["d_ov_lo"]),
        d_ov_hi_km=float(ov["d_ov_hi"]),
        d_ov_p05_km=d_p05,
        d_ov_p95_km=d_p95,
        n_pairs_total=int(len(a_u)),
        n_pairs_trimmed=int(pm_trim.sum()),
        n_pairs_active=int(info_t["n_pairs_active"]),
        pair_share_trimmed=float(pm_trim.mean()),
        weight_total=tot_w,
        weight_trimmed=trim_w,
        weight_within_trimmed=w_within_t,
        weight_cross_trimmed=w_cross_t,
        weight_share_trimmed=float(trim_w / tot_w) if tot_w > 0 else float("nan"),
        exp_beta_full=float(sb["exp_beta_full"]),
        exp_beta_full_ci_lo=float(sb["exp_beta_ci_lo"]),
        exp_beta_full_ci_hi=float(sb["exp_beta_ci_hi"]),
        exp_beta_ov=float(sb["exp_beta_ov"]),
        exp_beta_ov_ci_lo=float(sb["exp_beta_ov_ci_lo"]),
        exp_beta_ov_ci_hi=float(sb["exp_beta_ov_ci_hi"]),
        beta_trimmed=float(info_t["beta"]),
        exp_beta_trimmed=float(info_t["exp_beta"]),
        beta_ci_lo=float(boot_t["beta_ci_lo"]),
        beta_ci_hi=float(boot_t["beta_ci_hi"]),
        ci_lo=float(boot_t["exp_beta_ci_lo"]),
        ci_hi=float(boot_t["exp_beta_ci_hi"]),
        boot_n_boot=int(boot_t["n_boot"]),
        boot_n_valid=int(boot_t["n_valid"]),
        max_row_err=float(info_t["max_row_err"]),
        cross_err=float(info_t["cross_err"]),
        n_on_bound=int(info_t["n_on_bound"]),
        converged=bool(info_t["converged"]),
        underidentified=underidentified,
    )
    return city, spec, row, time.time() - t0


def write_deviance(df_dev: pd.DataFrame, year: int, force: bool):
    f_csv = out_dir(STAGE) / f"gravity_fit_deviance_{year}.csv"
    f_txt = out_dir(STAGE) / f"gravity_fit_deviance_{year}.txt"
    if not force:
        assert not f_csv.exists(), f"{f_csv} exists; use --force to overwrite"
    df_dev.to_csv(f_csv, index=False, float_format="%.6g")
    lines = [
        f"Stage 30 gravity-model Poisson deviance explained, SAE {year} (5 areas x 6 grades)",
        "Script: src/30_spatial_null/35_gravity_diagnostics.py (outline_5050.md item 9)",
        "",
        "Definitions (unordered pairs i < j, zero diagonal, S1):",
        "  - D0 : strength-only zero-diagonal configuration null P0 (shared.pairs.newman_expected,",
        "         sum_{j != i} P0_ij = k_i; max row err < 1e-13).",
        "  - D1 : saved RQ1 doubly constrained monotone_spline spatial null P_spa (no beta).",
        "  - D2 : saved RQ2 doubly constrained monotone_spline spatial + border null P_spa_beta",
        "         (multi-comuna cities only; NaN for single-comuna ANF).",
        "  - dev_expl_f = (D0 - D1) / D0; dev_expl_beta = (D1 - D2) / D0;",
        "    dev_expl_total = (D0 - D2) / D0; beta_over_f_gain = (D1 - D2) / (D0 - D1);",
        "    beta_share_of_explained = (D1 - D2) / (D0 - D2).",
        "",
        df_dev[["code", "spec", "schools", "total_weight", "D0", "D1", "D2",
                "dev_expl_f", "dev_expl_beta", "dev_expl_total",
                "beta_over_f_gain"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"),
        "",
    ]
    f_txt.write_text("\n".join(lines))
    return f_csv, f_txt


def write_bins_city(city: str, df_bins: pd.DataFrame, year: int, force: bool):
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    f_csv = od / f"beta_residual_bins_{ft}.csv"
    f_txt = od / f"beta_residual_bins_{ft}.txt"
    if not force:
        assert not f_csv.exists(), f"{f_csv} exists; use --force to overwrite"
    df_bins.to_csv(f_csv, index=False, float_format="%.6g")

    # Compact per-grade summary in .txt plus full table
    summ = []
    for spec, g in df_bins.groupby("spec", sort=False):
        for ptype in ("within_comuna", "cross_comuna"):
            sub = g[(g.pair_type == ptype) & (g.exp_weight >= 5.0)]
            summ.append(dict(
                spec=spec, pair_type=ptype,
                bins_exp_ge5=int(len(sub)),
                obs_sum=float(g[g.pair_type == ptype].obs_weight.sum()),
                exp_sum=float(g[g.pair_type == ptype].exp_weight.sum()),
                min_ratio=float(sub.obs_over_exp.min()) if len(sub) else float("nan"),
                med_ratio=float(sub.obs_over_exp.median()) if len(sub) else float("nan"),
                max_ratio=float(sub.obs_over_exp.max()) if len(sub) else float("nan"),
                max_abs_pearson=float(sub.pearson_resid.abs().max()) if len(sub) else float("nan"),
            ))
    df_summ = pd.DataFrame(summ)

    lines = [
        f"{CITIES[city]['label']} ({ft}), SAE {year}: RQ2 (+beta) residuals in 20 distance bins",
        "Script: src/30_spatial_null/35_gravity_diagnostics.py (outline_5050.md item 10)",
        "",
        "Definitions:",
        "  - 20 equal-pair-count quantile bins of school-pair great-circle distance (identical",
        "    to stage-30 deterrence_<CODE>_<year>.csv), split into within_comuna and cross_comuna.",
        "  - exp_weight sums the saved RQ2 P_spa_beta (monotone_spline + comuna border beta).",
        "  - obs_over_exp = obs_weight / exp_weight; resid_weight = obs - exp;",
        "    pearson_resid = (obs - exp) / sqrt(exp). By model construction, sum(obs) = sum(exp)",
        "    separately for within_comuna and cross_comuna in every grade.",
        "",
        "== Summary across bins with exp_weight >= 5 ==",
        df_summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "== All bins ==",
        df_bins[["spec", "bin", "pair_type", "d_lo_km", "d_hi_km", "d_mid_km",
                 "n_pairs", "obs_weight", "exp_weight", "obs_over_exp",
                 "pearson_resid"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"),
        "",
    ]
    f_txt.write_text("\n".join(lines))
    return f_csv, f_txt


def write_trimmed_city(city: str, rows: list, year: int, force: bool):
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    f_csv = od / f"spatial_beta_trimmed_{ft}.csv"
    f_txt = od / f"spatial_beta_trimmed_{ft}.txt"
    if not force:
        assert not f_csv.exists(), f"{f_csv} exists; use --force to overwrite"
    order = {s: i for i, s in enumerate(GRADES)}
    df = pd.DataFrame(sorted(rows, key=lambda r: order[r["spec"]]))
    df.to_csv(f_csv, index=False, float_format="%.6g")

    notes = []
    if df.underidentified.any():
        bad = ", ".join(df.loc[df.underidentified, "spec"].tolist())
        notes.append(
            f"  NOTE: underidentified trimmed window (n_pairs_active <= n_params) in: {bad}. "
            "In that grade within_p95 barely exceeds cross_p05, collapsing [d_ov_p05, d_ov_p95] "
            "to a tiny sliver with fewer active pairs than model parameters; treat its trimmed "
            "estimate as non-identifiable."
        )
    if (~df.converged).any():
        nc = ", ".join(df.loc[~df.converged, "spec"].tolist())
        notes.append(
            f"  NOTE: point fit max_row_err >= 1e-9 in: {nc} (check max_row_err and n_on_bound)."
        )

    lines = [
        f"{CITIES[city]['label']} ({ft}), SAE {year}: trimmed [d_ov_p05, d_ov_p95] border exp(beta)",
        "Script: src/30_spatial_null/35_gravity_diagnostics.py (outline_5050.md item 11)",
        "",
        "Definitions:",
        "  - Trimmed support: pairs with d_ov_p05 <= d_ij <= d_ov_p95, where",
        "    d_ov_p05 = max(q05 within, q05 cross) and d_ov_p95 = min(q95 within, q95 cross)",
        "    (identical to shared.spatial.overlap_support and spatial_beta_<CODE>_<year>.csv).",
        f"  - Model: doubly constrained {PRIMARY_F_FORM} + comuna border beta, refitted on the",
        "    trimmed pair mask with interior knots recomputed on trimmed pair distances.",
        f"  - Uncertainty: B = {int(df.boot_n_boot.iloc[0])} household-cluster bootstrap (F1 sibling",
        "    clusters, matching stage 30 S13); 95% percentile CI [ci_lo, ci_hi].",
        *notes,
        "",
        "== Side-by-side comparison: full vs common-support (ov) vs trimmed [p05, p95] ==",
        df[["spec", "d_ov_p05_km", "d_ov_p95_km", "n_pairs_trimmed", "n_pairs_active",
            "weight_share_trimmed", "exp_beta_full", "exp_beta_ov",
            "exp_beta_trimmed", "ci_lo", "ci_hi", "boot_n_valid",
            "converged", "underidentified"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"),
        "",
    ]
    f_txt.write_text("\n".join(lines))
    return f_csv, f_txt


def main(a) -> None:
    t0 = time.time()
    workers = min(int(a.workers), 4)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    # Items 9 & 10 (fast: reads saved npz and computes D0 + 20-bin residuals)
    t_db = time.time()
    df_dev, bins_by_city = compute_deviance_and_bins(a.cities, a.specs, a.year)
    print(f"Items 9-10 (deviance & 20-bin residuals) computed in {time.time() - t_db:.1f} s", flush=True)

    # Item 11 (trimmed beta + B=400 household-cluster bootstrap, multi-comuna cities)
    multi_cities = [c for c in a.cities if len(CITIES[c]["comunas"]) >= 2]
    tasks = [(c, s, GRADES.index(s), a.year, a.diryear, a.boot)
             for c in multi_cities for s in a.specs]
    trimmed_by_city = {c: [] for c in multi_cities}
    if tasks:
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for city, spec, row, secs in ex.map(_run_trimmed_task, tasks):
                    trimmed_by_city[city].append(row)
                    print(
                        f"  [trim {CITIES[city]['code']} {spec:6s}] {secs:5.1f} s | "
                        f"[{row['d_ov_p05_km']:.2f}, {row['d_ov_p95_km']:.2f}] km | "
                        f"w={row['weight_share_trimmed']:.1%} | "
                        f"full={row['exp_beta_full']:.3f} ov={row['exp_beta_ov']:.3f} "
                        f"trim={row['exp_beta_trimmed']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] "
                        f"valid={row['boot_n_valid']}/{row['boot_n_boot']} "
                        f"conv={row['converged']} underid={row['underidentified']}",
                        flush=True,
                    )
        else:
            for t in tasks:
                city, spec, row, secs = _run_trimmed_task(t)
                trimmed_by_city[city].append(row)
                print(
                    f"  [trim {CITIES[city]['code']} {spec:6s}] {secs:5.1f} s | "
                    f"[{row['d_ov_p05_km']:.2f}, {row['d_ov_p95_km']:.2f}] km | "
                    f"w={row['weight_share_trimmed']:.1%} | "
                    f"full={row['exp_beta_full']:.3f} ov={row['exp_beta_ov']:.3f} "
                    f"trim={row['exp_beta_trimmed']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] "
                    f"valid={row['boot_n_valid']}/{row['boot_n_boot']} "
                    f"conv={row['converged']} underid={row['underidentified']}",
                    flush=True,
                )

    if a.no_write:
        print(f"--no-write set; total runtime {time.time() - t0:.1f} s")
        return

    if set(a.cities) == set(CITIES) and set(a.specs) == set(GRADES):
        f_dc, f_dt = write_deviance(df_dev, a.year, a.force)
        print(f"Wrote {f_dc} ({len(df_dev)} rows) and {f_dt}")
    else:
        print("Skipped writing global gravity_fit_deviance (subset of cities/specs requested)")

    for city in multi_cities:
        if set(a.specs) == set(GRADES):
            f_bc, f_bt = write_bins_city(city, bins_by_city[city], a.year, a.force)
            f_tc, f_tt = write_trimmed_city(city, trimmed_by_city[city], a.year, a.force)
            print(f"Wrote {f_bc} and {f_tc}")
        else:
            print(f"Skipped writing {city} city files (subset of specs requested)")

    print(f"Total runtime: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cities", nargs="+", default=list(CITIES), choices=list(CITIES))
    ap.add_argument("--specs", nargs="+", default=list(GRADES), choices=list(GRADES))
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-write", action="store_true", help="timing / dry run only")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    main(ap.parse_args())
