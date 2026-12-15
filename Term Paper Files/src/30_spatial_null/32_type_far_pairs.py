"""Stage 30, step 32 (Step 3 promoted cross-city type check): area-free type-market checks
on far school pairs, with observed - expected and household-cluster bootstrap 95% CIs.

Replaces the area-based rule of step 31 across multi-comuna cities (src/KNOWN_ISSUES.md S10;
docs/stage30_redesign.md §2.7–2.8).

Per grade network (shared.config.GRADES):
  A = stage-10 co-application weights (zero diagonal), k = strengths, m = sum_{i<j} A_ij,
  D = great-circle distances (km, shared.geo.distances_km), all schools (rural included).
  copay c_i = shared.networks.school_flags(...).copay == 1 (missing counts as not copay).
  Pair classes over unordered pairs i < j: CC (both copay), CF (one), FF (neither).

  Primary (--null double, Step 3):
    - Null expectations:
        spatial       : RQ1 doubly constrained smooth f(d) (no beta), from step 30;
        spatial_beta  : RQ2 doubly constrained smooth f(d) + comuna border beta (multi-comuna);
        newman        : zero-diagonal configuration expectation P_ij = x_i x_j,
                        sum_{j != i} P_ij = k_i (S12; the doubly constrained null with f = const).
    - Key far points (CUT_KM retired; docs/stage30_redesign.md §2.7–2.8):
        d0     : d = 0 km (all pairs);
        median : grade's median pair distance over all pairs i < j;
        p75    : 75th percentile of copay-copay (CC) pair distances in that grade.
    - Measures:
        1. Far-pair excess R_X(d) = sum A_ij / sum P_ij AND diff = observed - expected,
           with 95% household-cluster bootstrap CIs (B = 400; resampling households (F1 sibling clusters), rebuilding A,
           and refitting the smooth spatial null on every draw) at d0, median, p75.
        2. Far-pair co-assignment S_X(d) + contrasts CC-CF, CC-FF for best-Q and 100-seed
           ensemble partitions (RQ1 spatial / spatial_ensemble, RQ2 spatial_beta /
           spatial_beta_ensemble in multi-comuna cities, and raw_leiden).
    - Sparse cell (*): < 10 pairs, or (excess) expected weight < 5.

  Replication (--null single): preserves the pre-Step-3 replication layout (CUT_KM, no boot).

Outputs: outputs/30_spatial_null/<city>_<year>/
           type_far_pairs{suf}_<CODE>_<year>.{csv,txt}
           fig_type_far_pairs{suf}_<CODE>_<year>.png

Usage:  python src/30_spatial_null/32_type_far_pairs.py --city antofagasta --year 2024 --null double
"""

import argparse
import importlib.util
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.communities import PALETTE  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, save  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.networks import family_incidence, load_graph, school_flags  # noqa: E402
from shared.pairs import (CLASSES, MIN_EXPECTED, MIN_PAIRS,  # noqa: E402
                          coassignment_matrix, far_pair_coassignment,
                          far_pair_coassignment_matrix, far_pair_excess, newman_expected,
                          pair_classes, upper)
from shared.spatial import (fit_smooth_gravity, project_from_incidence,  # noqa: E402
                            spline_knots_for)

_sp = importlib.util.spec_from_file_location("s30", Path(__file__).with_name("30_spatial_null.py"))
s30 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s30)
STAGE = s30.STAGE

# Retained only for --null single replication baseline; retired for primary (--null double) in Step 3.
CUT_KM = {"ANF": 14, "IQQ": 11, "LSC": 40, "VAP": 26, "CCP": 49}
BAND_KM = 2.0
CLASS_LABEL = {"CC": "copay–copay", "CF": "copay–free", "FF": "free–free"}
N_BOOT = 400
BOOT_SEED_BASE = 202432

PROVISIONAL = ("PROVISIONAL: spatial null singly constrained, strength misassigned by comuna "
               "(KNOWN_ISSUES S9); descriptive, no significance")


def header(city, year, cut, null: str = "double", n_boot: int = N_BOOT):
    multi = len(CITIES[city]["comunas"]) >= 2
    lines = [
        f"{CITIES[city]['label']}, SAE {year}: area-free type-market checks on far school pairs "
        f"(stage 30, step 32; {null} null), per grade network",
        "",
    ]
    if null == "double":
        beta_str = (" and spatial_beta (RQ2, + comuna border beta)" if multi else "")
        lines += [
            f"Spatial null: doubly constrained smooth {s30.PRIMARY_F_FORM} gravity null (RQ1, no beta){beta_str};",
            f"uncertainty from B = {n_boot} household-cluster bootstrap draws (resampling households (F1 sibling clusters), rebuilding A,",
            "and refitting the smooth null on each draw; never Poisson SEs).",
            "",
        ]
    elif CITIES[city]["code"] != "ANF":
        lines += [PROVISIONAL, ""]
    else:
        lines += ["Descriptive, no significance (spatial null singly constrained, KNOWN_ISSUES "
                  "S9; in ANF strength misassigned 3.4-5.3%).", ""]

    if null == "double":
        lines += [
            "Definitions (Step 3):",
            "  Pairs i<j of the grade network (all schools, rural included); A = stage-10 weights,",
            "  k = strengths, m = sum_{i<j} A_ij, D = great-circle distance (km).",
            "  copay = school_flags(...).copay == 1 (SAE offer, con_copago in any course of the grade); missing = not copay.",
            "  Classes: CC both copay, CF exactly one copay, FF neither.",
            f"  Nulls: spatial = RQ1 smooth {s30.PRIMARY_F_FORM} (row sums = k_i)"
            + ("; spatial_beta = RQ2 smooth + beta" if multi else "")
            + "; newman = zero-diagonal configuration expectation x_i x_j, row sums = k_i (S12).",
            "  1. Far-pair excess R_X(d) = sum A_ij / sum P_ij AND diff = observed - expected over class-X pairs D_ij >= d.",
            "  2. Co-assignment S_X(d) = share of class-X pairs D_ij >= d in the same community",
            "     (best-Q and 100-seed ensemble from step 30, plus stage-10 raw_leiden); contrasts CC-CF, CC-FF.",
            "  Key d: d0 = 0; median = grade median pair distance; p75 = 75th percentile of CC pair distances (CUT_KM retired).",
            f"  Sparse cell (*): < {MIN_PAIRS} pairs, or expected weight < {MIN_EXPECTED:g} (excess).",
            "  The CSV also has every whole km and banded sets [d, d+2) km.",
            "Reading: R_CC(d) > R_CF(d), R_CC(d) > 1, and (obs - exp) > 0 with bootstrap CI above 1 / 0",
            "at median and p75 means far-apart copay schools are co-listed more than the null predicts.",
            "",
        ]
    else:
        lines += [
            "Definitions (pre-specified replication baseline):",
            "  Pairs i<j of the grade network (all schools, rural included); A = stage-10 weights,",
            "  k = strengths, m = sum_{i<j} A_ij, D = great-circle distance (km).",
            "  copay = school_flags(...).copay == 1 (SAE offer, con_copago in any course of the grade); missing = not copay.",
            "  Classes: CC both copay, CF exactly one copay, FF neither.",
            "  Nulls: spatial P_ij = k_i k_j F_ij (singly constrained, 20 equal-count distance bins, saved by step 30); Newman = zero-diagonal configuration expectation x_i x_j, row sums = k_i (S12).",
            "  1. Far-pair excess R_X(d) = sum A_ij / sum P_ij over class-X pairs with D_ij >= d.",
            "  2. Co-assignment S_X(d) = share of class-X pairs with D_ij >= d in the same community",
            "     (spatial: best-Q partition of step 30; spatial_ensemble: 100-seed average; raw_leiden: stage 10); contrasts CC-CF, CC-FF.",
            f"  Key d: 0; the city's stage-20 axis cut ({cut} km); the grade's median pair distance.",
            f"  Sparse cell (*): < {MIN_PAIRS} pairs, or expected weight < {MIN_EXPECTED:g} (excess).",
            "  The CSV also has every whole km and banded sets [d, d+2) km.",
            "",
        ]
    return lines


def load_grade(city, year, diryear, spec, mem, null: str = "double"):
    g, nodes = load_graph(city, year, spec)
    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    np.fill_diagonal(A, 0.0)
    assert np.allclose(A, A.T)
    k = A.sum(axis=1)
    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
    npz = np.load(s30.null_path(city, year, spec, null))
    assert np.array_equal(npz["rbd"], nodes.rbd.to_numpy(dtype=np.int64)), (
        f"{spec}: saved null rbd order differs from stage-10 nodes")
    has_beta = bool(npz["has_beta"]) if "has_beta" in npz else False
    flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
    m_s = mem[mem.spec == spec].set_index("rbd").reindex(nodes.rbd)
    parts = ["spatial", "raw_leiden"] + (["spatial_beta"] if (null == "double" and has_beta and "spatial_beta" in m_s.columns) else [])
    assert m_s[parts].notna().all().all()
    pack = dict(
        nodes=nodes, A=A, k=k, D=D, P_spatial=npz["P"],
        seeds=npz["seeds"], has_beta=has_beta,
        P_beta=npz["P_beta"] if has_beta else None,
        seeds_beta=npz["seeds_beta"] if has_beta else None,
        comuna=npz["comuna"] if "comuna" in npz else None,
        f_form=str(npz["f_form"]) if "f_form" in npz else None,
        f_theta=npz["f_theta"] if "f_theta" in npz else None,
        f_beta_theta=npz["f_beta_theta"] if has_beta and "f_beta_theta" in npz else None,
        beta_full=float(npz["beta_full"]) if has_beta and "beta_full" in npz else np.nan,
        x=npz["x"] if "x" in npz else None,
        x_beta=npz["x_beta"] if has_beta and "x_beta" in npz else None,
        copay=(flags.copay == 1).to_numpy(),
        n_missing=int(flags.copay.isna().sum()),
        memb={p: m_s[p].astype(int).to_numpy() for p in parts},
    )
    return pack


def _bootstrap_far_pairs(city, year, diryear, spec, G, key_pts, cls, n_boot, seed,
                         unit: str | None = None):
    """Cluster bootstrap (B draws) for R_X(d) and (obs - exp) at key points (d0, median, p75).

    Resamples resampling clusters with replacement (unit = s30.RESAMPLE_UNIT by default:
    "household" = F1 sibling clusters, all members together, KNOWN_ISSUES S13; "applicant" =
    the pre-S13 rule, same RNG stream), rebuilds A^(b), refits the smooth RQ1 null
    (and RQ2 +beta null when has_beta=True) warm-started from the full-sample MLE, and
    returns dict[(null_name, pt_name, cls_name)] -> (ci_lo, ci_hi, diff_ci_lo, diff_ci_hi).
    """
    from shared.households import household_ids, resample_weights
    rbds = G["nodes"].rbd.to_numpy(dtype=np.int64)
    B_fam, fams = family_incidence(city, year, diryear, spec, rbds)
    assert np.array_equal(project_from_incidence(B_fam), G["A"]), f"{city} {spec}: B^T B != A"
    hh = household_ids(city, year, spec, fams, unit=unit or s30.RESAMPLE_UNIT)

    n_fam = B_fam.shape[0]
    list_len = np.asarray(B_fam.sum(axis=1)).ravel()
    has2 = list_len >= 2
    B2 = B_fam[has2].tocsr()
    idx2 = np.where(has2)[0]

    D = G["D"]
    iu = np.triu_indices(len(rbds), 1)
    d_u = D[iu]
    form = G["f_form"] or s30.PRIMARY_F_FORM
    knots_full = spline_knots_for(d_u)
    has_beta = G["has_beta"]
    comuna = G["comuna"]

    # Precompute warm-start dicts from full-sample fit
    _, _, _, _, inf_rq1 = fit_smooth_gravity(G["A"], D, form=form, include_beta=False, knots_spec=knots_full)
    init_rq1 = dict(lx_full=inf_rq1["lx_full"], theta=inf_rq1["theta"], beta=0.0)
    init_rq2 = None
    if has_beta:
        _, _, _, _, inf_rq2 = fit_smooth_gravity(G["A"], D, form=form, comuna=comuna,
                                                 include_beta=True, knots_spec=knots_full)
        init_rq2 = dict(lx_full=inf_rq2["lx_full"], theta=inf_rq2["theta"], beta=inf_rq2["beta"])

    null_names = ["spatial"] + (["spatial_beta"] if has_beta else []) + ["newman"]
    # Precompute pair masks per (point, class)
    masks = {}
    for pt_name, d_th in key_pts:
        if not np.isfinite(d_th):
            continue
        dm = d_u >= d_th
        for c in CLASSES:
            masks[(pt_name, c)] = dm & (cls == c)

    r_draws = {(nl, pk): np.full(n_boot, np.nan) for nl in null_names for pk in masks}
    d_draws = {(nl, pk): np.full(n_boot, np.nan) for nl in null_names for pk in masks}

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        w_all = resample_weights(rng, n_fam, hh)
        A_b = project_from_incidence(B2, w_all[idx2])
        a_u = A_b[iu]
        k_b = A_b.sum(axis=1)
        P_map = {"newman": newman_expected(k_b)[iu]}
        try:
            P1, _, _, _, i1 = fit_smooth_gravity(
                A_b, D, form=form, include_beta=False, knots_spec=knots_full,
                init_params=init_rq1, tol=1e-7)
            if i1["converged"]:
                P_map["spatial"] = P1[iu]
        except ValueError:
            pass
        if has_beta:
            try:
                P2, _, _, _, i2 = fit_smooth_gravity(
                    A_b, D, form=form, comuna=comuna, include_beta=True,
                    knots_spec=knots_full, init_params=init_rq2, tol=1e-7)
                if i2["converged"]:
                    P_map["spatial_beta"] = P2[iu]
            except ValueError:
                pass

        for nl, p_u in P_map.items():
            for pk, m_pc in masks.items():
                if not m_pc.any():
                    continue
                obs_v = float(a_u[m_pc].sum())
                exp_v = float(p_u[m_pc].sum())
                d_draws[(nl, pk)][b] = obs_v - exp_v
                if exp_v > 0:
                    r_draws[(nl, pk)][b] = obs_v / exp_v

    ci = {}
    for nl in null_names:
        for pk in masks:
            rv = r_draws[(nl, pk)]
            dv = d_draws[(nl, pk)]
            rok = rv[np.isfinite(rv)]
            dok = dv[np.isfinite(dv)]
            ci[(nl, pk[0], pk[1])] = (
                float(np.quantile(rok, 0.025)) if len(rok) >= 20 else np.nan,
                float(np.quantile(rok, 0.975)) if len(rok) >= 20 else np.nan,
                float(np.quantile(dok, 0.025)) if len(dok) >= 20 else np.nan,
                float(np.quantile(dok, 0.975)) if len(dok) >= 20 else np.nan,
            )
    return ci


def _grade_worker(task):
    city, year, diryear, spec, grid, cut, null, n_boot, grade_idx = task
    mem = pd.read_csv(s30.membership_path(city, year, null))
    G = load_grade(city, year, diryear, spec, mem, null=null)
    df, med, p75_cc, cls = grade_rows(city, year, diryear, spec, G, grid, cut,
                                      null=null, n_boot=n_boot, grade_idx=grade_idx)
    return spec, G, df, med, p75_cc, cls


def grade_rows(city, year, diryear, spec, G, grid, cut, null: str = "double",
               n_boot: int = N_BOOT, grade_idx: int = 0):
    """All CSV rows of one grade."""
    A, k, D = G["A"], G["k"], G["D"]
    cls = pair_classes(G["copay"])
    d_u = upper(D)
    med = float(np.median(d_u))
    cc_d = d_u[cls == "CC"]
    p75_cc = float(np.quantile(cc_d, 0.75)) if len(cc_d) > 0 else np.nan

    P = {"spatial": G["P_spatial"], "newman": newman_expected(k)}
    null_list = ["spatial", "newman"]
    if null == "double" and G["has_beta"]:
        P["spatial_beta"] = G["P_beta"]
        null_list = ["spatial", "spatial_beta", "newman"]

    # Sanity checks: every null's expected total over pairs i<j matches the observed total
    # weight (Newman = zero-diagonal configuration expectation since S12, so it does too)
    a_tot = upper(A).sum()
    assert np.isclose(upper(P["spatial"]).sum(), a_tot, rtol=1e-8)
    if "spatial_beta" in P:
        assert np.isclose(upper(P["spatial_beta"]).sum(), a_tot, rtol=1e-8)
    assert np.isclose(upper(P["newman"]).sum(), a_tot, rtol=1e-9)

    C_ens = coassignment_matrix(G["seeds"])
    C_beta_ens = coassignment_matrix(G["seeds_beta"]) if (null == "double" and G["has_beta"]) else None

    extra_pts = [med]
    if null == "double" and np.isfinite(p75_cc):
        extra_pts.append(p75_cc)
    sets = [("cumulative", grid), ("banded", grid), ("cumulative", extra_pts)]

    part_list = ["spatial", "raw_leiden"] + (["spatial_beta"] if (null == "double" and G["has_beta"]) else [])
    out = []
    for kind, th in sets:
        for nl in null_list:
            t = far_pair_excess(A, P[nl], D, cls, th, kind, BAND_KM)
            t["diff"] = t["observed"] - t["expected"]
            out.append(t.assign(null=nl, measure="excess", kind=kind))
        for part in part_list:
            t = far_pair_coassignment(G["memb"][part], D, cls, th, kind, BAND_KM)
            t["diff"] = np.nan
            out.append(t.assign(null=part, measure="coassign", kind=kind))
        t_ens = far_pair_coassignment_matrix(C_ens, D, cls, th, kind, BAND_KM)
        t_ens["diff"] = np.nan
        out.append(t_ens.assign(null="spatial_ensemble", measure="coassign", kind=kind))
        if C_beta_ens is not None:
            t_be = far_pair_coassignment_matrix(C_beta_ens, D, cls, th, kind, BAND_KM)
            t_be["diff"] = np.nan
            out.append(t_be.assign(null="spatial_beta_ensemble", measure="coassign", kind=kind))

    df = pd.concat(out, ignore_index=True).rename(columns={"cls": "class"})
    df["spec"] = spec
    df["point"] = ""
    cum = df.kind == "cumulative"
    df.loc[cum & (df.d == 0), "point"] = "d0"
    if null == "single":
        df.loc[cum & (df.d == cut), "point"] = "cut"
        df.loc[cum & np.isclose(df.d, med, atol=1e-12), "point"] = "median"
    else:
        df.loc[cum & np.isclose(df.d, med, atol=1e-12), "point"] = "median"
        if np.isfinite(p75_cc):
            df.loc[cum & np.isclose(df.d, p75_cc, atol=1e-12), "point"] = "p75"

    # Drop exact duplicate rows if med or p75_cc happened to land on a whole integer km
    df = df.drop_duplicates(subset=["spec", "null", "measure", "class", "kind", "d"], keep="last")

    df["ci_lo"] = np.nan
    df["ci_hi"] = np.nan
    df["diff_ci_lo"] = np.nan
    df["diff_ci_hi"] = np.nan
    if null == "double" and n_boot > 0:
        key_pts = [("d0", 0.0), ("median", med), ("p75", p75_cc)]
        ci = _bootstrap_far_pairs(city, year, diryear, spec, G, key_pts, cls,
                                  n_boot=n_boot, seed=BOOT_SEED_BASE + grade_idx * 10)
        ex_key = (df.measure == "excess") & (df.kind == "cumulative") & df.point.ne("")
        for idx_r in df.index[ex_key]:
            row = df.loc[idx_r]
            k_ci = (row["null"], row["point"], row["class"])
            if k_ci in ci:
                lo, hi, dlo, dhi = ci[k_ci]
                df.at[idx_r, "ci_lo"] = lo
                df.at[idx_r, "ci_hi"] = hi
                df.at[idx_r, "diff_ci_lo"] = dlo
                df.at[idx_r, "diff_ci_hi"] = dhi

    return df, med, p75_cc, cls


def fmt_r(r, show_ci: bool = False):
    if not r.pairs:
        return "n/a (0 pairs)"
    v = "n/a" if np.isnan(r.value) else f"{r.value:.2f}"
    sp = "*" if r["sparse"] else " "
    if show_ci and np.isfinite(r["ci_lo"]) and np.isfinite(r["ci_hi"]):
        return f"{v}{sp}[{r['ci_lo']:.2f},{r['ci_hi']:.2f}] Δ{r['diff']:+.0f} [{r['diff_ci_lo']:+.0f},{r['diff_ci_hi']:+.0f}]"
    if show_ci:
        return f"{v}{sp} Δ{r['diff']:+.0f} ({r.pairs}; {r.observed:g})"
    return f"{v}{sp} ({r.pairs}; {r.observed:g})"


def fmt_s(r):
    if np.isnan(r.value):
        return "n/a"
    s = f"{r.value:+.2f}" if "-" in r["class"] else f"{r.value:.2f}"
    return s + ("*" if r["sparse"] else " ")


def summary(spec, G, df, med, p75_cc, cls, null: str = "double"):
    K, n = int(G["copay"].sum()), len(G["nodes"])
    npair = {x: int((cls == x).sum()) for x in CLASSES}
    d = upper(G["D"])
    p75_str = f", CC p75 {p75_cc:.2f} km" if np.isfinite(p75_cc) else ""
    lines = [f"[{spec}] {SPECS[spec]['label']}: {n} schools, {K} copay (missing {G['n_missing']}); "
             f"pairs CC {npair['CC']}, CF {npair['CF']}, FF {npair['FF']}; median pair "
             f"distance {med:.2f} km{p75_str}, farthest {d.max():.1f} km"]
    key_pts = ["d0", "median", "p75"] if null == "double" else ["d0", "cut", "median"]
    null_list = (["spatial", "spatial_beta", "newman"] if (null == "double" and G["has_beta"])
                 else ["spatial", "newman"])
    coassign_list = (["spatial", "spatial_ensemble", "spatial_beta", "spatial_beta_ensemble", "raw_leiden"]
                     if (null == "double" and G["has_beta"])
                     else ["spatial", "spatial_ensemble", "raw_leiden"])

    if null == "double":
        lines.append("  far-pair excess R_X(d) [95% boot CI] and Δ = obs − exp [95% boot CI], D_ij >= d; * sparse")
        wcol = 38
    else:
        lines.append("  far-pair excess R_X(d) = observed / expected weight, D_ij >= d (pairs; observed weight); * sparse")
        wcol = 26
    lines.append(f"    {'d':<16}{'null':<14}" + "".join(f"{x:<{wcol}}" for x in CLASSES))
    key = df[df.kind.eq("cumulative") & df.point.ne("")]
    for pt in key_pts:
        for nl in null_list:
            s = key[(key.point == pt) & (key.measure == "excess") & (key.null == nl)]
            if s.empty:
                continue
            dl = f"{pt} = {s.d.iloc[0]:.2f}" if pt in ("median", "p75") else f"{pt} = {s.d.iloc[0]:g}"
            cells = {r["class"]: fmt_r(r, show_ci=(null == "double")) for _, r in s.iterrows()}
            lines.append(f"    {dl:<16}{nl:<14}" + "".join(f"{cells[x]:<{wcol}}" for x in CLASSES))
        if null == "double":
            # Also log pair counts + obs/exp at median and p75 for exact sparsity transparency
            s0 = key[(key.point == pt) & (key.measure == "excess") & (key.null == "spatial")]
            if not s0.empty and pt != "d0":
                by = {r["class"]: r for _, r in s0.iterrows()}
                lines.append("    " + " " * 16 + "(pairs/obs/exp) "
                             + "  |  ".join(f"{x}: {int(by[x].pairs)}p, obs {by[x].observed:g}, exp {by[x].expected:.1f}"
                                            for x in CLASSES))

    lines.append("  co-assignment: share of pairs with D_ij >= d in the same community (pairs CC/CF/FF); * sparse")
    cols = CLASSES + ["CC-CF", "CC-FF"]
    lines.append(f"    {'d':<16}{'partition':<23}" + "".join(f"{x:<8}" for x in cols) + "pairs")
    for pt in key_pts:
        for part in coassign_list:
            s = key[(key.point == pt) & (key.measure == "coassign") & (key.null == part)]
            if s.empty:
                continue
            dl = f"{pt} = {s.d.iloc[0]:.2f}" if pt in ("median", "p75") else f"{pt} = {s.d.iloc[0]:g}"
            by = {r["class"]: r for _, r in s.iterrows()}
            lines.append(f"    {dl:<16}{part:<23}"
                         + "".join(f"{fmt_s(by[x]):<8}" for x in cols)
                         + "/".join(str(int(by[x].pairs)) for x in CLASSES))
    lines.append("")
    return lines


def figure(city, year, res, df, meds, p75s, cut, path, null: str = "double"):
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    colors = dict(zip(CLASSES, PALETTE[:3]))
    has_beta = (null == "double") and ("spatial_beta" in set(df.null.unique()))

    if null == "double":
        cc_max = max(float(upper(G["D"])[pair_classes(G["copay"]) == "CC"].max())
                     for G in res.values() if (pair_classes(G["copay"]) == "CC").any())
        med_max = max(meds.values())
        x_hi = math.ceil(max(cc_max * 1.08, med_max * 1.25))
    else:
        x_hi = cut

    nulls_plot = ["spatial", "spatial_beta"] if has_beta else ["spatial"]
    sel = df[(df.measure == "excess") & (df.null.isin(nulls_plot)) & (df.kind == "cumulative")
             & (~df.point.isin(["median", "p75"])) & (df.d <= x_hi)]

    # Compute y-limits from non-sparse points (+ key points) so noisy sparse far-tail bins
    # cannot blow up the log y-axis.
    non_sp = sel[(~sel["sparse"]) & (sel.value > 0) & np.isfinite(sel.value)].value
    key_cc = df[(df.measure == "excess") & (df.null.isin(nulls_plot)) & (df.kind == "cumulative")
                & (df.point.isin(["median", "p75"])) & (df.value > 0) & np.isfinite(df.value)]
    ref_vals = pd.concat([non_sp, key_cc.loc[~key_cc["sparse"], "value"]])
    if ref_vals.empty:
        ref_vals = sel[(sel.value > 0) & np.isfinite(sel.value)].value
    lo = float(ref_vals.min())
    hi = float(ref_vals.max())
    # Include non-sparse CI bounds in y range if available
    if null == "double":
        ns_ci = key_cc[~key_cc["sparse"]]
        if ns_ci["ci_hi"].notna().any():
            hi = max(hi, float(ns_ci["ci_hi"].dropna().max()))
        if ns_ci["ci_lo"].notna().any():
            ci_lo_pos = ns_ci["ci_lo"].dropna()
            ci_lo_pos = ci_lo_pos[ci_lo_pos > 0]
            if len(ci_lo_pos):
                lo = min(lo, float(ci_lo_pos.min()))
    ylo = 10 ** (math.floor(math.log10(max(lo, 1e-3)) * 4) / 4 - 0.12)
    yhi = 10 ** (math.ceil(math.log10(max(hi, 1.5)) * 4) / 4 + 0.10)
    ylo, yhi = min(ylo, 0.4), max(yhi, 2.5)
    # Hard sanity cap so extreme sparse tails clip cleanly at top edge
    yhi = min(yhi, max(25.0, hi * 1.45))

    n_zero = 0
    n_capped_hi = 0
    with mpl.rc_context(rc):
        ncols = 3
        nrows = math.ceil(len(GRADES) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(10.2, 3.35 * nrows + 0.5), sharex=True,
                                 sharey=True, squeeze=False)
        for ax, spec in zip(axes.flat, GRADES):
            G = res[spec]
            # Plot RQ1 (spatial) and, for multi-comuna, RQ2 (spatial_beta)
            null_styles = ([("spatial", "-", "o", 1.5, 0.72 if has_beta else 1.0, 2.5),
                            ("spatial_beta", "--", "D", 1.85, 1.0, 3.5)]
                           if has_beta else [("spatial", "-", "o", 1.6, 1.0, 3.0)])
            for nl, ls, mk, lw, alp, zo in null_styles:
                s = sel[(sel.spec == spec) & (sel.null == nl)]
                for x in CLASSES:
                    t = s[s["class"] == x].sort_values("d")
                    if t.empty:
                        continue
                    v = t.value.to_numpy(float)
                    sp_mask = t["sparse"].to_numpy(bool)
                    ok = np.isfinite(v) & (v > 0)
                    in_rng = ok & (v <= yhi)
                    above = ok & (v > yhi)
                    n_capped_hi += int(above.sum())
                    # Line through positive in-range points
                    ax.plot(t.d, np.where(in_rng, v, np.nan), color=colors[x], lw=lw, ls=ls,
                            alpha=alp, zorder=zo)
                    full = in_rng & ~sp_mask
                    hol = in_rng & sp_mask
                    ms_base = 17 if mk == "o" else 15
                    if full.any():
                        ax.scatter(t.d[full], v[full], s=ms_base, color=colors[x], marker=mk,
                                   alpha=alp, edgecolors="white" if nl == "spatial" else "#111111",
                                   linewidths=0.45 if nl == "spatial" else 0.55, zorder=zo + 0.5)
                    if hol.any():
                        ax.scatter(t.d[hol], v[hol], s=ms_base, facecolors="white", marker=mk,
                                   edgecolors=colors[x], alpha=0.65 * alp, linewidths=1.0,
                                   zorder=zo + 0.4)
                    if above.any():
                        ax.scatter(t.d[above], np.ones(above.sum()), transform=ax.get_xaxis_transform(),
                                   s=18, marker="^", facecolors="white", edgecolors=colors[x],
                                   linewidths=1.0, clip_on=False, zorder=5)
                    z = np.isfinite(v) & (v == 0)
                    if z.any():
                        n_zero += int(z.sum())
                        ax.scatter(t.d[z], np.zeros(z.sum()), transform=ax.get_xaxis_transform(),
                                   s=15, marker="v", facecolors="white", edgecolors=colors[x],
                                   linewidths=1.0, clip_on=False, zorder=4)

            # Plot bootstrap 95% CIs at median and p75 for CC (the focal copay-copay contrast)
            if null == "double":
                for nl, dx_frac, col_ci, lw_ci in (
                    [("spatial", -0.012, colors["CC"], 1.4),
                     ("spatial_beta", +0.012, "#111111", 1.5)]
                    if has_beta else [("spatial", 0.0, colors["CC"], 1.5)]
                ):
                    kp = df[(df.spec == spec) & (df.null == nl) & (df.measure == "excess")
                            & (df["class"] == "CC") & (df.point.isin(["median", "p75"]))]
                    for _, kr in kp.iterrows():
                        if pd.notna(kr["ci_lo"]) and pd.notna(kr["ci_hi"]) and kr["value"] > 0:
                            xd = float(kr["d"]) + dx_frac * x_hi
                            y_lo_c = max(float(kr["ci_lo"]), ylo)
                            y_hi_c = min(float(kr["ci_hi"]), yhi)
                            if y_hi_c > y_lo_c:
                                ax.plot([xd, xd], [y_lo_c, y_hi_c], color=col_ci, lw=lw_ci,
                                        alpha=0.85, zorder=4.5)

            ax.axhline(1, color="#8a8a85", lw=0.9, ls="--", zorder=1)
            if null == "double":
                ax.axvline(meds[spec], color="#9b9b95", lw=0.85, ls=":", zorder=1)
                if np.isfinite(p75s[spec]):
                    ax.axvline(p75s[spec], color="#3b3b38", lw=0.9, ls="-.", zorder=1)
                rp1 = df[(df.spec == spec) & (df.null == "spatial") & (df.measure == "excess")
                         & (df["class"] == "CC") & (df.point == "p75")]
                rp2 = df[(df.spec == spec) & (df.null == "spatial_beta") & (df.measure == "excess")
                         & (df["class"] == "CC") & (df.point == "p75")] if has_beta else pd.DataFrame()
                # Also grab 100-seed co-assignment CC-CF contrast at p75
                c1 = df[(df.spec == spec) & (df.null == "spatial_ensemble") & (df.measure == "coassign")
                        & (df["class"] == "CC-CF") & (df.point == "p75")]
                c2 = df[(df.spec == spec) & (df.null == "spatial_beta_ensemble") & (df.measure == "coassign")
                        & (df["class"] == "CC-CF") & (df.point == "p75")] if has_beta else pd.DataFrame()
                sub_lines = []
                if has_beta and not rp1.empty and not rp2.empty:
                    r1, r2 = rp1.iloc[0], rp2.iloc[0]
                    s1 = "*" if r1["sparse"] else ""
                    s2 = "*" if r2["sparse"] else ""
                    ci2 = (f" [{r2['ci_lo']:.2f},{r2['ci_hi']:.2f}]"
                           if np.isfinite(r2["ci_lo"]) else "")
                    sub_lines.append(f"CC p75: RQ1 {r1['value']:.2f}{s1} → +β {r2['value']:.2f}{s2}{ci2}")
                    if not c1.empty and not c2.empty and np.isfinite(c1.iloc[0]["value"]) and np.isfinite(c2.iloc[0]["value"]):
                        sub_lines.append(f"ens CC−CF: {c1.iloc[0]['value']:+.2f} → {c2.iloc[0]['value']:+.2f}")
                elif not rp1.empty:
                    r0 = rp1.iloc[0]
                    sp_m = "*" if r0["sparse"] else ""
                    if np.isfinite(r0["ci_lo"]):
                        sub_lines.append(f"CC p75: {r0['value']:.2f}{sp_m} [{r0['ci_lo']:.2f}, {r0['ci_hi']:.2f}] (Δ{r0['diff']:+.0f})")
                    elif np.isfinite(r0["value"]):
                        sub_lines.append(f"CC p75: {r0['value']:.2f}{sp_m} (Δ{r0['diff']:+.0f})")
                K = int(G["copay"].sum())
                hdr = f"{SPECS[spec]['label']} ({len(G['nodes'])} sch, {K} copay)"
                if sub_lines:
                    hdr += "\n" + "\n".join(sub_lines)
                ax.set_title(hdr, fontsize=7.6, color="#1f1f1d", loc="left")
            else:
                K = int(G["copay"].sum())
                ax.set_title(f"{SPECS[spec]['label']} ({len(G['nodes'])} schools, {K} copay)",
                             fontsize=8.5, color="#1f1f1d", loc="left")
            ax.set_yscale("log")
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(-0.03 * x_hi, x_hi * 1.03)
            ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50)
                     if ylo <= t <= yhi]
            ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
            ax.grid(color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("d: pairs at distance ≥ d (km)")
        for ax in axes[:, 0]:
            ax.set_ylabel("observed / expected weight (log)")
        handles = [mpl.lines.Line2D([], [], color=colors[x], lw=1.7, marker="o", ms=4.5,
                                    label=f"{x} ({CLASS_LABEL[x]})") for x in CLASSES]
        if has_beta:
            handles.append(mpl.lines.Line2D([], [], color="#3b3b38", lw=1.5, ls="-", marker="o",
                                            ms=4, alpha=0.75, label="solid ○ = RQ1 (no β)"))
            handles.append(mpl.lines.Line2D([], [], color="#111111", lw=1.8, ls="--", marker="D",
                                            ms=4, label="dashed ◇ = RQ2 (+ comuna β)"))
        handles.append(mpl.lines.Line2D([], [], color="none", marker="o", ms=4,
                                        markerfacecolor="white", markeredgecolor="#6b6b66",
                                        label=f"sparse (< {MIN_PAIRS} pairs or exp < {MIN_EXPECTED:g}): hollow"))
        if n_capped_hi:
            cap_str = f"{yhi:.0f}" if yhi >= 10 else f"{yhi:.1f}"
            handles.append(mpl.lines.Line2D([], [], color="none", marker="^", ms=4.5,
                                            markerfacecolor="white", markeredgecolor="#6b6b66",
                                            label=f"above y-cap ({cap_str}): top edge ({n_capped_hi} pts)"))
        if n_zero:
            handles.append(mpl.lines.Line2D([], [], color="none", marker="v", ms=4.5,
                                            markerfacecolor="white", markeredgecolor="#6b6b66",
                                            label="observed weight 0: bottom edge"))
        handles.append(mpl.lines.Line2D([], [], color="#8a8a85", lw=0.9, ls="--",
                                        label="1 = null expectation"))
        if null == "double":
            handles.append(mpl.lines.Line2D([], [], color="#9b9b95", lw=0.9, ls=":",
                                            label="grade median pair distance"))
            handles.append(mpl.lines.Line2D([], [], color="#3b3b38", lw=0.9, ls="-.",
                                            label="CC p75 pair distance"))
        code = CITIES[city]["code"]
        full = max(float(upper(G["D"]).max()) for G in res.values())
        if null == "double":
            null_desc = ("RQ1 (no β) and RQ2 (+ comuna β)" if has_beta else "RQ1 (single comuna)")
            note = (f"x axis shown to {x_hi:g} km (covers all CC pairs; full range {full:.1f} km in CSV). "
                    f"Doubly constrained smooth {s30.PRIMARY_F_FORM} {null_desc}; "
                    "vertical bars at median & p75 show CC 95% household-cluster bootstrap CIs.")
        else:
            note = (f"x axis cut at {cut} km, the city's stage-20 distance-axis cut (full range "
                    f"{full:.1f} km; all distances in the CSV).\n"
                    + (PROVISIONAL + "." if code != "ANF" else
                       "Descriptive, no significance (spatial null singly constrained, KNOWN_ISSUES S9)."))
        txt = fig.text(0.01, 0.0, note, ha="left", va="bottom", fontsize=7, color="#6b6b66")
        fig.canvas.draw()
        h_in = fig.get_size_inches()[1]
        top = txt.get_window_extent().y1 / fig.dpi / h_in + 0.14 / h_in
        leg = fig.legend(handles=handles, loc="lower left", ncol=3, fontsize=7.3,
                         bbox_to_anchor=(0.01, top))
        fig.canvas.draw()
        leg_top = leg.get_window_extent().y1 / fig.dpi / h_in
        fig.tight_layout(rect=(0, leg_top + 0.10 / h_in, 1, 1), h_pad=1.4)
        p_form = f"x_i x_j f(d_ij) [smooth {s30.PRIMARY_F_FORM}]" if null == "double" else "k_i k_j f(d_ij)"
        sub_t = (f"R_X(d) = Σ A_ij / Σ P_ij under RQ1 (solid) vs. RQ2 +β (dashed) over pairs of type X at distance ≥ d"
                 if has_beta else
                 f"R_X(d) = Σ A_ij / Σ {p_form} over school pairs of type X at distance ≥ d")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: far-pair excess over the spatial "
                  f"null ({null}), by pair type", sub_t)
        save(fig, path, dpi=200)
        plt.close(fig)


def main(city: str, year: int, diryear: int, null: str = "double",
         n_boot: int = N_BOOT, workers: int = 6, plots_only: bool = False) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    tag, ft, suf = city_tag(city, year), file_tag(city, year), s30.null_suffix(null)
    code = CITIES[city]["code"]
    cut = CUT_KM[code]
    od = s30.out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    if plots_only:
        allrows = pd.read_csv(od / f"type_far_pairs{suf}_{ft}.csv")
        mem = pd.read_csv(s30.membership_path(city, year, null))
        res, meds, p75s = {}, {}, {}
        for spec in GRADES:
            G = load_grade(city, year, diryear, spec, mem, null=null)
            cls = pair_classes(G["copay"])
            d_u = upper(G["D"])
            res[spec] = G
            meds[spec] = float(np.median(d_u))
            cc_d = d_u[cls == "CC"]
            p75s[spec] = float(np.quantile(cc_d, 0.75)) if len(cc_d) > 0 else np.nan
        fig_p = od / f"fig_type_far_pairs{suf}_{ft}.png"
        figure(city, year, res, allrows, meds, p75s, cut, fig_p, null=null)
        print(f"wrote {fig_p} (--plots-only)")
        return

    mem = pd.read_csv(s30.membership_path(city, year, null))
    # Compute shared city-wide whole-km grid first
    dmax = 0.0
    for spec in GRADES:
        _, nodes = load_graph(city, year, spec)
        D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
        dmax = max(dmax, float(upper(D).max()))
    grid = np.arange(0, math.floor(dmax) + 1, dtype=float)

    tasks = [(city, year, diryear, spec, grid, cut, null, n_boot, i) for i, spec in enumerate(GRADES)]
    if workers > 1 and null == "double":
        with ProcessPoolExecutor(max_workers=min(workers, len(GRADES))) as ex:
            results = list(ex.map(_grade_worker, tasks))
    else:
        results = [_grade_worker(t) for t in tasks]

    out = header(city, year, cut, null=null, n_boot=n_boot)
    res, dfs, meds, p75s = {}, [], {}, {}
    for spec, G, df, med, p75_cc, cls in results:
        res[spec] = G
        dfs.append(df)
        meds[spec] = med
        p75s[spec] = p75_cc
        out += summary(spec, G, df, med, p75_cc, cls, null=null)

    cols = ["spec", "null", "measure", "class", "d", "kind", "point", "pairs", "observed",
            "expected", "diff", "value", "ci_lo", "ci_hi", "diff_ci_lo", "diff_ci_hi", "sparse"]
    allrows = pd.concat(dfs, ignore_index=True)[cols]
    allrows.to_csv(od / f"type_far_pairs{suf}_{ft}.csv", index=False)
    text = "\n".join(out)
    (od / f"type_far_pairs{suf}_{ft}.txt").write_text(text + "\n")
    print(text)
    figure(city, year, res, allrows, meds, p75s, cut,
           od / f"fig_type_far_pairs{suf}_{ft}.png", null=null)
    print(f"wrote {od}/{{type_far_pairs{suf}_{ft}.csv, type_far_pairs{suf}_{ft}.txt, "
          f"fig_type_far_pairs{suf}_{ft}.png}}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--null", default="double", choices=s30.NULL_CHOICES)
    p.add_argument("--boot", type=int, default=N_BOOT)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.null, a.boot, a.workers, a.plots_only)
