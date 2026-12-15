"""Stage 40, step 43: the Section 3 distributions under every rung of the null ladder.

Which distributions that depart from the popularity null (rung 1, stage 23) come into line
once the null knows school strength and distance (rung 2) or declared homes (rung 3)?
For each grade network, three distributions are compared with each null, using the same
definitions, grids and test as src/20_popularity_null/23_ccdf_null.py (its lift_values,
ccdf_points, ccdf_weighted and mc_ks are imported):

  lift      r_ij = M_ij / (M_i M_j / 2Z) over ALL school pairs i < j (zeros included); the
            denominator comes from the strengths of the same network (observed or draw);
            grid LIFT_GRID of stage 23;
  distance  pair-weighted CCDF of great-circle school-school distance (share of co-listings
            at >= d km); grid linspace(0, ceil(max D), 241) as stage 23;
  strength  raw strength s_i = sum_j M_ij, share of schools with s >= x on every integer x
            (as src/20_popularity_null/26_netstats_vs_null.py).
Test: network-level Monte Carlo KS. D0 = max |F_obs - mean null F|, D_b the same for each
null draw b, p = (1 + #{D_b >= D0}) / (N + 1). No textbook KS p-values.

Nulls
  rung 1  curveball   1,000 within-grade curveball shuffles (seed 1, 10 trades per family),
                      read from stage 20 (<spec>_ccdf_curves.npz, <spec>_netstats_null.npz);
                      all-family network.
  rung 2  spatial     doubly constrained gravity expectation P (monotone-spline f(d), no
                      border term), stage 30 <spec>_null.npz key P; 1,000 draws
                      M_ij ~ Poisson(P_ij) independently for i < j, symmetric, zero diagonal,
                      numpy default_rng(1), drawn in blocks of 100 rows. All-family network
                      (the network stage 30 fitted). One-comuna ANF has only this variant.
          spatial_beta  the same with the cross-comuna border term beta (key P_beta, saved
                      by stage 30 for multi-comuna areas), its own default_rng(1).
                      The `_single` files (singly constrained replication) are not rung 2.
          Strength matches only in expectation under rung 2, so the strength comparison is a
          check of the solver and of Poisson noise, not a test of allocation.
  rung 3  home0, home1, home_ses  the saved seed-1 conditional-Poisson draws of stage 40
                      (<spec>_null_<rung>.npy, 1,000 x n(n-1)/2 int16 pair counts, read with
                      mmap). Pair order: np.triu_indices(n, 1) over the stage-10 node order,
                      which equals <spec>_fit_params.npz `schools`. These nulls exclude
                      families with calidad_georef == 4, so they are compared with the
                      code-4-free observed network: the `observed` column of stage 40's
                      <spec>_expected.parquet (built by 40_home_null.analyse from
                      load_spec's lists B[keep], keep = calidad_georef != 4). With
                      --verify-observed it is rebuilt here through 40_home_null.load_spec.
                      home0 (flat decay) is the no-distance reference; home1 and home_ses are
                      rung 3 proper.

Checks (asserted): stage-23 observed curves equal ours; rung-1 D values equal the stage-23
summary and the stage-26 strength table; stage-30 rbd order equals the node table and
P's row sums equal the observed strengths; fit_params `schools` and the expected table's
rbd_i, rbd_j equal the node order and triu order; every rung-3 draw's total equals the
code-4-free observed total, which equals the "observed total weight" stage 40 reported;
the mean of the rung-3 draws equals the expected table's E_<rung>; the vectorized lift used
per draw equals stage 23's lift_values on the first draw. Rung-2 mean strength vs observed
strength is reported (solver check).

Inputs : data/processed/10_networks, 20_popularity_null, 30_spatial_null, 40_home_null
Outputs (refuse to overwrite unless --overwrite):
  data/processed/40_home_null/<city>_<year>/<spec>_distributions_by_rung.npz
      grids, observed curves (all-family and code-4-free), null curves per draw, D values.
      School- and pair-level only (no family-level field).
  data/processed/40_home_null/<city>_<year>/<spec>_distributions_by_rung.csv
  outputs/40_home_null/<city>_<year>/  (--figures)
      distributions_by_rung_<CODE>_<year>.csv, distributions_by_rung_<CODE>_<year>.txt,
      rung2_strength_check_<CODE>_<year>.csv (rung-2 per-school strength z-scores, per grade),
      fig_distributions_by_rung_<CODE>_<year>.png
  outputs/40_home_null/distributions_by_rung_summary_<year>.csv  (--figures; rebuilt from
      every city whose per-city CSV exists)

Usage:
  python src/40_home_null/43_distributions_by_rung.py --city antofagasta --spec medio1
  python src/40_home_null/43_distributions_by_rung.py --city antofagasta --all [--workers 4]
  python src/40_home_null/43_distributions_by_rung.py --city antofagasta --figures
"""

import argparse
import importlib.util
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, axis_cut, save  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.netstats import weighted_quantile  # noqa: E402
from shared.networks import load_network  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s23 = _load(SRC / "20_popularity_null" / "23_ccdf_null.py", "s23_ccdf_null")
lift_values, ccdf_points, ccdf_weighted, mc_ks = (s23.lift_values, s23.ccdf_points,
                                                  s23.ccdf_weighted, s23.mc_ks)
LIFT_GRID = s23.LIFT_GRID

STAGE = "40_home_null"
POP_STAGE = "20_popularity_null"
SPA_STAGE = "30_spatial_null"
N_DRAWS = 1000
SEED = 1
BLOCK = 100
HOME_RUNGS = ["home0", "home1", "home_ses"]
DISTS = ["lift", "distance", "strength"]
# null key -> (rung label, network compared, description)
NULLS = {
    "curveball": ("1", "all-family", "curveball shuffle (popularity, list lengths)"),
    "spatial": ("2", "all-family", "doubly constrained gravity, no border term"),
    "spatial_beta": ("2", "all-family", "doubly constrained gravity with comuna border beta"),
    "home0": ("3 (reference)", "code-4-free", "home null, flat decay (no distance)"),
    "home1": ("3", "code-4-free", "home null, one decay curve"),
    "home_ses": ("3", "code-4-free", "home null, decay by prioritario"),
}
SUMMARY = {"lift": "share of pairs with lift >= 1",
           "distance": "weighted median co-listing distance (km)",
           "strength": "coefficient of variation of strength (sd / mean)"}


def proc(city, year):
    return proc_dir(STAGE, city_tag(city, year))


def npz_path(city, year, spec):
    return proc(city, year) / f"{spec}_distributions_by_rung.npz"


def csv_path(city, year, spec):
    return proc(city, year) / f"{spec}_distributions_by_rung.csv"


# ---------------------------------------------------------------- per-draw statistics
class Acc:
    """Collects the per-draw curves and summaries of one null."""

    def __init__(self, n_draws, N, n_grid_d):
        self.lift = np.empty((n_draws, len(LIFT_GRID)), np.float32)
        self.dist = np.empty((n_draws, n_grid_d), np.float32)
        self.S = np.empty((n_draws, N), np.int64)
        self.share1 = np.empty(n_draws)
        self.med = np.empty(n_draws)
        self.total = np.empty(n_draws)
        self.k = 0


class Net:
    """Fixed geometry of one grade network (stage-10 node order)."""

    def __init__(self, nodes):
        self.N = len(nodes)
        self.iu = np.triu_indices(self.N, 1)
        D = distances_km(nodes.lat.to_numpy(float), nodes.lon.to_numpy(float))
        self.d = D[self.iu]
        self.order = np.argsort(self.d, kind="stable")
        self.d_sorted = self.d[self.order]
        self.dist_grid = np.linspace(0, np.ceil(D.max()), 241)

    def strength(self, v):
        i, j = self.iu
        return np.bincount(i, v, self.N) + np.bincount(j, v, self.N)

    def lift(self, v):
        """lift_values from the pair vector (same formula; checked against stage 23)."""
        s = self.strength(v)
        i, j = self.iu
        exp = s[i] * s[j] / s.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(exp > 0, v / exp, 0.0)

    def add(self, acc, v):
        v = np.asarray(v, float)
        lf = self.lift(v)
        k = acc.k
        acc.lift[k] = ccdf_points(lf, LIFT_GRID)
        acc.dist[k] = ccdf_weighted(self.d_sorted, v[self.order], self.dist_grid)
        acc.S[k] = np.rint(self.strength(v)).astype(np.int64)
        acc.share1[k] = (lf >= 1).mean()
        acc.med[k] = weighted_quantile(self.d_sorted, v[self.order], 0.5)
        acc.total[k] = v.sum()
        acc.k += 1

    def obs(self, v):
        v = np.asarray(v, float)
        lf = self.lift(v)
        return dict(lift=ccdf_points(lf, LIFT_GRID),
                    dist=ccdf_weighted(self.d_sorted, v[self.order], self.dist_grid),
                    S=np.rint(self.strength(v)).astype(np.int64), share1=(lf >= 1).mean(),
                    med=weighted_quantile(self.d_sorted, v[self.order], 0.5), total=v.sum())


def to_mat(v, N, iu):
    X = np.zeros((N, N))
    X[iu] = v
    return X + X.T


def strength_curves(s_obs, S):
    grid = np.arange(0, int(max(s_obs.max(), S.max())) + 2)
    return grid, ccdf_points(s_obs, grid), np.stack([ccdf_points(x, grid) for x in S])


def cv(S):
    S = np.atleast_2d(S).astype(float)
    m = S.mean(axis=1)
    return np.where(m > 0, S.std(axis=1) / np.where(m > 0, m, 1), np.nan)


def ks_row(spec, dist, key, obs_curve, null_curves, obs_sum, null_sums, n_draws, extra=None,
           ks=None):
    d0, dn, p = mc_ks(obs_curve, null_curves) if ks is None else ks
    rung, net, desc = NULLS[key]
    r = dict(spec=spec, grade=SPECS[spec]["label"], distribution=dist, null=key, rung=rung,
             network=net, D0=d0, D_null_max=dn.max(), D_null_median=np.median(dn),
             D_null_p95=np.percentile(dn, 95), ratio_D0_to_max=d0 / dn.max() if dn.max() > 0
             else np.inf, mc_p=p, summary=SUMMARY[dist], obs_summary=obs_sum,
             null_mean_summary=float(np.nanmean(null_sums)),
             null_lo_summary=float(np.nanpercentile(null_sums, 2.5)),
             null_hi_summary=float(np.nanpercentile(null_sums, 97.5)),
             n_draws=n_draws, seed=SEED, null_description=desc)
    r.update(extra or {})
    return r, (d0, dn, p)


# ---------------------------------------------------------------- one grade
def observed_no4_from_stage40(city, year, diryear, spec, N):
    """Rebuild the code-4-free observed pair vector through 40_home_null.load_spec (the same
    lists B and keep = calidad_georef != 4 that 40_home_null.analyse uses)."""
    s40 = _load(SRC / "40_home_null" / "40_home_null.py", "s40_home_null")
    d = s40.load_spec(city, year, diryear, spec)
    keep, _ = s40.variant_masks(d["fam"], "primary")
    Bp = d["B"][keep].astype(float)
    A = Bp.T @ Bp
    np.fill_diagonal(A, 0)
    assert len(A) == N
    return A[np.triu_indices(N, 1)]


def reported_total(city, year, spec):
    """First 'observed total weight' stage 40 printed for the spec (primary variant)."""
    f = proc(city, year) / "parts" / f"{spec}_report.txt"
    m = re.search(r"observed total weight (\d+)", f.read_text())
    return int(m.group(1))


def run(city, year, diryear, spec, overwrite=False, verify_observed=False):
    for f in [npz_path(city, year, spec), csv_path(city, year, spec)]:
        assert overwrite or not f.exists(), f"{f} exists; refusing to overwrite (--overwrite)"
    t0 = time.time()
    tag = city_tag(city, year)
    log = []
    edges, nodes = load_network(city, year, spec)
    net = Net(nodes)
    N, iu = net.N, net.iu
    rbd = nodes.rbd.to_numpy(np.int64)
    sidx = {r: i for i, r in enumerate(rbd)}
    M = np.zeros((N, N))
    M[edges.rbd_i.map(sidx), edges.rbd_j.map(sidx)] = edges.weight
    M = M + M.T
    v_all = M[iu]
    o_all = net.obs(v_all)
    assert np.allclose(net.lift(v_all), lift_values(M))
    rows, store = [], dict(lift_grid=LIFT_GRID, dist_grid=net.dist_grid, rbd=rbd,
                           obs_all_lift=o_all["lift"], obs_all_dist=o_all["dist"],
                           obs_all_strength=o_all["S"])

    def finish(key, acc, o, v_obs_mat=None):
        """KS rows for one null from its accumulator (draws we computed)."""
        sg, so, sn = strength_curves(o["S"], acc.S)
        extra_s = dict(obs_mean_strength=o["S"].mean(), null_mean_strength=acc.S.mean())
        out = []
        for dist, oc, nc, osum, nsum, ex in [
                ("lift", o["lift"], acc.lift, o["share1"], acc.share1, {}),
                ("distance", o["dist"], acc.dist, o["med"], acc.med, {}),
                ("strength", so, sn, float(cv(o["S"])[0]), cv(acc.S), extra_s)]:
            r, (d0, dn, p) = ks_row(spec, dist, key, oc, nc.astype(float), osum, nsum, acc.k, ex)
            out.append(r)
            store[f"{key}_{dist}_D_null"] = dn
        store[f"{key}_lift_null"] = acc.lift
        store[f"{key}_dist_null"] = acc.dist
        store[f"{key}_strength_grid"] = sg
        store[f"{key}_strength_obs"] = so
        store[f"{key}_strength_null"] = sn.astype(np.float32)
        return out

    # ---- rung 1: stage 20 curveball, stored
    pdir20 = proc_dir(POP_STAGE, tag)
    C = np.load(pdir20 / f"{spec}_ccdf_curves.npz")
    S20 = pd.read_csv(pdir20 / f"{spec}_ccdf_summary.csv").iloc[0]
    assert np.allclose(C["dist_grid"], net.dist_grid) and np.allclose(C["lift_grid"], LIFT_GRID)
    assert np.allclose(C["obs_lift"], o_all["lift"]) and np.allclose(C["obs_dist"], o_all["dist"]), \
        "stage 23 observed curves differ from ours"
    ns = np.load(pdir20 / f"{spec}_netstats_null.npz", allow_pickle=True)
    assert (ns["rbd"] == rbd).all()
    cols = list(ns["columns"])
    med1 = ns["scalars"][:, cols.index("median_km")]
    S1 = ns["strength"].astype(np.int64)
    n1 = len(C["null_lift"])
    for dist, oc, nc, osum, nsum, chk in [
            ("lift", o_all["lift"], C["null_lift"], o_all["share1"], C["null_share"][:, 0], "ks_lift"),
            ("distance", o_all["dist"], C["null_dist"], o_all["med"], med1, "ks_dist")]:
        dn_saved = C["d_null_lift" if dist == "lift" else "d_null_dist"]
        d0, dn, p = mc_ks(oc, nc)
        assert np.allclose(dn, dn_saved) and np.isclose(d0, S20[f"{chk}_D_obs"]) and \
            np.isclose(p, S20[f"{chk}_p"]), f"rung-1 {dist} KS differs from stage 23"
        r, _ = ks_row(spec, dist, "curveball", oc, nc, osum, nsum, n1, ks=(d0, dn, p))
        rows.append(r)
        store[f"curveball_{dist}_D_null"] = dn
    sg, so, sn = strength_curves(o_all["S"], S1)
    r, (d0, dn, p) = ks_row(spec, "strength", "curveball", so, sn, float(cv(o_all["S"])[0]),
                            cv(S1), n1, dict(obs_mean_strength=o_all["S"].mean(),
                                             null_mean_strength=S1.mean()))
    t26 = pd.read_csv(out_dir(POP_STAGE, tag) / f"ccdf_strength_{file_tag(city, year)}.csv")
    t26 = t26[t26.spec == spec].iloc[0]
    assert np.isclose(d0, t26.ks_D_obs, rtol=1e-5) and np.isclose(p, t26.ks_p, rtol=1e-5), \
        "rung-1 strength KS differs from stage 26"
    rows.append(r)
    store.update(curveball_strength_D_null=dn, curveball_lift_null=C["null_lift"].astype(np.float32),
                 curveball_dist_null=C["null_dist"].astype(np.float32),
                 curveball_strength_grid=sg, curveball_strength_obs=so,
                 curveball_strength_null=sn.astype(np.float32))
    log.append(f"[{spec}] rung 1 read and checked ({time.time() - t0:.1f} s)")

    # ---- rung 2: Poisson draws from stage 30's expectations
    z = np.load(proc_dir(SPA_STAGE, tag) / f"{spec}_null.npz", allow_pickle=True)
    assert (z["rbd"] == rbd).all(), "stage 30 rbd order differs from the node table"
    assert str(z["constraint"]) == "double" and str(z["f_form"]) == "monotone_spline"
    variants = [("spatial", z["P"])]
    if bool(z["has_beta"]):
        variants.append(("spatial_beta", z["P_beta"]))
    for key, P in variants:
        assert np.allclose(np.diag(P), 0)
        row_err = np.abs(P.sum(axis=1) - o_all["S"]).max()
        assert row_err < 1e-3 * max(1, o_all["S"].max()), f"{key}: P row sums differ from strength"
        lam = P[iu]
        rng = np.random.default_rng(SEED)
        acc = Acc(N_DRAWS, N, len(net.dist_grid))
        for b0 in range(0, N_DRAWS, BLOCK):
            X = rng.poisson(lam, size=(BLOCK, len(lam)))
            if b0 == 0:
                assert np.allclose(net.lift(X[0].astype(float)),
                                   lift_values(to_mat(X[0], N, iu)))
            for x in X:
                net.add(acc, x)
        out = finish(key, acc, o_all)
        smean = acc.S.mean(axis=0)
        rel = np.abs(smean - o_all["S"]) / np.maximum(o_all["S"], 1)
        for r in out:
            r.update(rung2_max_row_err_P=row_err, rung2_strength_mean_max_abs_diff=
                     np.abs(smean - o_all["S"]).max(), rung2_strength_mean_max_rel_diff=rel.max())
            if r["distribution"] == "strength":
                r["note"] = ("solver check: rung 2 matches strength in expectation, so this is "
                             "not a test of allocation")
        rows += out
        log.append(f"[{spec}] {key}: 1000 Poisson draws; P row-sum error {row_err:.1e}; mean "
                   f"draw strength vs observed: max |diff| {np.abs(smean - o_all['S']).max():.1f}"
                   f" ({rel.max():.2%} max relative) ({time.time() - t0:.1f} s)")
    if not bool(z["has_beta"]):
        log.append(f"[{spec}] spatial_beta: not saved (one-comuna area or no beta fit)")

    # ---- rung 3: stage 40 saved draws, code-4-free network
    pdir = proc(city, year)
    fp = np.load(pdir / f"{spec}_fit_params.npz")
    assert (fp["schools"] == rbd).all(), "fit_params schools differ from the node order"
    e = pd.read_parquet(pdir / f"{spec}_expected.parquet")
    assert (e.rbd_i.to_numpy() == rbd[iu[0]]).all() and (e.rbd_j.to_numpy() == rbd[iu[1]]).all(), \
        "expected table is not in triu order"
    assert (e.observed_all.to_numpy() == v_all).all()
    v_no4 = e.observed.to_numpy().astype(float)
    tot_rep = reported_total(city, year, spec)
    assert v_no4.sum() == tot_rep, f"code-4-free total {v_no4.sum()} != reported {tot_rep}"
    if verify_observed:
        v_chk = observed_no4_from_stage40(city, year, diryear, spec, N)
        assert (v_chk == v_no4).all(), "load_spec rebuild differs from the expected table"
        log.append(f"[{spec}] code-4-free observed rebuilt via 40_home_null.load_spec: equal")
    o_no4 = net.obs(v_no4)
    store.update(obs_no4_lift=o_no4["lift"], obs_no4_dist=o_no4["dist"],
                 obs_no4_strength=o_no4["S"])
    for key in HOME_RUNGS:
        arr = np.load(pdir / f"{spec}_null_{key}.npy", mmap_mode="r")
        assert arr.shape == (N_DRAWS, len(iu[0])), f"{key} shape {arr.shape}"
        acc = Acc(N_DRAWS, N, len(net.dist_grid))
        msum = np.zeros(len(iu[0]))
        for b0 in range(0, N_DRAWS, BLOCK):
            X = np.asarray(arr[b0:b0 + BLOCK], dtype=np.int64)
            assert (X.sum(axis=1) == tot_rep).all(), f"{key}: a draw's total != observed total"
            msum += X.sum(axis=0)
            for x in X:
                net.add(acc, x)
        assert np.allclose(msum / N_DRAWS, e[f"E_{key}"].to_numpy()), \
            f"{key}: draw mean differs from E_{key} (pair order?)"
        rows += finish(key, acc, o_no4)
        log.append(f"[{spec}] {key}: 1000 saved draws read; totals {tot_rep} and mean = E_{key} "
                   f"({time.time() - t0:.1f} s)")
    df = pd.DataFrame(rows)
    df.insert(0, "city", CITIES[city]["code"])
    df["n_schools"] = N
    df["n_pairs"] = len(iu[0])
    df["obs_total_weight"] = np.where(df.network == "code-4-free", v_no4.sum(), v_all.sum())
    df["seed"] = SEED
    df["seconds_grade"] = round(time.time() - t0, 1)
    store.update(obs_total_all=v_all.sum(), obs_total_no4=v_no4.sum(), n_draws=N_DRAWS, seed=SEED)
    np.savez_compressed(npz_path(city, year, spec), **store)
    df.to_csv(csv_path(city, year, spec), index=False)
    log.append(f"[{spec}] done in {time.time() - t0:.1f} s ({N} schools)")
    print("\n".join(log), flush=True)
    return time.time() - t0


def _task(a):
    return a[3], run(*a)


# ---------------------------------------------------------------- figures and tables
SLOT = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#1f1f1d", "#6b6b66", "#ecebe5"
NO4_INK = "#5a5a55"
# (key, legend label, color, line style, zorder): null means sit under the thin observed
# line, except rung 2, which is drawn above it with a long dash so both stay visible where
# they coincide (distance row).
FIG_NULLS = [("curveball", "rung 1: curveball", SLOT[0], "-", 3),
             ("spatial", "rung 2: gravity (no border)", SLOT[1], (0, (5, 2)), 7),
             ("home_ses", "rung 3: home_ses", SLOT[2], "-", 4)]
BAND_ALPHA = 0.30


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def fmt_p(p):
    return "<0.001" if p <= 1 / 1001 + 1e-12 else f"{p:.3f}"


def rung2_strength_check(city, year, spec, T):
    """Per-school z-scores of the rung-2 mean draw strength against the observed strength.

    Reproduces run()'s rung-2 Poisson draws exactly (same P, default_rng(SEED), blocks of
    BLOCK rows) and checks the mean draw strength against the max |diff| saved in the grade
    CSV. Under rung 2 a school's draw strength is Poisson with mean sum_j P_ij = s_i, so the
    mean of N_DRAWS draws has SD sqrt(s_i / N_DRAWS) and
        z_i = (mean draw strength_i - s_i) / sqrt(s_i / N_DRAWS)   (schools with s_i > 0).
    Returns one row per rung-2 variant."""
    tag = city_tag(city, year)
    zz = np.load(npz_path(city, year, spec))
    rbd, s_obs = zz["rbd"], zz["obs_all_strength"].astype(float)
    z = np.load(proc_dir(SPA_STAGE, tag) / f"{spec}_null.npz", allow_pickle=True)
    assert (z["rbd"] == rbd).all()
    N = len(rbd)
    iu = np.triu_indices(N, 1)
    variants = [("spatial", z["P"])] + ([("spatial_beta", z["P_beta"])] if bool(z["has_beta"])
                                        else [])
    out = []
    for key, P in variants:
        lam = P[iu]
        rng = np.random.default_rng(SEED)
        ssum = np.zeros(N)
        for b0 in range(0, N_DRAWS, BLOCK):
            X = rng.poisson(lam, size=(BLOCK, len(lam))).sum(axis=0).astype(float)
            ssum += np.bincount(iu[0], X, N) + np.bincount(iu[1], X, N)
        smean = ssum / N_DRAWS
        diff = smean - s_obs
        q = T[(T.spec == spec) & (T.null == key) & (T.distribution == "strength")].iloc[0]
        assert np.isclose(np.abs(diff).max(), q.rung2_strength_mean_max_abs_diff), \
            f"{spec} {key}: reproduced rung-2 draws differ from the saved run"
        pos = s_obs > 0
        zsc = diff[pos] / np.sqrt(s_obs[pos] / N_DRAWS)
        rel = np.abs(diff) / np.maximum(s_obs, 1)
        out.append(dict(city=CITIES[city]["code"], spec=spec, null=key, n_schools=N,
                        n_schools_zero_strength=int((~pos).sum()), n_draws=N_DRAWS,
                        max_abs_diff=np.abs(diff).max(), max_rel_diff=rel.max(),
                        max_abs_z=np.abs(zsc).max(),
                        n_abs_z_gt_1_96=int((np.abs(zsc) > 1.96).sum()), share_abs_z_gt_1_96=(np.abs(zsc) > 1.96).mean(),
                        mean_z=zsc.mean(), sd_z=zsc.std()))
    return out


def figures(city, year, overwrite=False):
    mpl.rcParams["font.family"] = FONT
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#d6d5ce", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "axes.titlesize": 9, "legend.frameon": False})
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    names = dict(csv=od / f"distributions_by_rung_{ft}.csv",
                 txt=od / f"distributions_by_rung_{ft}.txt",
                 fig=od / f"fig_distributions_by_rung_{ft}.png",
                 chk=od / f"rung2_strength_check_{ft}.csv")
    for p in names.values():
        assert overwrite or not p.exists(), f"{p} exists; refusing to overwrite (--overwrite)"
    T = pd.concat([pd.read_csv(csv_path(city, year, s)) for s in GRADES], ignore_index=True)
    Z = {s: np.load(npz_path(city, year, s)) for s in GRADES}
    where = f"{CITIES[city]['label']}, SAE {year}"

    fig, axes = plt.subplots(3, 6, figsize=(13, 6.9), sharey="row")
    # distance: one display cut for the city (shared.figures.axis_cut over all nulls drawn)
    cuts, beyond = [], []
    for key, *_ in FIG_NULLS:
        c, b = axis_cut([Z[s]["dist_grid"] for s in GRADES], [Z[s]["obs_all_dist"] for s in GRADES],
                        [Z[s][f"{key}_dist_null"] for s in GRADES], threshold=0.01)
        cuts.append(c)
        beyond.append(b)
    cut = max(cuts)
    obs_kw = dict(color=INK, lw=0.9, zorder=5)
    no4_kw = dict(color=NO4_INK, lw=1.0, ls=(0, (1.5, 1.2)), zorder=6)
    for c, s in enumerate(GRADES):
        z = Z[s]
        t = T[T.spec == s].set_index(["distribution", "null"])
        for r, dist in enumerate(DISTS):
            ax = axes[r, c]
            txt = []
            for key, lab, col, ls, zo in FIG_NULLS:
                if dist == "strength":
                    # difference from the null's own reference network (all-family for
                    # rungs 1 and 2, code-4-free for rung 3), on that null's grid
                    x, nl = z[f"{key}_strength_grid"], z[f"{key}_strength_null"]
                    ref = z[f"{key}_strength_obs"]
                    nl = nl - ref[None, :]
                else:
                    x = z["lift_grid"] if dist == "lift" else z["dist_grid"]
                    nl = z[f"{key}_{'lift' if dist == 'lift' else 'dist'}_null"]
                lo, hi = np.percentile(nl, [2.5, 97.5], axis=0)
                ax.fill_between(x, lo, hi, color=col, alpha=BAND_ALPHA, lw=0, zorder=2)
                ax.plot(x, nl.mean(axis=0), color=col, lw=1.4, ls=ls, zorder=zo,
                        label=f"{lab}, mean and 95% band")
                q = t.loc[(dist, key)]
                txt.append(f"{key.replace('curveball', 'r1').replace('spatial', 'r2').replace('home_ses', 'r3')}"
                           f" {q.ratio_D0_to_max:.1f}x, p {fmt_p(q.mc_p)}")
            if dist == "strength":
                ax.axhline(0, label="observed (all families)", **obs_kw)
            else:
                k2 = "lift" if dist == "lift" else "dist"
                xo = z["lift_grid"] if dist == "lift" else z["dist_grid"]
                ax.plot(xo, z[f"obs_all_{k2}"], label="observed (all families)", **obs_kw)
                ax.plot(xo, z[f"obs_no4_{k2}"],
                        label="observed (code-4-free, rung 3's reference)", **no4_kw)
            ax.text(0.97, 0.96, "D0/max Db\n" + "\n".join(txt), transform=ax.transAxes,
                    ha="right", va="top", fontsize=5.6, color=INK2, zorder=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
            if dist == "lift":
                ax.set_xscale("log")
                ax.axvline(1, color=INK2, lw=0.7, ls="--", zorder=1)
            elif dist == "distance":
                ax.set_xlim(0, cut)
            else:
                ax.set_xlim(0, None)
            if r == 0:
                ax.set_title(SPECS[s]["label"])
            style(ax)
    lim = max(abs(v) for v in axes[2, 0].get_ylim())
    axes[2, 0].set_ylim(-lim, 1.35 * lim)      # room for the panel text
    for r, lab in enumerate(["share of pairs\nwith lift ≥ r", "share of co-listings\nat ≥ d km",
                             "null minus observed share\nof schools with strength ≥ s"]):
        axes[r, 0].set_ylabel(lab)
    for r, lab in enumerate(["lift r (log scale)", "school-school distance d (km)",
                             "raw strength s"]):
        for ax in axes[r]:
            ax.set_xlabel(lab, fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.5,
               handlelength=3.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.0)
    fig.text(0.5, -0.005, f"Panel text: D0 / max D_b and Monte Carlo p (1,000 draws each; floor "
             f"p < 0.001) for r1 curveball, r2 gravity without border term, r3 home_ses. "
             f"Rung 3 is compared with the code-4-free network. Distance axis cut at {cut:g} km "
             f"(display only; tests use the full range).", ha="center", va="top", fontsize=6.5,
             color=INK2)
    add_title(fig, f"Lift, distance and strength CCDFs under three nulls, {where}",
              "Strength row: each null's CCDF minus the observed CCDF of its reference network "
              "(zero line). Rung 2 matches strength in expectation, so its strength curve is a "
              "solver check.")
    od.mkdir(parents=True, exist_ok=True)
    save(fig, names["fig"], dpi=200)
    plt.close(fig)

    chk = pd.DataFrame([r for s in GRADES for r in rung2_strength_check(city, year, s, T)])
    chk.to_csv(names["chk"], index=False, float_format="%.6g")
    T.to_csv(names["csv"], index=False)
    names["txt"].write_text(report_text(city, year, T, cut, chk))
    print(names["txt"].read_text())
    cross_city_summary(year)
    print(f"wrote {od}")


def report_text(city, year, T, cut, chk=None):
    lab = CITIES[city]["label"]
    L = [f"{lab} ({file_tag(city, year)}), SAE {year}: Section 3 distributions under the null "
         "ladder",
         "Script: src/40_home_null/43_distributions_by_rung.py. Monte Carlo KS against the mean "
         "null CCDF; p = (1 + #{D_b >= D0}) / (N + 1), floor 1/1001.",
         "Rung 1 (curveball, seed 1) and rung 2 (Poisson draws from stage 30's doubly "
         "constrained gravity expectation, default_rng(1)) are compared with the all-family "
         "network. Rung 3 (stage 40's saved seed-1 draws) excludes calidad_georef 4 families and "
         "is compared with the code-4-free network. home0 has flat decay and is the "
         "no-distance reference.",
         "Under rung 2, strength matches only in expectation, so the strength result there is a "
         "solver check, not a test.",
         "Summaries: lift = share of all pairs with lift >= 1; distance = weighted median "
         "co-listing distance (km); strength = coefficient of variation (sd / mean).", ""]
    order = [k for k in NULLS if k in set(T.null)]
    for dist in DISTS:
        L.append(f"== {dist}: D0 / max D_b (p) ==")
        sub = T[T.distribution == dist]
        tab = pd.DataFrame({k: [f"{r.ratio_D0_to_max:5.2f} ({fmt_p(r.mc_p)})" for _, r in
                                sub[sub.null == k].set_index("spec").reindex(GRADES).iterrows()]
                            for k in order}, index=GRADES)
        L.append(tab.to_string())
        L.append(f"-- {SUMMARY[dist]}: observed / null mean --")
        tab = pd.DataFrame({k: [f"{r.obs_summary:.3f} / {r.null_mean_summary:.3f}" for _, r in
                                sub[sub.null == k].set_index("spec").reindex(GRADES).iterrows()]
                            for k in order}, index=GRADES)
        L.append(tab.to_string())
        L.append("")
    s2 = T[(T.null == "spatial") & (T.distribution == "strength")]
    L.append("Rung 2 solver check: mean draw strength vs observed strength, max relative "
             f"difference over schools {s2.rung2_strength_mean_max_rel_diff.max():.2%} "
             f"(worst grade); P row-sum error at most {s2.rung2_max_row_err_P.max():.1e}.")
    if chk is not None:
        L.append("A relative difference mixes solver error with Poisson noise in the mean of "
                 "1,000 draws. Scaled by that noise, "
                 "z_i = (mean draw strength - s_i) / sqrt(s_i / 1000) for schools with s_i > 0 "
                 "(about 5% of |z| > 1.96 is expected if the solver is exact):")
        tab = chk.set_index(["spec", "null"])[["max_rel_diff", "max_abs_z",
                                               "share_abs_z_gt_1_96", "n_schools_zero_strength"]]
        tab = tab.rename(columns={"max_rel_diff": "max rel diff", "max_abs_z": "max |z|",
                                  "share_abs_z_gt_1_96": "share |z|>1.96",
                                  "n_schools_zero_strength": "s_i = 0"})
        L.append(tab.to_string(formatters={"max rel diff": "{:.2%}".format,
                                           "max |z|": "{:.2f}".format,
                                           "share |z|>1.96": "{:.1%}".format}))
        npos = (chk.n_schools - chk.n_schools_zero_strength).sum()
        L.append(f"Over all grades and rung-2 variants: max |z| {chk.max_abs_z.max():.2f}; "
                 f"|z| > 1.96 for {chk.n_abs_z_gt_1_96.sum()} of {npos} school-grade cases "
                 f"({chk.n_abs_z_gt_1_96.sum() / npos:.1%}; per grade "
                 f"{chk.share_abs_z_gt_1_96.min():.1%} to {chk.share_abs_z_gt_1_96.max():.1%}) "
                 f"(per-grade table: rung2_strength_check_{file_tag(city, year)}.csv).")
    L.append(f"Distance figure axis cut at {cut:g} km (display only).")
    return "\n".join(L) + "\n"


def cross_city_summary(year):
    parts = []
    for c in CITIES:
        f = out_dir(STAGE, city_tag(c, year)) / f"distributions_by_rung_{file_tag(c, year)}.csv"
        if f.exists():
            parts.append(pd.read_csv(f))
    A = pd.concat(parts, ignore_index=True)
    g = A.groupby(["city", "distribution", "null", "rung", "network"], sort=False)
    S = g.agg(grades=("spec", "count"), ratio_min=("ratio_D0_to_max", "min"),
              ratio_max=("ratio_D0_to_max", "max"),
              grades_p_le_0_05=("mc_p", lambda p: int((p <= 0.05).sum())),
              p_max=("mc_p", "max"), obs_summary_min=("obs_summary", "min"),
              obs_summary_max=("obs_summary", "max"),
              null_mean_summary_min=("null_mean_summary", "min"),
              null_mean_summary_max=("null_mean_summary", "max")).reset_index()
    S["summary"] = S.distribution.map(SUMMARY)
    f = out_dir(STAGE) / f"distributions_by_rung_summary_{year}.csv"
    S.to_csv(f, index=False)
    print(f"wrote {f} ({A.city.nunique()} cities)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--diryear", type=int, default=2024)
    ap.add_argument("--spec", nargs="+", default=None, choices=GRADES)
    ap.add_argument("--all", action="store_true", help="all six grades")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify-observed", action="store_true",
                    help="rebuild the code-4-free observed network via 40_home_null.load_spec")
    a = ap.parse_args()
    specs = GRADES if a.all else (a.spec or [])
    assert a.workers <= 4, "at most 4 processes"
    t0 = time.time()
    if specs:
        tasks = [(a.city, a.year, a.diryear, s, a.overwrite, a.verify_observed) for s in specs]
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers) as ex:
                secs = dict(ex.map(_task, tasks))
        else:
            secs = dict(_task(t) for t in tasks)
        print("per-grade seconds: " + ", ".join(f"{s} {v:.1f}" for s, v in secs.items())
              + f"; wall {time.time() - t0:.1f} s")
    if a.figures:
        figures(a.city, a.year, a.overwrite)
