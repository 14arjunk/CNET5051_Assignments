"""Stage 30, step 33 (Step 1c): balancing-factor diagnostics and 100-seed ensemble reporting.

Reporting-only: reads the saved null matrix P, balancing factors (x, a), and 100 seed
partitions from data/processed/30_spatial_null/<city>_<year>/<spec>_null{suf}.npz (written
by step 30) and never refits the null or modifies step 30's partitions.

Per grade network (shared.config.GRADES):
  1. Balancing-factor diagnostics (docs/stage30_redesign.md §2.2):
       - max_i |sum_j P_ij / k_i - 1| and per-school relative strength error;
       - balancing factors a_i = x_i / k_i (expected to vary smoothly from center to
         periphery; checked via Spearman rho(a_i, mean_dist_km));
       - Haberman boundary-face detection (KNOWN_ISSUES S9): flags grades where
         max |x_i x_j f(d_ij) - P_ij| / max P > 1e-6 (on those networks, P is exact but
         saved x, a_i and f are face-fit diagnostics only, explicitly annotated on both
         the CSV and map).
  2. 100-seed ensemble reporting (docs/stage30_redesign.md §2.6):
       - symmetric N x N co-assignment matrix C_ij (saved to data/processed/30_spatial_null/);
       - distributions of off-diagonal Q_spa, community count K, and effective number of
         markets K_eff = exp(-sum_c p_c ln p_c) (Hill-1 of community listing shares,
         weighted by nodes.popularity per docs/statistics_review.md §3(e); school-weighted
         K_eff_schools also recorded);
       - seed stability: mean/min ARI to best-Q partition, share of pairs always together
         (C_ij = 1), always apart (C_ij = 0), ambiguous (0.1 <= C_ij <= 0.9), and mean
         pairwise binary entropy (bits).

Outputs:
  data/processed/30_spatial_null/<city>_<year>/<spec>_coassignment{suf}.npy
  outputs/30_spatial_null/<city>_<year>/
      spatial_balancing{suf}_<CODE>_<year>.csv
      spatial_seed_ensemble{suf}_<CODE>_<year>.csv
      spatial_diagnostics{suf}_<CODE>_<year>.txt
      fig_balancing_factors{suf}_<CODE>_<year>.png   (double null only)
      fig_seed_ensemble{suf}_<CODE>_<year>.png

Usage:  python src/30_spatial_null/33_spatial_diagnostics.py --city antofagasta --year 2024
"""

import argparse
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import igraph as ig
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, basemap, map_window, save  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.networks import load_graph, load_network, school_flags  # noqa: E402
from shared.pairs import coassignment_matrix, f_from_table, upper  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402
from shared.spatial import q_of  # noqa: E402

_sp = importlib.util.spec_from_file_location("s30", Path(__file__).with_name("30_spatial_null.py"))
s30 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s30)
STAGE = s30.STAGE
NULL_CHOICES = s30.NULL_CHOICES


def k_eff(memb, weights=None) -> float:
    """Effective number of communities K_eff = exp(-sum_c p_c ln p_c) (Hill-1, Hill 1973;
    Jost 2006), matching docs/statistics_review.md §3(e). When weights is given (e.g.
    school popularity = listing count), p_c is community c's share of total weight."""
    memb = np.asarray(memb)
    w = np.ones(len(memb), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    tot = float(w.sum())
    if tot <= 0:
        return np.nan
    shares = pd.Series(w).groupby(memb).sum().to_numpy(dtype=float) / tot
    pos = shares[shares > 0]
    return float(np.exp(-np.sum(pos * np.log(pos))))


def ari(a, b) -> float:
    return ig.compare_communities([int(x) for x in a], [int(x) for x in b],
                                  method="adjusted_rand")


def binary_entropy_bits(p: np.ndarray) -> np.ndarray:
    """Elementwise binary entropy H_2(p) in bits (0 at p=0 or 1; 1 at p=0.5)."""
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    m = (p > 0.0) & (p < 1.0)
    pm = p[m]
    out[m] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return out


def analyse_grade(city, year, diryear, spec, att, null: str = "double"):
    g, nodes = load_graph(city, year, spec)
    rbds = nodes.rbd.to_numpy(dtype=np.int64)
    N = len(rbds)
    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    np.fill_diagonal(A, 0.0)
    k = A.sum(axis=1)
    m = A.sum() / 2.0
    D = distances_km(nodes.lat.to_numpy(), nodes.lon.to_numpy())
    mean_dist = D.sum(axis=1) / max(N - 1, 1)

    npz = np.load(s30.null_path(city, year, spec, null))
    assert np.array_equal(npz["rbd"], rbds), f"{spec}: saved null rbd order mismatch"
    P = npz["P"]
    seeds = npz["seeds"]
    best_idx = int(npz["best_seed_idx"])
    x = npz["x"]
    a_fac = npz["a"]

    # Independent Haberman boundary-face check (KNOWN_ISSUES S9): does x_i x_j f(d_ij) = P_ij?
    if "F" in npz:
        F = npz["F"]
    else:
        tab = pd.read_parquet(s30.deterrence_path(city, year, spec, null))
        F = f_from_table(tab, D)
    P_xf = np.outer(x, x) * F
    np.fill_diagonal(P_xf, 0.0)
    xf_rel_err = float(np.abs(P_xf - P).max() / max(float(P.max()), 1e-30))
    boundary_face = bool(null == "double" and xf_rel_err > 1e-6)

    exp_k = P.sum(axis=1)
    rel_k_err = np.where(k > 0, (exp_k - k) / np.where(k > 0, k, 1.0), 0.0)
    max_row_err = float(np.max(np.abs(rel_k_err[k > 0]))) if (k > 0).any() else 0.0

    # Balancing factor scaling & smoothness
    pos_a = (k > 0) & np.isfinite(a_fac) & (a_fac > 0)
    med_a = float(np.median(a_fac[pos_a])) if pos_a.any() else np.nan
    a_rel = np.where(pos_a, a_fac / med_a, np.nan)
    log10_a = np.where(pos_a, np.log10(a_fac), np.nan)
    log10_a_rel = np.where(pos_a, np.log10(a_rel), np.nan)
    if pos_a.sum() >= 3 and np.std(a_fac[pos_a]) > 0:
        rho_a_d = float(spearmanr(a_fac[pos_a], mean_dist[pos_a]).statistic)
    else:
        rho_a_d = np.nan

    flags = school_flags(year, diryear, spec, rbds)
    copay = (flags.copay == 1).to_numpy().astype(int)
    pop = nodes.popularity.to_numpy(dtype=float)
    cod = att.cod_comuna.reindex(rbds).to_numpy().astype(int)
    cname = att.comuna.reindex(rbds).to_numpy()

    bal_df = pd.DataFrame({
        "spec": spec,
        "rbd": rbds,
        "nombre": nodes.nombre.to_numpy(),
        "cod_comuna": cod,
        "comuna": cname,
        "lat": nodes.lat.to_numpy(),
        "lon": nodes.lon.to_numpy(),
        "copay": copay,
        "popularity": pop,
        "strength_k": k,
        "expected_strength": exp_k,
        "rel_strength_err": rel_k_err,
        "x": x,
        "a": a_fac,
        "log10_a": log10_a,
        "a_rel_median": a_rel,
        "log10_a_rel": log10_a_rel,
        "mean_dist_km": mean_dist,
        "boundary_face": boundary_face,
    })

    # 100-seed ensemble statistics
    B = A - P
    n_seeds = seeds.shape[0]
    q_vals = np.array([q_of(B, seeds[s], m) for s in range(n_seeds)], dtype=float)
    best_q = float(q_vals[best_idx])
    assert abs(best_q - float(q_vals.max())) <= 1e-12, (
        f"{spec}: best_seed_idx Q ({best_q}) != max Q ({q_vals.max()})")
    n_within_1pct = int((q_vals >= 0.99 * best_q).sum()) if best_q > 0 else n_seeds

    k_vals = np.array([len(set(seeds[s])) for s in range(n_seeds)], dtype=int)
    keff_vals = np.array([k_eff(seeds[s], pop) for s in range(n_seeds)], dtype=float)
    keff_sch_vals = np.array([k_eff(seeds[s], None) for s in range(n_seeds)], dtype=float)

    best_part = seeds[best_idx]
    ari_to_best = np.array([ari(seeds[s], best_part) for s in range(n_seeds) if s != best_idx],
                           dtype=float)

    C = coassignment_matrix(seeds)
    c_up = upper(C)
    share_same = float((c_up == 1.0).mean())
    share_diff = float((c_up == 0.0).mean())
    share_ambig = float(((c_up >= 0.1) & (c_up <= 0.9)).mean())
    mean_ent = float(binary_entropy_bits(c_up).mean())

    k_counts = Counter(k_vals.tolist())
    k_mode, k_mode_n = max(k_counts.items(), key=lambda kv: (kv[1], -kv[0]))
    a_p10, a_p50, a_p90 = (np.quantile(a_fac[pos_a], [0.10, 0.50, 0.90])
                           if pos_a.any() else (np.nan, np.nan, np.nan))
    a_ratio = float(a_fac[pos_a].max() / a_fac[pos_a].min()) if pos_a.any() else np.nan

    ens_row = dict(
        spec=spec,
        schools=N,
        n_seeds=n_seeds,
        best_seed_idx=best_idx,
        best_q=best_q,
        q_min=float(q_vals.min()),
        q_p10=float(np.quantile(q_vals, 0.10)),
        q_median=float(np.median(q_vals)),
        q_p90=float(np.quantile(q_vals, 0.90)),
        q_max=float(q_vals.max()),
        n_within_1pct_q=n_within_1pct,
        k_best=int(k_vals[best_idx]),
        k_min=int(k_vals.min()),
        k_p10=float(np.quantile(k_vals, 0.10)),
        k_median=float(np.median(k_vals)),
        k_p90=float(np.quantile(k_vals, 0.90)),
        k_max=int(k_vals.max()),
        k_mode=int(k_mode),
        k_mode_share=float(k_mode_n / n_seeds),
        keff_best=float(keff_vals[best_idx]),
        keff_min=float(keff_vals.min()),
        keff_p10=float(np.quantile(keff_vals, 0.10)),
        keff_median=float(np.median(keff_vals)),
        keff_p90=float(np.quantile(keff_vals, 0.90)),
        keff_max=float(keff_vals.max()),
        keff_schools_best=float(keff_sch_vals[best_idx]),
        keff_schools_median=float(np.median(keff_sch_vals)),
        mean_ari_to_best=float(ari_to_best.mean()) if len(ari_to_best) else 1.0,
        min_ari_to_best=float(ari_to_best.min()) if len(ari_to_best) else 1.0,
        share_always_same=share_same,
        share_always_diff=share_diff,
        share_ambiguous=share_ambig,
        mean_coassign_entropy_bits=mean_ent,
        max_row_err=max_row_err,
        boundary_face=boundary_face,
        xf_rel_err=xf_rel_err,
        a_p10=float(a_p10),
        a_median=float(a_p50),
        a_p90=float(a_p90),
        a_max_min_ratio=a_ratio,
        spearman_a_meandist=rho_a_d,
    )
    seed_detail = dict(q=q_vals, k=k_vals, keff=keff_vals, best_idx=best_idx,
                       k_counts=dict(sorted(k_counts.items())))
    return bal_df, ens_row, C, seed_detail


# ---------------------------------------------------------------- figures
def fig_balancing(city, year, diryear, bal_by_spec, ens_by_spec, path):
    """Spatial map of balancing factors log10(a_i / median(a)) per grade (double null)."""
    alln = pd.concat([load_network(city, year, s)[1] for s in SPECS]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    window = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                        core=(rural == 0).to_numpy())
    (x0, x1), (y0, y1) = window
    shape = (x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)) / (y1 - y0)
    pw = float(np.clip(5.2 * shape, 2.6, 8.0))
    nrows = 1 if pw * len(GRADES) <= 22 else 2
    ncols = math.ceil(len(GRADES) / nrows)

    # Symmetric color scale fitted to IN-WINDOW schools (96th percentile) so distant rural edge
    # outliers don't wash out the urban center-to-periphery color gradient; colorbar uses extend="both".
    in_win_vals = []
    for s in GRADES:
        if ens_by_spec[s]["boundary_face"]:
            continue
        dfb = bal_by_spec[s]
        inw = (dfb.lon >= x0) & (dfb.lon <= x1) & (dfb.lat >= y0) & (dfb.lat <= y1)
        vv = dfb.loc[inw, "log10_a_rel"].dropna().to_numpy()
        if len(vv):
            in_win_vals.append(vv)
    if not in_win_vals:
        in_win_vals = [bal_by_spec[s].log10_a_rel.dropna().to_numpy() for s in GRADES]
    vals = np.concatenate(in_win_vals)
    vmax = max(0.35, float(np.quantile(np.abs(vals), 0.96))) if len(vals) else 1.0
    vmax = round(vmax * 20) / 20.0

    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols + 1.1, 5.4 * nrows + 0.7),
                                 sharex=True, sharey=True, squeeze=False)
        for ax in axes.flat[len(GRADES):]:
            ax.set_visible(False)
        axes_use = list(axes.flat[:len(GRADES)])
        ex, ey = 0.01 * (x1 - x0), 0.01 * (y1 - y0)
        cmap = plt.get_cmap("RdBu_r")
        norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax)
        n_bf = 0
        n_zero_k = 0
        n_off_max = 0
        for ax, spec in zip(axes_use, GRADES):
            df = bal_by_spec[spec]
            er = ens_by_spec[spec]
            bf = er["boundary_face"]
            if bf:
                n_bf += 1
            off = ((df.lon < x0) | (df.lon > x1) | (df.lat < y0) | (df.lat > y1)).to_numpy()
            n_off_max = max(n_off_max, int(off.sum()))
            lon = df.lon.clip(x0 + ex, x1 - ex).to_numpy()
            lat = df.lat.clip(y0 + ey, y1 - ey).to_numpy()
            sz = 14.0 + 115.0 * df.popularity.to_numpy() / max(df.popularity.max(), 1.0)
            v = df.log10_a_rel.to_numpy()
            ok = np.isfinite(v)
            n_zero_k += int((~ok).sum())
            # Standardized encoding: free = circle (subtle gray border for contrast on light basemap),
            # copay = diamond with crisp dark border (#111111)
            for cp, mk, ec, lw, sf, zo in [
                (0, "o", "#555550", 0.55, 1.0, 3.0),
                (1, "D", "#111111", 0.95, 0.72, 4.0),
            ]:
                m = ok & ~off & (df.copay.to_numpy() == cp)
                if m.any():
                    ax.scatter(lon[m], lat[m], s=sz[m] * sf, c=v[m], cmap=cmap, norm=norm,
                               marker=mk, edgecolors=ec, linewidths=lw, zorder=zo)
                mo = ok & off & (df.copay.to_numpy() == cp)
                if mo.any():
                    ax.scatter(lon[mo], lat[mo], s=36, c=v[mo], cmap=cmap, norm=norm,
                               marker="^", edgecolors=ec, linewidths=0.85 if cp else 0.55,
                               zorder=zo + 0.5)
            if (~ok).any():
                ax.scatter(lon[~ok], lat[~ok], s=22, c="#7a7a75", marker="x", linewidths=1.0,
                           zorder=3.5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=7)
            basemap(ax)
            label = SPECS[spec].get("short", SPECS[spec]["label"])
            rho = er["spearman_a_meandist"]
            rho_s = f"ρ(a, d̄) = {rho:+.2f}" if np.isfinite(rho) else "ρ = n/a"
            sub = (f"BOUNDARY-FACE FIT ONLY (S9)\n{rho_s}" if bf else
                   f"a p90/p10 = {er['a_p90'] / max(er['a_p10'], 1e-30):.1f}×, {rho_s}")
            ax.set_title(f"{label}\n{sub}", fontsize=8,
                         color="#b33939" if bf else "#1f1f1d", loc="left")
        for ax in axes_use[::ncols]:
            ax.set_ylabel("latitude", fontsize=8)
        for ax in axes_use[-ncols:]:
            ax.set_xlabel("longitude", fontsize=8)
        fig.subplots_adjust(left=0.07, right=0.885, top=0.90, bottom=0.11, wspace=0.08, hspace=0.22)
        cax = fig.add_axes([0.905, 0.14, 0.018, 0.72])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
        cb.set_label("log₁₀(aᵢ / median a)  [blue: central/low, red: peripheral/high]", fontsize=8)
        handles = [
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor="#cccccc",
                             markeredgecolor="#555550", markeredgewidth=0.7, ms=6.5,
                             label="free school (size = listings)"),
            mpl.lines.Line2D([], [], marker="D", color="none", markerfacecolor="#cccccc",
                             markeredgecolor="#111111", markeredgewidth=1.0, ms=6,
                             label="copay school (dark border)"),
        ]
        if n_zero_k:
            handles.append(mpl.lines.Line2D([], [], marker="x", color="none",
                                            markeredgecolor="#7a7a75", markeredgewidth=1.2, ms=6,
                                            label="zero strength k = 0 (not balanced)"))
        if n_off_max:
            handles.append(mpl.lines.Line2D([], [], marker="^", color="none",
                                            markerfacecolor="#cccccc", markeredgecolor="#111111",
                                            ms=6, label=f"outside map, at edge (up to {n_off_max}/grade)"))
        # legend and note go below the lowest tick/axis labels (measured, so they never overlap
        # "longitude" whatever the figure height); save() uses bbox_inches="tight"
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        fh = fig.get_size_inches()[1] * fig.dpi
        y_lab = min(ax.get_tightbbox(rend).y0 for ax in axes_use) / fh
        gap = 6 / 72 / fig.get_size_inches()[1]          # 6 pt
        leg = fig.legend(handles=handles, loc="upper left", ncol=len(handles), fontsize=7.4,
                         bbox_to_anchor=(0.06, y_lab - gap))
        fig.canvas.draw()
        y_leg = leg.get_window_extent(rend).y0 / fh
        note = "Doubly constrained spatial null balancing factors aᵢ = xᵢ / sᵢ (sᵢ = school strength)."
        if n_bf:
            note += ("  Red-titled panels are Haberman boundary-face fits (KNOWN_ISSUES S9): "
                     "P is exact, but saved aᵢ are face-fit diagnostics only.")
        fig.text(0.06, y_leg - gap / 2, note, ha="left", va="top", fontsize=7, color="#6b6b66")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: doubly constrained balancing factors aᵢ = xᵢ / sᵢ",
                  "Expected to increase smoothly from center to periphery. Sharp jumps flag misspecification")
        save(fig, path, dpi=200)
        plt.close(fig)


def fig_seed_ensemble(city, year, ens_by_spec, detail_by_spec, path, null: str = "double"):
    """6-panel 100-seed ensemble summary: K_eff (listing-weighted) vs off-diagonal Q_spa.

    Groups exact discrete ties to show seed multiplicities (bubble area + counts) so collapsed
    or converged ensembles (e.g., 100/100 identical seeds, or 97/100 on one point) are never
    hidden behind the best-Q star, uses a white-safe truncated colormap with a shared colorbar
    across all 6 panels, and pads axis limits so markers never clip spines.
    """
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    # Shared global K scale across all 6 panels; truncated viridis_r avoids pale yellow on white
    all_k = np.concatenate([detail_by_spec[s]["k"] for s in GRADES])
    k_lo, k_hi = int(all_k.min()), int(all_k.max())
    base_cmap = plt.get_cmap("viridis_r")
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "viridis_r_safe", base_cmap(np.linspace(0.18, 0.96, 256)))
    knorm = mpl.colors.Normalize(vmin=k_lo - 0.5, vmax=k_hi + 0.5)

    with mpl.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.9))
        for ax, spec in zip(axes.flat, GRADES):
            er = ens_by_spec[spec]
            dt = detail_by_spec[spec]
            qv, kv, ke = dt["q"], dt["k"], dt["keff"]
            bi = dt["best_idx"]

            # Group exact (or numerically tied) solutions to compute multiplicities
            groups: dict[tuple, list[int]] = {}
            for idx_s in range(len(qv)):
                key = (round(float(ke[idx_s]), 5), round(float(qv[idx_s]), 6), int(kv[idx_s]))
                groups.setdefault(key, []).append(idx_s)
            best_key = (round(float(ke[bi]), 5), round(float(qv[bi]), 6), int(kv[bi]))
            best_n = len(groups[best_key])

            pts = []
            for (g_ke, g_q, g_k), idxs in groups.items():
                pts.append((g_ke, g_q, g_k, len(idxs), (g_ke, g_q, g_k) == best_key))
            # Draw largest bubbles first so smaller bubbles remain visible on top
            pts.sort(key=lambda t: -t[3])

            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            ks = np.array([p[2] for p in pts])
            ns = np.array([p[3] for p in pts])
            sizes = 22.0 + 3.4 * ns

            ax.scatter(xs, ys, c=ks, cmap=cmap, norm=knorm, s=sizes, alpha=0.88,
                       edgecolors="#222222", linewidths=0.6, zorder=3)
            ax.scatter([ke[bi]], [qv[bi]], marker="*", s=155, c="#f47230",
                       edgecolors="#111111", linewidths=0.85, zorder=6)
            ax.axvline(er["keff_median"], color="#6b6b66", lw=0.9, ls="--", zorder=2)

            # Generous padding so stars and large multiplicity bubbles never clip spines
            x_span = float(xs.max() - xs.min())
            y_span = float(ys.max() - ys.min())
            x_pad = max(0.14 * x_span, 0.08)
            y_pad_lo = max(0.14 * y_span, 0.004)
            y_pad_hi = max(0.18 * y_span, 0.005)
            ax.set_xlim(float(xs.min()) - x_pad, float(xs.max()) + x_pad)
            ax.set_ylim(float(ys.min()) - y_pad_lo, float(ys.max()) + y_pad_hi)

            # Annotate multiplicities clearly
            if len(pts) == 1:
                ax.text(0.5, 0.22, f"all 100/100 seeds identical\n(single optimum, K = {int(ks[0])})",
                        transform=ax.transAxes, ha="center", va="center", fontsize=7.5,
                        color="#333330",
                        bbox=dict(fc="#f7f6f2", ec="#d6d5ce", lw=0.7, pad=3.5))
            else:
                # Label clusters with >= 10 seeds (and always best cluster if >= 5)
                for g_ke, g_q, g_k, cnt, is_b in pts:
                    if cnt >= 10 or (is_b and cnt >= 5):
                        dy = 10 if not is_b else -14
                        ax.annotate(f"{cnt}", (g_ke, g_q), xytext=(7, dy),
                                    textcoords="offset points", ha="left", va="center",
                                    fontsize=7.0, fontweight="bold",
                                    color="#b33f00" if is_b else "#2b2b28",
                                    bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.8),
                                    zorder=7)

            label = SPECS[spec].get("short", SPECS[spec]["label"])
            k_str = f"K={er['k_min']}" if er["k_min"] == er["k_max"] else f"K={er['k_min']}–{er['k_max']}, best {er['k_best']}"
            ax.set_title(
                f"{label}  ({k_str}; {len(pts)} uniq, best {best_n}/100)\n"
                f"K_eff med {er['keff_median']:.2f} [{er['keff_p10']:.2f}–{er['keff_p90']:.2f}] · "
                f"ARI {er['mean_ari_to_best']:.2f} · ambig {er['share_ambiguous']:.1%}",
                fontsize=7.3, color="#1f1f1d", loc="left")
            ax.grid(color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)

        for ax in axes[1]:
            ax.set_xlabel("K_eff = exp(−Σ p_c ln p_c)")
        for ax in axes[:, 0]:
            ax.set_ylabel("off-diagonal Q_spa")
        fig.subplots_adjust(left=0.075, right=0.885, top=0.88, bottom=0.19, wspace=0.26, hspace=0.42)

        # Shared colorbar for K across all 6 panels
        cax = fig.add_axes([0.905, 0.20, 0.017, 0.65])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=knorm, cmap=cmap), cax=cax)
        step = max(1, int(math.ceil((k_hi - k_lo + 1) / 8)))
        cb.set_ticks(list(range(k_lo, k_hi + 1, step)))
        cb.set_label("raw community count K", fontsize=8)

        # Legend for bubble size + best star + median line
        handles = [
            mpl.lines.Line2D([], [], marker="*", color="none", markerfacecolor="#f47230",
                             markeredgecolor="#111111", ms=10, label="best-Q seed"),
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor="#3b828e",
                             markeredgecolor="#222222", ms=5, label="1 seed"),
            mpl.lines.Line2D([], [], marker="o", color="none", markerfacecolor="#3b828e",
                             markeredgecolor="#222222", ms=9.5, label="50 tied seeds (area ∝ count)"),
            mpl.lines.Line2D([], [], color="#6b6b66", lw=1.0, ls="--", label="median K_eff"),
        ]
        fig.legend(handles=handles, loc="lower left", ncol=4, fontsize=7.5,
                   bbox_to_anchor=(0.06, 0.048))
        fig.text(0.06, 0.008,
                 "Tied seeds are grouped into one bubble (area and bold callout numbers ≥10 = seed count; total = 100 seeds/panel). "
                 "ARI = mean ARI vs best-Q seed; ambig = share of pairs with co-assignment in [0.1, 0.9].",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: 100-seed Leiden ensemble ({null} spatial null)",
                  "Sensitivity of community count K, K_eff (Hill-1, popularity-weighted), and Q_spa across optimizer seeds")
        save(fig, path, dpi=200)
        plt.close(fig)


def main(city: str, year: int, diryear: int, null: str = "double",
         plots_only: bool = False) -> None:
    tag, ft, suf = city_tag(city, year), file_tag(city, year), s30.null_suffix(null)
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    pd_ = proc_dir(STAGE, tag)
    od = out_dir(STAGE, tag)
    pd_.mkdir(parents=True, exist_ok=True)
    od.mkdir(parents=True, exist_ok=True)

    bal_by_spec, ens_by_spec, detail_by_spec = {}, {}, {}
    bal_frames, ens_rows = [], []
    lines = [
        f"{CITIES[city]['label']}, SAE {year}: Stage 30 Step 1c diagnostics ({null} spatial null)",
        "  Balancing factors a_i = x_i / k_i (double null) and 100-seed Leiden ensemble stability.",
        "  K_eff = exp(-sum_c p_c ln p_c) (Hill-1, weighted by school listing count `popularity`;",
        "  matches docs/statistics_review.md §3(e)). No consensus partition is constructed.",
        "",
    ]
    for spec in GRADES:
        bal_df, ens_row, C, detail = analyse_grade(city, year, diryear, spec, att, null=null)
        bal_by_spec[spec] = bal_df
        ens_by_spec[spec] = ens_row
        detail_by_spec[spec] = detail
        bal_frames.append(bal_df)
        ens_rows.append(ens_row)
        if not plots_only:
            np.save(pd_ / f"{spec}_coassignment{suf}.npy", C.astype(np.float32))

        bf_note = (f"  *** HABERMAN BOUNDARY FACE (S9): max |x_i x_j f - P| / max P = "
                   f"{ens_row['xf_rel_err']:.2e}; P is exact, saved a_i are face-fit diagnostics only ***"
                   if ens_row["boundary_face"] else "")
        lines.append(f"[{spec}] {SPECS[spec]['label']} ({ens_row['schools']} schools, "
                     f"{ens_row['n_seeds']} seeds)")
        lines.append(f"  margins: max |sum_j P_ij / k_i - 1| = {ens_row['max_row_err']:.2e}"
                     + (f"; a_i p10={ens_row['a_p10']:.2f}, med={ens_row['a_median']:.2f}, "
                        f"p90={ens_row['a_p90']:.2f} (max/min {ens_row['a_max_min_ratio']:.1f}x); "
                        f"Spearman(a_i, mean_dist) = {ens_row['spearman_a_meandist']:+.3f}"
                        if null == "double" else ""))
        if bf_note:
            lines.append(bf_note)
        if null == "double":
            top_hi = bal_df.dropna(subset=["a_rel_median"]).nlargest(3, "a_rel_median")
            top_lo = bal_df.dropna(subset=["a_rel_median"]).nsmallest(3, "a_rel_median")
            lines.append("  highest a_i / med: " + ", ".join(
                f"{int(r.rbd)} ({r.comuna}, {r.a_rel_median:.2f}x, d̄={r.mean_dist_km:.1f}km)"
                for _, r in top_hi.iterrows()))
            lines.append("  lowest  a_i / med: " + ", ".join(
                f"{int(r.rbd)} ({r.comuna}, {r.a_rel_median:.2f}x, d̄={r.mean_dist_km:.1f}km)"
                for _, r in top_lo.iterrows()))
        lines.append(f"  off-diagonal Q_spa: best {ens_row['best_q']:.4f} "
                     f"(min {ens_row['q_min']:.4f}, med {ens_row['q_median']:.4f}, "
                     f"{ens_row['n_within_1pct_q']}/100 within 1% of best)")
        lines.append(f"  communities K: best {ens_row['k_best']}, range {ens_row['k_min']}–{ens_row['k_max']}, "
                     f"mode {ens_row['k_mode']} ({ens_row['k_mode_share']:.0%}), counts {detail['k_counts']}")
        lines.append(f"  K_eff (listings): best {ens_row['keff_best']:.2f}, "
                     f"med {ens_row['keff_median']:.2f} [p10 {ens_row['keff_p10']:.2f}, "
                     f"p90 {ens_row['keff_p90']:.2f}, range {ens_row['keff_min']:.2f}–{ens_row['keff_max']:.2f}] "
                     f"(schools-weighted: best {ens_row['keff_schools_best']:.2f}, med {ens_row['keff_schools_median']:.2f})")
        lines.append(f"  co-assignment: mean ARI vs best {ens_row['mean_ari_to_best']:.3f} "
                     f"(min {ens_row['min_ari_to_best']:.3f}); pairs always same {ens_row['share_always_same']:.1%}, "
                     f"always diff {ens_row['share_always_diff']:.1%}, ambiguous [0.1,0.9] {ens_row['share_ambiguous']:.1%}, "
                     f"mean entropy {ens_row['mean_coassign_entropy_bits']:.3f} bits")
        lines.append("")

    if not plots_only:
        pd.concat(bal_frames, ignore_index=True).to_csv(od / f"spatial_balancing{suf}_{ft}.csv", index=False)
        pd.DataFrame(ens_rows).to_csv(od / f"spatial_seed_ensemble{suf}_{ft}.csv", index=False)
        txt = "\n".join(lines)
        (od / f"spatial_diagnostics{suf}_{ft}.txt").write_text(txt + "\n")
        print(txt)

    if null == "double":
        fig_balancing(city, year, diryear, bal_by_spec, ens_by_spec,
                      od / f"fig_balancing_factors{suf}_{ft}.png")
    fig_seed_ensemble(city, year, ens_by_spec, detail_by_spec,
                      od / f"fig_seed_ensemble{suf}_{ft}.png", null=null)
    if plots_only:
        print(f"wrote {od}/fig_*_{ft}.png (--plots-only, null={null})")
    else:
        print(f"wrote {od}/{{spatial_balancing, spatial_seed_ensemble, spatial_diagnostics, "
              f"fig_seed_ensemble" + (", fig_balancing_factors" if null == "double" else "")
              + f"}}{suf}_{ft}; {pd_}/<spec>_coassignment{suf}.npy")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--null", default="double", choices=NULL_CHOICES)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.null, a.plots_only)
