"""Stage 40, step 41: figures of the home-based null (step 40). Moved from the class repo's
src/fig_home_null.py (design Q9: the figures move with stage 40). Legacy ANF reproduction
figures were verified and archived at commit e3b66d5; --legacy code paths have been retired.

Reads the step-40 city files (outputs/40_home_null/<city>_<year>/) and writes beside them:
  fig_home_null_decay_<CODE>_<year>.png  fitted decay g(d) per grade: one curve for all
        families with a decay (home1) vs prioritario = 1 / = 0 (home_ses), relative to the
        first distance bin; y range from the data; structural g = 0 bins as hollow markers
        on the bottom edge; the open-ended last bin drawn at its lower edge (triangle);
  fig_home_null_maps_..png  per grade, communities under stage 30's primary spatial null
        (smooth monotone-spline f(d), doubly constrained, recomputed without code-4
        families; KNOWN_ISSUES H11) and under home1, in adjacent rows;
        panels sized from the city window, grades wrapping onto more rows when needed;
        fill = community (shared 16-colour palette, the 16 largest per panel, rest gray);
        black outline = community holding the most copay schools; copay schools as
        diamonds, free as circles; window from shared.figures.map_window, schools outside it
        drawn as triangles at its edge; x = listed only by code-4 families;
  fig_home_null_pairs_..png / fig_home_null_far_pairs_..png  pair sets: observed / expected
        co-listing summed over the set, copay-copay, free-free, copay-free, under each null;
        filled = Monte Carlo p <= 0.05; rung (i) from `E_spatial_double_no4`.
Maps draw Esri tiles (contextily, internet): run in the maps venv.
Usage:  python src/40_home_null/41_fig_home_null.py --city antofagasta
"""

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.communities import OTHER, PALETTE, match_panel_colors  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, basemap, map_window, save  # noqa: E402
from shared.networks import load_network  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402

STAGE = "40_home_null"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2, GRID, MUTED = "#9a9a94", "#1f1f1d", "#6b6b66", "#ecebe5", "#666666"
RC = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
      "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
      "axes.titlecolor": INK, "axes.titlesize": 9, "legend.frameon": False}
LABEL = {s: SPECS[s].get("short", SPECS[s]["label"]) for s in GRADES}


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def legend_below(fig, axes, handles, labels, ncol, gap=0.015):
    """Figure legend just under the lowest axis."""
    fig.canvas.draw()
    y0 = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y0 - gap), ncol=ncol)


# ---------------------------------------------------------------- 1. decay
def fig_decay(dec, path, city, year):
    """Display rules (2026-12-14; g values unchanged): the y range comes from the data, so no
    positive g falls below the axis; bins with g = 0 (structural zeros, KNOWN_ISSUES H9) are
    hollow markers on the bottom edge with a gap in the line, as in stage 30's decay figure;
    the last bin is open-ended (upper edge = infinity), so it is drawn at its LOWER edge as a
    right-pointing triangle ("this distance and beyond"), not at the median of its pairs;
    x axes are shared within the city."""
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.0), sharey=True, sharex=True)
    labs = ["one curve, all families (home1)", "prioritario = 1 (home_ses)",
            "prioritario = 0 (home_ses)"]
    lines = [("home1", "all", SLOT[0], labs[0]), ("home_ses", "prio1", SLOT[1], labs[1]),
             ("home_ses", "prio0", SLOT[2], labs[2])]
    prim = dec[dec.variant == "primary"]
    pos = prim.g_rel_bin0[prim.g_rel_bin0 > 0]
    ylo = 10 ** np.floor(np.log10(pos.min() / 2))
    n_zero = n_pts = 0
    xmax = 0.0
    for ax, s in zip(axes.ravel(), GRADES):
        d = prim[prim.spec == s]
        for rung, grp, col, _ in lines:
            t = d[(d.rung == rung) & (d.group == grp)].sort_values("bin")
            if t.empty:
                continue
            last = np.isinf(t.d_hi.to_numpy())
            x = np.where(last, t.d_lo, t.d_median)
            g = t.g_rel_bin0.to_numpy()
            zero = g == 0
            ax.plot(x, np.where(zero, np.nan, g), color=col, lw=2, zorder=2)
            ok = ~zero & ~last
            ax.scatter(x[ok], g[ok], s=14, color=col, edgecolors="white", linewidths=0.6,
                       zorder=3)
            ax.scatter(x[~zero & last], g[~zero & last], s=36, marker=">", color=col,
                       edgecolors="white", linewidths=0.6, zorder=3)
            # g = 0: hollow marker on the bottom edge (x in data units, y in axes units)
            ax.scatter(x[zero], np.zeros(zero.sum()), transform=ax.get_xaxis_transform(),
                       s=18, marker="o", facecolors="white",
                       edgecolors=col, linewidths=1.1, clip_on=False, zorder=5)
            n_zero += int(zero.sum())
            n_pts += len(g)
            xmax = max(xmax, float(np.nanmax(x)))
        ax.set_title(LABEL[s], loc="left")
        style(ax, "both")
    ax0 = axes.ravel()[0]
    ax0.set_yscale("log")
    ax0.set_ylim(ylo, 1.6)
    ax0.set_xlim(0, 1.06 * xmax)
    ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax0.yaxis.set_minor_formatter(plt.NullFormatter())
    fig.supxlabel("home–school distance (km; median of each bin's candidate pairs)",
                  color=INK2, fontsize=8)
    fig.supylabel("decay g(d), relative to the nearest bin (log)", color=INK2, fontsize=8)
    fig.tight_layout()
    hs = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=4) for _, _, c, _ in lines]
    hs.append(plt.Line2D([], [], color=INK2, marker=">", ls="", ms=6))
    labels = [lab for *_, lab in lines] + ["last bin: open-ended, drawn at its lower edge"]
    if n_zero:
        hs.append(plt.Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=INK2))
        labels.append(f"g = 0 (structural zero): bottom edge, gap in the line "
                      f"({n_zero} of {n_pts} bins)")
    legend_below(fig, axes.ravel(), hs, labels, ncol=3, gap=0.12)
    add_title(fig, f"{CITIES[city]['label']}, SAE {year}: distance decay from home, by family SES",
              "same school attractiveness for all families; 20 equal-count distance bins")
    save(fig, path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. maps
def fig_maps(mem, path, city, year, diryear):
    rungs = ["spatial_double_no4", "home1"]
    spa_lbl = ("stage-30 smooth monotone-spline doubly constrained spatial null, "
               "recomputed without code-4 families")
    short = {"spatial_double_no4": "school distance", "home1": "home distance (home1)"}
    nodes = {s: load_network(city, year, s)[1].set_index("rbd") for s in GRADES}
    alln = pd.concat([nodes[s].reset_index() for s in GRADES]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    xlim, ylim = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                            core=(rural == 0).to_numpy())
    # Layout (2026-12-14): panels sized from the window's shape (like stages 10 and 30), not
    # a fixed 2 x 6 strip; if six panels per row would be too wide, the grades wrap onto more
    # rows, keeping the two nulls of the same grades in adjacent rows.
    aspect_lat = (ylim[0] + ylim[1]) / 2
    shape = (xlim[1] - xlim[0]) * np.cos(np.deg2rad(aspect_lat)) / (ylim[1] - ylim[0])
    pw = float(np.clip(5.0 * shape, 2.6, 7.5))
    ph = float(np.clip(pw / shape, 2.6, 7.0))
    gpr = next(g for g in (6, 3, 2) if pw * g <= 20 or g == 2)      # grades per row
    blocks = [GRADES[i:i + gpr] for i in range(0, len(GRADES), gpr)]
    nrows = len(blocks) * len(rungs)
    fig, axes = plt.subplots(nrows, gpr, figsize=(pw * gpr + 0.7, ph * nrows + 0.4 * nrows),
                             squeeze=False)
    # Match colors largest-to-smallest across grades and between school-distance and home1 rows
    panel_list, prot_list = [], []
    for s in GRADES:
        m = mem[mem.spec == s].reset_index(drop=True)
        for r in rungs:
            lab = m[r].to_numpy()
            ncop = m[lab > 0].groupby(r).copay.apply(lambda x: (x == 1).sum())
            cc = int(ncop.idxmax()) if len(ncop) else None
            panel_list.append((m.rbd.to_numpy(), lab))
            prot_list.append([cc] if cc is not None else [])
    cmaps, collapsed_sets = match_panel_colors(panel_list, protected=prot_list,
                                               collapse_lt=3, collapse_when_gt=10)
    cmap_by, coll_by = {}, {}
    idx = 0
    for s in GRADES:
        for r in rungs:
            cmap_by[(s, r)] = cmaps[idx]
            coll_by[(s, r)] = collapsed_sets[idx]
            idx += 1

    ex, ey = 0.01 * (xlim[1] - xlim[0]), 0.01 * (ylim[1] - ylim[0])
    n_out, n_gray, n_ref0 = 0, 0, 0
    for b, grades in enumerate(blocks):
        for j, s in enumerate(grades):
            m = mem[mem.spec == s].reset_index(drop=True)
            nd = nodes[s].reindex(m.rbd)
            lat, lon = nd.lat.to_numpy(), nd.lon.to_numpy()
            off = (lon < xlim[0]) | (lon > xlim[1]) | (lat < ylim[0]) | (lat > ylim[1])
            n_out = max(n_out, int(off.sum()))
            # marker area scales with the panel and shrinks for crowded networks
            sc = (float(np.clip(np.sqrt(pw * ph / 12), 0.7, 1.6))
                  * float(np.clip(np.sqrt(80 / len(m)), 0.45, 1.0)))
            size = (6 + 80 * nd.popularity.to_numpy() / nd.popularity.max()) * sc
            for i, r in enumerate(rungs):
                ax = axes[b * len(rungs) + i, j]
                lab = m[r].to_numpy()
                ncop = m[lab > 0].groupby(r).copay.apply(lambda x: (x == 1).sum())
                cc = ncop.idxmax()                   # community holding most copay schools
                sizes = m[lab > 0].groupby(r).size().sort_values(ascending=False)
                col = cmap_by[(s, r)]
                coll = coll_by[(s, r)]
                n_gray = max(n_gray, len(coll) + sum(1 for c in sizes.index if c not in coll and col.get(c, OTHER) == OTHER))
                draw_order = [c for c in sizes.index if c in coll] + [c for c in sizes.index if c not in coll]
                for c in draw_order:
                    colr = col.get(c, OTHER)
                    # Standardized copay encoding: free = circle with white border;
                    # copay = diamond with crisp dark border (#111111)
                    for cop, mk, ec, lw, f, zo in [
                        (0, "o", "white", 0.65, 1.0, 2.5),
                        (1, "D", "#111111", 0.95, 0.72, 4.0),
                    ]:
                        k = (lab == c) & (m.copay == cop).to_numpy()
                        if (k & ~off).any():
                            ax.scatter(lon[k & ~off], lat[k & ~off], s=size[k & ~off] * f, c=colr,
                                       marker=mk, edgecolors=ec, linewidths=lw, zorder=zo)
                        if (k & off).any():
                            ax.scatter(np.clip(lon[k & off], xlim[0] + ex, xlim[1] - ex),
                                       np.clip(lat[k & off], ylim[0] + ey, ylim[1] - ey),
                                       s=24 * sc, c=colr, marker="^", edgecolors=ec,
                                       linewidths=0.85 if cop else 0.55, zorder=5, clip_on=False)
                z = lab == 0                         # not in the code-4-free reference network
                if z.any():
                    n_ref0 = max(n_ref0, int(z.sum()))
                    ax.scatter(np.clip(lon[z], xlim[0] + ex, xlim[1] - ex),
                               np.clip(lat[z], ylim[0] + ey, ylim[1] - ey), s=20 * sc,
                               marker="x", c=INK2, linewidths=0.9, zorder=5)
                head = f"{LABEL[s]}\n" if i == 0 else ""
                ax.set_title(f"{head}{short[r]}\n{len(sizes)} communities; most copay "
                             f"{ncop[cc]}/{int((m.copay == 1).sum())}", fontsize=8)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_aspect(1 / np.cos(np.deg2rad(aspect_lat)))
                ax.set_xticks([])
                ax.set_yticks([])
                basemap(ax, zoom="auto")
        for j in range(len(grades), gpr):
            for i in range(len(rungs)):
                axes[b * len(rungs) + i, j].set_visible(False)
    handles = [plt.Line2D([], [], marker="D", color="#d9d9d4", ls="", ms=6, mec="#111111", mew=1.0),
               plt.Line2D([], [], marker="o", color=INK2, ls="", ms=7, mec="white", mew=0.7),
               plt.Line2D([], [], marker="o", color=PALETTE[0], ls="", ms=7, mec="white")]
    labels = ["copay school (dark border)", "free school (marker area = families listing it)",
              "fill colour: community (ordered largest-to-smallest, matched across panels)"]
    if n_gray:
        handles.append(plt.Line2D([], [], marker="o", color=OTHER, ls="", ms=7))
        labels.append(f"gray: small communities (< 3 schools; up to {n_gray} per panel)")
    if n_out:
        handles.append(plt.Line2D([], [], marker="^", color=INK2, ls="", ms=6))
        labels.append(f"outside the map, at its edge (up to {n_out} per grade)")
    if n_ref0:
        handles.append(plt.Line2D([], [], marker="x", color=INK2, ls="", ms=6))
        labels.append(f"listed only by code-4 families: not in the school-distance network "
                      f"(up to {n_ref0})")
    fig.tight_layout(h_pad=3.2, w_pad=0.6)
    legend_below(fig, axes.ravel(), handles, labels, ncol=2 if gpr <= 3 else 3, gap=0.01)
    add_title(fig, f"{CITIES[city]['label']}, SAE {year}: copay community under each "
              f"distance null, by grade",
              f"school distance = {spa_lbl}; home distance = home1")
    save(fig, path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. pairs
def rung_i_rows(pt, exp):
    """Rung (i) observed / expected over each pair set (no test), from stage 30's smooth
    monotone-spline doubly constrained spatial null recomputed on the code-4-free network
    (`E_spatial_double_no4`)."""
    rows = []
    for s in GRADES:
        e = exp[s]
        Pv = e.E_spatial_double_no4.to_numpy()
        for (by, st), g in pt[pt.spec == s].groupby(["pairs_by", "set"], sort=False):
            mask = set_mask(e, by, st, g)
            o = e.observed.to_numpy()[mask].sum()
            ee = Pv[mask].sum()
            rows.append(dict(spec=s, rung="i_spatial", pairs_by=by, set=st, pairs=int(mask.sum()),
                             observed=o, expected=ee, ratio=o / ee if ee > 0 else np.nan,
                             p_upper=np.nan))
    return pd.DataFrame(rows)


def set_mask(e, by, st, g):
    cp_i, cp_j = e.copay_i.to_numpy(), e.copay_j.to_numpy()
    cls = {"copay-copay": (cp_i == 1) & (cp_j == 1), "free-free": (cp_i == 0) & (cp_j == 0),
           "copay-free": cp_i != cp_j}[st]
    if by == "north_south":
        ns = (((e.end_i == "North") & (e.end_j == "South"))
              | ((e.end_i == "South") & (e.end_j == "North"))).to_numpy()
        return ns & cls
    return (e.d_km.to_numpy() >= g.d_min.iloc[0]) & cls


def fig_pairs(pt, exp, path, city, year, by):
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10}):
        _fig_pairs(pt, exp, path, city, year, by)


def _fig_pairs(pt, exp, path, city, year, by):
    pt = pt[pt.pairs_by == by]
    ri = rung_i_rows(pt, exp)
    allp = pd.concat([pt, ri])
    sets = ["copay-copay", "free-free", "copay-free"]
    rungs = [("i_spatial", SLOT[0], -0.22,
              "(i) school-to-school distance, smooth doubly constrained, no code 4"),
             ("home1", SLOT[1], 0.0, "(ii) home distance, one curve"),
             ("home_ses", SLOT[2], 0.22, "(iii) home distance, curve by prioritario")]
    # Display (2026-12-14): x range from the data (log, symmetric around 1 enough to show
    # both sides); the number of pairs in each set is written in a margin column to the
    # right of each panel, outside the data area, so it cannot collide with the points.
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True, sharex=True)
    y = np.arange(len(GRADES))[::-1]
    r_all = allp[allp.rung.isin([r for r, *_ in rungs])].ratio
    r_all = r_all[np.isfinite(r_all) & (r_all > 0)]
    lo = min(0.8, 0.8 * r_all.min())
    hi = max(1.25, 1.25 * r_all.max())
    for ax, st in zip(axes, sets):
        ax.axvline(1, color=INK2, lw=0.8, zorder=1)
        for r, col, dy, _ in rungs:
            t = allp[(allp.rung == r) & (allp.set == st)].set_index("spec").reindex(GRADES)
            sig = ((t.p_upper <= 0.05) | t.p_upper.isna()).to_numpy()   # (i): no test, filled
            ax.scatter(t.ratio[sig], (y + dy)[sig], s=60, color=col, edgecolors="white",
                       linewidths=0.6, zorder=3)
            ax.scatter(t.ratio[~sig], (y + dy)[~sig], s=60, facecolors="white",
                       edgecolors=col, linewidths=1.2, zorder=3)
        npairs = pt[(pt.rung == "home1") & (pt.set == st)].set_index("spec").pairs.reindex(GRADES)
        for yy, n in zip(y, npairs):
            ax.text(1.02, yy, f"{n:,}", transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=8, color=INK2, clip_on=False)
        ax.text(1.02, len(GRADES) - 0.35, "pairs", transform=ax.get_yaxis_transform(),
                ha="left", va="bottom", fontsize=8, color=INK2, clip_on=False)
        ax.set_title(st, loc="left")
        ax.set_xscale("log")
        ax.set_xticks([t for t in [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]
                       if lo <= t <= hi])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(lo, hi)
        ax.set_xlabel("observed / expected co-listing")
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[s] for s in GRADES])
        style(ax, "x")
    fig.tight_layout(w_pad=3.2)
    hs = [plt.Line2D([], [], marker="o", color=c, ls="", ms=6) for _, c, _, _ in rungs]
    hs.append(plt.Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK2))
    legend_below(fig, axes, hs, [lab for *_, lab in rungs] + ["hollow: Monte Carlo p > 0.05 "
                                                             "((i) has no test)"], ncol=2,
                 gap=0.12)
    if by == "north_south":
        title = "Cross-city co-listing against each null"
        sub = ("school pairs with one school at each end (North × South), summed; "
               "line at 1 = as the null expects")
    else:
        title = "Far-pair co-listing against each null"
        sub = ("school pairs at least the grade's median pair distance apart, summed; "
               "line at 1 = as the null expects")
    add_title(fig, f"{CITIES[city]['label']}, SAE {year}: {title.lower()}", sub)
    save(fig, path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    a = p.parse_args()
    tag, ft = city_tag(a.city, a.year), file_tag(a.city, a.year)
    od, pdir = out_dir(STAGE, tag), proc_dir(STAGE, tag)
    dec = pd.read_csv(od / f"home_decay_{ft}.csv")
    mem = pd.read_csv(od / f"home_membership_{ft}.csv")
    pt = pd.read_csv(od / f"home_pair_tests_{ft}.csv")
    exp = {s: pd.read_parquet(pdir / f"{s}_expected.parquet") for s in GRADES}
    with mpl.rc_context(RC):
        fig_decay(dec, od / f"fig_home_null_decay_{ft}.png", a.city, a.year)
        for by in pt.pairs_by.unique():
            name = "pairs" if by == "north_south" else "far_pairs"
            fig_pairs(pt, exp, od / f"fig_home_null_{name}_{ft}.png", a.city, a.year, by)
        fig_maps(mem, od / f"fig_home_null_maps_{ft}.png", a.city, a.year, a.diryear)
    print(f"wrote {od}/fig_home_null_*_{ft}.png")


if __name__ == "__main__":
    main()
