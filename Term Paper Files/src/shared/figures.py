"""Figure helpers shared by all stages.

Every map gets basemap tiles (Esri World Light Gray Canvas, drawn by contextily under
axes in longitude/latitude, EPSG:4326). Tiles need an internet connection and the
contextily package. Call basemap() after the axis limits are final.
"""

import matplotlib as mpl
import numpy as np

MUTED = "#666666"


def map_window(lat, lon, override: dict | None = None, core=None, pad: float = 0.06):
    """(xlim, ylim) in degrees for a city's maps.

    Default: the extent of the `core` schools (boolean mask; the stages pass urban
    schools, directory field rural == 0, so a comuna's distant rural schools do not
    shrink the city) plus a margin (pad x range, at least 0.005°). core=None: all schools.
    override (shared/config.py CITIES[city]["window"]) may fix "lat" and/or "lon"; the
    other axis is then fitted to the core schools inside the fixed one. Schools outside
    the window are drawn at its edge (shared.communities.draw)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    override = override or {}
    keep = np.isfinite(lat) & np.isfinite(lon)
    if core is not None and np.asarray(core, bool)[keep].any():
        keep &= np.asarray(core, bool)
    if "lat" in override:
        keep &= (lat >= override["lat"][0]) & (lat <= override["lat"][1])
    if "lon" in override:
        keep &= (lon >= override["lon"][0]) & (lon <= override["lon"][1])

    def fit(v):
        lo, hi = v[keep].min(), v[keep].max()
        m = max(pad * (hi - lo), 0.005)
        return (lo - m, hi + m)
    return (tuple(override.get("lon", fit(lon))), tuple(override.get("lat", fit(lat))))


def basemap(ax, zoom="auto") -> None:
    """Esri light-gray tiles under an axis in lon/lat; set the limits first."""
    import contextily as ctx
    ctx.add_basemap(ax, crs="EPSG:4326", source=ctx.providers.Esri.WorldGrayCanvas,
                    zoom=zoom, attribution=False, zorder=0)
    ax.text(0.98, 0.01, "Basemap © Esri", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=0.6 * mpl.rcParams["font.size"], color=MUTED, zorder=10)


# ---------------------------------------------------------------- titles and saving
# Moved from the class repo's src/figstyle.py (add_title, save; logic unchanged).
# Every figure gets one title: bold, left-aligned with the leftmost element of the figure,
# above everything else, 1.5x the figure's body font size; an optional muted subtitle
# under it, only for a note the figure cannot be read correctly without. Place titles
# after the layout is final, then save() writes with bbox_inches="tight" so neither the
# title nor a wide legend is clipped.
# The old figstyle set mpl.rcParams["font.family"] = FONT on import; here a script that
# wants that font sets it itself (so importing this module changes no other figure).
FONT = ["Helvetica Neue", "DejaVu Sans"]
TITLE_INK = "#191919"
COPAY_EDGE = "#111111"
FREE_EDGE = "white"


def _boxes(fig, artists):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    return [a.get_window_extent(r) for a in artists]


def legends_touch(fig, axes, ncols, pad_px=8):
    """True if two horizontally neighbouring legends (same row) overlap or nearly touch."""
    legs = [ax.get_legend() for ax in axes]
    valid = [(i, lg) for i, lg in enumerate(legs) if lg is not None]
    if len(valid) < 2:
        return False
    boxes = dict(zip([i for i, _ in valid], _boxes(fig, [lg for _, lg in valid])))
    for i in range(len(axes) - 1):
        if (i + 1) % ncols == 0:
            continue
        if i in boxes and (i + 1) in boxes:
            if boxes[i].x1 + pad_px > boxes[i + 1].x0:
                return True
    return False


def gap_rows(fig, axes, nrows, ncols, gap_in=0.30):
    """Adjust figure height and vertical subplot spacing so no row's bottom legend overlaps
    the next row's panel title (ported from stage 30 and generalized to nrows >= 2)."""
    if nrows <= 1:
        return
    axes_list = list(axes)
    for _ in range(8):
        max_need = 0.0
        for r in range(nrows - 1):
            top_row = [ax for ax in axes_list[r * ncols:(r + 1) * ncols] if ax.get_visible()]
            bot_row = [ax for ax in axes_list[(r + 1) * ncols:(r + 2) * ncols] if ax.get_visible()]
            top_legs = [ax.get_legend() for ax in top_row if ax.get_legend() is not None]
            if not top_legs or not bot_row:
                continue
            legs = _boxes(fig, top_legs)
            tops = _boxes(fig, [ax.title for ax in bot_row] + bot_row)
            need = (max(b.y1 for b in tops) - min(b.y0 for b in legs)) / fig.dpi + gap_in
            if need > max_need:
                max_need = need
        if max_need <= 0.01:
            return
        w, h = fig.get_size_inches()
        sp = fig.subplotpars
        slot = (sp.top - sp.bottom) * h / (nrows + sp.hspace * (nrows - 1))
        gap = sp.hspace * slot + max_need
        assert gap > 0, "rows cannot be placed"
        dh = max_need * (nrows - 1)
        h2 = h + dh
        fig.set_size_inches(w, h2)
        fig.subplots_adjust(top=1 - (1 - sp.top) * h / h2, bottom=sp.bottom * h / h2,
                            hspace=gap / slot)
    # Final check: allow tiny sub-pixel residual without crashing
    fig.canvas.draw()


def fit_map_legends(fig, axes, nrows, ncols, build_legend_fn, gap_in=0.30):
    """Place per-panel map legends with ncol=2 (falling back to ncol=1 and widening wspace
    if adjacent legends still touch), then expand row spacing via gap_rows()."""
    axes_list = list(axes)
    placed = False
    for ncol in (2, 1):
        build_legend_fn(axes_list, ncol)
        if not legends_touch(fig, axes_list, ncols):
            placed = True
            break
    if not placed:
        # Narrow panels with wide labels: gradually widen wspace until legends clear
        for ws in (0.14, 0.22, 0.32, 0.45):
            fig.subplots_adjust(wspace=ws)
            build_legend_fn(axes_list, 1)
            if not legends_touch(fig, axes_list, ncols):
                break
    gap_rows(fig, axes_list, nrows, ncols, gap_in=gap_in)


def add_title(fig, title, sub=None):
    """Put the title (and optional subtitle) above everything already in fig."""
    base = mpl.rcParams["font.size"]
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())       # inches
    w, h = fig.get_size_inches()
    x, y = bb.x0 / w, bb.y1 / h + 0.6 * base / 72 / h
    if sub:
        fig.text(x, y, sub, ha="left", va="bottom", fontsize=1.15 * base, color=MUTED)
        y += 1.6 * 1.15 * base / 72 / h
    fig.text(x, y, title, ha="left", va="bottom", fontsize=1.5 * base, fontweight="bold",
             color=TITLE_INK)


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)


# ---------------------------------------------------------------- distance-CCDF axis cut
# Moved from verification/distance_cut_analysis.py (logic and docstring unchanged; rule
# adopted 2026-12-13, see docs/distance_cut_proposal.md). Used by step 23's
# distance figure.
def axis_cut(grid, obs, null, threshold=0.01, step_km=1.0, band=(2.5, 97.5)):
    """x-axis limit for distance-CCDF panels, and the share of co-applications beyond it.

    Display only: the KS test and all statistics stay on the full range.

    Arguments (one panel, or several panels that will share the x axis):
      grid  distance grid (km), shape (n,), starting at 0, or a list of such grids;
      obs   observed CCDF on that grid, shape (n,), or a list;
      null  null CCDFs on that grid, shape (n_null, n), or a list.
    The grids may differ between panels (step 23 uses 0..ceil(max distance) per grade).

    Rule. Per panel, the envelope is max(observed, null mean, null band upper edge
    (band[1] percentile)); the panel's last grid distance where the envelope still reaches
    `threshold` is d_p, and d_p+ is the next grid point (where the envelope is below the
    threshold for good). The cut is the smallest multiple of step_km at or above
    max_p d_p+, capped at the largest grid distance. Hence, from the cut on, every curve and
    the whole band are below `threshold` on every panel's grid.

    Share beyond. A CCDF at the cut IS the share of co-applications at >= the cut, so it is
    what the curve's height at the right edge shows. It is read at the largest grid point
    <= cut, which (the CCDF being non-increasing) is an upper bound on the exact share.

    Returns (cut_km, beyond): beyond is an array (n_panels, 2) with, per panel, the share
    beyond the cut for the observed curve and for the null mean (fractions, not percent).
    Suggested figure text: f"x axis cut at {cut_km:g} km; beyond it lie at most
    {100 * beyond[:, 0].max():.2f}% of real and {100 * beyond[:, 1].max():.2f}% of
    null-mean co-applications in any grade (KS tests on the full range)".
    """
    single = np.ndim(grid) == 1 and np.ndim(null) == 2 and not isinstance(grid, (list, tuple))
    grids, obss, nulls = ([grid], [obs], [null]) if single else (grid, obs, null)
    last, top, mean = [], [], []
    for g, o, nl in zip(grids, obss, nulls):
        g, o, nl = np.asarray(g, float), np.asarray(o, float), np.asarray(nl, float)
        m = nl.mean(axis=0)
        env = np.maximum.reduce([o, m, np.percentile(nl, band[1], axis=0)])
        hit = np.nonzero(env >= threshold)[0]
        # first grid point after the last one that reaches the threshold (grids differ
        # between panels, so each panel needs its own next point for the bound to hold)
        last.append(g[min(hit[-1] + 1, len(g) - 1)] if len(hit) else 0.0)
        top.append(g[-1])
        mean.append(m)
    cut = min(np.ceil(max(last) / step_km - 1e-9) * step_km, max(top))
    beyond = np.empty((len(grids), 2))
    for p, (g, o, m) in enumerate(zip(grids, obss, mean)):
        k = np.searchsorted(np.asarray(g, float), cut, side="right") - 1   # largest grid pt <= cut
        beyond[p] = [np.asarray(o, float)[k], m[k]]
    return float(cut), beyond
