"""Backbones of a co-application network: graph, communities on it, map.

Moved from the class repo (logic unchanged):
  backbone_graph, n_disconnected, analyse   old src/12_city_backbone.py (version with the
                                            2026-12-13 fix: φ weights assert φ > 0; backbones
                                            that keep edges whatever the sign of φ use counts)
  draw                                      old src/12_city_backbone.py draw(), restyled as
                                            shared.communities.draw (map window, edge
                                            triangles, legend below); keeps old 12's two
                                            features: kept edges in gray, dropped schools
                                            as hollow circles
analyse() now uses shared.communities (run, north_to_south, describe, SEEDS) in place of
old step 11, whose functions shared.communities reproduces.

A backbone = the city's schools with only the edges that pass a test (a boolean mask
on the edge table of stage 20, src/20_popularity_null/20_edge_tests.py). Schools left
without an edge are dropped before community detection.
"""

import itertools

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared.communities import OTHER, PALETTE, SEEDS, colour, describe, north_to_south, run

ARI = dict(method="adjusted_rand")


def ari(a, b) -> float:
    return ig.compare_communities([int(x) for x in a], [int(x) for x in b], **ARI)


def backbone_graph(edges: pd.DataFrame, nodes: pd.DataFrame, weight: str = "phi"):
    """Graph on all city schools (dropped schools become isolates); keeps the edges with
    edges.ttest_pass True (callers pass any test as `edges.assign(ttest_pass=mask)`).

    weight="phi": φ weights. Every kept edge must have φ > 0 (true for the shuffle+BH
      (primary since 2026-12-14), t-test, BOTH and V1 backbones, which all require
      φ > 0); asserted, never clipped.
    weight="count": raw co-application counts M_ij. For backbones that keep edges
      whatever the sign of φ (V3), where φ cannot serve as a weight.
    Fixed 2026-12-13 in the class repo (its docs/project_audit_2026-12-13.md, A1): V2 and
    V3 used to be weighted by φ clipped at 1e-6, so their negative-φ edges were silently
    erased and V3 ("no φ") changed with the φ normalisation.
    """
    kept = edges[edges.ttest_pass]
    idx = {r: i for i, r in enumerate(nodes.rbd)}
    g = ig.Graph(n=len(nodes), edges=list(zip(kept.rbd_i.map(idx), kept.rbd_j.map(idx))))
    if weight == "phi":
        assert (kept.phi > 0).all(), "φ weights need φ > 0 on every kept edge; use weight='count'"
        g.es["weight"] = kept.phi.tolist()
    elif weight == "count":
        g.es["weight"] = kept.weight.astype(float).tolist()
    else:
        raise ValueError(f"weight must be 'phi' or 'count', not {weight!r}")
    g["weight_kind"] = weight
    return g


def n_disconnected(g: ig.Graph, memb) -> int:
    return sum(not g.induced_subgraph([i for i, x in enumerate(memb) if x == c]).is_connected()
               for c in set(memb))


def analyse(g, nodes, raw_leiden, out, n_iterations: int = -1):
    """Louvain and Leiden (100 seeds each) on the backbone's non-isolated schools.
    n_iterations: passed to shared.communities.run() (Leiden only; KNOWN_ISSUES P14).

    raw_leiden: DataFrame with columns rbd, community (raw Leiden, stage 10).
    Appends old step 12's lines to out. Returns (h, hn, memb): the backbone without
    isolates, its node table, and the best-Q Leiden partition numbered north -> south.
    (Old signature analyse(g, nodes, spec, raw_leiden, out); spec was unused.)"""
    keep = [v.index for v in g.vs if v.degree() > 0]
    h = g.induced_subgraph(keep)
    hn = nodes.iloc[keep].reset_index(drop=True)
    comps = h.connected_components()
    wlabel, wfmt = (("count (weight) kept", ".0f") if g["weight_kind"] == "count"
                    else ("φ kept", ".3f"))
    out.append(f"  backbone: {h.ecount():,} edges on {h.vcount()} of {g.vcount()} schools "
               f"({g.vcount() - h.vcount()} dropped); {len(comps)} component(s), "
               f"sizes {sorted(comps.sizes(), reverse=True)}; "
               f"{wlabel} {min(h.es['weight']):{wfmt}}-{max(h.es['weight']):{wfmt}}")
    best = {}
    for algo in ["louvain", "leiden"]:
        parts = [run(h, algo, s, n_iterations=n_iterations) for s in SEEDS]
        qs = np.array([h.modularity(p, weights="weight") for p in parts])
        b = parts[int(qs.argmax())]
        ncom = pd.Series([len(set(p)) for p in parts]).value_counts().sort_index()
        a = np.mean([ig.compare_communities(parts[i], parts[j], **ARI)
                     for i, j in itertools.combinations(range(len(parts)), 2)])
        disc = sum(n_disconnected(h, p) for p in parts)
        out.append(f"  {algo}: best Q {qs.max():.4f}; communities per seed {ncom.to_dict()}; "
                   f"stability ARI {a:.3f}; disconnected communities over 100 seeds: {disc}")
        best[algo] = north_to_south(b, hn.lat.to_numpy())
    out.append(f"  Louvain vs Leiden (best): ARI "
               f"{ig.compare_communities(list(best['louvain']), list(best['leiden']), **ARI):.3f}")
    memb = best["leiden"]
    out.append(f"  Leiden vs connected components: ARI "
               f"{ig.compare_communities(list(memb), comps.membership, **ARI):.3f} "
               f"({len(set(memb))} communities, {len(comps)} components)")
    raw = raw_leiden.set_index("rbd").community.reindex(hn.rbd).to_numpy()
    # printed as "stage 10" (was "step 11", the class repo's raw-markets step)
    out.append(f"  backbone Leiden vs raw Leiden (stage 10) on the {len(hn)} kept schools: ARI "
               f"{ig.compare_communities(list(memb), list(raw), **ARI):.3f}")
    out.append("  crosstab (rows = backbone, cols = raw):\n"
               + pd.crosstab(memb, raw, rownames=["bb"], colnames=["raw"]).to_string())
    out.append("  backbone communities north->south (Leiden):")
    describe(hn, memb, out)
    return h, hn, memb


def clip_segment(x0, y0, x1, y1, xlim, ylim):
    """Liang-Barsky: the part of segment (x0, y0)-(x1, y1) inside the box xlim x ylim,
    as ((x0', y0'), (x1', y1')), or None if the segment misses the box."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in [(-dx, x0 - xlim[0]), (dx, xlim[1] - x0), (-dy, y0 - ylim[0]), (dy, ylim[1] - y0)]:
        if p == 0:
            if q < 0:
                return None
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    if t0 > t1:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def draw(ax, nodes, h, hn, memb, title, window, copay=None, color_map=None, collapsed=None):
    """A backbone's communities on a map, in the style of shared.communities.draw.

    nodes: all schools of the network; h, hn, memb: as returned by analyse(). Kept edges
    are gray lines; schools the backbone drops (no kept edge) are hollow gray circles/diamonds.
    copay (optional dict/Series rbd->bool or array aligned with nodes): encodes copay schools
    as diamonds with crisp dark borders (#111111) and free schools as circles with white borders.
    color_map / collapsed: largest-to-smallest / cross-panel stabilized colors.
    Add tiles with shared.figures.basemap(ax)."""
    xlim, ylim = window
    memb = np.asarray(memb)
    ex, ey = 0.01 * (xlim[1] - xlim[0]), 0.01 * (ylim[1] - ylim[0])   # keep markers inside
    clip = lambda d: (d.lon.clip(xlim[0] + ex, xlim[1] - ex).to_numpy(float),
                      d.lat.clip(ylim[0] + ey, ylim[1] - ey).to_numpy(float))
    outside = lambda d: ((d.lon < xlim[0]) | (d.lon > xlim[1])
                         | (d.lat < ylim[0]) | (d.lat > ylim[1])).to_numpy()
    lon, lat = clip(hn)
    off = outside(hn)
    pos = dict(zip(hn.rbd, zip(lon, lat)))
    tlon, tlat = hn.lon.to_numpy(float), hn.lat.to_numpy(float)   # true coordinates
    n_hidden = 0   # edges with both ends outside that do not cross the window
    for e in h.es:
        (x0, y0), (x1, y1) = pos[hn.rbd[e.source]], pos[hn.rbd[e.target]]
        if off[e.source] or off[e.target]:
            seg = clip_segment(tlon[e.source], tlat[e.source], tlon[e.target], tlat[e.target],
                               xlim, ylim)
            if seg is None:
                n_hidden += 1
                continue
            (cx0, cy0), (cx1, cy1) = seg
            x0, y0 = (x0, y0) if not off[e.source] else (cx0, cy0)
            x1, y1 = (x1, y1) if not off[e.target] else (cx1, cy1)
        ax.plot([x0, x1], [y0, y1], color="#b5b4ac", lw=0.4, zorder=1)

    if copay is not None:
        if isinstance(copay, pd.Series):
            cp_map = copay.to_dict()
        elif isinstance(copay, dict):
            cp_map = copay
        else:
            cp_map = dict(zip(nodes.rbd.to_numpy(), np.asarray(copay, bool)))
        cp_h = np.array([bool(cp_map.get(r, False)) for r in hn.rbd.to_numpy()], dtype=bool)
    else:
        cp_map = None
        cp_h = np.zeros(len(hn), dtype=bool)

    collapsed = set(collapsed) if collapsed is not None else set()
    vc = pd.Series(memb).value_counts()
    order = sorted(vc.index.tolist(), key=lambda c: (-int(vc[c]), int(c)))
    if color_map is None:
        non_col = [c for c in order if c not in collapsed]
        color_map = {c: (PALETTE[i] if i < len(PALETTE) else OTHER)
                     for i, c in enumerate(non_col)}
        for c in collapsed:
            color_map[c] = OTHER

    size = (12 + 220 * hn.popularity / nodes.popularity.max()).to_numpy(float)

    n_sm = 0
    if collapsed:
        mc_all = np.isin(memb, list(collapsed))
        n_sm = int(mc_all.sum())
        for is_cp, mk, ec, lw, sf, zo in [
            (False, "o", "white", 0.75, 1.0, 3),
            (True, "D", "#111111", 0.95, 0.72, 4),
        ]:
            m = mc_all & ~off & (cp_h == is_cp)
            if m.any():
                ax.scatter(lon[m], lat[m], s=size[m] * sf, c=OTHER, marker=mk,
                           edgecolors=ec, linewidths=lw, zorder=zo)
            mo = mc_all & off & (cp_h == is_cp)
            if mo.any():
                ax.scatter(lon[mo], lat[mo], s=40, c=OTHER, marker="^",
                           edgecolors=ec, linewidths=0.85 if is_cp else 0.6, zorder=4.5)

    for c in order:
        if c in collapsed:
            continue
        col = color_map.get(c, OTHER)
        mc = (memb == c)
        cnt = int(mc.sum())
        m_free = mc & ~off & ~cp_h
        m_cop = mc & ~off & cp_h
        if m_free.any():
            ax.scatter(lon[m_free], lat[m_free], s=size[m_free], c=col, marker="o",
                       edgecolors="white", linewidths=0.85, zorder=3)
        if m_cop.any():
            ax.scatter(lon[m_cop], lat[m_cop], s=size[m_cop] * 0.72, c=col, marker="D",
                       edgecolors="#111111", linewidths=0.95, zorder=4)
        mo_free = mc & off & ~cp_h
        mo_cop = mc & off & cp_h
        if mo_free.any():
            ax.scatter(lon[mo_free], lat[mo_free], s=40, c=col, marker="^",
                       edgecolors="white", linewidths=0.6, zorder=4)
        if mo_cop.any():
            ax.scatter(lon[mo_cop], lat[mo_cop], s=42, c=col, marker="^",
                       edgecolors="#111111", linewidths=0.95, zorder=4.5)
        ax.scatter([], [], s=40, c=col, marker="o", edgecolors="white", linewidths=0.8,
                   label=f"C{c} ({cnt})")

    if collapsed:
        ax.scatter([], [], s=40, c=OTHER, marker="o", edgecolors="white", linewidths=0.8,
                   label=f"small (<3): {len(collapsed)} grp ({n_sm})")

    dn = nodes[~nodes.rbd.isin(hn.rbd)]
    if len(dn):
        dlon, dlat = clip(dn)
        doff = outside(dn)
        if cp_map is not None:
            cp_d = np.array([bool(cp_map.get(r, False)) for r in dn.rbd.to_numpy()], dtype=bool)
            ax.scatter(dlon[~doff & ~cp_d], dlat[~doff & ~cp_d], s=18, marker="o",
                       facecolors="none", edgecolors="#9a9a94", linewidths=0.8, zorder=2)
            ax.scatter(dlon[~doff & cp_d], dlat[~doff & cp_d], s=15, marker="D",
                       facecolors="none", edgecolors="#555552", linewidths=0.85, zorder=2.2)
        else:
            ax.scatter(dlon[~doff], dlat[~doff], s=18, facecolors="none", edgecolors="#9a9a94",
                       linewidths=0.8, zorder=2)
        ax.scatter(dlon[doff], dlat[doff], s=40, marker="^", facecolors="none",
                   edgecolors="#9a9a94", linewidths=0.8, zorder=2)
        ax.scatter([], [], s=24, marker="o", facecolors="none", edgecolors="#9a9a94",
                   linewidths=0.9, label=f"dropped: no edge ({len(dn)})")
    if cp_map is not None:
        n_cp_tot = int(sum(bool(cp_map.get(r, False)) for r in nodes.rbd.to_numpy()))
        ax.scatter([], [], s=34, marker="D", facecolors="#d9d9d4", edgecolors="#111111",
                   linewidths=1.0, label=f"copay school ({n_cp_tot})")
    n_off = int(off.sum()) + (int(outside(dn).sum()) if len(dn) else 0)
    if n_off:
        ax.scatter([], [], s=40, marker="^", facecolors="none", edgecolors="#1f1f1d",
                   linewidths=0.8, label=f"outside map, at edge ({n_off})")
    if n_hidden:
        ax.plot([], [], color="#b5b4ac", lw=0.8, label=f"edges outside map ({n_hidden})")
    leg = ax.legend(title="community (schools)", fontsize=7, title_fontsize=7, frameon=False,
                    loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    for hd in leg.legend_handles:
        if hasattr(hd, "set_sizes"):
            hd.set_sizes([36])
    ax.set_title(title, fontsize=9, color="#1f1f1d")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1 / np.cos(np.deg2rad(nodes.lat.mean())))
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=7, colors="#6b6b66")
    for s in ax.spines.values():
        s.set_color("#d6d5ce")
