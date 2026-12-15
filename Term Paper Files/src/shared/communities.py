"""Community detection helpers shared by all stages (from former steps 11 and 15).

Louvain and Leiden with weighted Newman modularity, 100 seeds; communities are
renumbered north -> south by mean school latitude, so C1 is always the
northernmost and colours are comparable across panels.
"""

import itertools
import random
from collections import Counter

import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SEEDS = range(100)
# Community colours in fixed order (C1 = slot 1). Slots 1-8: dataviz reference palette.
# Slots 9-16 (added 2026-12-13, Arjun's decision, for the raw networks, which can have up
# to 11 communities): each at least 10.5 OKLab Delta E x100 from every other slot (normal
# vision; computed in Python, the palette validator needs Node). Beyond 16: gray.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948",
           "#8c564b", "#00a5b8", "#a5a01b", "#1f3b73",
           "#9b1d5a", "#86d14a", "#333333", "#b39ddb"]
OTHER = "#9a9a94"


def colour(c: int) -> str:
    """Colour of community c (1-based)."""
    return PALETTE[c - 1] if c <= len(PALETTE) else OTHER


def modularity_by_hand(g: ig.Graph, memb) -> float:
    """Q = (1/2m) sum_ij [A_ij - k_i k_j / 2m] delta(c_i, c_j), weighted."""
    A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
    k = A.sum(axis=1)
    two_m = A.sum()
    same = np.equal.outer(memb, memb)
    return float(((A - np.outer(k, k) / two_m) * same).sum() / two_m)


def run(g: ig.Graph, algo: str, seed: int, n_iterations: int = -1) -> list:
    """One Louvain or Leiden run. n_iterations: leidenalg passes (-1 = until no change, the
    project default; leidenalg's own default is 2; KNOWN_ISSUES P14); ignored by Louvain.
    Callers pass it explicitly."""
    if algo == "louvain":
        random.seed(seed)  # igraph draws from Python's random module
        return g.community_multilevel(weights="weight").membership
    return leidenalg.find_partition(g, leidenalg.ModularityVertexPartition,
                                    weights="weight", seed=seed,
                                    n_iterations=n_iterations).membership


def north_to_south(memb, lat) -> np.ndarray:
    memb = np.asarray(memb)
    order = pd.Series(lat).groupby(memb).mean().sort_values(ascending=False).index
    relabel = {c: i + 1 for i, c in enumerate(order)}
    return np.array([relabel[c] for c in memb])


def analyse(g: ig.Graph, nodes: pd.DataFrame, algo: str, out: list, n_iterations: int = -1):
    """Best-Q partition over SEEDS, numbered north -> south; stability lines appended to out.
    n_iterations: passed to run() (Leiden only)."""
    parts = [run(g, algo, s, n_iterations=n_iterations) for s in SEEDS]
    qs = np.array([g.modularity(p, weights="weight") for p in parts])
    best = parts[int(qs.argmax())]
    ncom = pd.Series([len(set(p)) for p in parts]).value_counts().sort_index()
    pairs = itertools.combinations(range(len(parts)), 2)
    ari = np.mean([ig.compare_communities(parts[a], parts[b], method="adjusted_rand")
                   for a, b in pairs])
    n_same = sum(ig.compare_communities(p, best, method="adjusted_rand") > 0.9999
                 for p in parts)
    out.append(f"  {algo}: best Q {qs.max():.4f} (by hand {modularity_by_hand(g, best):.4f}); "
               f"Q range {qs.min():.4f}-{qs.max():.4f}")
    out.append(f"    communities per seed: {ncom.to_dict()}")
    out.append(f"    stability: mean pairwise ARI {ari:.3f}; "
               f"{n_same}/{len(parts)} seeds give the best partition exactly")
    return north_to_south(best, nodes.lat.to_numpy())


def describe(nodes: pd.DataFrame, memb, out: list):
    """Per community: schools, listings, mean latitude, mean IVE, priority share of listings."""
    d = nodes.assign(c=memb, psub=nodes.dependencia.eq("Particular Subvencionado"))
    # listings = sum over schools of families listing it (a family counts once per school)
    t = d.groupby("c").agg(schools=("rbd", "size"), listings=("popularity", "sum"),
                           n_prio=("n_prio", "sum"),
                           mean_lat=("lat", "mean"), mean_ive=("ive", "mean"),
                           n_ive=("ive", "count"), share_part_subv=("psub", "mean"))
    t.insert(t.columns.get_loc("mean_ive") + 1, "prio_share", t.n_prio / t.listings)
    out.append(t.drop(columns="n_prio").round(3).to_string())


def composition(nodes, flags, memb, out, title):
    """Exact counts per community from data fields (see shared.networks.school_flags)."""
    d = nodes[["rbd", "dependencia", "lat"]].merge(flags, on="rbd").assign(c=memb)
    t = d.groupby("c").agg(schools=("rbd", "size"),
                           part_subv=("dependencia", lambda x: (x == "Particular Subvencionado").sum()),
                           copay_offer=("copay", lambda x: int((x == 1).sum())),
                           copay_missing=("copay", lambda x: int(x.isna().sum())),
                           sep_free=("ee_gratuito", lambda x: int((x == 1).sum())),
                           sep_not_free=("ee_gratuito", lambda x: int((x == 0).sum())),
                           sep_missing=("ee_gratuito", lambda x: int(x.isna().sum())),
                           tp_3medio=("tp_3medio", "sum"))
    out.append(f"    composition ({title}; exact counts from data fields):")
    out.append("    " + t.to_string().replace("\n", "\n    "))


def match_panel_colors(panels, protected=None, collapse_lt: int = 3, collapse_when_gt: int = 10):
    """Assign community colors largest-to-smallest and stabilize across panels by school overlap.

    panels: list of (rbds, memb) arrays (entries with memb <= 0 or NaN are ignored).
    protected: optional list of iterables of community IDs per panel that must never be
               collapsed into OTHER gray (e.g. the community holding the most copay schools).
    collapse_lt / collapse_when_gt: when a panel has > collapse_when_gt communities, any
               non-protected community with < collapse_lt schools is collapsed to OTHER gray.

    Returns (color_maps, collapsed_sets):
      color_maps[p]     : dict {community_id: hex_color}
      collapsed_sets[p] : set of collapsed community IDs for panel p
    """
    n_panels = len(panels)
    if protected is None:
        prot_list = [set() for _ in range(n_panels)]
    else:
        prot_list = [set(p) if p is not None else set() for p in protected]

    slot_schools: list[Counter] = []
    color_maps: list[dict[int, str]] = []
    collapsed_sets: list[set[int]] = []

    for p, (rbds, memb) in enumerate(panels):
        rbds_arr = np.asarray(rbds)
        memb_arr = np.asarray(memb)
        valid = np.isfinite(memb_arr.astype(float)) & (memb_arr.astype(float) > 0)
        rbds_v = rbds_arr[valid]
        memb_v = memb_arr[valid].astype(int)

        comm_schools: dict[int, set] = {}
        for r, c in zip(rbds_v, memb_v):
            comm_schools.setdefault(int(c), set()).add(int(r))

        sizes = {c: len(s) for c, s in comm_schools.items()}
        # Collapse tiny communities only in crowded panels
        collapsed = set()
        if collapse_lt > 1 and len(sizes) > collapse_when_gt:
            for c, sz in sizes.items():
                if sz < collapse_lt and c not in prot_list[p]:
                    collapsed.add(c)

        active = sorted([c for c in sizes if c not in collapsed],
                        key=lambda c: (-sizes[c], c))

        cmap_p: dict[int, str] = {c: OTHER for c in collapsed}
        used_slots: set[int] = set()
        assigned: dict[int, int] = {}

        if slot_schools and active:
            # Build overlap score matrix between active communities and existing color slots
            n_a, n_s = len(active), len(slot_schools)
            score = np.zeros((n_a, n_s), dtype=float)
            for i, c in enumerate(active):
                sc = comm_schools[c]
                for j, hist in enumerate(slot_schools):
                    shared = [r for r in sc if r in hist]
                    if not shared:
                        continue
                    # Require meaningful relative overlap so tiny coincidences don't steal major colors
                    frac = len(shared) / max(1, min(len(sc), len(hist)))
                    if frac >= 0.15 or len(shared) >= 3:
                        score[i, j] = sum(hist[r] for r in shared) + 0.01 * len(shared)
            row_ind, col_ind = linear_sum_assignment(-score)
            for i, j in zip(row_ind, col_ind):
                if score[i, j] > 0:
                    c = active[i]
                    assigned[c] = j
                    used_slots.add(j)

        # Assign remaining active communities in largest-to-smallest order
        for c in active:
            if c in assigned:
                continue
            if len(slot_schools) < len(PALETTE):
                slot_idx = len(slot_schools)
                slot_schools.append(Counter())
            else:
                # Reuse the earliest palette slot not already used in this panel, if any
                free = [j for j in range(len(PALETTE)) if j not in used_slots]
                if free:
                    slot_idx = free[0]
                else:
                    slot_idx = -1
            if slot_idx >= 0:
                assigned[c] = slot_idx
                used_slots.add(slot_idx)
            else:
                cmap_p[c] = OTHER

        for c, slot_idx in assigned.items():
            cmap_p[c] = PALETTE[slot_idx]
            slot_schools[slot_idx].update(comm_schools[c])

        color_maps.append(cmap_p)
        collapsed_sets.append(collapsed)

    return color_maps, collapsed_sets


def draw(ax, nodes, memb, title, window, copay=None, color_map=None, collapsed=None):
    """Schools at their coordinates, coloured by community; dot size = popularity.
    window = (xlim, ylim) from shared.figures.map_window. Schools outside it are drawn as
    triangles at the nearest point of its edge, and counted in the legend.
    copay (optional bool array aligned with nodes): when given, copay schools are drawn as
    diamonds with crisp dark borders (#111111) and free schools as circles with white borders.
    color_map (optional dict {c: hex}): when None, assigns PALETTE largest-to-smallest.
    collapsed (optional set of community IDs): grouped into one gray legend entry.
    Add tiles with shared.figures.basemap(ax) afterwards."""
    xlim, ylim = window
    memb = np.asarray(memb)
    size = (12 + 220 * nodes.popularity / nodes.popularity.max()).to_numpy(float)
    ex, ey = 0.01 * (xlim[1] - xlim[0]), 0.01 * (ylim[1] - ylim[0])   # keep markers inside
    lon = nodes.lon.clip(xlim[0] + ex, xlim[1] - ex).to_numpy(float)
    lat = nodes.lat.clip(ylim[0] + ey, ylim[1] - ey).to_numpy(float)
    off = ((nodes.lon < xlim[0]) | (nodes.lon > xlim[1])
           | (nodes.lat < ylim[0]) | (nodes.lat > ylim[1])).to_numpy()
    cp = np.asarray(copay, bool) if copay is not None else np.zeros(len(nodes), dtype=bool)
    collapsed = set(collapsed) if collapsed is not None else set()

    # Order communities largest-to-smallest (tie-broken by C id)
    vc = pd.Series(memb).value_counts()
    order = sorted(vc.index.tolist(), key=lambda c: (-int(vc[c]), int(c)))
    if color_map is None:
        non_col = [c for c in order if c not in collapsed]
        color_map = {c: (PALETTE[i] if i < len(PALETTE) else OTHER)
                     for i, c in enumerate(non_col)}
        for c in collapsed:
            color_map[c] = OTHER

    # Draw collapsed small communities first (underneath major communities); add legend key after major ones
    n_sm = 0
    if collapsed:
        mc_all = np.isin(memb, list(collapsed))
        n_sm = int(mc_all.sum())
        for is_cp, mk, ec, lw, sf, zo in [
            (False, "o", "white", 0.75, 1.0, 2),
            (True, "D", "#111111", 0.95, 0.72, 3),
        ]:
            m = mc_all & ~off & (cp == is_cp)
            if m.any():
                ax.scatter(lon[m], lat[m], s=size[m] * sf, c=OTHER, marker=mk,
                           edgecolors=ec, linewidths=lw, zorder=zo)
            mo = mc_all & off & (cp == is_cp)
            if mo.any():
                ax.scatter(lon[mo], lat[mo], s=40, c=OTHER, marker="^",
                           edgecolors=ec, linewidths=0.8 if is_cp else 0.6, zorder=4)

    for c in order:
        if c in collapsed:
            continue
        col = color_map.get(c, OTHER)
        mc = (memb == c)
        cnt = int(mc.sum())
        # Plot free circles and copay diamonds
        m_free = mc & ~off & ~cp
        m_cop = mc & ~off & cp
        if m_free.any():
            ax.scatter(lon[m_free], lat[m_free], s=size[m_free], c=col, marker="o",
                       edgecolors="white", linewidths=0.85, zorder=2)
        if m_cop.any():
            ax.scatter(lon[m_cop], lat[m_cop], s=size[m_cop] * 0.72, c=col, marker="D",
                       edgecolors="#111111", linewidths=0.95, zorder=3.5)
        mo_free = mc & off & ~cp
        mo_cop = mc & off & cp
        if mo_free.any():
            ax.scatter(lon[mo_free], lat[mo_free], s=40, c=col, marker="^",
                       edgecolors="white", linewidths=0.6, zorder=3)
        if mo_cop.any():
            ax.scatter(lon[mo_cop], lat[mo_cop], s=42, c=col, marker="^",
                       edgecolors="#111111", linewidths=0.95, zorder=4)
        # Clean legend proxy handle (uniform circle in community color)
        ax.scatter([], [], s=40, c=col, marker="o", edgecolors="white", linewidths=0.8,
                   label=f"C{c} ({cnt})")

    if collapsed:
        ax.scatter([], [], s=40, c=OTHER, marker="o", edgecolors="white", linewidths=0.8,
                   label=f"small (<3): {len(collapsed)} grp ({n_sm})")

    if copay is not None:
        ax.scatter([], [], s=34, marker="D", facecolors="#d9d9d4", edgecolors="#111111",
                   linewidths=1.0, label=f"copay school ({int(cp.sum())})")
    if off.any():
        ax.scatter([], [], s=40, marker="^", facecolors="none", edgecolors="#1f1f1d",
                   linewidths=0.8, label=f"outside map, at edge ({int(off.sum())})")

    leg = ax.legend(title="community (schools)", fontsize=7, title_fontsize=7, frameon=False,
                    loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    for h in leg.legend_handles:
        h.set_sizes([36])
    ax.set_title(title, fontsize=9, color="#1f1f1d")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1 / np.cos(np.deg2rad(nodes.lat.mean())))
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=7, colors="#6b6b66")
    for s in ax.spines.values():
        s.set_color("#d6d5ce")


# ---------------------------------------------------------------- appended for stage 20
# (moved from old src/17_city_grade_topology.py, logic unchanged; also needed by the
# resolution sweep, stage 50)
def matrix_graph(M) -> ig.Graph:
    """Weighted igraph Graph from a dense symmetric school x school array (upper triangle,
    zero entries dropped; weight = M_ij). Vertex order = row order of M. Old step 17 graph()."""
    iu = np.triu_indices(len(M), 1)
    m = M[iu] > 0
    g = ig.Graph(n=len(M), edges=list(zip(iu[0][m], iu[1][m])))
    g.es["weight"] = M[iu][m].tolist()
    return g


def leiden(g: ig.Graph, gamma: float = 1.0, seeds=(0,), n_iterations: int = -1):
    """Leiden with the RB configuration objective at resolution gamma, one run per seed.
    Returns (best partition by quality, all partitions). Old step 17 leiden().
    At gamma = 1 the objective is weighted Newman modularity (same as run(.., "leiden")).
    n_iterations: leidenalg passes (-1 = until no change, the project default; KNOWN_ISSUES P14)."""
    parts = [leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition,
                                      weights="weight", resolution_parameter=gamma, seed=s,
                                      n_iterations=n_iterations)
             for s in seeds]
    best = max(parts, key=lambda p: p.quality())
    return best, parts
