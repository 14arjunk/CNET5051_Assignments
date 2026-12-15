"""Stage 10, step 11: raw markets. Louvain and Leiden on each raw network (no filter).

For every spec: 100 seeds per algorithm; best-Q partition (weighted Newman
modularity, recomputed by hand as a check on igraph); number of communities across
seeds; stability (mean pairwise ARI); Louvain vs Leiden agreement; per-community
summary (IVE, priority share of listings) and exact composition from data fields
(dependency, copay offer, SEP free status, TP in 3° medio). Also pooled vs
pooled_cortes: does keeping the system-added continuity rows change the markets?

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
Outputs: outputs/10_networks/<city>_<year>/   (CODE = three-letter city code, shared/config.py)
           raw_markets_<CODE>_<year>.txt
           raw_membership_<CODE>_<year>.csv   spec, algo, rbd, nombre, community (C1 = northernmost),
                                              ive, prio_share
           fig_raw_markets_{pooled,grades}_<CODE>_<year>.png   (Leiden best partitions,
           on Esri basemap tiles: needs contextily and an internet connection)

Usage:  python src/10_networks/11_raw_markets.py --city antofagasta --year 2024
"""

import argparse
import math
import sys
import textwrap
from pathlib import Path

import igraph as ig
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.communities import (analyse, composition, describe, draw,  # noqa: E402
                                match_panel_colors)
from shared.config import CITIES, GRADES, POOLED, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import (FONT, add_title, basemap, fit_map_legends,  # noqa: E402
                            map_window, save)
from shared.networks import STAGE, load_graph, load_network, school_flags  # noqa: E402
from shared.paths import PROC_DATA, out_dir  # noqa: E402

ARI = dict(method="adjusted_rand")
N_ITERATIONS = -1   # leidenalg passes per Leiden run: until no change (KNOWN_ISSUES P14)


def _add_title_wrapped(fig, title, sub):
    """add_title with the subtitle wrapped to the figure width (local, so add_title stays as is)."""
    base = mpl.rcParams["font.size"]
    w, h = fig.get_size_inches()
    width = max(40, int(w * 72 / (0.5 * 1.15 * base)))   # ~0.5 em per character
    lines = textwrap.wrap(sub, width)
    add_title(fig, title, "\n".join(lines))
    # add_title lifts the title by one subtitle line; lift it by the extra wrapped lines too
    if len(lines) > 1:
        t = fig.texts[-1]
        t.set_y(t.get_position()[1] + (len(lines) - 1) * 1.2 * 1.15 * base / 72 / h)


def _rebuild_legends(axes, ncol):
    for ax in axes:
        leg = ax.legend(title="community (schools)", fontsize=7, title_fontsize=7, frameon=False,
                        loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=ncol)
        for h in leg.legend_handles:
            if hasattr(h, "set_sizes"):
                h.set_sizes([36])


def plot_raw_markets(city: str, year: int, diryear: int, leiden: dict, od: Path, ft: str) -> None:
    """Render pooled and grades raw-market maps with unified styling, matched colors, and
    standardized copay diamond+dark-border encoding."""
    alln = pd.concat([leiden[s][0] for s in SPECS]).drop_duplicates("rbd")
    rural = (pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet")
             .set_index("rbd").rural.reindex(alln.rbd))
    window = map_window(alln.lat, alln.lon, CITIES[city].get("window"),
                        core=(rural == 0).to_numpy())
    (x0, x1), (y0, y1) = window
    shape = (x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)) / (y1 - y0)
    pw = float(np.clip(6 * shape, 2.5, 9))
    rc = {"font.family": FONT, "font.size": 8}
    with mpl.rc_context(rc):
        for name, specs in [("pooled", POOLED), ("grades", GRADES)]:
            nrows = 1 if pw * len(specs) <= 24 else 2
            ncols = math.ceil(len(specs) / nrows)
            fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols + 0.8, 8.2 * nrows),
                                     sharex=True, sharey=True, squeeze=False)
            for ax in axes.flat[len(specs):]:
                ax.set_visible(False)
            axes_use = list(axes.flat[:len(specs)])
            cmaps, collapsed_sets = match_panel_colors(
                [(leiden[s][0].rbd.to_numpy(), leiden[s][1]) for s in specs])
            for ax, spec, cmap, coll in zip(axes_use, specs, cmaps, collapsed_sets):
                nodes, memb, agree, copay = leiden[spec]
                title = SPECS[spec].get("short", SPECS[spec]["label"])
                draw(ax, nodes, memb, f"{title}: Leiden\n(Louvain ARI {agree:.2f})", window,
                     copay=copay, color_map=cmap, collapsed=coll)
            for ax in axes_use:
                basemap(ax)
            for ax in axes_use[::ncols]:
                ax.set_ylabel("latitude", fontsize=8, color="#6b6b66")
            fig.subplots_adjust(left=0.7 / fig.get_size_inches()[0], right=0.99, top=0.93,
                                bottom=0.07, wspace=0.08, hspace=0.30)
            fit_map_legends(fig, axes_use, nrows, ncols, _rebuild_legends, gap_in=0.32)
            _add_title_wrapped(
                fig,
                f"{CITIES[city]['label']}, SAE {year}: raw markets (Leiden, raw co-application weights)",
                "Colors ordered largest-to-smallest and matched across panels (C1 = northernmost in CSV). "
                "Diamond (dark border) = copay school, circle = free, size = listings.",
            )
            save(fig, od / f"fig_raw_markets_{name}_{ft}.png", dpi=200)
            plt.close(fig)


def load_saved_leiden(city: str, year: int, diryear: int, od: Path, ft: str) -> dict:
    """Load saved raw_membership_<ft>.csv + node tables for --plots-only."""
    mem = pd.read_csv(od / f"raw_membership_{ft}.csv")
    leiden = {}
    for spec in SPECS:
        _, nodes = load_network(city, year, spec)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        m_lei = mem[(mem.spec == spec) & (mem.algo == "leiden")].set_index("rbd").community.reindex(nodes.rbd).to_numpy()
        m_lou = mem[(mem.spec == spec) & (mem.algo == "louvain")].set_index("rbd").community.reindex(nodes.rbd).to_numpy()
        agree = ig.compare_communities([int(x) for x in m_lou], [int(x) for x in m_lei], **ARI)
        leiden[spec] = (nodes, m_lei.astype(int), agree, (flags.copay == 1).to_numpy())
    return leiden


def main(city: str, year: int, diryear: int, plots_only: bool = False) -> None:
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    if plots_only:
        leiden = load_saved_leiden(city, year, diryear, od, ft)
        plot_raw_markets(city, year, diryear, leiden, od, ft)
        print(f"wrote {od}/fig_raw_markets_{{pooled,grades}}_{ft}.png (--plots-only)")
        return

    out, members, leiden = [], [], {}
    for spec, cfg in SPECS.items():
        g, nodes = load_graph(city, year, spec)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        out.append(f"[{spec}] {cfg['label']}: {g.vcount()} schools, {g.ecount()} edges, "
                   f"total weight {sum(g.es['weight']):,.0f}")
        best = {}
        for algo in ["louvain", "leiden"]:
            best[algo] = analyse(g, nodes, algo, out, n_iterations=N_ITERATIONS)
            out.append(f"    communities north->south ({algo}, best partition):")
            describe(nodes, best[algo], out)
            members.append(pd.DataFrame({"spec": spec, "algo": algo, "rbd": nodes.rbd,
                                         "nombre": nodes.nombre, "community": best[algo],
                                         "ive": nodes.ive,
                                         "prio_share": nodes.n_prio / nodes.popularity}))
        composition(nodes, flags, best["leiden"], out, "raw Leiden")
        agree = ig.compare_communities(list(best["louvain"]), list(best["leiden"]), **ARI)
        out.append(f"  Louvain vs Leiden (best partitions): ARI {agree:.3f}\n")
        leiden[spec] = (nodes, best["leiden"], agree, (flags.copay == 1).to_numpy())

    mem = pd.concat(members)
    lei = mem[mem.algo == "leiden"].pivot(index="rbd", columns="spec", values="community")
    both = lei[["pooled", "pooled_cortes"]].dropna().astype(int)
    out.append(f"pooled vs pooled_cortes (continuity rows dropped vs kept), Leiden best "
               f"partitions on {len(both)} shared schools: ARI "
               f"{ig.compare_communities(list(both.pooled), list(both.pooled_cortes), **ARI):.3f}")
    out.append("  crosstab (rows = pooled, cols = pooled_cortes):\n"
               + pd.crosstab(both.pooled, both.pooled_cortes).to_string())

    plot_raw_markets(city, year, diryear, leiden, od, ft)

    mem.to_csv(od / f"raw_membership_{ft}.csv", index=False)
    text = "\n".join(out)
    (od / f"raw_markets_{ft}.txt").write_text(text + "\n")
    print(text)
    print(f"wrote {od}/{{raw_markets, raw_membership, fig_raw_markets_*}}_{ft}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.plots_only)
