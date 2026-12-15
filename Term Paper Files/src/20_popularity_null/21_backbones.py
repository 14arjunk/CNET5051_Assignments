"""Stage 20, step 21: communities on the backbones of each grade network.

Moved from old src/15_city_grade_pipeline.py, part "backbones" (run with --phi-norm 2z),
with old step 12's analysis (shared/backbones.py). Logic unchanged. For each grade
spec, a backbone keeps the edges that pass one test of step 20 (edge table in
data/processed/20_popularity_null/):

  bh      PRIMARY: one-tailed curveball shuffle test (2Z φ),   φ weights
          φ > 0 and Benjamini-Hochberg at FDR q = 0.05 per grade
          network (step 20's shuffle_pass_bh; Arjun, 2026-12-14,
          docs/migration_notes.md §0.4b item 1; KNOWN_ISSUES P2, P12)
  ttest1  Candia et al. (2019) t-test, one-tailed (replication;   φ weights
          the primary until 2026-12-14)
  both1   one-tailed t-test and shuffle test                    φ weights
  ttest   two-tailed t-test (old step 12)                      φ weights
  both    two-tailed t-test and shuffle test                   φ weights
  v1      shuffle test only, unadjusted (φ > 0, p <= 0.05)       φ weights
  v3      shuffle test on raw counts (any sign of φ)            raw-count weights

On each: Louvain and Leiden, 100 seeds (best Q, communities per seed, stability,
disconnected communities), Leiden vs components and vs raw Leiden (stage 10),
community summary and exact composition from data fields (shared.networks.school_flags).
Then the agreement (ARI) between raw Leiden and every backbone partition. (Old step 15's
spatial-null column belongs to stage 30.)

Inputs : data/processed/10_networks/<city>_<year>/<spec>_nodes.parquet (and every spec's,
           for the map window)
         data/processed/20_popularity_null/<city>_<year>/<spec>_edge_tests.parquet (step 20)
         outputs/10_networks/<city>_<year>/raw_membership_<CODE>_<year>.csv (raw Leiden)
Outputs: outputs/20_popularity_null/<city>_<year>/
           backbones_<CODE>_<year>.txt
           backbone_membership_<CODE>_<year>.csv   spec, rbd, nombre, raw_leiden, bh (primary),
                                                   ttest1, both1, ttest, both, v1, v3
                                                   (C1 = northernmost; empty = school
                                                   dropped by that backbone)
           fig_backbones_grades_<CODE>_<year>.png  primary backbone (bh), Leiden, per grade
                                                   (Esri tiles: needs contextily and internet)

Usage:  python src/20_popularity_null/21_backbones.py --city antofagasta --year 2024
"""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.backbones import analyse, ari, backbone_graph, draw  # noqa: E402
from shared.communities import composition, match_panel_colors  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import (FONT, add_title, basemap, fit_map_legends,  # noqa: E402
                            map_window, save)
from shared.networks import STAGE as NET_STAGE  # noqa: E402
from shared.networks import load_network, school_flags  # noqa: E402
from shared.paths import PROC_DATA, out_dir  # noqa: E402

# step 20's file names (its module name starts with a digit: load it by path)
_sp = importlib.util.spec_from_file_location("s20", Path(__file__).with_name("20_edge_tests.py"))
s20 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s20)
STAGE = s20.STAGE
PRIMARY = "bh"      # shuffle test + BH-FDR q = 0.05 (2026-12-14; was "ttest1")
PRIMARY_COL = "shuffle_pass_bh"   # its edge-table column (step 20)
PRIMARY_DESC = ("one-tailed curveball shuffle test on 2Z φ, φ > 0, "
                "Benjamini-Hochberg FDR q = 0.05 per grade network")
N_ITERATIONS = -1   # leidenalg passes per Leiden run: until no change (KNOWN_ISSUES P14)


def variants(e):
    """(key, label, mask, weight) for every backbone, primary first (old step 15, 2Z)."""
    return [("bh", "PRIMARY: shuffle test, BH-FDR q = 0.05", e[PRIMARY_COL], "phi"),
            ("ttest1", "Candia et al. 2019 t-test, one-tailed (replication)",
             e.ttest_pass_1tail, "phi"),
            ("both1", "BOTH (t-test one-tailed and shuffle)", e.both_pass_1tail, "phi"),
            # two-tailed t-test, the class repo's old step 12 (printed label without the step)
            ("ttest", "t-test backbone", e.ttest_pass, "phi"),
            ("both", "BOTH (t-test and shuffle)", e.both_pass, "phi"),
            ("v1", "V1 shuffle only (φ > 0, p <= 0.05)", e.shuffle_pass, "phi"),
            # V3 keeps edges whatever the sign of φ: weighted by raw counts (audit A1, 2026-12-13)
            ("v3", "V3 shuffle on raw counts (weights: raw counts)", e.V3, "count")]


def backbone_step(e, mask, nodes, raw_df, out, label, weight="phi"):
    """Communities on a backbone (edges where mask) with old step 12's analyse()."""
    out.append(f"\n  ---- {label}: {int(mask.sum())} edges ----")
    g = backbone_graph(e.assign(ttest_pass=mask), nodes, weight=weight)
    if g.ecount() == 0:
        out.append("  no edges kept")
        return None
    h, hn, memb = analyse(g, nodes, raw_df, out, n_iterations=N_ITERATIONS)
    return g, h, hn, memb


def grade(city, year, diryear, spec, raw_all, out):
    _, nodes = load_network(city, year, spec)
    e = pd.read_parquet(s20.edge_tests_path(city, year, spec))
    flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
    raw = raw_all[(raw_all.spec == spec) & (raw_all.algo == "leiden")].set_index("rbd").community
    assert set(raw.index) == set(nodes.rbd)
    raw_df = pd.DataFrame({"rbd": nodes.rbd, "community": raw.reindex(nodes.rbd).to_numpy()})
    out.append(f"[{spec}] {SPECS[spec]['label']}: {len(nodes)} schools, {len(e):,} edges; "
               f"raw Leiden (stage 10): {raw_df.community.nunique()} communities")
    # primary = BH on the one-tailed shuffle p over all len(e) edges; a subset of V1
    assert not (e[PRIMARY_COL] & ~e.shuffle_pass).any(), "BH edges must pass the shuffle test"
    n_bh, n_v1 = int(e[PRIMARY_COL].sum()), int(e.shuffle_pass.sum())
    floor = 1 / (s20.N_SHUFFLES + 1)
    p_max = e.p_shuffle[e[PRIMARY_COL]].max() if n_bh else np.nan
    out.append(f"  primary (BH, q = 0.05, m = {len(e):,} tests): {n_bh} edges = "
               f"{n_bh / n_v1:.1%} of V1's {n_v1}; largest kept p {p_max:.4f}; "
               f"{int((e.p_shuffle <= floor + 1e-12).sum())} edges at the p floor 1/"
               f"{s20.N_SHUFFLES + 1}")
    bb = {}
    for key, label, mask, weight in variants(e):
        r = backbone_step(e, mask, nodes, raw_df, out, label, weight)
        bb[key] = r
        if r is not None:
            composition(r[2], flags.set_index("rbd").reindex(r[2].rbd).reset_index(),
                        r[3], out, label)

    memb = nodes[["rbd", "nombre"]].assign(spec=spec, raw_leiden=raw_df.community.to_numpy())
    memb = memb[["spec", "rbd", "nombre", "raw_leiden"]]
    for col, r in bb.items():
        memb[col] = (pd.Series(r[3], index=r[2].rbd.to_numpy()).reindex(memb.rbd).to_numpy()
                     if r is not None else np.nan)
    cols = ["raw_leiden"] + list(bb)
    tab = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        for c2 in cols:
            if c1 == c2:
                tab.loc[c1, c2] = 1.0
                continue
            d = memb[[c1, c2]].dropna()
            tab.loc[c1, c2] = ari(d[c1], d[c2]) if len(d) > 1 else np.nan
    out.append("\n== agreement between partitions (ARI on schools present in both) ==")
    out.append(tab.round(3).to_string())
    out.append("  communities per partition: "
               + ", ".join(f"{c} {memb[c].nunique()}" for c in cols) + "\n")
    return nodes, bb, memb


def _rebuild_legends(axes, ncol):
    for ax in axes:
        if not ax.get_legend_handles_labels()[0]:
            continue
        leg = ax.legend(title="community (schools)", fontsize=7, title_fontsize=7, frameon=False,
                        loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=ncol)
        for hd in leg.legend_handles:
            if hasattr(hd, "set_sizes"):
                hd.set_sizes([36])


def plot_backbones(city: str, year: int, diryear: int, res: dict, od: Path, ft: str) -> None:
    """Render primary backbone community maps across grades with unified titles,
    collision-free legends, stabilized largest-to-smallest colors, and copay diamonds."""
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

    panels = []
    for spec in GRADES:
        nodes, r, _ = res[spec]
        if r is None:
            panels.append((np.array([], dtype=int), np.array([], dtype=int)))
        else:
            _, _, hn, memb = r
            panels.append((hn.rbd.to_numpy(), memb))
    cmaps, collapsed_sets = match_panel_colors(panels)

    rc = {"font.family": FONT, "font.size": 8}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols + 0.8, 8.2 * nrows),
                                 sharex=True, sharey=True, squeeze=False)
        for ax in axes.flat[len(GRADES):]:
            ax.set_visible(False)
        axes_use = list(axes.flat[:len(GRADES)])
        for ax, spec, cmap, coll in zip(axes_use, GRADES, cmaps, collapsed_sets):
            nodes, r, copay = res[spec]
            title = SPECS[spec].get("short", SPECS[spec]["label"])
            if r is None:
                ax.set_title(f"{title}: no edge kept", fontsize=9, color="#1f1f1d")
                ax.set_xlim(*window[0])
                ax.set_ylim(*window[1])
                continue
            g, h, hn, memb = r
            draw(ax, nodes, h, hn, memb,
                 f"{title}: Leiden on the backbone\n({h.ecount()} edges, {len(set(memb))} "
                 f"communities)", window, copay=copay, color_map=cmap, collapsed=coll)
        for ax in axes_use:
            basemap(ax)
        for ax in axes_use[::ncols]:
            ax.set_ylabel("latitude", fontsize=8, color="#6b6b66")
        fig.subplots_adjust(left=0.7 / fig.get_size_inches()[0], right=0.99, top=0.93,
                            bottom=0.07, wspace=0.08, hspace=0.30)
        fit_map_legends(fig, axes_use, nrows, ncols, _rebuild_legends, gap_in=0.32)
        add_title(
            fig,
            f"{CITIES[city]['label']}, SAE {year}: communities on the primary backbone "
            "(φ > 0, Z = Σ M_i, one-tailed shuffle test, BH-FDR q = 0.05)",
            "Colors ordered largest-to-smallest and matched across grades (C1 = northernmost in CSV); "
            "diamond (dark border) = copay, hollow = dropped; gray lines = kept edges",
        )
        save(fig, od / f"fig_backbones_grades_{ft}.png", dpi=200)
        plt.close(fig)


def load_saved_backbones(city: str, year: int, diryear: int, od: Path, ft: str) -> dict:
    """Reconstruct primary backbone graphs and saved memberships for --plots-only."""
    bm = pd.read_csv(od / f"backbone_membership_{ft}.csv")
    res = {}
    for spec in GRADES:
        _, nodes = load_network(city, year, spec)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        copay = (flags.copay == 1).to_numpy()
        e = pd.read_parquet(s20.edge_tests_path(city, year, spec))
        g = backbone_graph(e.assign(ttest_pass=e[PRIMARY_COL]), nodes, weight="phi")
        if g.ecount() == 0:
            res[spec] = (nodes, None, copay)
            continue
        keep = [v.index for v in g.vs if v.degree() > 0]
        h = g.induced_subgraph(keep)
        hn = nodes.iloc[keep].reset_index(drop=True)
        ms = bm[bm.spec == spec].set_index("rbd")[PRIMARY].reindex(hn.rbd).to_numpy()
        assert pd.notna(ms).all(), f"{city} {spec}: missing saved {PRIMARY} membership"
        res[spec] = (nodes, (g, h, hn, ms.astype(int)), copay)
    return res


def main(city: str, year: int, diryear: int, plots_only: bool = False) -> None:
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    if plots_only:
        res = load_saved_backbones(city, year, diryear, od, ft)
        plot_backbones(city, year, diryear, res, od, ft)
        print(f"wrote {od}/fig_backbones_grades_{ft}.png (--plots-only)")
        return

    raw_all = pd.read_csv(out_dir(NET_STAGE, tag) / f"raw_membership_{ft}.csv")
    out = [f"{CITIES[city]['label']}, SAE {year}: communities on the backbones of the grade "
           "networks (φ 2Z; t-test and shuffle tests from step 20)",
           f"PRIMARY backbone (since 2026-12-14): {PRIMARY_DESC} (column `{PRIMARY}`). "
           "The one-tailed t-test backbone (`ttest1`, primary before) is kept as the "
           "Candia et al. 2019 replication; V1 = shuffle test unadjusted.", ""]
    res, members = {}, []
    for spec in GRADES:
        nodes, bb, memb = grade(city, year, diryear, spec, raw_all, out)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        res[spec] = (nodes, bb[PRIMARY], (flags.copay == 1).to_numpy())
        members.append(memb)
    pd.concat(members).to_csv(od / f"backbone_membership_{ft}.csv", index=False)
    text = "\n".join(out)
    (od / f"backbones_{ft}.txt").write_text(text + "\n")
    print(text)

    plot_backbones(city, year, diryear, res, od, ft)
    print(f"wrote {od}/{{backbones, backbone_membership, fig_backbones_grades}}_{ft}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.plots_only)
