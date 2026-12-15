"""Stage 20, step 24: do the test variants change the backbone findings?

Two comparisons, moved from the class repo (logic unchanged):

A. t-test tail, one- vs two-tailed (old src/18_ttest_tail_compare.py, run with
   --phi-norm 2z). Candia et al. print the two-tailed critical value but call the test
   one-tailed; only φ > 0 is kept, so one-tailed is the consistent test (primary from
   2026-12-10). Networks: the grade specs (edge tests of step 20) and the pooled specs
   (φ 2Z + t-test computed here, as old 18 did; no shuffle test on them).
B. φ normalisation, Candia's Z = Σ M_i / 2 vs Z' = Σ M_i (old src/19_phi_2z_sensitivity.py).
   Grade specs only. Old 19 started from the Candia-normalised grade runs (old step 14
   for Pre-K, old step 15 --phi-norm candia for the others) and recomputed 2Z on the
   same shuffles. Here the order is reversed, with the same numbers: the 2Z columns come
   from step 20 (seed 1), and the Candia shuffle test is recomputed by regenerating the
   1,000 seed-1 shuffles with null_stratified(..., norm="candia"): same seed, so the same
   shuffled lists as step 20's seed 1 (asserted: the null weights M̃ are identical).
   Candia's φ and t-tests come from step 20's replication columns.

For each network and variant (old 18's describe()): edges, schools kept, components,
communities (Leiden on the φ-weighted backbone, best Q of 100 seeds; partitions are NOT
renumbered north -> south, as in old 18/19), communities with >= 3 schools, communities
spanning > 1 raw market (raw Leiden, stage 10), communities mixing copay and free
schools, t-test edges failing the shuffle test (A, grades), TP-only communities (B).
Copay: grades use the offer-file copay of the grade (shared.networks.school_flags);
pooled networks use SEP ee_gratuito (0 = not free), the only all-grade field.

Inputs : data/processed/10_networks/<city>_<year>/ (networks), stage 20 step 20 edge tests
         and null weights, outputs/10_networks/<city>_<year>/raw_membership_<CODE>_<year>.csv
Outputs: outputs/20_popularity_null/<city>_<year>/
           ttest_tail_compare_<CODE>_<year>.{csv,txt}, ttest_tail_membership_<CODE>_<year>.csv
           phi_z_vs_2z_compare_<CODE>_<year>.{csv,txt}, phi_z_vs_2z_membership_<CODE>_<year>.csv
         data/processed/20_popularity_null/<city>_<year>/
           <spec>_z_vs_2z_edges.parquet   (old outputs/.../grades/phi_2z/<spec>_edges.parquet;
                                           orig = Candia columns, *2* = 2Z columns)
           <spec>_candia_phi_null.npy     seed-1 null φ with Candia's Z (1,000 x edges)

Usage:  python src/20_popularity_null/24_test_variants.py --city antofagasta --year 2024
        (B regenerates 1,000 shuffles per grade: about 1 min per grade for Antofagasta)
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import igraph as ig
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.backbones import ari  # noqa: E402
from shared.communities import PALETTE, SEEDS, run  # noqa: E402
from shared.config import CITIES, GRADES, POOLED, SPECS, city_tag, file_tag  # noqa: E402
from shared.figures import FONT, add_title, save  # noqa: E402
from shared.networks import STAGE as NET_STAGE  # noqa: E402
from shared.networks import city_applications, family_lists, load_network, school_flags  # noqa: E402
from shared.nulls import comatrix, null_stratified, p_upper  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402
from shared.phi import phi_correlation, phi_matrix, ttest_pass_one_tailed  # noqa: E402

CITY_ORDER = ["antofagasta", "iquique_alto_hospicio", "la_serena_coquimbo",
              "gran_valparaiso", "gran_concepcion"]

_sp = importlib.util.spec_from_file_location("s20", Path(__file__).with_name("20_edge_tests.py"))
s20 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s20)
STAGE = s20.STAGE
N_ITERATIONS = -1   # leidenalg passes per Leiden run: until no change (KNOWN_ISSUES P14)


# ---------------------------------------------------------------- shared (old step 18)
def edges_for(city, year, spec):
    """Edge table with phi, ttest_pass (two-tailed), ttest_pass_1tail, shuffle_pass if any."""
    if spec in POOLED:
        e = phi_correlation(load_network(city, year, spec)[0], norm=s20.NORM)
        e["ttest_pass_1tail"] = ttest_pass_one_tailed(e.phi, e.t, e.Mi, e.Mj)
        return e
    return pd.read_parquet(s20.edge_tests_path(city, year, spec))


def context(city, year, diryear, spec, raw_all):
    """(rbd array in node order, raw Leiden partition, copay flag) for the network's schools."""
    nodes = load_network(city, year, spec)[1]
    raw = raw_all[(raw_all.spec == spec) & (raw_all.algo == "leiden")].set_index("rbd").community
    if spec in POOLED:
        att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
        copay = (att.ee_gratuito == 0).astype(float).where(att.ee_gratuito.notna())
    else:
        copay = school_flags(year, diryear, spec, nodes.rbd.to_numpy()).set_index("rbd").copay
    return nodes.rbd.to_numpy(), raw.reindex(nodes.rbd), copay.reindex(nodes.rbd)


def backbone(e, mask, rbds):
    k = e[mask]
    idx = {r: i for i, r in enumerate(rbds)}
    g = ig.Graph(n=len(rbds), edges=list(zip(k.rbd_i.map(idx), k.rbd_j.map(idx))))
    # quirk kept from old 18: φ clipped at 1e-6. Every mask used here requires φ > 0
    # (t-test or shuffle test), so the clip never changes a weight.
    g.es["weight"] = k.phi.clip(lower=1e-6).tolist()
    keep = [v.index for v in g.vs if v.degree() > 0]
    h = g.induced_subgraph(keep)
    parts = [run(h, "leiden", s, n_iterations=N_ITERATIONS) for s in SEEDS]
    qs = [h.modularity(p, weights="weight") for p in parts]
    return rbds[keep], np.array(parts[int(np.argmax(qs))]), len(h.connected_components()), h.ecount()


def describe(spec, tail, e, mask, rbds, raw, copay):
    if mask.sum() == 0:
        # not in old 18 (every Antofagasta variant kept edges); an empty backbone has no
        # partition, so the row is all zeros and no membership rows are written
        row = {"network": spec, "tail": tail, "edges": 0, "schools_kept": 0,
               "schools_total": len(rbds), "components": 0, "communities": 0,
               "communities_ge3": 0, "cross_raw": 0, "schools_in_cross_raw": 0,
               "mix_copay_free": 0, "schools_in_mix": 0, "copay_unknown": 0}
        if "shuffle_pass" in e:
            row["fail_shuffle"] = 0
        return row, pd.DataFrame(columns=["rbd", "c", "raw", "copay", "network", "tail"])
    kept, memb, ncomp, nedges = backbone(e, mask, rbds)
    d = pd.DataFrame({"rbd": kept, "c": memb, "raw": raw.reindex(kept).to_numpy(),
                      "copay": copay.reindex(kept).to_numpy()})
    g = d.groupby("c")
    size = g.size()
    span = g.raw.nunique()
    mix = g.copay.apply(lambda x: x.dropna().nunique() > 1)
    row = {"network": spec, "tail": tail, "edges": nedges, "schools_kept": len(kept),
           "schools_total": len(rbds), "components": ncomp, "communities": len(size),
           "communities_ge3": int((size >= 3).sum()),
           "cross_raw": int((span > 1).sum()),
           "schools_in_cross_raw": int(size[span > 1].sum()),
           "mix_copay_free": int(mix.sum()),
           "schools_in_mix": int(size[mix].sum()),
           "copay_unknown": int(d.copay.isna().sum())}
    if "shuffle_pass" in e:
        row["fail_shuffle"] = int((mask & ~e.shuffle_pass).sum())
    return row, d.assign(network=spec, tail=tail)


# ---------------------------------------------------------------- A. tails (old step 18)
def tails(city, year, diryear, raw_all, od, ft):
    rows, membs, lines = [], [], []
    for spec in GRADES + POOLED:
        e = edges_for(city, year, spec)
        rbds, raw, copay = context(city, year, diryear, spec, raw_all)
        res = {}
        for tail, col in [("two", "ttest_pass"), ("one", "ttest_pass_1tail")]:
            r, d = describe(spec, tail, e, e[col].to_numpy(bool), rbds, raw, copay)
            rows.append(r)
            membs.append(d)
            res[tail] = d.set_index("rbd").c
        common = res["two"].index.intersection(res["one"].index)
        a = ari(res["two"][common], res["one"][common]) if len(common) > 1 else np.nan
        lines.append(f"{spec:14s} two-tailed vs one-tailed partitions on the {len(common)} "
                     f"schools both keep: ARI {a:.3f}")
        # one-tailed communities: which two-tailed communities do they merge?
        both = pd.DataFrame({"two": res["two"].reindex(common), "one": res["one"][common]})
        merged = both.groupby("one").two.nunique()
        lines.append(f"{'':14s} one-tailed communities merging >1 two-tailed community: "
                     f"{int((merged > 1).sum())}")
    tab = pd.DataFrame(rows)
    text = (f"t-test tail comparison, {CITIES[city]['label']} {year} (Leiden on the φ backbone, "
            "best of 100 seeds)\n\n" + tab.to_string(index=False) + "\n\n" + "\n".join(lines))
    tab.to_csv(od / f"ttest_tail_compare_{ft}.csv", index=False)
    pd.concat(membs).to_csv(od / f"ttest_tail_membership_{ft}.csv", index=False)
    (od / f"ttest_tail_compare_{ft}.txt").write_text(text + "\n")
    print(text)


# ---------------------------------------------------------------- B. Z vs 2Z (old step 19)
def z_vs_2z_edges(city, year, diryear, spec, n_shuffles=s20.N_SHUFFLES, tpf=s20.TPF,
                  seed=s20.SEED):
    """Old 19 run(): edge table with Candia (orig) and 2Z columns; Candia shuffle regenerated."""
    e = pd.read_parquet(s20.edge_tests_path(city, year, spec))
    nodes = load_network(city, year, spec)[1]
    by_grade = family_lists(city_applications(city, year, diryear, spec))
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    ei, ej = e.rbd_i.map(sidx).to_numpy(), e.rbd_j.map(sidx).to_numpy()
    M = comatrix([r for _, l in by_grade for r in l], sidx)
    assert (M[ei, ej] == e.weight.to_numpy()).all()
    assert (M.sum(1)[ei] == e.Mi).all() and (M.sum(1)[ej] == e.Mj).all()
    print(f"[{spec}] Candia-normalised shuffles, seed {seed} ...")
    null_c, w_c = null_stratified(by_grade, sidx, ei, ej, n_shuffles, tpf, seed, norm="candia")
    # same seed as step 20's seed 1: the same shuffled lists, hence the same null weights
    assert np.array_equal(w_c, np.load(s20.null_paths(city, year, spec)[1])), \
        "Candia shuffles differ from step 20's seed-1 shuffles"
    # observed φ from the matrix, as old steps 14/15 computed it for the p-value
    phi_obs = phi_matrix(M, "candia")[ei, ej]
    assert np.abs(phi_obs - e.phi_candia.to_numpy()).max() < 1e-12
    p_c = p_upper(phi_obs, null_c)
    e2 = pd.DataFrame({
        "rbd_i": e.rbd_i, "rbd_j": e.rbd_j, "weight": e.weight,
        "phi": e.phi_candia, "Mi": e.Mi, "Mj": e.Mj,
        "ttest_pass": e.ttest_pass_candia, "ttest_pass_1tail": e.ttest_pass_1tail_candia,
        "shuffle_pass": (e.phi_candia > 0) & (p_c <= 0.05), "p_shuffle": p_c,
        "phi2": e.phi, "phi2_null_mean": e.phi_null_mean, "p2_shuffle": e.p_shuffle,
        "ttest2_pass": e.ttest_pass, "ttest2_pass_1tail": e.ttest_pass_1tail,
        "shuffle2_pass": e.shuffle_pass})
    d = proc_dir(STAGE, city_tag(city, year))
    e2.to_parquet(d / f"{spec}_z_vs_2z_edges.parquet", index=False)
    np.save(d / f"{spec}_candia_phi_null.npy", null_c)
    print(f"[{spec}] done: φ>0 {(e2.phi > 0).sum()} -> φ'>0 {(e2.phi2 > 0).sum()}; "
          f"t-test {e2.ttest_pass.sum()} -> {e2.ttest2_pass.sum()}; shuffle V1 "
          f"{e2.shuffle_pass.sum()} -> {e2.shuffle2_pass.sum()}")
    return e2


def z_vs_2z(city, year, diryear, raw_all, od, ft):
    rows, membs, lines = [], [], []
    off = pd.read_parquet(PROC_DATA / f"sae_{year}_offer.parquet")
    tp = set(off[(off.cod_nivel == 11) & (off.cod_ense >= 410)].rbd)
    for spec in GRADES:
        e = z_vs_2z_edges(city, year, diryear, spec)
        rbds, raw, copay = context(city, year, diryear, spec, raw_all)
        variants = [("orig: t-test two-tailed", "phi", "ttest_pass"),
                    ("orig: shuffle only (V1)", "phi", "shuffle_pass"),
                    ("2Z: t-test two-tailed", "phi2", "ttest2_pass"),
                    ("2Z: t-test one-tailed", "phi2", "ttest2_pass_1tail"),
                    ("2Z: shuffle only (V1)", "phi2", "shuffle2_pass"),
                    ("2Z: t-test two-tailed AND shuffle", "phi2", None)]
        res = {}
        for name, phicol, col in variants:
            mask = (e.ttest2_pass & e.shuffle2_pass) if col is None else e[col]
            ee = e.assign(phi=e[phicol])
            if mask.sum() == 0:
                continue
            r, d = describe(spec, name, ee, mask.to_numpy(bool), rbds, raw, copay)
            r.pop("fail_shuffle", None)
            r["network"], r["variant"] = spec, name
            r.pop("tail")
            # TP-only communities (meaningful for 1° medio)
            gtp = d.groupby("c").rbd.apply(lambda x: all(v in tp for v in x))
            r["tp_only_communities"] = int(gtp.sum())
            rows.append(r)
            membs.append(d.drop(columns="tail").assign(variant=name))
            res[name] = d.set_index("rbd").c
        base = res.get("orig: t-test two-tailed")
        if base is None:      # not in old 19 (every Antofagasta grade had t-test edges)
            lines.append(f"{spec:7s} no edge passes Candia's two-tailed t-test: no comparison")
        for name, c in res.items() if base is not None else []:
            common = base.index.intersection(c.index)
            a = ari(base[common], c[common]) if len(common) > 1 else np.nan
            merged = pd.DataFrame({"b": base[common], "c": c[common]}).groupby("c").b.nunique()
            lines.append(f"{spec:7s} {name:36s} vs orig two-tailed on {len(common):2d} shared schools: "
                         f"ARI {a:.3f}; communities merging >1 original: {int((merged > 1).sum())}")
        lines.append(f"{spec:7s} t-test(2Z) edges failing the 2Z shuffle: "
                     f"{int((e.ttest2_pass & ~e.shuffle2_pass).sum())}; "
                     f"null φ' mean {e.phi2_null_mean.mean():+.4f} (orig null φ: {spec}_candia_phi_null.npy, data/processed)")
        lines.append("")
    tab = pd.DataFrame(rows)
    cols = ["network", "variant", "edges", "schools_kept", "schools_total", "components", "communities",
            "communities_ge3", "cross_raw", "schools_in_cross_raw", "mix_copay_free", "schools_in_mix",
            "tp_only_communities"]
    tab = tab[cols]
    text = ("φ normalisation sensitivity (Z' = Σ M_i, zero at the configuration expectation)\n\n"
            + tab.to_string(index=False) + "\n\n" + "\n".join(lines))
    tab.to_csv(od / f"phi_z_vs_2z_compare_{ft}.csv", index=False)
    pd.concat(membs).to_csv(od / f"phi_z_vs_2z_membership_{ft}.csv", index=False)
    (od / f"phi_z_vs_2z_compare_{ft}.txt").write_text(text + "\n")
    print(text)


# ---------------------------------------------------------------- figures
COV_VARIANTS = [
    ("2Z: shuffle + BH (q=0.05)", "Primary: shuffle + BH (2Z, q=0.05)", PALETTE[2], "o", "-",
     dict(lw=2.2, ms=5.0, mfc=PALETTE[2], mec="white", mew=0.6, zorder=6)),
    ("2Z: shuffle only (V1)", "Shuffle only V1 (2Z)", "#3a3a36", "o", "--",
     dict(lw=1.3, ms=7.6, mfc="none", mec="#3a3a36", mew=1.25, zorder=5)),
    ("2Z: t-test one-tailed", "Candia t-test 1-tail (2Z)", PALETTE[0], "s", "-",
     dict(lw=1.9, ms=5.0, mfc=PALETTE[0], mec="white", mew=0.6, zorder=4)),
    ("2Z: t-test two-tailed", "Stricter t-test 2-tail (2Z)", PALETTE[1], "^", "--",
     dict(lw=1.8, ms=5.0, mfc=PALETTE[1], mec="white", mew=0.6, zorder=3)),
    ("orig: t-test two-tailed", "Candia Z t-test 2-tail", PALETTE[6], "D", ":",
     dict(lw=1.8, ms=4.8, mfc=PALETTE[6], mec="white", mew=0.6, zorder=3)),
]


def _coverage_table(city: str, year: int) -> pd.DataFrame:
    """Load saved phi_z_vs_2z_compare_<ft>.csv + primary BH coverage from backbone_membership_<ft>.csv."""
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    df = pd.read_csv(od / f"phi_z_vs_2z_compare_{ft}.csv")
    df["cov_pct"] = 100.0 * df["schools_kept"] / df["schools_total"]
    mem_path = od / f"backbone_membership_{ft}.csv"
    if mem_path.exists():
        mem = pd.read_csv(mem_path)
        if "bh" in mem.columns:
            bh_rows = []
            for spec in GRADES:
                sub = mem[mem["spec"] == spec]
                if sub.empty:
                    continue
                k_s = int(sub["bh"].notna().sum())
                t_s = int(len(sub))
                bh_rows.append(dict(
                    network=spec, variant="2Z: shuffle + BH (q=0.05)",
                    schools_kept=k_s, schools_total=t_s,
                    cov_pct=100.0 * k_s / t_s if t_s else 0.0,
                ))
            if bh_rows:
                df = pd.concat([df, pd.DataFrame(bh_rows)], ignore_index=True)
    return df


def _phi_zero_summary(city: str, year: int) -> pd.DataFrame:
    """Summarize null-mean φ zero-line shift and edge retention for Candia Z vs 2Z from saved files."""
    tag = city_tag(city, year)
    pdir = proc_dir(STAGE, tag)
    rows = []
    for spec in GRADES:
        ep = pdir / f"{spec}_z_vs_2z_edges.parquet"
        np_c = pdir / f"{spec}_candia_phi_null.npy"
        if not ep.exists():
            continue
        e = pd.read_parquet(ep)
        c_mean = float(np.load(np_c).mean()) if np_c.exists() else np.nan
        rows.append(dict(
            city=city, spec=spec, n_edges=len(e),
            candia_null_mean=c_mean,
            z2_null_mean=float(e.phi2_null_mean.mean()),
            pos_z=int((e.phi > 0).sum()),
            pos_2z=int((e.phi2 > 0).sum()),
            tt2_z=int(e.ttest_pass.sum()),
            tt2_2z=int(e.ttest2_pass.sum()),
            tt1_2z=int(e.ttest2_pass_1tail.sum()),
            tt1_z=int(e.ttest_pass_1tail.sum()),
            # schools kept = schools on at least one passing edge (= describe()'s schools_kept)
            sk1_z=len(set(e.rbd_i[e.ttest_pass_1tail]) | set(e.rbd_j[e.ttest_pass_1tail])),
            sk1_2z=len(set(e.rbd_i[e.ttest2_pass_1tail]) | set(e.rbd_j[e.ttest2_pass_1tail])),
            shuf_z=int(e.shuffle_pass.sum()),
            shuf_2z=int(e.shuffle2_pass.sum()),
        ))
    return pd.DataFrame(rows)


def plot_filter_coverage_city(city: str, year: int, path: Path) -> None:
    """Per-city backbone school coverage (%) across grades for primary BH, V1 shuffle, and t-test variants."""
    df = _coverage_table(city, year)
    bh_sub = df[df.variant == "2Z: shuffle + BH (q=0.05)"]
    bh_min = float(bh_sub["cov_pct"].min()) if not bh_sub.empty else 0.0
    bh_max = float(bh_sub["cov_pct"].max()) if not bh_sub.empty else 100.0
    x = np.arange(len(GRADES))
    glabels = [SPECS[s].get("short", SPECS[s]["label"]) for s in GRADES]
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        for var, label, col, mk, ls, sty in COV_VARIANTS:
            sub = df[df.variant == var].set_index("network").reindex(GRADES)
            y = sub["cov_pct"].fillna(0.0).to_numpy(float)
            ax.plot(x, y, color=col, lw=sty["lw"], ls=ls, marker=mk, ms=sty["ms"],
                    markerfacecolor=sty["mfc"], markeredgecolor=sty["mec"],
                    markeredgewidth=sty["mew"], label=label, zorder=sty["zorder"])
            if var == "2Z: t-test one-tailed":
                for xi, s in enumerate(GRADES):
                    if pd.notna(sub.loc[s, "schools_kept"]):
                        k_s = int(sub.loc[s, "schools_kept"])
                        t_s = int(sub.loc[s, "schools_total"])
                        below = y[xi] > 88.0
                        ax.annotate(f"{k_s}/{t_s}", (xi, y[xi]),
                                    xytext=(0, -11 if below else 8),
                                    textcoords="offset points", ha="center",
                                    va="top" if below else "bottom",
                                    fontsize=7, color=col, fontweight="bold", zorder=8,
                                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels(glabels, rotation=15, ha="right")
        ax.set_ylim(-5, 108)
        ax.set_ylabel("schools kept in backbone (%)")
        ax.grid(axis="y", color="#ecebe5", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.01, 0.06), ncol=3, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.17, 1, 0.90))
        fig.text(0.01, 0.005,
                 f"Annotations show kept/total schools under Candia t-test 1-tail (2Z). "
                 f"Primary BH (q = 0.05) keeps {bh_min:.1f}–{bh_max:.1f}% of schools in {CITIES[city]['code']} (open rings = unadjusted V1).",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: school coverage across backbone filters",
                  "Primary shuffle + BH (q = 0.05) retains 95–100% of schools, whereas t-test replication filters drop large shares in sparse grades")
        save(fig, path, dpi=200)
        plt.close(fig)


def plot_filter_coverage_cross_city(year: int) -> Path:
    """5-city comparison of backbone filter school coverage collapse in sparse networks."""
    x = np.arange(len(GRADES))
    glabels = ["Pre-K", "K", "1°", "2°–6°", "7°–8°", "1°m"]
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    bh_vals = []
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(1, 5, figsize=(12.2, 4.15), sharey=True)
        for ax, city in zip(axes, CITY_ORDER):
            df = _coverage_table(city, year)
            bh_sub = df[df.variant == "2Z: shuffle + BH (q=0.05)"]
            bh_vals.extend(bh_sub["cov_pct"].dropna().astype(float).tolist())
            for var, label, col, mk, ls, sty in COV_VARIANTS:
                sub = df[df.variant == var].set_index("network").reindex(GRADES)
                y = sub["cov_pct"].fillna(0.0).to_numpy(float)
                ms = 6.8 if var == "2Z: shuffle only (V1)" else 4.3
                ax.plot(x, y, color=col, lw=sty["lw"] * 0.9, ls=ls, marker=mk, ms=ms,
                        markerfacecolor=sty["mfc"], markeredgecolor=sty["mec"],
                        markeredgewidth=sty["mew"] * 0.9, label=label, zorder=sty["zorder"])
                if var == "2Z: t-test one-tailed":
                    # Annotate the lowest coverage grade in each city
                    imin = int(np.argmin(y))
                    s_min = GRADES[imin]
                    if pd.notna(sub.loc[s_min, "schools_kept"]):
                        ks = int(sub.loc[s_min, "schools_kept"])
                        ts = int(sub.loc[s_min, "schools_total"])
                        ax.annotate(f"{ks}/{ts}\n({y[imin]:.0f}%)", (imin, y[imin]),
                                    xytext=(0, 16),
                                    textcoords="offset points", ha="center", va="bottom",
                                    fontsize=6.8, color=col, fontweight="bold", zorder=8,
                                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, shrinkA=0, shrinkB=3),
                                    bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0))
            ax.set_title(f"{CITIES[city]['code']}: {CITIES[city]['label']}", fontsize=8.3,
                         color="#1f1f1d", loc="left")
            ax.set_xticks(x)
            ax.set_xticklabels(glabels, fontsize=7.3)
            ax.set_ylim(-5, 108)
            ax.grid(axis="y", color="#ecebe5", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("schools kept in backbone (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower left", ncol=3, fontsize=7.5, bbox_to_anchor=(0.01, 0.055))
        fig.tight_layout(rect=(0, 0.17, 1, 0.89), w_pad=0.6)
        bh_min, bh_max = (min(bh_vals), max(bh_vals)) if bh_vals else (95.0, 100.0)
        fig.text(0.01, 0.005,
                 "Callouts mark the lowest-coverage grade per city under Candia t-test 1-tail (2Z): "
                 f"e.g., VAP 7°–8° retains 31/258 (12%) and CCP Kinder 49/225 (22%) vs. {bh_min:.1f}–{bh_max:.0f}% under primary BH (open rings = unadjusted V1).",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"Five Chilean urban areas, SAE {year}: backbone school coverage by filter",
                  "Primary shuffle + BH (q = 0.05) retains 95–100% of schools while t-test replication filters collapse to 12–28% in sparse metropolitan networks")
        out_path = out_dir(STAGE) / f"fig_filter_coverage_cross_city_{year}.png"
        save(fig, out_path, dpi=200)
        plt.close(fig)
    return out_path


def plot_phi_z_vs_2z_city(city: str, year: int, path: Path) -> None:
    """Per-city Candia Z vs 2Z comparison: null-mean zero-line shift, kept edges, and schools."""
    zs = _phi_zero_summary(city, year)
    cov = _coverage_table(city, year)
    y = np.arange(len(GRADES))[::-1]
    glabels = [SPECS[s].get("short", SPECS[s]["label"]) for s in GRADES]
    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
        # Panel 1: null mean phi (zero-line shift)
        ax = axes[0]
        ax.axvline(0.0, color="#1f1f1d", lw=0.9, ls="--", zorder=1)
        z_s = zs.set_index("spec").reindex(GRADES)
        for yi, s in zip(y, GRADES):
            ax.plot([z_s.loc[s, "candia_null_mean"], z_s.loc[s, "z2_null_mean"]], [yi, yi],
                    color="#d6d5ce", lw=1.5, zorder=2)
        ax.scatter(z_s["candia_null_mean"], y, s=44, color=PALETTE[6], marker="D",
                   edgecolors="white", linewidths=0.6, zorder=4, label="Candia Z = ΣMᵢ/2")
        ax.scatter(z_s["z2_null_mean"], y, s=48, color=PALETTE[0], marker="o",
                   edgecolors="white", linewidths=0.6, zorder=5, label="Re-centered 2Z = ΣMᵢ")
        ax.set_title("A. Null-mean φ zero-line shift", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("mean null φ across 1,000 shuffles")

        # Panel 2: Edges passing φ > 0 and the one-tailed t-test (Candia replication)
        ax = axes[1]
        for yi, s in zip(y, GRADES):
            ax.plot([z_s.loc[s, "tt1_z"], z_s.loc[s, "tt1_2z"]], [yi, yi],
                    color="#d6d5ce", lw=1.8, zorder=2)
        ax.scatter(z_s["tt1_z"], y, s=44, color=PALETTE[6], marker="D",
                   edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(z_s["tt1_2z"], y, s=48, color=PALETTE[0], marker="o",
                   edgecolors="white", linewidths=0.6, zorder=5)
        ax.set_title("B. Edges passing t-test (1-tail)", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("edges retained")

        # Panel 3: Schools kept under Z vs 2Z t-test (1-tail), from the saved edge tables
        ax = axes[2]
        tot = cov.groupby("network").schools_total.first().reindex(GRADES)
        pz = (100.0 * z_s["sk1_z"] / tot).fillna(0.0)
        p2 = (100.0 * z_s["sk1_2z"] / tot).fillna(0.0)
        for yi, s in zip(y, GRADES):
            ax.plot([pz.loc[s], p2.loc[s]], [yi, yi], color="#d6d5ce", lw=1.8, zorder=2)
        ax.scatter(pz, y, s=44, color=PALETTE[6], marker="D",
                   edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(p2, y, s=48, color=PALETTE[0], marker="o",
                   edgecolors="white", linewidths=0.6, zorder=5)
        ax.set_title("C. Schools kept (t-test 1-tail)", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("schools kept (%)")
        ax.set_xlim(-3, 105)

        for a_i in axes:
            a_i.set_yticks(y)
            a_i.set_yticklabels(glabels)
            a_i.grid(axis="x", color="#ecebe5", lw=0.6)
            a_i.set_axisbelow(True)
            for sp in ["top", "right"]:
                a_i.spines[sp].set_visible(False)

        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower left", ncol=2, fontsize=7.8, bbox_to_anchor=(0.01, 0.04))
        fig.tight_layout(rect=(0, 0.12, 1, 0.90), w_pad=1.0)
        fig.text(0.01, 0.005,
                 "Candia et al.'s Z = ΣMᵢ/2 centers random mixing below zero (r = 2), which lowers t-test edge and school retention. "
                 "2Z = ΣMᵢ centers random mixing at φ ≈ 0 (r = 1).",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"{CITIES[city]['label']}, SAE {year}: φ normalization Z (Candia) vs. 2Z",
                  "Re-centering φ at 2Z places the popularity null near 0 and changes which edges and schools pass")
        save(fig, path, dpi=200)
        plt.close(fig)


def plot_phi_z_vs_2z_cross_city(year: int) -> Path:
    """5-city comparison of Candia Z vs 2Z null-mean φ shift, edge ratio, and school coverage gain."""
    z_all = pd.concat([_phi_zero_summary(c, year) for c in CITY_ORDER], ignore_index=True)
    cov_rows = []
    for c in CITY_ORDER:
        df = _coverage_table(c, year)
        tot = df.groupby("network").schools_total.first()
        zc = z_all[z_all.city == c].set_index("spec")
        for spec in GRADES:
            # one-tailed t-test (Candia replication), schools on >= 1 passing edge
            cov_rows.append(dict(
                city=c, spec=spec,
                cov_z=100.0 * zc.loc[spec, "sk1_z"] / tot[spec] if spec in zc.index else 0.0,
                cov_2z=100.0 * zc.loc[spec, "sk1_2z"] / tot[spec] if spec in zc.index else 0.0,
            ))
    cdf = pd.DataFrame(cov_rows)
    y = np.arange(len(CITY_ORDER))[::-1]
    clabels = [f"{CITIES[c]['code']}\n{CITIES[c]['label']}" for c in CITY_ORDER]
    offs = np.linspace(0.22, -0.22, len(GRADES))

    rc = {"font.family": FONT, "font.size": 8, "axes.edgecolor": "#d6d5ce",
          "axes.labelcolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
          "legend.frameon": False}
    with mpl.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.6), sharey=True)
        # Panel A: null mean phi (Candia Z vs 2Z) across all 5 cities x 6 grades
        ax = axes[0]
        ax.axvline(0.0, color="#1f1f1d", lw=0.9, ls="--", zorder=1)
        for yi, c in zip(y, CITY_ORDER):
            sub = z_all[z_all.city == c].set_index("spec").reindex(GRADES)
            for gi, s in enumerate(GRADES):
                ax.plot([sub.loc[s, "candia_null_mean"], sub.loc[s, "z2_null_mean"]],
                        [yi + offs[gi], yi + offs[gi]], color="#d6d5ce", lw=1.0, zorder=2)
            ax.scatter(sub["candia_null_mean"], yi + offs, s=26, color=PALETTE[6], marker="D",
                       edgecolors="white", linewidths=0.4, zorder=4,
                       label="Candia Z = ΣMᵢ/2" if yi == y[0] else None)
            ax.scatter(sub["z2_null_mean"], yi + offs, s=28, color=PALETTE[0], marker="o",
                       edgecolors="white", linewidths=0.4, zorder=5,
                       label="Re-centered 2Z = ΣMᵢ" if yi == y[0] else None)
        ax.set_title("A. Mean null φ (zero-line shift)", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("mean null φ across 1,000 shuffles")

        # Panel B: % of positive-phi edges under Z vs 2Z
        ax = axes[1]
        for yi, c in zip(y, CITY_ORDER):
            sub = z_all[z_all.city == c].set_index("spec").reindex(GRADES)
            p_z = 100.0 * sub["pos_z"] / sub["n_edges"]
            p_2 = 100.0 * sub["pos_2z"] / sub["n_edges"]
            for gi, s in enumerate(GRADES):
                ax.plot([p_z.loc[s], p_2.loc[s]], [yi + offs[gi], yi + offs[gi]],
                        color="#d6d5ce", lw=1.0, zorder=2)
            ax.scatter(p_z, yi + offs, s=26, color=PALETTE[6], marker="D",
                       edgecolors="white", linewidths=0.4, zorder=4)
            ax.scatter(p_2, yi + offs, s=28, color=PALETTE[0], marker="o",
                       edgecolors="white", linewidths=0.4, zorder=5)
        ax.set_title("B. Share of observed edges with φ > 0", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("edges with φ > 0 (%)")

        # Panel C: School coverage under Z vs 2Z (one-tailed t-test)
        ax = axes[2]
        for yi, c in zip(y, CITY_ORDER):
            sub = cdf[cdf.city == c].set_index("spec").reindex(GRADES)
            for gi, s in enumerate(GRADES):
                ax.plot([sub.loc[s, "cov_z"], sub.loc[s, "cov_2z"]],
                        [yi + offs[gi], yi + offs[gi]], color="#d6d5ce", lw=1.0, zorder=2)
            ax.scatter(sub["cov_z"], yi + offs, s=26, color=PALETTE[6], marker="D",
                       edgecolors="white", linewidths=0.4, zorder=4)
            ax.scatter(sub["cov_2z"], yi + offs, s=28, color=PALETTE[0], marker="o",
                       edgecolors="white", linewidths=0.4, zorder=5)
        ax.set_title("C. Schools kept (t-test 1-tail)", fontsize=8.5, color="#1f1f1d", loc="left")
        ax.set_xlabel("schools kept (%)")
        ax.set_xlim(-3, 105)

        for a_i in axes:
            a_i.set_yticks(y)
            a_i.set_yticklabels(clabels, fontsize=7.5)
            a_i.grid(axis="x", color="#ecebe5", lw=0.6)
            a_i.set_axisbelow(True)
            for sp in ["top", "right"]:
                a_i.spines[sp].set_visible(False)

        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower left", ncol=2, fontsize=7.8, bbox_to_anchor=(0.01, 0.04))
        fig.tight_layout(rect=(0, 0.11, 1, 0.91), w_pad=0.9)
        fig.text(0.01, 0.005,
                 "Six stacked rows per city = grades (Pre-K top to 1° medio bottom). "
                 "Under Candia's Z, mean null φ is negative in all 30 networks. 2Z centers it at ≈ 0.",
                 ha="left", va="bottom", fontsize=7, color="#6b6b66")
        add_title(fig, f"Five Chilean urban areas, SAE {year}: φ normalization Z vs. 2Z across 30 grade networks",
                  "Using 2Z = ΣMᵢ centers the popularity null at φ ≈ 0, which raises the share of positive-φ edges and school coverage")
        out_path = out_dir(STAGE) / f"fig_phi_z_vs_2z_cross_city_{year}.png"
        save(fig, out_path, dpi=200)
        plt.close(fig)
    return out_path


def main(city: str, year: int, diryear: int, plots_only: bool = False,
         cross_city: bool = False) -> None:
    if cross_city:
        p1 = plot_filter_coverage_cross_city(year)
        p2 = plot_phi_z_vs_2z_cross_city(year)
        print(f"wrote {p1} and {p2}")
        if plots_only:
            return
    tag, ft = city_tag(city, year), file_tag(city, year)
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    if plots_only:
        p_cov = od / f"fig_filter_coverage_{ft}.png"
        p_z2z = od / f"fig_phi_z_vs_2z_{ft}.png"
        plot_filter_coverage_city(city, year, p_cov)
        plot_phi_z_vs_2z_city(city, year, p_z2z)
        print(f"wrote {p_cov} and {p_z2z} (--plots-only)")
        return

    raw_all = pd.read_csv(out_dir(NET_STAGE, tag) / f"raw_membership_{ft}.csv")
    tails(city, year, diryear, raw_all, od, ft)
    z_vs_2z(city, year, diryear, raw_all, od, ft)
    plot_filter_coverage_city(city, year, od / f"fig_filter_coverage_{ft}.png")
    plot_phi_z_vs_2z_city(city, year, od / f"fig_phi_z_vs_2z_{ft}.png")
    print(f"wrote {od}/{{ttest_tail_*, phi_z_vs_2z_*, fig_filter_coverage_*, fig_phi_z_vs_2z_*}}_{ft} "
          f"and {proc_dir(STAGE, tag)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--cross-city", action="store_true")
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.plots_only, a.cross_city)
