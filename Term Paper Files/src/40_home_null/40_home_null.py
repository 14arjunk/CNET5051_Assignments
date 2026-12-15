"""Stage 40, step 40: home-based gravity null, with distance decay by family SES (travel or
taste?). Moved from the class repo's src/21_home_null.py (old step 21). Legacy ANF
reproduction parity was verified and archived at commit e3b66d5 (73/73, audit 343/0);
--legacy code paths have been retired.

Question. Under the school-to-school spatial null (stage 30) one community holds most of
Antofagasta's copay schools from both ends of the city. That null uses one decay curve for
all families and distance BETWEEN SCHOOLS, so it cannot tell
  travel: families who list copay schools live where far-apart copay schools are both
          reachable, or travel farther; from
  taste:  families choose by school type whatever the distance.
This step replaces school-school distance with each family's home-to-school distance and
lets the decay differ by family SES (prioritario).

Model (shared/home_null.py): a doubly constrained bipartite gravity null. Family f keeps
its number k_f of city schools (families listing one city school are left out of the null,
as in stage 20); its list is a random k_f-subset with P(S) prop. to prod_{s in S} w_fs,
w_fs = A_s g_G(f)(d_fs) (conditional Poisson sampling, exact inclusion probabilities).
A_s per (grade, school) matches each school's expected listings; g_G per distance bin and
family group matches the expected listings per bin. Single-bin families (whose candidate
schools all fall in one distance bin) have g cancel identically from P(S) and are given
effective group -1 (KNOWN_ISSUES H9); any resulting g = 0 bin is a structural zero for
multi-bin families. Rungs:
  home0     no distance (w = A_s): a soft curveball shuffle; checked against stage 20's
            shuffle mean (check_rung0);
  home1     one decay curve for all decay-eligible families;
  home_ses  decay by prioritario (0 / 1).
The decay is never conditioned on what families chose (copay or not).

Monte Carlo: 1,000 null bipartite networks per rung (seed 1), each projected to M = B^T B
(pairs i < j); an independent 1,000 (seed 2) checks convergence of E[M].
Tests per grade: communities against E[M] (two-layer signed Leiden, 100 seeds,
n_iterations = -1, numbered north -> south); the community holding the most copay schools
(exact counts by comuna, plus ends for Antofagasta); pair tests (observed vs E sums of
co-listing, null 95% band, Monte Carlo upper p).

Settings (decided by Arjun 2026-12-14, docs/migration_notes.md 4c decisions 5-6), every city:
  calidad_georef 4 (municipality coordinates imputed) dropped from observed AND null;
  codes 1, 2, 3, 5 accepted (2 = geometric center, imprecise: KNOWN_ISSUES H4);
  homes > 5 km from every school KEPT with their real distance (they get the decay);
  spatial-null reference (`spatial_double_no4`): stage 30's primary RQ1 null (smooth
    monotone-spline f(d), doubly constrained, no comuna beta; KNOWN_ISSUES H11) recomputed
    here on the same code-4-free observed network; used by every stage-40 vs spatial
    comparison;
  sensitivity variants home1_drop5km, home_ses_drop5km additionally drop homes > 5 km from
    every school;
  bins: 20 equal-count bins of the candidate distances of the variant's families with a decay;
  pair tests: far pairs (D_ij >= the grade's median school-pair distance; classes from
    shared.pairs.pair_classes; upper copay-copay quantile far point pending, design Q8),
    plus North x South for Antofagasta;
  per grade, an aggregate geocoding table (no family-level values).

Outputs, per city, one file with a `spec` column:
  outputs/40_home_null/<city>_<year>/home_null_<CODE>_<year>.txt     report
      home_membership_..csv, home_pair_tests_..csv, home_decay_..csv,
      home_null_summary_..csv, home_geocoding_..csv
  data/processed/40_home_null/<city>_<year>/  <spec>_fit_params.npz (family-level:
      mrun, homes, group_eff_<key>; never in outputs/), <spec>_null_<rung>.npy (seed-1 draws),
      <spec>_expected.parquet (pair table), parts/ (per-spec pieces for --collect)
Grades can run as separate processes (--spec), then --collect writes the city files; every
(rung, seed) has its own default_rng(seed), so results do not depend on run order.

Usage:
  python src/40_home_null/40_home_null.py --city antofagasta --all
  python src/40_home_null/40_home_null.py --city gran_concepcion --spec medio1  (then --collect)
  python src/40_home_null/40_home_null.py --city gran_concepcion --all --fit-only --time-draws
      (dry run: fits only, plus the time of 50 draws and one 100-seed Leiden per grade)
"""

import argparse
import sys
import time
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.communities import north_to_south  # noqa: E402
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.geo import distances_km  # noqa: E402
from shared.home_null import (N_BINS, R_FAR, bin_edges, bin_index, fit,  # noqa: E402
                              rung_groups, sample_M, strata_candidates)
from shared.homes import (attach_homes, family_table, home_school_distances,  # noqa: E402
                          location_flags)
from shared.networks import load_network, school_flags  # noqa: E402
from shared.pairs import pair_classes  # noqa: E402
from shared.paths import PROC_DATA, out_dir, proc_dir  # noqa: E402
from shared.spatial import best_of_seeds, fit_smooth_gravity, spline_knots_for  # noqa: E402

STAGE = "40_home_null"
POP_STAGE = "20_popularity_null"
SPA_STAGE = "30_spatial_null"
# Antofagasta's two ends by school latitude (old step 21, from the deck's region()):
# North if lat > -23.61, South if lat < -23.64, else Center-south. ANF only (KNOWN_ISSUES H3).
ENDS = {"antofagasta": (-23.61, -23.64)}
N_ITERATIONS = -1
# spatial-null reference: stage 30's primary RQ1 f(d) form (= PRIMARY_F_FORM in
# src/30_spatial_null/30_spatial_null.py; KNOWN_ISSUES H11)
SPA_F_FORM = "monotone_spline"
VARIANTS = [("primary", ""), ("drop5km", "_drop5km")]
# nearest-school distance classes (km) of homes > R_FAR from every school (aggregate only)
FAR_CLASSES = [(5, 10), (10, 20), (20, 50), (50, np.inf)]


def variant_masks(fam, variant):
    """(keep, decay) over all null families: who is in the variant's observed network and
    null, and who gets a decay.
    primary: calidad_georef != 4 kept, all with decay;
    drop5km: located only (calidad_georef != 4 AND home <= 5 km from nearest school)."""
    located, centroid = fam.located.to_numpy(), fam.centroid.to_numpy()
    keep = ~centroid if variant == "primary" else located
    return keep, keep


def ari(a, b):
    """Adjusted Rand Index (same as shared.backbones.ari)."""
    return ig.compare_communities([int(x) for x in a], [int(x) for x in b],
                                  method="adjusted_rand")


def end_of(lat, city):
    lat_n, lat_s = ENDS[city]
    lat = np.asarray(lat)
    return np.where(lat > lat_n, "North", np.where(lat < lat_s, "South", "Center-south"))


def to_mat(v, N, iu):
    X = np.zeros((N, N))
    X[iu] = v
    return X + X.T


# ---------------------------------------------------------------- paths
def paths(city, year):
    tag, ft = city_tag(city, year), file_tag(city, year)
    pdir, odir = proc_dir(STAGE, tag), out_dir(STAGE, tag)
    return dict(
        pdir=pdir, parts=pdir / "parts", odir=odir,
        fit=lambda s: pdir / f"{s}_fit_params.npz",
        null=lambda s, key: pdir / f"{s}_null_{key}.npy",
        expected=lambda s: pdir / f"{s}_expected.parquet",
        report=odir / f"home_null_{ft}.txt",
        membership=odir / f"home_membership_{ft}.csv",
        pair_tests=odir / f"home_pair_tests_{ft}.csv",
        decay=odir / f"home_decay_{ft}.csv",
        summary=odir / f"home_null_summary_{ft}.csv",
        geocoding=odir / f"home_geocoding_{ft}.csv")


# ---------------------------------------------------------------- data
def load_spec(city, year, diryear, spec):
    """Families with >= 2 city schools, their lists B, homes, strata, candidates, D."""
    niveles = SPECS[spec]["niveles"]
    edges, nodes = load_network(city, year, spec)
    assert nodes.lat.notna().all() and nodes.lon.notna().all(), "school without coordinates"
    schools = nodes.rbd.to_numpy()
    copay = school_flags(year, diryear, spec, schools).copay
    assert copay.notna().all(), "school without copay flag"
    sidx = {r: i for i, r in enumerate(schools)}
    fam = attach_homes(family_table(city, year, diryear, spec), year)
    F, N = len(fam), len(schools)
    B = np.zeros((F, N), bool)
    for f, r in enumerate(fam.rbds):
        B[f, [sidx[s] for s in r]] = True
    # check: the projection reproduces stage 10's edges and popularity
    M = B.T.astype(float) @ B.astype(float)
    assert (np.diag(M) == nodes.popularity.to_numpy()).all()
    W = np.zeros((N, N))
    W[edges.rbd_i.map(sidx), edges.rbd_j.map(sidx)] = edges.weight
    W = W + W.T
    np.fill_diagonal(M, 0)
    assert (M == W).all(), "family lists do not reproduce stage 10's edges"
    n_all, n_single = F, int((B.sum(axis=1) == 1).sum())
    # schools of the code-4-free network as stage 10 would build it (any family, singletons
    # included, listing the school; used by the spatial-null reference)
    listed_no4 = B[(fam.georef != 4).to_numpy()].any(axis=0)
    multi = B.sum(axis=1) >= 2            # singletons out of the null (stage 20)
    fam, B = fam[multi].reset_index(drop=True), B[multi]
    st, lev, cand = strata_candidates(fam.nivel.to_numpy(), B, niveles)
    fam["stratum"] = st
    D = home_school_distances(fam, nodes)
    location_flags(fam, D, R_FAR)
    return dict(spec=spec, nodes=nodes, copay=copay.to_numpy().astype(int), fam=fam, B=B,
                cand=cand, D=D, A=M, schools=schools, strata=lev, n_all=n_all,
                n_single=n_single, listed_no4=listed_no4)


def spatial_partition(city, year, spec, schools):
    """Saved stage 30 primary spatial-null partition of the grade (smooth monotone-spline,
    doubly constrained, all families; diagnostic)."""
    f = out_dir(SPA_STAGE, city_tag(city, year)) / \
        f"spatial_membership_{file_tag(city, year)}.csv"
    m = pd.read_csv(f)
    m = m[m.spec == spec].set_index("rbd").spatial
    assert set(m.index) == set(schools), f"stage 30 partition does not match {spec} schools"
    return m.reindex(schools).to_numpy()


# ---------------------------------------------------------------- one rung
def run_null(fam, B, cand, D, edges, located, rung, seeds, n_mc, out, fit_only=False):
    """Fit one rung on families fam / lists B; draw n_mc networks per seed."""
    k = B.sum(axis=1).astype(int)
    st = fam.stratum.to_numpy()
    binidx = bin_index(edges, D)
    group, n_groups = rung_groups(rung, located, fam.prio.to_numpy())
    t0 = time.time()
    fr = fit(B, k, cand, st, group, binidx, n_groups, len(edges) - 1)
    fr.update(group=group, binidx=binidx, k=k, seconds=time.time() - t0)
    out.append(f"  [{rung}] fit: {fr['lbfgs_iters']} L-BFGS + {fr['polish_iters']} polish "
               f"iterations, largest relative margin error {fr['err']:.1e} "
               f"({'converged' if fr['converged'] else 'NOT converged'}), "
               f"{fr['n_on_bound']} on bound")
    if not fr["converged"]:
        out.append(f"  WARNING: [{rung}] fit did not reach tolerance")
    if fr["n_on_bound"]:
        out.append(f"  WARNING: [{rung}] {fr['n_on_bound']} active parameter(s) on box bound")
    sb_by_group = {}
    if n_groups:
        parts_sb = []
        for G in range(n_groups):
            lab = "all" if rung == "home1" else ("prio0" if G == 0 else "prio1")
            m_raw = group == G
            m_sb = m_raw & fr["single_bin"]
            n_sb = int(m_sb.sum())
            l_sb = int(B[m_sb].sum())
            l_tot = int(B[m_raw].sum())
            share = l_sb / l_tot if l_tot else 0.0
            sb_by_group[G] = dict(n_single_bin=n_sb, single_bin_listings=l_sb,
                                  single_bin_listing_share=share)
            parts_sb.append(f"{lab} {n_sb} ({share:.2%} of listings)")
        out.append("    single-bin families (g cancels from P(S), excluded from decay): "
                   + ", ".join(parts_sb))
        n_zero_g = int((fr["g"] == 0).sum())
        if n_zero_g:
            out.append(f"    NOTE: structural zero g = 0 in {n_zero_g} (group, bin) cell(s) "
                       "(multi-bin families never listed a school in those bin(s), so the "
                       "null assigns probability 0 there for multi-bin families; same S4 "
                       "zero-bin issue as stage 30, resolved later by a smooth decay)")
    fr["single_bin_by_group"] = sb_by_group
    if fit_only:
        return fr, None, None, None
    iu = np.triu_indices(B.shape[1], 1)
    nulls = []
    for sd in seeds:
        arr, deg = sample_M(fr["w"], k, n_mc, np.random.default_rng(sd), iu)
        nulls.append(arr)
        out.append(f"    MC seed {sd}: {n_mc} networks; mean school count vs exact expectation: "
                   f"max |diff| {np.abs(deg - fr['pi'].sum(axis=0)).max():.2f} families")
    E1, E2 = nulls[0].mean(axis=0), nulls[1].mean(axis=0)
    out.append(f"    convergence of E[M_ij] (seed {seeds[0]} vs {seeds[1]}): max |diff| "
               f"{np.abs(E1 - E2).max():.3f}, largest E {E1.max():.1f}; sum E {E1.sum():.1f} "
               f"(= observed total weight {(k * (k - 1) / 2).sum():.0f})")
    return fr, E1, E2, nulls[0]


def communities(Aobs, E, lat, m, out, label):
    p = best_of_seeds(Aobs - E, m, out, label, n_iterations=N_ITERATIONS)
    return north_to_south(p, lat)


def pair_sets_ns(copay, ends, iu):
    """North x South school pairs: copay-copay, free-free, copay-free (Antofagasta)."""
    i, j = iu
    ns = ((ends[i] == "North") & (ends[j] == "South")) | ((ends[i] == "South") & (ends[j] == "North"))
    cc = ns & (copay[i] == 1) & (copay[j] == 1)
    ff = ns & (copay[i] == 0) & (copay[j] == 0)
    cf = ns & (copay[i] != copay[j])
    return {"copay-copay": cc, "free-free": ff, "copay-free": cf}


def pair_tests(obs, sets, rung, E, null, out, width=16, tag=""):
    """Observed vs null sums over each pair set: ratio, null 95% band, Monte Carlo upper p
    = (1 + #{null >= obs}) / (N + 1) (as shared.nulls.p_upper on integers), and the number
    of pairs with per-pair p <= 0.05."""
    rows = []
    for name, s in sets.items():
        o, e = obs[s].sum(), E[s].sum()
        ns = null[:, s].sum(axis=1)
        p = (1 + (ns >= o).sum()) / (len(ns) + 1)
        pp = (1 + (null[:, s] >= obs[s][None, :]).sum(axis=0)) / (len(null) + 1)
        n_sig = int((pp <= 0.05).sum())
        lo, hi = np.percentile(ns, [2.5, 97.5])
        rows.append(dict(rung=rung, set=name, pairs=int(s.sum()),
                         pairs_listed=int((obs[s] > 0).sum()), observed=int(o), expected=e,
                         ratio=o / e if e > 0 else np.nan, null_lo=lo, null_hi=hi,
                         p_upper=p, pairs_p05=n_sig))
        out.append(f"    {rung:{width}} {tag}{name:12} {int(s.sum()):3} pairs: observed {int(o):4}, "
                   f"expected {e:7.1f}, obs/exp {o / e if e > 0 else np.nan:5.2f}"
                   f", null 95% {lo:.0f}-{hi:.0f}, p {p:.4f}, pairs with p<=0.05: {n_sig}")
    return rows


def check_rung0(city, year, spec, schools, E0, out):
    """Rung 0 (no distance) vs stage 20's curveball shuffle mean on the observed edges."""
    pdir = proc_dir(POP_STAGE, city_tag(city, year))
    e = pd.read_parquet(pdir / f"{spec}_edge_tests.parquet")
    w = np.load(pdir / f"{spec}_w_null.npy").mean(axis=0)
    N = len(schools)
    sidx = {r: i for i, r in enumerate(schools)}
    X = to_mat(E0, N, np.triu_indices(N, 1))
    e0 = X[e.rbd_i.map(sidx), e.rbd_j.map(sidx)]
    pos = w > 0
    out.append(f"    check vs stage 20 shuffle mean on {len(e)} observed edges: correlation "
               f"{np.corrcoef(e0, w)[0, 1]:.4f}, max |diff| {np.abs(e0 - w).max():.2f}, "
               f"median ratio {np.median(e0[pos] / w[pos]):.3f}")


def describe_families_ns(fam, B, copay, ends, city, out):
    """Descriptive only (not used in any null): who co-lists the North x South pairs."""
    north_c = B[:, (copay == 1) & (ends == "North")].any(axis=1)
    south_c = B[:, (copay == 1) & (ends == "South")].any(axis=1)
    north_f = B[:, (copay == 0) & (ends == "North")].any(axis=1)
    south_f = B[:, (copay == 0) & (ends == "South")].any(axis=1)
    hend = pd.Series(end_of(fam.hlat.to_numpy(), city))
    out.append("\n== descriptive (not part of any null): families listing both ends ==")
    for lab, sel in [("all families", np.ones(len(fam), bool)),
                     ("North copay AND South copay", north_c & south_c),
                     ("North free AND South free", north_f & south_f)]:
        h = hend[sel].value_counts()
        out.append(f"  {lab}: {sel.sum():,} families, prioritario {fam.prio[sel].mean():.1%}; "
                   f"with a home {sel.sum():,}, home by school-end rule: "
                   + ", ".join(f"{e} {int(h.get(e, 0))}" for e in ["North", "Center-south", "South"]))


# ---------------------------------------------------------------- city-general helpers
def school_comunas(diryear, schools):
    """(cod_comuna, comuna name) per school, node order (directory fields)."""
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    return (att.cod_comuna.reindex(schools).to_numpy().astype(int),
            att.comuna.reindex(schools).to_numpy())


def by_comuna(mask, cod, name):
    """'NAME n; NAME n' over comunas (ascending code) with n > 0 schools in mask."""
    t = pd.Series(mask.astype(int)).groupby(cod).sum()
    nm = dict(zip(cod, name))
    return "; ".join(f"{nm[c]} {int(n)}" for c, n in t.items() if n > 0) or "none"


def copay_community_gen(memb, copay, cod, name, ends, out, label):
    """Community with the most copay schools: exact counts by comuna (data field cod_comuna),
    and by end where the city has ends (Antofagasta)."""
    t = pd.Series(copay).groupby(memb).sum()
    best = t[t == t.max()].index.tolist()
    c = best[0]
    inC = memb == c
    cp, fr = inC & (copay == 1), inC & (copay == 0)
    row = dict(n_comm=len(set(memb)), copay_comm=int(c), comm_schools=int(inC.sum()),
               comm_copay=int(cp.sum()), copay_total=int((copay == 1).sum()))
    e_cp = e_fr = ""
    if ends is not None:
        for e, k in [("North", "north"), ("Center-south", "center"), ("South", "south")]:
            row[f"comm_copay_{k}"] = int((cp & (ends == e)).sum())
        for e, k in [("North", "north"), ("Center-south", "center"), ("South", "south")]:
            row[f"comm_free_{k}"] = int((fr & (ends == e)).sum())
        e_cp = (f"North {row['comm_copay_north']}, Center-south {row['comm_copay_center']}, "
                f"South {row['comm_copay_south']}; ")
        e_fr = (f"North {row['comm_free_north']}, Center-south {row['comm_free_center']}, "
                f"South {row['comm_free_south']}; ")
    row.update(comm_comunas=int(len(set(cod[inC]))),
               comm_copay_by_comuna=by_comuna(cp, cod, name),
               comm_free_by_comuna=by_comuna(fr, cod, name), tie=len(best) > 1)
    out.append(f"    {label}: {row['n_comm']} communities; most copay in C{c}: "
               f"{row['comm_copay']} of {row['copay_total']} copay schools ({e_cp}by comuna: "
               f"{row['comm_copay_by_comuna']}); C{c} has {row['comm_schools']} schools in "
               f"{row['comm_comunas']} comuna(s), {int(fr.sum())} free ({e_fr}by comuna: "
               f"{row['comm_free_by_comuna']})" + ("; TIE for most copay" if row["tie"] else ""))
    return row


def pair_sets_far(copay, Dss, iu):
    """Far pairs (design Q8): D_ij >= the grade's median school-pair distance, by class
    (shared.pairs.pair_classes). Returns (median km, sets)."""
    d = Dss[iu]
    med = float(np.median(d))
    cls = pair_classes(copay == 1)
    far = d >= med
    return med, {"copay-copay": far & (cls == "CC"), "free-free": far & (cls == "FF"),
                 "copay-free": far & (cls == "CF")}


def describe_far(fam, B, sets, iu, N, med, out):
    """Descriptive only: families whose list holds at least one far pair of each class."""
    out.append(f"\n== descriptive (not part of any null): families listing a far pair "
               f"(>= {med:.2f} km, the median school-pair distance) ==")
    Bf = B.astype(float)
    lines = [("all null families in this network", np.ones(len(fam), bool))]
    for name in ["copay-copay", "free-free", "copay-free"]:
        X = np.zeros((N, N))
        X[iu[0][sets[name]], iu[1][sets[name]]] = 1
        X = X + X.T
        lines.append((f"at least one far {name} pair", ((Bf @ X) * Bf).sum(axis=1) > 0))
    for lab, sel in lines:
        out.append(f"  {lab}: {int(sel.sum()):,} families, prioritario "
                   f"{fam.prio[sel].mean() if sel.any() else np.nan:.1%}")


def geocoding_row(city, spec, d, nodes_cod, nodes_name):
    """Aggregate geocoding table row for one grade (no family-level values)."""
    fam, D = d["fam"], d["D"]
    F = len(fam)
    row = dict(city=CITIES[city]["code"], spec=spec, families=d["n_all"], null_families=F)
    for c in [1, 2, 3, 4, 5]:
        row[f"georef_{c}"] = int((fam.georef == c).sum())
    row["dropped_georef4"] = int(fam.centroid.sum())
    row["dropped_share"] = round(fam.centroid.mean(), 4)
    far = fam.far.to_numpy()
    row["far_5km"] = int(far.sum())
    row["far_share_of_kept"] = round(far.sum() / (~fam.centroid).sum(), 4)
    nk = fam.nearest_km.to_numpy()
    for lo, hi in FAR_CLASSES:
        k = f"far_{lo}_{hi:g}km" if np.isfinite(hi) else f"far_gt{lo}km"
        row[k] = int((far & (nk > lo) & (nk <= hi)).sum()) if lo > 5 else \
            int((far & (nk <= hi)).sum())
    near = far & (nk <= 20)
    nearest = D[near].argmin(axis=1) if near.any() else np.array([], int)
    row["far_5_20km_nearest_school_comuna"] = by_comuna(
        np.ones(len(nearest), bool), nodes_cod[nearest], nodes_name[nearest]) if near.any() else "none"
    return row


def geocoding_lines(row):
    cls = (f"5-10 km {row['far_5_10km']}, 10-20 km {row['far_10_20km']}, "
           f"20-50 km {row['far_20_50km']}, > 50 km {row['far_gt50km']}")
    drop_sh = row["dropped_georef4"] / row["null_families"]
    kept_n = row["null_families"] - row["dropped_georef4"]
    far_sh = row["far_5km"] / kept_n if kept_n else 0.0
    return [f"  calidad_georef 4 (municipality coordinates imputed): {row['dropped_georef4']} "
            f"({drop_sh:.1%}) of {row['null_families']:,} null families, dropped "
            f"from observed and null",
            f"  homes > {R_FAR:g} km from every school (kept, with their real distance): "
            f"{row['far_5km']} ({far_sh:.1%} of the kept families); "
            f"km to the nearest school: {cls}",
            f"    nearest school of the 5-20 km homes, by comuna: "
            f"{row['far_5_20km_nearest_school_comuna']}"]


def spatial_reference_no4(city, year, spec, d, keep, Dss, lat, out):
    """Spatial-null reference (Arjun, 2026-12-14; KNOWN_ISSUES H7, H11): stage 30's primary
    RQ1 null, the smooth doubly constrained Poisson gravity null with a monotone-spline f(d)
    (no comuna beta), recomputed on the SAME code-4-free observed network stage 40 uses (the
    saved stage-30 outputs include code-4 families). Same calls and settings as the primary
    path of src/30_spatial_null/30_spatial_null.py grade(): knots = spline_knots_for(D[i<j]),
    fit_smooth_gravity(A, D, form='monotone_spline', include_beta=False, knots_spec=knots)
    (default tol 1e-9; convergence asserted), best_of_seeds(A - P, m, n_iterations=-1),
    north -> south. Network: the schools listed by >= 1 family without code 4 (as stage 10
    would build it); a school outside it gets label 0 and P = 0. Returns (labels, P)."""
    N = len(d["schools"])
    Bp = d["B"][keep].astype(float)
    Ap = Bp.T @ Bp
    np.fill_diagonal(Ap, 0)
    sub = d["listed_no4"]
    ix = np.ix_(sub, sub)
    A1 = Ap[ix]
    D1 = Dss[ix]
    knots = spline_knots_for(D1[np.triu_indices(len(A1), 1)])
    P1, _, _, _, info = fit_smooth_gravity(A1, D1, form=SPA_F_FORM, include_beta=False,
                                           knots_spec=knots)
    assert info["converged"], f"{city} {spec}: spatial reference fit did not converge ({info})"
    m1 = A1.sum() / 2
    out.append(f"  spatial-null reference (`spatial_double_no4`): stage 30's primary RQ1 null "
               f"(smooth {SPA_F_FORM} f(d), doubly constrained, no beta) recomputed on the "
               f"code-4-free observed network ({int(sub.sum())} of {N} schools, {int(m1):,} "
               f"co-listings; converged={info['converged']}, lbfgs={info['lbfgs_iters']}, "
               f"max row err {info['max_row_err']:.1e}, n_on_bound={info['n_on_bound']}); "
               f"every stage-40 vs spatial comparison below uses it")
    ps = best_of_seeds(A1 - P1, m1, out, "spatial reference communities", n_iterations=N_ITERATIONS)
    spa = np.zeros(N, int)
    spa[sub] = north_to_south(ps, lat[sub])
    P = np.zeros((N, N))
    P[ix] = P1
    saved = spatial_partition(city, year, spec, d["schools"])
    out.append(f"    (diagnostic) vs the saved stage-30 partition on all families: ARI "
               f"{ari(spa, saved):.3f}")
    return spa, P


# ---------------------------------------------------------------- per spec
def analyse(city, year, diryear, spec, n_mc, seeds, overwrite=False, fit_only=False,
            time_draws=False):
    P = paths(city, year)
    if not fit_only:
        mine = [P["fit"](spec), P["expected"](spec), P["parts"] / f"{spec}_report.txt"]
        for f in mine:
            assert overwrite or not f.exists(), f"{f} exists; refusing to overwrite (--overwrite)"
    d = load_spec(city, year, diryear, spec)
    nodes, fam, B, copay = d["nodes"], d["fam"], d["B"], d["copay"]
    F, N = B.shape
    lat = nodes.lat.to_numpy()
    has_ends = city in ENDS
    ends = end_of(lat, city) if has_ends else None
    cod, cname = school_comunas(diryear, d["schools"])
    iu = np.triu_indices(N, 1)
    m = d["A"].sum() / 2
    comunas = ", ".join(str(c) for c in CITIES[city]["comunas"])
    geo = geocoding_row(city, spec, d, cod, cname)
    out = [f"[{spec}] {CITIES[city]['label']} ({comunas}), SAE {year}, cod_nivel "
           f"{SPECS[spec]['niveles']}: home-based null (calidad_georef 4 dropped, "
           f"homes > 5 km kept, Leiden n_iterations=-1)",
           f"  {d['n_all']:,} families, {d['n_single']} list one city school (left out of the "
           f"null, as in steps 14-15); null families {F:,}, {N} schools; "
           f"{int(B.sum()):,} listings",
           "  (all counts below are of null families, i.e. those listing >= 2 city schools)",
           f"  prioritario = 1: {fam.prio.sum():,} ({fam.prio.mean():.1%})",
           "  calidad_georef: " + ", ".join(f"{c}: {n}" for c, n in
                                            fam.georef.value_counts().sort_index().items())
           + "  (1 rooftop or range-interpolated, 2 geometric center, 3 several answers "
             "centered, 4 municipality coordinates imputed, 5 shared by the user)"]
    out += geocoding_lines(geo)
    if has_ends:
        out.append(f"  copay schools: {(copay == 1).sum()} of {N}; school ends: "
                   + ", ".join(f"{e} {int((ends == e).sum())} ({int(((ends == e) & (copay == 1)).sum())} copay)"
                               for e in ["North", "Center-south", "South"]))
    out.append(f"  {'' if has_ends else f'copay schools: {(copay == 1).sum()} of {N}; '}"
               f"schools by comuna (copay): "
               + "; ".join(f"{dict(zip(cod, cname))[c]} {int((cod == c).sum())} "
                           f"({int(((cod == c) & (copay == 1)).sum())})"
                           for c in sorted(set(cod))))

    # bins per variant: equal-count over the candidate pairs of its families with a decay
    masks = {v: variant_masks(fam, v) for v, _ in VARIANTS}
    edges_v = {v: bin_edges(d["D"][dm][d["cand"][dm]], N_BINS) for v, (_, dm) in masks.items()}
    edges = edges_v["primary"]

    Dss = distances_km(lat, nodes.lon.to_numpy())
    spa, P_ref = spatial_reference_no4(city, year, spec, d, masks["primary"][0], Dss, lat, out)
    spa_key = "spatial_double_no4"

    pair_families = []                                   # (pairs_by, d_min, tag, sets)
    if has_ends:
        pair_families.append(("north_south", np.nan, "N x S ", pair_sets_ns(copay, ends, iu)))
    med, far_sets = pair_sets_far(copay, Dss, iu)
    pair_families.append(("far_median", med, f"far>={med:.1f}km ", far_sets))
    cls = pair_classes(copay == 1)
    out.append(f"  far pairs: school pairs >= {med:.2f} km apart (the grade's median pair "
               f"distance): {int(far_sets['copay-copay'].sum())} copay-copay, "
               f"{int(far_sets['copay-free'].sum())} copay-free, "
               f"{int(far_sets['free-free'].sum())} free-free (of {int((cls == 'CC').sum())}, "
               f"{int((cls == 'CF').sum())}, {int((cls == 'FF').sum())} pairs); upper "
               f"copay-copay quantile far point: pending (design Q8)")

    res = {spa_key: spa}
    cols = {"rbd_i": d["schools"][iu[0]], "rbd_j": d["schools"][iu[1]]}
    if has_ends:
        cols.update(end_i=ends[iu[0]], end_j=ends[iu[1]])
    cols.update(copay_i=copay[iu[0]], copay_j=copay[iu[1]], d_km=Dss[iu],
                observed_all=d["A"][iu].astype(int), E_spatial_double_no4=P_ref[iu])
    exp_tab = pd.DataFrame(cols)
    decay_rows, params, nulls, rows_c, rows_p, fits = [], {"bin_edges": edges}, {}, [], [], []
    for variant, vsfx in VARIANTS:
        keep, dmask = masks[variant]
        ev = edges_v[variant]
        if variant != "primary":
            params[f"bin_edges{vsfx}"] = ev
        fsub, Bsub = fam[keep].reset_index(drop=True), B[keep]
        csub, Dsub = d["cand"][keep], d["D"][keep]
        locsub = dmask[keep]
        Aobs = Bsub.T.astype(float) @ Bsub.astype(float)
        np.fill_diagonal(Aobs, 0)
        msub = Aobs.sum() / 2
        obs_v = Aobs[iu]
        what = ("calidad_georef 4 dropped" if variant == "primary" else
                f"sensitivity: calidad_georef 4 AND homes > {R_FAR:g} km from every school dropped")
        out.append(f"\n== home null, {variant}: {len(fsub):,} families ({what} from observed "
                   f"and null; {int(msub):,} of {int(m):,} co-listings remain) ==")
        out.append(f"  distance bins: {len(ev) - 1} equal-count bins of "
                   f"{int(csub[locsub].sum()):,} candidate (family, school) pairs; inner "
                   f"edges " + ", ".join(f"{v:.2f}" for v in ev[1:-1]) + " km")
        if variant == "primary":
            exp_tab["observed"] = obs_v.astype(int)
        rungs = ["home0", "home1", "home_ses"] if variant == "primary" else ["home1", "home_ses"]
        for rung in rungs:
            key = rung + vsfx
            fr, E1, E2, null = run_null(fsub, Bsub, csub, Dsub, ev, locsub, rung, seeds,
                                        n_mc, out, fit_only)
            sb_mask = fr["single_bin"]
            raw_loc = fr["group"] >= 0
            sb_share = (float(Bsub[sb_mask].sum() / Bsub[raw_loc].sum())
                        if raw_loc.any() and Bsub[raw_loc].sum() else 0.0)
            row_f = dict(city=CITIES[city]["code"], spec=spec, variant=variant, rung=rung,
                         key=key, families=len(fsub), schools=N, max_k=int(fr["k"].max()),
                         lbfgs_iters=int(fr["lbfgs_iters"]),
                         polish_iters=int(fr["polish_iters"]),
                         n_on_bound=int(fr["n_on_bound"]),
                         error=fr["err"],
                         converged=bool(fr["converged"]),
                         n_single_bin=int(sb_mask.sum()),
                         single_bin_listing_share=round(sb_share, 6),
                         zero_bins=int((fr["obs_gb"] == 0).sum()),
                         seconds=round(fr["seconds"], 2))
            print(f"  {spec} {key}: fit {fr['lbfgs_iters']} L-BFGS + {fr['polish_iters']} polish "
                  f"in {fr['seconds']:.1f} s (err {fr['err']:.1e}, bound {fr['n_on_bound']})"
                  + ("" if fr["converged"] else "  WARNING: NOT converged"),
                  flush=True)
            if fit_only:
                if time_draws and key == "home1":
                    t0 = time.time()
                    arr, _ = sample_M(fr["w"], fr["k"], 50, np.random.default_rng(seeds[0]), iu)
                    row_f["ms_per_draw"] = round(1000 * (time.time() - t0) / 50, 2)
                    t0 = time.time()
                    communities(Aobs, to_mat(arr.mean(axis=0), N, iu), lat, msub, [], "t")
                    row_f["leiden_100_seeds_s"] = round(time.time() - t0, 2)
                fits.append(row_f)
                continue
            fits.append(row_f)
            p1 = communities(Aobs, to_mat(E1, N, iu), lat, msub, out, f"{key} communities")
            p2 = communities(Aobs, to_mat(E2, N, iu), lat, msub, out,
                             f"{key} (E from seed {seeds[1]})")
            out.append(f"      partition from E seed {seeds[0]} vs seed {seeds[1]}: ARI {ari(p1, p2):.3f}; "
                       f"vs spatial reference (no code 4): ARI {ari(p1, spa):.3f}")
            res[key] = p1
            row = copay_community_gen(p1, copay, cod, cname, ends, out, key)
            row.update(ari_vs_spatial=ari(p1, spa), ari_seed_E=ari(p1, p2))
            rows_c.append(dict(rung=key, **row))
            for by, dmin, tag, sets in pair_families:
                rp = pair_tests(obs_v, sets, key, E1, null, out, 16, tag)
                rp = [dict(r, pairs_by=by, d_min=dmin) for r in rp]
                rows_p += rp
            q = np.percentile(null, [2.5, 50, 97.5], axis=0)
            pu = (1 + (null >= obs_v[None, :]).sum(axis=0)) / (len(null) + 1)
            if variant == "primary":
                exp_tab[f"E_{key}"] = E1
                exp_tab[f"q025_{key}"], exp_tab[f"q50_{key}"], exp_tab[f"q975_{key}"] = q
                exp_tab[f"p_upper_{key}"] = pu
                nulls[key] = null.astype(np.int16)
            else:
                exp_tab[f"observed{vsfx}"] = obs_v.astype(int)
                exp_tab[f"E_{key}"] = E1
                exp_tab[f"p_upper_{key}"] = pu
            params[f"A_{key}"] = fr["A"]
            params[f"g_{key}"] = fr["g"]
            params[f"group_eff_{key}"] = fr["group_eff"]
            if variant == "primary" and rung == "home0":
                check_rung0(city, year, spec, d["schools"], E1, out)
                out.append("      (home0 here leaves out the calidad_georef 4 families; the "
                           "stage-20 shuffle keeps them)")
            for G in range(fr["g"].shape[0]):
                lab = "all" if rung == "home1" else ("prio0" if G == 0 else "prio1")
                sb_g = fr["single_bin_by_group"][G]
                for b in range(len(ev) - 1):
                    sel = (fr["group_eff"] == G)[:, None] & (fr["binidx"] == b) & csub
                    decay_rows.append(dict(variant=variant, rung=rung, group=lab, bin=b,
                                           d_lo=ev[b], d_hi=ev[b + 1],
                                           d_median=np.median(Dsub[sel]) if sel.any() else np.nan,
                                           candidates=int(sel.sum()), g=fr["g"][G, b],
                                           g_rel_bin0=fr["g"][G, b] / fr["g"][G, 0],
                                           observed=fr["obs_gb"][G, b],
                                           expected=fr["exp_gb"][G, b],
                                           n_single_bin=sb_g["n_single_bin"],
                                           single_bin_listing_share=round(
                                               sb_g["single_bin_listing_share"], 6)))
        if variant == "primary" and not fit_only:
            if has_ends:
                describe_families_ns(fsub, Bsub, copay, ends, city, out)
            describe_far(fsub, Bsub, far_sets, iu, N, med, out)
    if fit_only:
        return fits, out, geo

    dec = pd.DataFrame(decay_rows)
    out.append("\n== fitted decay g(d), primary, relative to the first bin ==")
    pv = dec[dec.variant == "primary"].pivot_table(index="bin", columns=["rung", "group"],
                                                    values="g_rel_bin0")
    pv.columns = [f"{a}:{b}" for a, b in pv.columns]
    dmed = dec[(dec.variant == "primary") & (dec.rung == "home1")].set_index("bin").d_median
    pv.insert(0, "d_median_km", dmed.reindex(pv.index).to_numpy())
    out.append(pv.round(3).to_string())
    b10 = min(10, len(pv) - 1)
    for col in pv.columns[1:]:
        out.append(f"  {col}: g at bin {b10} (median {pv.d_median_km.iloc[b10]:.1f} km) = "
                   f"{pv[col].iloc[b10]:.3f} of bin 0; last bin {pv[col].iloc[-1]:.4f}")

    out.append("\n== agreement between partitions (ARI) ==")
    keys = list(res)
    tab = pd.DataFrame([[ari(res[a], res[b]) for b in keys] for a in keys], index=keys, columns=keys)
    out.append(tab.round(3).to_string())
    out.append("  communities: " + ", ".join(f"{k} {len(set(v))}" for k, v in res.items()))

    mc = {"spec": spec, "rbd": d["schools"], "nombre": nodes.nombre, "cod_comuna": cod,
          "lat": lat, "lon": nodes.lon}
    if has_ends:
        mc["end"] = ends
    mc.update(copay=copay, popularity=nodes.popularity, **res)
    mem = pd.DataFrame(mc)
    pc = pd.DataFrame(rows_c)
    pt = pd.DataFrame(rows_p).assign(spec=spec)
    pt = pt[["rung", "pairs_by", "d_min"] + [c for c in pt.columns
                                              if c not in ("rung", "pairs_by", "d_min")]]
    piv = pt.assign(setkey=np.where(pt.pairs_by == "north_south", "", "far_") + pt.set).pivot_table(
        index="rung", columns="setkey", values=["observed", "expected", "ratio", "p_upper"])
    summ = pc.merge(piv.pipe(
        lambda x: x.set_axis([f"{a}_{b}" for a, b in x.columns], axis=1)).reset_index(),
        on="rung", how="left")
    summ.insert(0, "spec", spec)
    summ["null_families"] = F
    summ["families"] = int(masks["primary"][0].sum())
    summ["centroid"] = int(fam.centroid.sum())
    summ["far"] = int(fam.far.sum())

    # family-level and Monte Carlo arrays: data/processed only (never outputs/)
    P["parts"].mkdir(parents=True, exist_ok=True)
    fam_cols = ["mrun", "nivel", "stratum", "prio", "hlat", "hlon", "georef", "nearest_km",
                "centroid", "far", "located"]
    params.update({f"fam_{c}": fam[c].to_numpy() for c in fam_cols},
                  schools=d["schools"], k=B.sum(axis=1))
    np.savez(P["fit"](spec), **params)
    for key, arr in nulls.items():
        np.save(P["null"](spec, key), arr)
    exp_tab.to_parquet(P["expected"](spec), index=False)
    mem.to_parquet(P["parts"] / f"{spec}_membership.parquet", index=False)
    pt.to_parquet(P["parts"] / f"{spec}_pair_tests.parquet", index=False)
    dec.assign(spec=spec).to_parquet(P["parts"] / f"{spec}_decay.parquet", index=False)
    summ.to_parquet(P["parts"] / f"{spec}_summary.parquet", index=False)
    pd.DataFrame([geo]).to_parquet(P["parts"] / f"{spec}_geocoding.parquet", index=False)
    pd.DataFrame(fits).to_csv(P["parts"] / f"{spec}_fits.csv", index=False)
    text = "\n".join(out)
    (P["parts"] / f"{spec}_report.txt").write_text(text + "\n")
    print(text)
    return fits, out, geo


def collect(city, year):
    """City files from the six per-spec parts (SPECS order)."""
    P = paths(city, year)
    missing = [s for s in GRADES if not (P["parts"] / f"{s}_report.txt").exists()]
    assert not missing, f"missing grades {missing}: run them with --spec first"
    P["odir"].mkdir(parents=True, exist_ok=True)
    P["report"].write_text("\n".join((P["parts"] / f"{s}_report.txt").read_text()
                                     for s in GRADES))
    for name in ["membership", "pair_tests", "decay", "summary", "geocoding"]:
        df = pd.concat([pd.read_parquet(P["parts"] / f"{s}_{name}.parquet") for s in GRADES],
                       ignore_index=True)
        if name == "decay":
            df = df[["spec"] + [c for c in df.columns if c != "spec"]]
        df.to_csv(P[name], index=False)
    print(f"wrote {P['odir']}/{{home_null, home_membership, home_pair_tests, home_decay, "
          f"home_null_summary, home_geocoding}}_{file_tag(city, year)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--spec", choices=GRADES)
    p.add_argument("--all", action="store_true", help="every grade, then --collect")
    p.add_argument("--collect", action="store_true", help="write the city files from parts")
    p.add_argument("--fit-only", action="store_true", help="dry run: fits only, no draws")
    p.add_argument("--time-draws", action="store_true",
                   help="with --fit-only: time 50 draws and one 100-seed Leiden (home1)")
    p.add_argument("--n-mc", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seed2", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    assert a.spec or a.all or a.collect, "give --spec, --all or --collect"
    specs = GRADES if a.all else ([a.spec] if a.spec else [])
    fits, geos = [], []
    for s in specs:
        f, _, g = analyse(a.city, a.year, a.diryear, s, a.n_mc, (a.seed, a.seed2),
                          a.overwrite, a.fit_only, a.time_draws)
        fits += f
        geos.append(g)
    if a.fit_only:
        P = paths(a.city, a.year)
        P["pdir"].mkdir(parents=True, exist_ok=True)
        tag = a.spec if a.spec else "all"
        f = P["pdir"] / f"dryrun_{tag}.csv"
        pd.DataFrame(fits).to_csv(f, index=False)
        pd.DataFrame(geos).to_csv(P["pdir"] / f"dryrun_geocoding_{tag}.csv", index=False)
        print(pd.DataFrame(fits).to_string(index=False))
        print(f"wrote {f}")
        if not all(r["converged"] for r in fits):
            print("WARNING: some fits did not converge: see the table")
    elif a.all or a.collect:
        collect(a.city, a.year)


if __name__ == "__main__":
    main()
