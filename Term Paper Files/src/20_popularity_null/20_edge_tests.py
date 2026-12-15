"""Stage 20, step 20: edge tests against the popularity null (φ, t-test, shuffle test).

Moved from old src/15_city_grade_pipeline.py, parts "3. φ + t-test" and "4. shuffle",
as run with --phi-norm 2z (logic unchanged). For each grade spec (shared.config.GRADES):

  φ (2Z: Z = Σ M_i, φ = 0 at the configuration expectation; shared.phi) and the t-test,
    two-tailed (ttest_pass) and one-tailed (ttest_pass_1tail, the primary t-test);
  Candia's φ and t-tests kept as replication columns (phi_candia, ttest_pass_candia,
    ttest_pass_1tail_candia; no shuffle test on Candia's φ here, see step 24);
  Candia's shuffle test: 1,000 curveball shuffles of the families' lists (10 trades per
    family, families with >= 2 city schools, stratified by grade) for seed 1 and seed 2
    (shared.nulls.null_stratified); p_shuffle = (1 + #{φ̃ >= φ}) / 1001;
    shuffle_pass = φ > 0 and p <= 0.05; V3 = shuffle test on the raw counts M_ij
    (p_shuffle_w <= 0.05, whatever the sign of φ); both_pass(_1tail) = t-test (two- or
    one-tailed) and shuffle; shuffle_pass_bh = φ > 0 and Benjamini-Hochberg at FDR 0.05.

Inputs : data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         data/processed/00_data_preparation/ (application rows, for the family lists)
Outputs: data/processed/20_popularity_null/<city>_<year>/
           <spec>_edge_tests.parquet   edge table with every test column
           <spec>_phi_null.npy         seed-1 null φ (1,000 x edges, edge-table order)
           <spec>_w_null.npy           seed-1 null weights M̃_ij
         outputs/20_popularity_null/<city>_<year>/edge_tests_<CODE>_<year>.txt  (one block per grade)

Usage:  python src/20_popularity_null/20_edge_tests.py --city antofagasta --year 2024
        (about 1-2.5 min per grade for Antofagasta)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.networks import city_applications, family_lists, load_network  # noqa: E402
from shared.nulls import bh, comatrix, null_stratified, p_upper  # noqa: E402
from shared.paths import out_dir, proc_dir  # noqa: E402
from shared.phi import phi_correlation, phi_matrix, ttest_pass_one_tailed  # noqa: E402

STAGE = "20_popularity_null"
NORM = "2z"          # primary φ normalisation (decided 2026-12-09); Candia's kept as columns
N_SHUFFLES, TPF, SEED, SEED2 = 1000, 10, 1, 2


def edge_tests_path(city: str, year: int, spec: str):
    return proc_dir(STAGE, city_tag(city, year)) / f"{spec}_edge_tests.parquet"


def null_paths(city: str, year: int, spec: str):
    d = proc_dir(STAGE, city_tag(city, year))
    return d / f"{spec}_phi_null.npy", d / f"{spec}_w_null.npy"


def edge_tests(city, year, diryear, spec, out, n_shuffles=N_SHUFFLES, tpf=TPF,
               seed=SEED, seed2=SEED2):
    edges, nodes = load_network(city, year, spec)
    g = city_applications(city, year, diryear, spec)
    by_grade = family_lists(g)
    assert nodes.lat.notna().all() and nodes.lon.notna().all(), "school without coordinates"
    n = len(nodes)
    list_len = g.drop_duplicates(["mrun", "rbd"]).groupby("mrun").size()
    niveles = SPECS[spec]["niveles"]
    out.append(f"[{spec}] {SPECS[spec]['label']}: {CITIES[city]['label']}, SAE {year}, "
               f"cod_nivel {niveles}; continuity rows dropped")
    out.append(f"  {len(list_len):,} families, {n} schools; {int((list_len == 1).sum()):,} list "
               f"one city school; mean city-list length {list_len.mean():.2f}")
    out.append(f"  {len(edges):,} edges of {n * (n - 1) // 2:,} possible; "
               f"median weight {edges.weight.median():.0f}, max {edges.weight.max()}")
    out.append("  families shuffled (>= 2 schools), by grade: "
               + ", ".join(f"{nv}: {len(l):,}" for nv, l in by_grade))

    # 3. φ + t-test, 4. shuffle (old step 15, unchanged)
    e = phi_correlation(edges, norm=NORM)
    sidx = {r: i for i, r in enumerate(nodes.rbd)}
    ei, ej = e.rbd_i.map(sidx).to_numpy(), e.rbd_j.map(sidx).to_numpy()
    M = comatrix([r for _, l in by_grade for r in l], sidx)
    assert (M[ei, ej] == e.weight.to_numpy()).all(), "lists do not reproduce the weights"
    phi_obs = phi_matrix(M, NORM)[ei, ej]
    assert np.abs(phi_obs - e.phi.to_numpy()).max() < 1e-12
    print(f"[{spec}] shuffling, seed {seed} ...")
    null1, w1 = null_stratified(by_grade, sidx, ei, ej, n_shuffles, tpf, seed, NORM)
    print(f"[{spec}] shuffling, seed {seed2} ...")
    null2, _ = null_stratified(by_grade, sidx, ei, ej, n_shuffles, tpf, seed2, NORM)
    p1, p2 = p_upper(phi_obs, null1), p_upper(phi_obs, null2)
    p_w = (1 + (w1 >= e.weight.to_numpy()).sum(axis=0)) / (n_shuffles + 1)
    e = e.assign(phi_null_mean=null1.mean(0), phi_null_sd=null1.std(0), w_null_mean=w1.mean(0),
                 p_shuffle=p1, p_shuffle_seed2=p2, p_shuffle_w=p_w,
                 shuffle_pass=(e.phi > 0) & (p1 <= 0.05),
                 shuffle_pass_seed2=(e.phi > 0) & (p2 <= 0.05),
                 V3=p_w <= 0.05,
                 ttest_pass_1tail=ttest_pass_one_tailed(e.phi, e.t, e.Mi, e.Mj))
    e["both_pass"] = e.shuffle_pass & e.ttest_pass
    e["both_pass_1tail"] = e.shuffle_pass & e.ttest_pass_1tail   # primary (decided 2026-12-10)
    e["shuffle_pass_bh"] = (e.phi > 0) & bh(p1)
    ec = phi_correlation(edges, norm="candia")   # replication columns (no shuffle test)
    e["phi_candia"] = ec.phi.to_numpy()
    e["ttest_pass_candia"] = ec.ttest_pass.to_numpy()
    e["ttest_pass_1tail_candia"] = ttest_pass_one_tailed(ec.phi, ec.t, ec.Mi, ec.Mj)

    out.append(f"\n== edge tests, φ normalisation: {NORM} "
               "(Z = Σ M_i, zero at the configuration expectation) ==")
    out.append(f"== ({n_shuffles} shuffles x 2 seeds, {tpf} trades per "
               f"family, {'stratified by grade' if len(niveles) > 1 else 'one grade'}) ==")
    out.append(f"  φ > 0: {(e.phi > 0).sum()} of {len(e)}; t-test (two-tailed): "
               f"{e.ttest_pass.sum()}; one-tailed: {e.ttest_pass_1tail.sum()}")
    out.append(f"  shuffle test (φ > 0, p <= 0.05): seed {seed} {e.shuffle_pass.sum()}, "
               f"seed {seed2} {e.shuffle_pass_seed2.sum()}; changing status "
               f"{(e.shuffle_pass != e.shuffle_pass_seed2).sum()}; with BH "
               f"{e.shuffle_pass_bh.sum()}")
    out.append(f"  shuffle on raw counts (V3): {e.V3.sum()}")
    out.append(f"  BOTH (Candia's full recipe): {e.both_pass.sum()}; t-test edges failing the "
               f"shuffle: {(e.ttest_pass & ~e.shuffle_pass).sum()}")
    out.append(f"  null φ: mean {null1.mean():.4f}, median sd {np.median(e.phi_null_sd):.4f}; "
               f"null mean weight / (Mi Mj / 2Z): median "
               f"{np.median(e.w_null_mean / (e.Mi * e.Mj / (2 * e.weight.sum()))):.2f} "
               f"(Z = sum of weights; Candia's φ = 0 sits at Mi Mj / Z, twice this)")
    out.append("")

    pe = edge_tests_path(city, year, spec)
    pphi, pw = null_paths(city, year, spec)
    pe.parent.mkdir(parents=True, exist_ok=True)
    e.to_parquet(pe, index=False)
    np.save(pphi, null1)
    np.save(pw, w1)
    return e


def main(city: str, year: int, diryear: int, specs) -> None:
    tag, ft = city_tag(city, year), file_tag(city, year)
    out = []
    for spec in specs:
        t0 = time.time()
        edge_tests(city, year, diryear, spec, out)
        print(f"[{spec}] done in {time.time() - t0:.0f} s")
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    txt = od / f"edge_tests_{ft}.txt"
    if list(specs) != GRADES:            # partial run: do not overwrite the full report
        txt = od / f"edge_tests_{ft}_{'_'.join(specs)}.txt"
    txt.write_text("\n".join(out))
    print("\n".join(out))
    print(f"wrote {proc_dir(STAGE, tag)} and {txt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--specs", nargs="+", default=GRADES, choices=GRADES)
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.specs)
