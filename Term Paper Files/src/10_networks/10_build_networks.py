"""Stage 10, step 10: build the school x school co-application networks for one city.

One network per spec in shared/config.py SPECS:
  pooled, pooled_cortes             all grades (pooled_cortes keeps system-added rows, as Cortés 2026)
  prek, k, b1, b2_6, b7_8, medio1   one grade or grade group each
Projection: shared/networks.py (M = B^T B; continuity rows dropped except pooled_cortes).

Each block also reports how many listings of the city's families go to schools outside
the city (and to which comunas): a check that the city's comunas capture its families'
choice sets (shared/config.py CITIES).

Inputs : data/processed/00_data_preparation/ (sae_<year>_*, school_attributes_<diryear>)
Outputs: data/processed/10_networks/<city>_<year>/<spec>_{edges,nodes}.parquet
         outputs/10_networks/<city>_<year>/networks_<CODE>_<year>.txt  (one block per spec)

Usage:  python src/10_networks/10_build_networks.py --city antofagasta --year 2024
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, SPECS, city_tag, file_tag  # noqa: E402
from shared.networks import (STAGE, city_applications, network_paths, outside_listings,  # noqa: E402
                             project)
from shared.paths import out_dir  # noqa: E402


def main(city: str, year: int, diryear: int) -> None:
    tag = city_tag(city, year)
    out = [f"{CITIES[city]['label']} (comunas {CITIES[city]['comunas']}), SAE {year}", ""]
    for spec, cfg in SPECS.items():
        g = city_applications(city, year, diryear, spec)
        edges, nodes, info = project(g, year, diryear)
        ol = outside_listings(city, year, diryear, spec)
        pe, pn = network_paths(city, year, spec)
        pe.parent.mkdir(parents=True, exist_ok=True)
        edges.to_parquet(pe, index=False)
        nodes.to_parquet(pn, index=False)
        n = len(nodes)
        top = edges.nlargest(1, "weight").iloc[0]
        out += [f"[{spec}] {cfg['label']}: {info['families']:,} families, {n} schools",
                f"  families listing only 1 city school (add no edges): {info['singletons']:,} "
                f"({info['singletons'] / info['families']:.1%}); mean city-list length "
                f"{info['mean_len']:.2f}",
                f"  edges {len(edges):,} of {n * (n - 1) // 2:,} possible "
                f"(density {len(edges) / (n * (n - 1) / 2):.2f}); w=1 "
                f"{(edges.weight == 1).mean():.1%}, median w {int(edges.weight.median())}, "
                f"max w {edges.weight.max()}",
                f"  coords for {nodes.lat.notna().sum()}/{n} schools; prioritario share of "
                f"listings {nodes.n_prio.sum() / nodes.popularity.sum():.1%} "
                f"(families with missing flag: {info['prio_missing']})",
                f"  heaviest edge: {top.rbd_i} -- {top.rbd_j}, weight {top.weight}",
                f"  listings outside the city by its {ol['families']:,} families: {ol['outside']:,} "
                f"of {ol['listings']:,} ({ol['outside'] / ol['listings']:.1%}), by "
                f"{ol['families_outside']:,} families; top comunas: "
                + (", ".join(f"{c} {n}" for c, n in ol["top"]) or "none"), ""]
    od = out_dir(STAGE, tag)
    od.mkdir(parents=True, exist_ok=True)
    txt = od / f"networks_{file_tag(city, year)}.txt"
    txt.write_text("\n".join(out))
    print("\n".join(out))
    print(f"wrote {pe.parent} and {txt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    a = p.parse_args()
    main(a.city, a.year, a.diryear)
