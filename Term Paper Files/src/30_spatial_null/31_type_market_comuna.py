"""Stage 30, step 31: type-market descriptive table (ANF-only under primary double null, Step 3).

Step 3 demotion (docs/stage30_redesign.md §2.7, KNOWN_ISSUES S10):
  - Under the primary doubly constrained null (--null double), this binary type-market rule
    is an Antofagasta-only descriptive table. The area criterion does not transfer cleanly to
    5- and 10-comuna cities; cross-city type checks live in step 32 (32_type_far_pairs.py)
    and multi-comuna border effects (exp(beta) + secondary partition comuna metrics) live in
    step 30 (spatial_beta_<CODE>_<year>.csv).
  - Under the replication baseline (--null single), all cities remain runnable unchanged.
"""

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared
from shared.config import CITIES, GRADES, SPECS, city_tag, file_tag  # noqa: E402
from shared.networks import STAGE as NET_STAGE  # noqa: E402
from shared.networks import load_graph, school_flags  # noqa: E402
from shared.pairs import newman_expected  # noqa: E402
from shared.paths import PROC_DATA, out_dir  # noqa: E402

# step 30's paths (module name starts with a digit: load it by path)
_sp = importlib.util.spec_from_file_location("s30", Path(__file__).with_name("30_spatial_null.py"))
s30 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s30)
STAGE = s30.STAGE
PARTITIONS = ["raw_leiden", "spatial"]
PART_LABEL = {"raw_leiden": "raw Leiden (stage 10)", "spatial": "spatial null (step 30)"}
COMP_TITLE = {"raw_leiden": "raw Leiden", "spatial": "spatial null"}

RULES = """Rules (pre-specified; descriptive, no significance claimed):
(a) TYPE MARKET. copay = school_flags(...).copay == 1 (SAE offer, con_copago in any course
    of the grade); missing copay counts as not copay (number reported). Take the community
    holding the most copay schools (ties: every tied community reported). TYPE MARKET if
      (i)   it holds >= half of all copay schools in the network,
      (ii)  >= half of its schools are copay, and
      (iii) its copay schools lie in at least two areas.
    Areas: city with >= 2 comunas: the comunas (directory cod_comuna). One-comuna city:
    the northern and southern third of the grade network's schools by latitude
    (south: lat <= q(1/3), north: lat >= q(2/3), np.quantile, linear interpolation);
    (iii) requires copay schools in BOTH the northern and the southern third.
(b) COMUNA AGREEMENT (>= 2 comunas only). ARI, NMI (partition vs comuna); communities with
    schools from > 1 comuna, and schools on the minority side (outside the community's most
    common comuna); cross-comuna share of edge weight: observed sum_{i<j,diff} A_ij /
    sum_{i<j} A_ij; expected under Newman (zero-diagonal configuration
    expectation, row sums = k_i; S12) and spatial null (k_i k_j f(d_ij))
    as sum over different-comuna pairs / sum over all pairs; ratios observed / expected.
    Observed / expected (spatial) < 1: less cross-comuna co-application than distance and
    popularity predict."""


def composition_copay(path: Path, spec: str, title: str) -> pd.Series:
    """copay_offer per community from a composition table in a report (text)."""
    txt = path.read_text()
    block = re.search(rf"^\[{spec}\][^\n]*\n[\s\S]*?(?=\n\[|\Z)", txt, re.M).group(0)
    lines = block.split("\n")
    i = next(n for n, l in enumerate(lines) if f"composition ({title};" in l)
    cols = lines[i + 1].split()
    rows = {}
    for l in lines[i + 3:]:
        f = l.split()
        if not f or not re.fullmatch(r"\d+", f[0]) or len(f) != len(cols) + 1:
            break
        rows[int(f[0])] = int(f[1 + cols.index("copay_offer")])
    return pd.Series(rows)


def type_market(memb, copay, lat, comuna, multi):
    """Rows (one per community tied for the most copay schools) of the type-market test."""
    n_copay = int(copay.sum())
    if n_copay == 0:      # every community would tie at 0: no test
        return [dict(top_community=np.nan, tied=False, top_size=np.nan, copay_in_top=0,
                     copay_areas="", i_half_of_copay=False, ii_half_copay=False,
                     iii_two_areas=False, verdict="not applicable: no copay schools")]
    per = pd.Series(copay).groupby(memb).sum()
    top = per.index[per == per.max()]
    if multi:
        areas = sorted(pd.unique(comuna))
        area_of = np.asarray(comuna)
    else:
        q1, q2 = np.quantile(lat, [1 / 3, 2 / 3])
        area_of = np.where(lat >= q2, "north", np.where(lat <= q1, "south", "middle"))
        areas = ["north", "middle", "south"]
    rows = []
    for c in top:
        inc = memb == c
        size, cin = int(inc.sum()), int((inc & copay).sum())
        counts = {a: int(((area_of == a) & inc & copay).sum()) for a in areas}
        i = cin >= n_copay / 2
        ii = cin >= size / 2
        iii = (sum(v > 0 for v in counts.values()) >= 2 if multi
               else counts["north"] > 0 and counts["south"] > 0)
        rows.append(dict(top_community=int(c), tied=len(top) > 1, top_size=size,
                         copay_in_top=cin,
                         copay_areas="; ".join(f"{a}: {v}" for a, v in counts.items()),
                         i_half_of_copay=bool(i), ii_half_copay=bool(ii),
                         iii_two_areas=bool(iii),
                         verdict="TYPE MARKET" if (i and ii and iii) else "not a type market"))
    return rows


def comuna_agreement(memb, comuna, A, k, P):
    """Part (b) numbers for one partition."""
    memb, comuna = np.asarray(memb), np.asarray(comuna)
    codes = {c: n for n, c in enumerate(sorted(set(comuna)))}
    cint = [codes[c] for c in comuna]
    mint = [int(x) for x in memb]
    ari = ig.compare_communities(mint, cint, method="adjusted_rand")
    nmi = ig.compare_communities(mint, cint, method="nmi")
    mixed, minority = 0, 0
    for c in sorted(set(memb)):
        vc = pd.Series(comuna[memb == c]).value_counts()
        if len(vc) > 1:
            mixed += 1
            minority += int(vc.sum() - vc.iloc[0])
    iu = np.triu_indices(len(k), 1)
    diff = (comuna[:, None] != comuna[None, :])[iu]
    # Newman = zero-diagonal configuration expectation (S12), same as steps 30 and 32
    a, newman, spatial = A[iu], newman_expected(k)[iu], P[iu]
    # sanity: the Newman null reproduces the observed total weight over pairs i<j
    assert np.isclose(newman.sum(), a.sum(), rtol=1e-9), (newman.sum(), a.sum())
    # sanity: the spatial null reproduces the observed total weight
    assert np.isclose(spatial.sum(), a.sum(), rtol=1e-9), (spatial.sum(), a.sum())
    obs = a[diff].sum() / a.sum()
    exp_n = newman[diff].sum() / newman.sum()
    exp_s = spatial[diff].sum() / spatial.sum()
    return dict(ari_comuna=ari, nmi_comuna=nmi, communities_multi_comuna=mixed,
                schools_minority_side=minority, cross_share_observed=obs,
                cross_share_expected_newman=exp_n, cross_share_expected_spatial=exp_s,
                ratio_obs_newman=obs / exp_n, ratio_obs_spatial=obs / exp_s)


def main(city: str, year: int, diryear: int, null: str = "double") -> None:
    if null == "double" and CITIES[city]["code"] != "ANF":
        print(f"Step 31 (--null double) is ANF-only per docs/stage30_redesign.md §2.7 and "
              f"KNOWN_ISSUES S10. Skipping {city}: use step 32 (32_type_far_pairs.py) for "
              f"cross-city type checks and step 30 (spatial_beta) for comuna border metrics.")
        return
    tag, ft, suf = city_tag(city, year), file_tag(city, year), s30.null_suffix(null)
    od = out_dir(STAGE, tag)
    multi = len(CITIES[city]["comunas"]) >= 2
    mem = pd.read_csv(s30.membership_path(city, year, null))
    att = pd.read_parquet(PROC_DATA / f"school_attributes_{diryear}.parquet").set_index("rbd")
    reports = {"raw_leiden": out_dir(NET_STAGE, tag) / f"raw_markets_{ft}.txt",
               "spatial": od / f"spatial_null{suf}_{ft}.txt"}
    null_desc = (f"doubly constrained smooth {s30.PRIMARY_F_FORM} (P_ij = x_i x_j f(d_ij), row sums = k_i)"
                 if null == "double" else "singly constrained (P_ij = k_i k_j f(d_ij))")
    rules = RULES.replace("spatial null (k_i k_j f(d_ij))", f"spatial null ({null_desc})")
    scope_note = (" (ANF-only descriptive table; Step 3)" if null == "double" else "")
    out = [f"{CITIES[city]['label']}, SAE {year}: type-market test and comuna agreement{scope_note}, "
           f"per grade network, raw Leiden and spatial-null ({null}) partitions", "", rules, ""]
    rows = []
    for spec in GRADES:
        g, nodes = load_graph(city, year, spec)
        m_s = mem[mem.spec == spec].set_index("rbd").reindex(nodes.rbd)
        assert m_s.notna().all().all() and len(m_s) == len(nodes)
        flags = school_flags(year, diryear, spec, nodes.rbd.to_numpy())
        copay = (flags.copay == 1).to_numpy()
        n_missing = int(flags.copay.isna().sum())
        lat = nodes.lat.to_numpy()
        comuna = att.cod_comuna.reindex(nodes.rbd).to_numpy()
        assert pd.notna(comuna).all() and set(comuna) <= set(CITIES[city]["comunas"])
        out.append(f"[{spec}] {SPECS[spec]['label']}: {len(nodes)} schools; copay schools "
                   f"{int(copay.sum())}; copay missing {n_missing}")
        if not multi:
            q1, q2 = np.quantile(lat, [1 / 3, 2 / 3])
            n_s, n_n = int((lat <= q1).sum()), int((lat >= q2).sum())
            out.append(f"  latitude terciles: south third lat <= {q1:.4f} ({n_s} schools), "
                       f"north third lat >= {q2:.4f} ({n_n} schools)")
        if multi:
            A = np.array(g.get_adjacency(attribute="weight").data, dtype=float)
            k = A.sum(axis=1)
            npz = np.load(s30.null_path(city, year, spec, null))
            assert np.array_equal(npz["rbd"], nodes.rbd.to_numpy(dtype=np.int64)), (
                f"{spec}: saved null rbd order differs from stage-10 nodes")
            P = npz["P"]
        for part in PARTITIONS:
            memb = m_s[part].astype(int).to_numpy()
            comp = composition_copay(reports[part], spec, COMP_TITLE[part])
            per = pd.Series(copay).groupby(memb).sum()
            assert comp.sum() == copay.sum(), (spec, part, comp.sum(), copay.sum())
            assert comp.sort_index().equals(per.astype(int).sort_index()), (spec, part)
            base = dict(spec=spec, partition=part, n_schools=len(nodes),
                        n_communities=len(set(memb)), n_copay=int(copay.sum()),
                        n_copay_missing=n_missing)
            tm = type_market(memb, copay, lat, comuna, multi)
            ca = (comuna_agreement(memb, comuna, A, k, P) if multi else
                  dict(ari_comuna=np.nan, nmi_comuna=np.nan, communities_multi_comuna=np.nan,
                       schools_minority_side=np.nan, cross_share_observed=np.nan,
                       cross_share_expected_newman=np.nan,
                       cross_share_expected_spatial=np.nan, ratio_obs_newman=np.nan,
                       ratio_obs_spatial=np.nan))
            out.append(f"  {PART_LABEL[part]}: {base['n_communities']} communities")
            for r in tm:
                out.append(f"    (a) top copay community C{r['top_community']}"
                           f"{' (TIED)' if r['tied'] else ''}: {r['top_size']} schools, "
                           f"{r['copay_in_top']} copay of {base['n_copay']}; copay by area: "
                           f"{r['copay_areas']}")
                out.append(f"        (i) >= half of copay: {r['i_half_of_copay']}; "
                           f"(ii) >= half copay: {r['ii_half_copay']}; "
                           f"(iii) two areas: {r['iii_two_areas']}  ->  {r['verdict']}")
                rows.append({**base, **r, **ca})
            if multi:
                out.append(f"    (b) vs comuna: ARI {ca['ari_comuna']:.3f}, NMI "
                           f"{ca['nmi_comuna']:.3f}; {ca['communities_multi_comuna']} "
                           f"communities span > 1 comuna ({ca['schools_minority_side']} "
                           f"schools on the minority side)")
                out.append(f"        cross-comuna share of edge weight: observed "
                           f"{ca['cross_share_observed']:.4f}; expected Newman "
                           f"{ca['cross_share_expected_newman']:.4f}, spatial "
                           f"{ca['cross_share_expected_spatial']:.4f}; observed/expected: "
                           f"Newman {ca['ratio_obs_newman']:.3f}, spatial "
                           f"{ca['ratio_obs_spatial']:.3f}")
            else:
                out.append("    (b) comuna agreement: not applicable: one comuna")
        out.append("")

    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / f"type_market_comuna{suf}_{ft}.csv", index=False)
    text = "\n".join(out)
    (od / f"type_market_comuna{suf}_{ft}.txt").write_text(text + "\n")
    print(text)
    print(f"wrote {od}/type_market_comuna{suf}_{ft}.{{csv,txt}}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", default="antofagasta", choices=sorted(CITIES))
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--diryear", type=int, default=2024)
    p.add_argument("--null", default="double", choices=s30.NULL_CHOICES)
    a = p.parse_args()
    main(a.city, a.year, a.diryear, a.null)
