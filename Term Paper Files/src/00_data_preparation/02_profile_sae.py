"""Step 02: load raw SAE regular-stage files for one year, convert to parquet,
and write descriptive profile tables (counts, list lengths, node-unit checks).

Inputs : data/raw/sae_applications/<year>/{A1,B1,C1,D1}_*.csv
Outputs: data/processed/00_data_preparation/sae_<year>_{offer,applicants,applications,results}.parquet
         outputs/00_data_preparation/sae_profile_{by_grade,list_length}_CHL_<year>.csv  and a printed summary

Usage:  python src/00_data_preparation/02_profile_sae.py 2024
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared.paths
from shared.config import NATIONAL  # noqa: E402
from shared.paths import OUT_DATA, PROC_DATA, raw_dir  # noqa: E402

NIVEL = {-1: "Pre-K", 0: "K", 1: "1B", 2: "2B", 3: "3B", 4: "4B", 5: "5B",
         6: "6B", 7: "7B", 8: "8B", 9: "1M", 10: "2M", 11: "3M", 12: "4M"}


def read_sae(year: int, prefix: str) -> pd.DataFrame:
    """Read a regular-stage SAE csv (';'-delimited, decimal comma).

    Archives nest files in inconsistently named subfolders (SAE_2020 unpacks
    into 'SAE 2021/'), and some years carry a UTF-8 BOM, hence rglob + utf-8-sig.
    """
    [path] = raw_dir("sae_applications", year).rglob(f"{prefix}_*.csv")
    df = pd.read_csv(path, sep=";", decimal=",", low_memory=False,
                     na_values=[" ", ""], encoding="utf-8-sig")
    df.columns = df.columns.str.lower().str.strip()
    return df


def load(year: int) -> dict[str, pd.DataFrame]:
    PROC_DATA.mkdir(parents=True, exist_ok=True)
    names = {"A1": "offer", "B1": "applicants", "C1": "applications", "D1": "results"}
    out = {}
    for prefix, name in names.items():
        pq = PROC_DATA / f"sae_{year}_{name}.parquet"
        if pq.exists():
            out[name] = pd.read_parquet(pq)
        else:
            out[name] = read_sae(year, prefix)
            out[name].to_parquet(pq, index=False)
    return out


def profile(year: int) -> None:
    d = load(year)
    offer, apl, app, res = d["offer"], d["applicants"], d["applications"], d["results"]
    outdir = OUT_DATA
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== SAE {year} regular stage ===")
    for k, v in d.items():
        print(f"{k:13s} rows={len(v):>9,}  cols={list(v.columns)}")

    # --- headline counts -------------------------------------------------
    fam = app[app.agregada_por_continuidad == 0]
    print("\nApplicants (B1 rows):", f"{len(apl):,}", "| unique mrun:", f"{apl.mrun.nunique():,}")
    print("Applicants in C1:", f"{app.mrun.nunique():,}")
    print("Applicant-course rows (C1):", f"{len(app):,}")
    print("  added by system for continuity:", f"{(app.agregada_por_continuidad == 1).sum():,}")
    print("  family-listed rows:", f"{len(fam):,}")
    print("Distinct RBDs applied to (all rows):", f"{app.rbd.nunique():,}",
          "| family-listed:", f"{fam.rbd.nunique():,}")
    print("Distinct (rbd, cod_curso) applied to:", f"{app[['rbd','cod_curso']].drop_duplicates().shape[0]:,}")
    print("Distinct RBDs in offer (A1):", f"{offer.rbd.nunique():,}",
          "| (rbd, cod_curso) rows:", f"{len(offer):,}")

    # --- node-unit checks: same RBD listed more than once? ---------------
    per_app_rbd = fam.groupby(["mrun", "rbd"]).size()
    multi = per_app_rbd[per_app_rbd > 1]
    print("\n(applicant, rbd) pairs with >1 course listed:", f"{len(multi):,}",
          f"of {len(per_app_rbd):,} ({len(multi)/len(per_app_rbd):.2%})")
    print("Applicants with any repeated RBD:", f"{multi.index.get_level_values(0).nunique():,}")
    print("Applicants spanning >1 cod_nivel in C1:",
          f"{(app.groupby('mrun').cod_nivel.nunique() > 1).sum():,}")

    # courses per (rbd, nivel) in the offer
    cpr = offer.groupby(["rbd", "cod_nivel"]).size()
    print("Offer: share of (rbd, nivel) with >1 course:", f"{(cpr > 1).mean():.2%}",
          "| max:", cpr.max())

    # --- by grade ---------------------------------------------------------
    fam_len = fam.groupby(["mrun", "cod_nivel"]).size().rename("len_courses")
    fam_rbd_len = fam.groupby(["mrun", "cod_nivel"]).rbd.nunique().rename("len_rbds")
    all_len = app.groupby(["mrun", "cod_nivel"]).size().rename("len_all")
    L = pd.concat([all_len, fam_len, fam_rbd_len], axis=1).fillna(0).reset_index()

    g = L.groupby("cod_nivel")
    by_grade = pd.DataFrame({
        "applicants": g.size(),
        "rows_all": g.len_all.sum(),
        "rows_family": g.len_courses.sum(),
        "rbds_applied": fam.groupby("cod_nivel").rbd.nunique(),
        "rbds_offering": offer.groupby("cod_nivel").rbd.nunique(),
        "mean_len_rbds": g.len_rbds.mean().round(2),
        "median_len_rbds": g.len_rbds.median(),
        "p90_len_rbds": g.len_rbds.quantile(0.9),
        "max_len_rbds": g.len_rbds.max(),
        "share_len1": g.len_rbds.apply(lambda s: (s == 1).mean()).round(3),
        "share_len0_family": g.len_rbds.apply(lambda s: (s == 0).mean()).round(3),
        "pairs_for_projection": g.len_rbds.apply(lambda s: int((s * (s - 1) / 2).sum())),
        "share_prioritario": apl.groupby("cod_nivel").prioritario.mean().round(3),
    })
    by_grade.index = [f"{i} {NIVEL[i]}" for i in by_grade.index]
    by_grade.loc["TOTAL"] = [
        L.mrun.nunique(), len(app), len(fam), fam.rbd.nunique(), offer.rbd.nunique(),
        round(L.len_rbds.mean(), 2), L.len_rbds.median(), L.len_rbds.quantile(0.9),
        L.len_rbds.max(), round((L.len_rbds == 1).mean(), 3),
        round((L.len_rbds == 0).mean(), 3),
        int((L.len_rbds * (L.len_rbds - 1) / 2).sum()), round(apl.prioritario.mean(), 3)]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nBy entry grade (list length = distinct family-listed RBDs):")
    print(by_grade)
    by_grade.to_csv(outdir / f"sae_profile_by_grade_{NATIONAL}_{year}.csv")

    # list-length histogram per grade
    hist = (L.assign(len_rbds=L.len_rbds.clip(upper=15).astype(int))
             .pivot_table(index="len_rbds", columns="cod_nivel", values="mrun",
                          aggfunc="count", fill_value=0))
    hist.columns = [NIVEL[c] for c in hist.columns]
    hist.index = [str(i) if i < 15 else "15+" for i in hist.index]
    print("\nList-length histogram (distinct family RBDs, rows) x grade:")
    print(hist)
    hist.to_csv(outdir / f"sae_profile_list_length_{NATIONAL}_{year}.csv")

    # rank field sanity
    print("\npreferencia_postulante range (family rows):",
          fam.preferencia_postulante.min(), "-", fam.preferencia_postulante.max(),
          "| continuity rows rank range:",
          app.loc[app.agregada_por_continuidad == 1, "preferencia_postulante"].agg(["min", "max"]).tolist())
    gaps = (fam.groupby("mrun").preferencia_postulante
               .agg(lambda s: s.max() - s.min() + 1 != s.nunique()).mean())
    print("Share of applicants whose family ranks are non-contiguous:", f"{gaps:.3%}")

    # SES fields
    print("\nB1 prioritario distribution:", apl.prioritario.value_counts(dropna=False).to_dict())
    print("B1 calidad_georef:", apl.calidad_georef.value_counts(dropna=False).sort_index().to_dict()
          if "calidad_georef" in apl else "n/a")
    print("A1 con_copago share (rbd x course):", round(offer.con_copago.mean(), 3))


if __name__ == "__main__":
    profile(int(sys.argv[1]) if len(sys.argv) > 1 else 2024)
