"""Step 04: build one school-level (RBD) attribute table for a directory year.

Joins three MINEDUC/JUNAEB sources into a tidy per-RBD table used to annotate
network nodes and to compare revealed markets against administrative units:
- Directorio Oficial : comuna, region, dependency, rural, coordinates, enrolment.
- SEP summary        : counts of priority / preferential / SEP-beneficiary pupils.
- JUNAEB IVE-SINAE   : school vulnerability share (basica / media sheets).

Run 01_download.py --directorio <y> --sep <y> --ive <y'> first.
IVE is published only as 2023 & 2025; pass the nearest available year via --ive.

Output: data/processed/00_data_preparation/school_attributes_<diryear>.parquet
        outputs/00_data_preparation/school_attributes_coverage_CHL_<diryear>.csv

Usage:  python src/00_data_preparation/04_school_attributes.py --directorio 2024 --sep 2024 --ive 2025
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared.paths
from shared.config import NATIONAL  # noqa: E402
from shared.paths import OUT_DATA, PROC_DATA, ROOT, raw_dir  # noqa: E402

DEPE2 = {1: "Municipal", 2: "Particular Subvencionado", 3: "Particular Pagado",
         4: "Corp. Adm. Delegada", 5: "SLEP"}


def read_directorio(year: int) -> pd.DataFrame:
    [path] = raw_dir("school_directory", year).rglob("*Directorio_Oficial*WEB.csv")
    d = pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False,
                    dtype=str)
    d.columns = d.columns.str.upper().str.strip()
    keep = {"RBD": "rbd", "NOM_RBD": "nombre", "COD_COM_RBD": "cod_comuna",
            "NOM_COM_RBD": "comuna", "COD_REG_RBD": "cod_region",
            "NOM_REG_RBD_A": "region", "COD_DEPE2": "cod_depe2",
            "RURAL_RBD": "rural", "LATITUD": "lat", "LONGITUD": "lon",
            "MAT_TOTAL": "matricula", "PAGO_MENSUAL": "pago_mensual",
            "ESTADO_ESTAB": "estado"}
    d = d[list(keep)].rename(columns=keep)
    for c in ["lat", "lon"]:  # stored as text with a decimal comma, " " = missing
        d[c] = pd.to_numeric(d[c].str.strip().str.replace(",", ".", regex=False),
                             errors="coerce")
    for c in ["rbd", "cod_comuna", "cod_region", "cod_depe2", "rural",
              "matricula", "estado"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    d["dependencia"] = d["cod_depe2"].map(DEPE2)
    return d


def read_sep(year: int) -> pd.DataFrame:
    [path] = raw_dir("sep_priority_students", year).rglob("*_SEP_*RBD*.csv")
    s = pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False)
    s.columns = s.columns.str.upper().str.strip()
    keep = {"RBD": "rbd", "N_PRIO": "sep_n_prio", "N_PREF": "sep_n_pref",
            "N_BEN": "sep_n_ben", "CLASIFICACION_SEP": "sep_clasificacion",
            "EE_GRATUITO": "ee_gratuito", "CONVENIO_SEP": "convenio_sep"}
    return s[list(keep)].rename(columns=keep)


def read_ive(year: int) -> pd.DataFrame:
    """IVE workbook: BASICA and MEDIA sheets, one RBD each, header near row 4-5.

    Some RBDs appear in both sheets (schools spanning both levels); we keep both
    columns and also a single coalesced `ive` (basica preferred, else media).
    """
    path = raw_dir("ive_vulnerability_index", year) / f"IVE-{year}.xlsx"
    out = {}
    for sheet, tag in [("BÁSICA", "basica"), ("MEDIA", "media")]:
        raw = pd.read_excel(path, sheet_name=sheet, header=None, nrows=8)
        hdr = next(i for i in range(len(raw))
                   if raw.iloc[i].astype(str).str.contains("ID_RBD").any())
        df = pd.read_excel(path, sheet_name=sheet, header=hdr)
        df.columns = [str(c).strip() for c in df.columns]
        ive_col = next(c for c in df.columns if c.upper().startswith("IVE-SINAE"))
        df = df[["ID_RBD", ive_col]].dropna(subset=["ID_RBD"])
        df["ID_RBD"] = df["ID_RBD"].astype(int)
        out[tag] = df.set_index("ID_RBD")[ive_col].rename(f"ive_{tag}")
    ive = pd.concat(out.values(), axis=1).reset_index().rename(columns={"ID_RBD": "rbd"})
    ive["ive"] = ive["ive_basica"].fillna(ive["ive_media"])
    return ive


def main(diryear: int, sepyear: int, iveyear: int) -> None:
    PROC_DATA.mkdir(parents=True, exist_ok=True)
    d = read_directorio(diryear)
    sep = read_sep(sepyear)
    ive = read_ive(iveyear)

    att = d.merge(sep, on="rbd", how="left").merge(ive, on="rbd", how="left")
    att["sep_share_prio"] = att["sep_n_prio"] / att["matricula"].where(att["matricula"] > 0)
    att.attrs = {}

    out = PROC_DATA / f"school_attributes_{diryear}.parquet"
    att.to_parquet(out, index=False)

    operating = att[(att.estado == 1) & (att.matricula > 0)]
    cov = pd.DataFrame({
        "n": [len(att), len(operating)],
        "has_coords": [att.lat.notna().mean(), operating.lat.notna().mean()],
        "has_ive": [att.ive.notna().mean(), operating.ive.notna().mean()],
        "has_sep": [att.sep_n_prio.notna().mean(), operating.sep_n_prio.notna().mean()],
    }, index=["all_rbd", "operating_with_matricula"]).round(3)
    outdir = OUT_DATA
    outdir.mkdir(parents=True, exist_ok=True)
    cov.to_csv(outdir / f"school_attributes_coverage_{NATIONAL}_{diryear}.csv")

    print(f"school_attributes_{diryear}: {len(att):,} RBDs -> {out.relative_to(ROOT)}")
    print("\nCoverage:\n", cov)
    print("\nDependency (operating):\n", operating.dependencia.value_counts(dropna=False))
    print("\nIVE by dependency (operating, mean):\n",
          operating.groupby("dependencia").ive.mean().round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directorio", type=int, default=2024)
    p.add_argument("--sep", type=int, default=2024)
    p.add_argument("--ive", type=int, default=2025)
    a = p.parse_args()
    main(a.directorio, a.sep, a.ive)
