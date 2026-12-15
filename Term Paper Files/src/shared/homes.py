"""Families of a grade network and their homes (stage 40; later stage 60 and the survival
tests).

Moved from the class repo's src/21_home_null.py load_spec (logic unchanged):
  family_table      old lines 154-159 (old step 14 load_lists per nivel, singletons kept),
                    built on shared.networks.city_applications (comunas from
                    shared/config.py CITIES instead of one hard-coded comuna)
  attach_homes      old lines 160-166
  location_flags    old lines 194-197
New: home_school_distances (shared.geo.distances_km_between: bit-identical to the old
stacked distances_km slice, without the (F + N)^2 matrix), GEOREF.

Family = one applicant (mrun) of the spec's grades who listed >= 1 city school; its list is
the set of city schools it listed (continuity rows dropped, one entry per school).
Family-level data (mrun, home coordinates) never go to outputs/ (data/processed/ only).
"""

import numpy as np
import pandas as pd

from shared.config import SPECS
from shared.geo import distances_km_between
from shared.home_null import R_FAR
from shared.networks import city_applications
from shared.paths import PROC_DATA

# calidad_georef codes of the SAE applicants file (B1), from the class repo's
# docs/codebooks_text/ER_Admisión_B1_PUBL_2024.txt. 2024 counts (all applicants):
# 1: 277,948, 2: 117,441, 4: 33,497, 5: 44,596 (3 does not occur).
GEOREF = {1: "rooftop or range-interpolated",
          2: "geometric center",
          3: "several coherent answers, centered",
          4: "municipality coordinates imputed",
          5: "location shared by the user"}


def family_table(city: str, year: int, diryear: int, spec: str) -> pd.DataFrame:
    """One row per family: mrun, nivel, rbds (sorted list of the city schools it listed),
    singletons included. Row order: nivel in the spec's order, then mrun ascending (the
    order old step 21 drew its families in; it fixes the random stream of the null)."""
    app = city_applications(city, year, diryear, spec)
    rows = []
    for nv in SPECS[spec]["niveles"]:
        g = app[app.cod_nivel == nv]
        lists = g.drop_duplicates(["mrun", "rbd"]).groupby("mrun").rbd.apply(set)
        rows += [(m, nv, sorted(r)) for m, r in lists.items()]
    fam = pd.DataFrame(rows, columns=["mrun", "nivel", "rbds"])
    assert fam.mrun.is_unique, "a family spans grades"
    return fam


def attach_homes(fam: pd.DataFrame, year: int) -> pd.DataFrame:
    """Adds prio (prioritario), hlat, hlon (lat_con_error, lon_con_error) and georef
    (calidad_georef) from the applicants file; returns fam (changed in place)."""
    apl = pd.read_parquet(PROC_DATA / f"sae_{year}_applicants.parquet").set_index("mrun")
    a = apl.reindex(fam.mrun)
    assert a.prioritario.notna().all()
    fam["prio"] = a.prioritario.to_numpy().astype(int)
    fam["hlat"] = a.lat_con_error.to_numpy()
    fam["hlon"] = a.lon_con_error.to_numpy()
    fam["georef"] = a.calidad_georef.to_numpy().astype(int)
    return fam


def home_school_distances(fam: pd.DataFrame, nodes: pd.DataFrame) -> np.ndarray:
    """Great-circle km from every family's home (rows) to every school (columns, node
    order)."""
    return distances_km_between(fam.hlat.to_numpy(), fam.hlon.to_numpy(),
                                nodes.lat.to_numpy(), nodes.lon.to_numpy())


def location_flags(fam: pd.DataFrame, D: np.ndarray, r_far: float = R_FAR) -> pd.DataFrame:
    """Adds (old step 21 definitions, unchanged):
      nearest_km  km from home to the nearest school of the grade network;
      centroid    calidad_georef == 4 (municipality coordinates imputed);
      far         not centroid and nearest_km > r_far;
      located     neither centroid nor far (the old location rule).
    Which families a run treats as location-free is the stage script's choice (legacy:
    not located; new default: centroid only). Returns fam (changed in place)."""
    fam["nearest_km"] = D.min(axis=1)
    fam["centroid"] = fam.georef == 4
    fam["far"] = ~fam.centroid & (fam.nearest_km > r_far)
    fam["located"] = ~fam.centroid & ~fam.far
    return fam
