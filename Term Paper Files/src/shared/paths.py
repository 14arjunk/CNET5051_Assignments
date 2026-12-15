"""Every path the pipeline uses, defined once.

Scripts live in src/<stage>/ and import this module after putting src/ on the
import path (two lines at the top of each script). Nothing else in a script should
build a path from its own location.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # src/shared/paths.py -> repository root

DATA = ROOT / "data"            # git-ignored; re-created by the pipeline
RAW = DATA / "raw"              # downloads, as published: RAW/<source>/<year>/
PROC = DATA / "processed"       # built from RAW by the pipeline
# stage 00, data preparation: national tables (sae_<year>_*.parquet, school attributes)
PROC_DATA = PROC / "00_data_preparation"


def raw_dir(source: str, year: int) -> Path:
    """Folder of one download: the original file (archive or .xlsx) and, for archives,
    its extracted contents. Sources:
      sae_applications         SAE admission files (MINEDUC): offer, applicants, lists, results
      school_directory         official school directory (MINEDUC Directorio Oficial)
      sep_priority_students    SEP subsidy summary: priority students per school (MINEDUC)
      ive_vulnerability_index  school vulnerability index IVE-SINAE (JUNAEB)
    """
    return RAW / source / str(year)

OUTPUTS = ROOT / "outputs"
# stage 00, data preparation: national profiles and coverage tables
OUT_DATA = OUTPUTS / "00_data_preparation"


def proc_dir(stage: str, city: str | None = None) -> Path:
    """Intermediate files of a stage: data/processed/<stage>/[<city>_<year>/]."""
    return PROC / stage / city if city else PROC / stage


def out_dir(stage: str, city: str | None = None) -> Path:
    """Results of a stage: outputs/<stage>/[<city>_<year>/]."""
    return OUTPUTS / stage / city if city else OUTPUTS / stage
