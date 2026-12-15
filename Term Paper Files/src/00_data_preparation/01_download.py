"""Step 01: download and extract every external input the pipeline uses.

Sources:
- SAE application files (MINEDUC): https://datosabiertos.mineduc.cl/sistema-de-admision-escolar-sae/
  File labels are the *application* year (e.g. SAE_2024 = "Postulantes 2024 -
  Admision 2025", i.e. families applied in 2024 for the 2025 school year).
- Directorio Oficial, SEP summary (MINEDUC) and IVE-SINAE (JUNAEB, via mirror).
- Candia et al. (2019) paper + supplement (reference only; nothing computes on them).

Each download goes to data/raw/<source>/<year>/ (sources: sae_applications, school_directory,
sep_priority_students, ive_vulnerability_index);
archives are extracted into the same folder, next to the original file. The Candia
paper goes to data/raw/literature/. Re-running skips anything already present.

Every file is checked against the SHA-256 recorded in CHECKSUMS below (taken
from the downloads the published results were computed on, 2026-09-23). The
sources are live websites, so a publisher can replace a file; a mismatch is
reported loudly and the script exits with status 1, but the file is kept.
A mismatch means downstream numbers may legitimately differ from the results.

Usage:
  python src/00_data_preparation/01_download.py --all                  # everything the pipeline needs
  python src/00_data_preparation/01_download.py 2024 2023 --directorio 2024 --ive 2025 --sep 2024 --literature
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/, for shared.paths
from shared.paths import RAW, ROOT, raw_dir  # noqa: E402

BASE = "https://datosabiertos.mineduc.cl/wp-content/uploads"
SAE_URLS = {
    2016: f"{BASE}/2021/12/SAE_2016.rar",
    2017: f"{BASE}/2021/12/SAE_2017.rar",
    2018: f"{BASE}/2021/12/SAE_2018.rar",
    2019: f"{BASE}/2021/12/SAE_2019.zip",
    2020: f"{BASE}/2021/12/SAE-2020.zip",
    2021: f"{BASE}/2022/02/SAE_2021.rar",
    2022: f"{BASE}/2023/03/SAE_2022.rar",
    2023: f"{BASE}/2024/04/SAE-2023.rar",
    2024: f"{BASE}/2025/04/SAE_2024.rar",
    2025: f"{BASE}/2026/03/SAE_2025.rar",
}
# Directorio Oficial de Establecimientos (one row per RBD, as of 30 April).
# Page: https://datosabiertos.mineduc.cl/directorio-de-establecimientos-educacionales/
DIRECTORIO_URLS = {
    2024: f"{BASE}/2024/11/Directorio-Oficial-EE-2024-.rar",  # trailing '-' is real
    2025: f"{BASE}/2025/11/Directorio-Oficial-EE-2025.rar",
}
# JUNAEB IVE-SINAE, school-level vulnerability share (via MINEDUC's
# comunidadescolar.cl mirror; junaeb.cl is unreachable). Plain .xlsx, no archive.
IVE_URLS = {
    2023: "https://www.comunidadescolar.cl/wp-content/uploads/2023/10/IVE-2023.xlsx",
    2025: "https://www.comunidadescolar.cl/wp-content/uploads/2025/10/IVE-2025.xlsx",
}
# MINEDUC SEP summary by school: priority/preferential/beneficiary counts per RBD.
# Page: https://datosabiertos.mineduc.cl/f-resumen-alumnos-preferentes-prioritarios-beneficiarios-sep-establecimiento/
SEP_URLS = {
    2024: f"{BASE}/2024/12/Resumen-SEP-2024.rar",
    2025: f"{BASE}/2026/01/Resumen-SEP-2025.rar",
}
# Candia, Encarnação & Pinheiro (2019), EPJ Data Science 8:39 (CC-BY). Springer
# blocks scripted access to the article PDF, so the main text comes from the
# Wayback Machine's 2020 capture (byte-identical to the copy the notes were
# written from); the supplement is served directly.
LITERATURE_URLS = {
    "candia2019_epjds.pdf":
        "https://web.archive.org/web/2020id_/https://epjdatascience.springeropen.com"
        "/track/pdf/10.1140/epjds/s13688-019-0218-4.pdf",
    "candia2019_supplement.pdf":
        "https://static-content.springer.com/esm/art%3A10.1140%2Fepjds%2Fs13688-019-0218-4"
        "/MediaObjects/13688_2019_218_MOESM1_ESM.pdf",
}

# SHA-256 of the files the published results were computed on (2026-09-23).
# Files not listed (Directorio 2025, IVE 2023, SEP 2025) were never used.
CHECKSUMS = {
    "SAE_2016.rar": "2672ef5d1801c9d20feb96e137a30f3e73b0f26794ecb6f602dc8669bd0e485a",
    "SAE_2017.rar": "96b4cc6a6e9c32bca39f70e194ac33b85e4490fa6ea309ec2d23fd30a71f0759",
    "SAE_2018.rar": "962691eaf3900a49855fcf475e3c35556d62a3860892cd6e56fd2952392d7c98",
    "SAE_2019.zip": "79df389c05e37b040c728dfc80bdc0dfd7ca1cbdde708710771e3e048e582f6e",
    "SAE-2020.zip": "c477f9061b8cd7cb9a3aee17ec0bfc66f335be2a656f48a0d0096e8bf66351ca",
    "SAE_2021.rar": "8bd459562803c6a57e60e51ecf8198beb212100400e8cdd058cbcfbf1aa29261",
    "SAE_2022.rar": "40cc01cd49b99090fc40175f2d9d28c1607f31ee7c19ad147455ca93bb0bca57",
    "SAE-2023.rar": "952903edd7f7ebf0d4a9ef850a248934e996d6ececb6e42b8e2143d6eb89fbc3",
    "SAE_2024.rar": "15db323cec4bbc7f1ad9677605996eed9568195adacf64df65a4ad8835c6ee59",
    "SAE_2025.rar": "2975f1041677d1fd648e5c88c44b9d2b0f42bd8864240636910af0527790bb15",
    "Directorio-Oficial-EE-2024-.rar": "5fb467c7cf2d513660ebe2297edc7de55395b2e2ad1b3618f4cc995fb5b3923f",
    "Resumen-SEP-2024.rar": "a8b21911300209d4068b08deaec2e81d6ce0b35b12cdea5a8f9679c1609b2894",
    "IVE-2025.xlsx": "cd2b34cfd916ce6e90965fc87b88b13a5d05d690d58f538ca8a3d779e916da07",
    "candia2019_epjds.pdf": "19503552cc44f2b8deb66d057924702c64f3101017921fb03e7662ae5d1ea690",
    "candia2019_supplement.pdf": "f459f2230c3c8f7e6cbf2a66e4b3c75dcded8d97ac60922681e67c388c5f3e9e",
}

# what `--all` fetches: exactly the inputs used by steps 02-07 and the figure
ALL = {"years": list(range(2016, 2026)), "directorio": [2024], "ive": [2025],
       "sep": [2024], "literature": True}

HEADERS = {"User-Agent": "Mozilla/5.0 (research download; CNET5050 term paper)"}


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest.name}")
        return dest
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def verify(path: Path) -> str:
    """Return 'ok', 'MISMATCH' or 'unrecorded' against CHECKSUMS."""
    want = CHECKSUMS.get(path.name)
    if want is None:
        print(f"  checksum: none recorded for {path.name}")
        return "unrecorded"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() == want:
        print("  checksum: ok")
        return "ok"
    print(f"  !!! CHECKSUM MISMATCH for {path.name}: the publisher's file differs from"
          f" the one the results were computed on.\n      got  {h.hexdigest()}\n      want {want}")
    return "MISMATCH"


def extract(archive: Path, outdir: Path) -> None:
    """Unpack `archive` into `outdir`, its own folder; skip if extracted files are already
    there. Hidden files (e.g. macOS .DS_Store) and partial downloads do not count."""
    if any(p != archive and not p.name.startswith(".") and p.suffix != ".part"
           for p in outdir.rglob("*")):
        print(f"  already extracted: {outdir.relative_to(ROOT)}")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    # macOS bsdtar (libarchive) handles both .zip and .rar
    subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(outdir)], check=True)
    print(f"  extracted to {outdir.relative_to(ROOT)}")


def main(years, directorio, ive, sep, literature) -> int:
    status = {}
    jobs = [(f"SAE {y}", SAE_URLS[y], raw_dir("sae_applications", y)) for y in years]
    jobs += [(f"Directorio {y}", DIRECTORIO_URLS[y], raw_dir("school_directory", y))
             for y in directorio]
    jobs += [(f"SEP {y}", SEP_URLS[y], raw_dir("sep_priority_students", y)) for y in sep]
    for label, url, outdir in jobs:
        print(label)
        outdir.mkdir(parents=True, exist_ok=True)
        archive = download(url, outdir / url.rsplit("/", 1)[1])
        status[archive.name] = verify(archive)
        extract(archive, outdir)
    for y in ive:  # plain xlsx, no extraction
        print(f"IVE {y}")
        raw_dir("ive_vulnerability_index", y).mkdir(parents=True, exist_ok=True)
        f = download(IVE_URLS[y], raw_dir("ive_vulnerability_index", y) / f"IVE-{y}.xlsx")
        status[f.name] = verify(f)
    if literature:
        (RAW / "literature").mkdir(parents=True, exist_ok=True)
        for name, url in LITERATURE_URLS.items():
            print(f"Literature {name}")
            f = download(url, RAW / "literature" / name)
            status[f.name] = verify(f)

    bad = [k for k, v in status.items() if v == "MISMATCH"]
    ok = sum(v == "ok" for v in status.values())
    print(f"\nChecksums: {ok} ok, {len(bad)} mismatched, "
          f"{sum(v == 'unrecorded' for v in status.values())} unrecorded")
    if bad:
        print("MISMATCHED FILES (results may not reproduce exactly):", ", ".join(bad))
        return 1
    return 0


def parse(argv: list[str]) -> dict:
    if argv == ["--all"]:
        return ALL
    buckets = {"years": [], "directorio": [], "ive": [], "sep": [], "literature": False}
    cur = "years"
    for a in argv:
        if a == "--literature":
            buckets["literature"] = True
        elif a.startswith("--"):
            cur = a[2:]
            if cur not in buckets:
                sys.exit(f"unknown option {a}; use --all, --directorio, --ive, --sep, --literature")
        else:
            buckets[cur].append(int(a))
    if not argv:
        buckets["years"] = [2024]
    return buckets


if __name__ == "__main__":
    b = parse(sys.argv[1:])
    sys.exit(main(b["years"], b["directorio"], b["ive"], b["sep"], b["literature"]))
