"""Study settings shared by all stages: cities and network specifications."""

# Output files are named <name>_<CODE>_<year>: CODE is the city's three-letter code (its
# airport's IATA code) or NATIONAL for national tables.
NATIONAL = "CHL"   # ISO 3166 code of Chile

# Cities. code: three-letter designator used in output file names. comunas: directory
# comuna codes whose schools form the city network (a family's list is restricted to these
# schools). window (optional): map window override in degrees;
# without it the window is the extent of the city's schools (see shared.figures.map_window).
CITIES = {
    "antofagasta": dict(label="Antofagasta", code="ANF", comunas=[2101],
                        # urban area; one school ~13 km north is drawn at the map edge
                        window=dict(lat=(-23.70, -23.545))),
    "iquique_alto_hospicio": dict(label="Iquique + Alto Hospicio", code="IQQ",
                                  comunas=[1101, 1107]),
    "la_serena_coquimbo": dict(label="La Serena + Coquimbo", code="LSC", comunas=[4101, 4102],
                               # urban conurbation; Tongoy/Guanaqueros (~25-35 km SW) and
                               # distant Elqui-valley schools are drawn at the map edge
                               window=dict(lat=(-30.02, -29.855), lon=(-71.375, -71.195))),
    "gran_valparaiso": dict(label="Gran Valparaíso", code="VAP",
                            comunas=[5101, 5103, 5109, 5801, 5804]),
    "gran_concepcion": dict(label="Gran Concepción", code="CCP",
                            comunas=[8101, 8102, 8103, 8105, 8106, 8107, 8108, 8110, 8111, 8112]),
}


def file_tag(city: str, year) -> str:
    """Suffix of a city's output file names, e.g. ANF_2024 (fig_raw_markets_grades_ANF_2024.png)."""
    return f"{CITIES[city]['code']}_{year}"


def city_tag(city: str, year: int) -> str:
    """Folder name for one city and SAE year, e.g. antofagasta_2024."""
    assert city in CITIES, f"unknown city {city!r}; add it to shared/config.py CITIES"
    return f"{city}_{year}"


# Network specifications. niveles: SAE cod_nivel values included (None = all grades).
# keep_continuity: keep the rows the system adds for an applicant's current school
# (agregada_por_continuidad == 1). The family did not list that school, so every
# specification drops them except pooled_cortes, which mirrors Cortés (2026).
# short (optional): label for figure titles, where `label` is too long.
SPECS = {
    "pooled":        dict(niveles=None, keep_continuity=False, label="all grades"),
    "pooled_cortes": dict(niveles=None, keep_continuity=True,
                          label="all grades, system-added rows kept (as Cortés 2026)",
                          short="all grades + system-added rows"),
    "prek":   dict(niveles=[-1], keep_continuity=False, label="Pre-K"),
    "k":      dict(niveles=[0], keep_continuity=False, label="Kinder"),
    "b1":     dict(niveles=[1], keep_continuity=False, label="1° básico"),
    "b2_6":   dict(niveles=[2, 3, 4, 5, 6], keep_continuity=False, label="2°–6° básico"),
    "b7_8":   dict(niveles=[7, 8], keep_continuity=False, label="7°–8° básico"),
    "medio1": dict(niveles=[9], keep_continuity=False, label="1° medio"),
}
POOLED = ["pooled", "pooled_cortes"]
GRADES = ["prek", "k", "b1", "b2_6", "b7_8", "medio1"]
