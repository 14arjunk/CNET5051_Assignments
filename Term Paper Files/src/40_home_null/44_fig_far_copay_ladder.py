"""Far copay-copay co-listing ratio R_CC across the null ladder, all five areas (CNET 5051 F13).

Reads saved outputs only (no nulls are rerun):
  - popularity only, no distance: outputs/40_home_null/<city>_2024/home_pair_tests_<CODE>_2024.csv
    (rung = home0, flat distance decay, code-4-free network)
  - strength only, no distance: outputs/30_spatial_null/<city>_2024/type_far_pairs_<CODE>_2024.csv
    (null = newman, the zero-diagonal configuration expectation)
  - strength + distance (rung 2): the same file, null = spatial in one-comuna ANF and
    spatial_beta (with the comuna border term) elsewhere
  - home locations + SES decay (rung 3): home_pair_tests, rung = home_ses
Far pairs are copay pairs at least the grade's median school-pair distance apart
(pairs_by = far_median in Stage 40, point = median in Stage 30); the pair sets match.

Intervals: Stage 30 rows carry 95% household-bootstrap CIs (ci_lo, ci_hi). Stage 40 rows carry
the null's 2.5-97.5% band of the expected count, shown here as observed / band (a null band,
not a confidence interval). Writes
  outputs/40_home_null/far_copay_ladder_2024.csv
  outputs/40_home_null/fig_far_copay_ladder_2024.png

Usage: python src/40_home_null/44_fig_far_copay_ladder.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from shared.config import GRADES  # noqa: E402
from shared.figures import FONT, MUTED, add_title, save  # noqa: E402

CITIES = [("antofagasta", "ANF", "Antofagasta"),
          ("iquique_alto_hospicio", "IQQ", "Iquique–Alto Hospicio"),
          ("la_serena_coquimbo", "LSC", "La Serena–Coquimbo"),
          ("gran_valparaiso", "VAP", "Gran Valparaíso"),
          ("gran_concepcion", "CCP", "Gran Concepción")]
GRADE_LABEL = {"prek": "Pre-K", "k": "Kinder", "b1": "1° básico", "b2_6": "2°–6°",
               "b7_8": "7°–8°", "medio1": "1° medio"}
RUNGS = [("home0", "Popularity only, no distance", "#9a9a94", "o"),
         ("newman", "Strength only, no distance", "#5b8db8", "s"),
         ("spatial", "Strength + distance (rung 2)", "#d0743c", "D"),
         ("home_ses", "Homes + SES decay (rung 3)", "#2e7d4f", "^")]


# Sparse cell, the Stage 30 rule (32_type_far_pairs.py): < 10 pairs or expected weight < 5.
# Stage 30 rows carry its own flag; Stage 40 rows get the same rule here.
MIN_PAIRS, MIN_EXPECTED = 10, 5.0


def rows_for(city, code, year):
    out = []
    home = pd.read_csv(ROOT / f"outputs/40_home_null/{city}_{year}/home_pair_tests_{code}_{year}.csv")
    home = home[(home.pairs_by == "far_median") & (home.set == "copay-copay")]
    for rung in ("home0", "home_ses"):
        for r in home[home.rung == rung].itertuples():
            lo = r.observed / r.null_hi if r.null_hi > 0 else np.nan
            hi = r.observed / r.null_lo if r.null_lo > 0 else np.nan
            out.append(dict(code=code, grade=r.spec, rung=rung, null_used=rung, pairs=r.pairs,
                            observed=r.observed, expected=r.expected, ratio=r.ratio,
                            lo=lo, hi=hi, interval="null band", p_upper=r.p_upper,
                            sparse=bool(r.pairs < MIN_PAIRS or r.expected < MIN_EXPECTED)))
    tfp = pd.read_csv(ROOT / f"outputs/30_spatial_null/{city}_{year}/type_far_pairs_{code}_{year}.csv")
    tfp = tfp[(tfp.measure == "excess") & (tfp["class"] == "CC") & (tfp.point == "median")]
    spatial = "spatial" if code == "ANF" else "spatial_beta"
    for rung, null in (("newman", "newman"), ("spatial", spatial)):
        for r in tfp[tfp.null == null].itertuples():
            out.append(dict(code=code, grade=r.spec, rung=rung, null_used=null, pairs=r.pairs,
                            observed=r.observed, expected=r.expected, ratio=r.value,
                            lo=r.ci_lo, hi=r.ci_hi, interval="household bootstrap 95% CI",
                            p_upper=np.nan, sparse=bool(r.sparse)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()

    df = pd.DataFrame([r for c, code, _ in CITIES for r in rows_for(c, code, a.year)])
    df["grade"] = pd.Categorical(df.grade, GRADES, ordered=True)
    df = df.sort_values(["code", "grade", "rung"])
    out_dir = ROOT / "outputs/40_home_null"
    df.to_csv(out_dir / f"far_copay_ladder_{a.year}.csv", index=False)

    plt.rcParams["font.family"] = FONT
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.4), sharey=True)
    offs = np.linspace(-0.27, 0.27, len(RUNGS))
    for ax, (_, code, name) in zip(axes, CITIES):
        sub = df[df.code == code]
        for (rung, label, color, marker), off in zip(RUNGS, offs):
            s = sub[sub.rung == rung].set_index("grade").reindex(GRADES)
            x = np.arange(len(GRADES)) + off
            y = s.ratio.to_numpy(float)
            lo, hi = s.lo.to_numpy(float), s.hi.to_numpy(float)
            sp = s["sparse"].fillna(False).to_numpy(bool)
            open_hi = ~np.isfinite(hi) & np.isfinite(y)        # null band reaches 0
            hi = np.where(open_hi, y, hi)
            err = np.clip(np.vstack([y - lo, hi - y]), 0, None)
            for mask, alpha in ((~sp, 1.0), (sp, 0.3)):
                if not mask.any():
                    continue
                ax.errorbar(x[mask], y[mask], yerr=err[:, mask], fmt=marker, ms=5, color=color,
                            ecolor=color, elinewidth=1, capsize=0, alpha=alpha,
                            label=label if alpha == 1.0 else None,
                            mfc=color if rung != "home0" else "white")
            for xi, yi in zip(x[open_hi], y[open_hi]):          # unbounded upper end
                ax.annotate("", (xi, yi * 2.2), (xi, yi), zorder=4,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1,
                                            mutation_scale=7))
            for xi, yi in zip(x[sp], y[sp]):
                ax.text(xi, yi * 1.18, "*", ha="center", va="bottom", fontsize=9, color=MUTED)
        ax.axhline(1, color="#191919", lw=0.8, zorder=0)
        ax.set_yscale("log")
        ax.set_xticks(range(len(GRADES)))
        ax.set_xticklabels([GRADE_LABEL[g] for g in GRADES], rotation=45, ha="right")
        ax.set_title(name, fontsize=11)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Observed / expected far copay–copay co-listing (log scale)")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.text(0.01, -0.07,
             "Far pairs: copay pairs at least the grade's median school-pair distance apart. Bars: "
             "household-bootstrap 95% CI (strength nulls) or null 2.5–97.5% band (home nulls); an arrow "
             "marks a band with no upper end. Rung 2 includes the comuna border term outside Antofagasta.\n"
             "* Faded: sparse cell (fewer than 10 pairs or expected weight below 5). Home-null columns use "
             "the network without code-4 (municipality-centroid) homes; strength columns use all families.\n"
             "The home nulls do not match projected school strength (issue H1). Rescaling them to "
             "observed strength lowers the ANF, CCP and VAP ratios and raises IQQ's (Section 5.2).",
             color=MUTED, fontsize=8, va="top", linespacing=1.5)
    add_title(fig, "Far copay–copay co-listing across the null ladder",
              sub="Observed over expected weight among far copay pairs, by area and grade")
    save(fig, out_dir / f"fig_far_copay_ladder_{a.year}.png", 200)
    print(df.groupby(["code", "rung"]).ratio.agg(["min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
