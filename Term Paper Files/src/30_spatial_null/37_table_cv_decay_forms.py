"""CNET 5050 Table T4: household cross-validation comparison of the six distance-decay forms.

Reads the saved stage-30 model-selection output only (no refit, no new folds):
  outputs/30_spatial_null/cv_f_selection_<year>.csv
      one row per city x grade x form: cv_deviance_total (held-out Poisson deviance summed over
      the five household folds), zero_pred_hits, monotone
Writes
  outputs/30_spatial_null/table_cv_decay_forms_<year>.csv   (one row per form)
  outputs/30_spatial_null/table_cv_decay_forms_<year>.md
  outputs/30_spatial_null/table_cv_decay_forms_<year>.txt

Per form: networks with finite held-out deviance, zero-prediction events, total held-out
deviance over all 30 networks (infinite if any network is infinite), the median and maximum
percentage difference from monotone_spline over networks where both are finite, wins among the
monotone forms, and wins among all finite smooth forms (monotone forms plus spline_free).

Usage: python src/30_spatial_null/37_table_cv_decay_forms.py [--year 2024]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))   # src/, for shared
from shared.paths import out_dir  # noqa: E402

FORMS = ["exp", "power", "exp_power", "monotone_spline", "spline_free", "binned_20"]
LABEL = {"exp": "Exponential", "power": "Power", "exp_power": "Exponential × power",
         "monotone_spline": "Monotone I-spline (primary)", "spline_free": "Unconstrained spline",
         "binned_20": "20 distance bins"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    y = ap.parse_args().year
    od = out_dir("30_spatial_null")
    cv = pd.read_csv(od / f"cv_f_selection_{y}.csv")
    cv["net"] = cv.code + "_" + cv.spec
    wide = cv.pivot(index="net", columns="form", values="cv_deviance_total")[FORMS]
    assert len(wide) == 30, len(wide)
    mono = [f for f in FORMS if bool(cv[cv.form == f].monotone.iloc[0])]
    win_mono = wide[mono].idxmin(axis=1).value_counts()
    win_smooth = wide[mono + ["spline_free"]].idxmin(axis=1).value_counts()
    rows = []
    for f in FORMS:
        v = wide[f]
        fin = np.isfinite(v)
        pct = 100 * (v[fin] - wide.monotone_spline[fin]) / wide.monotone_spline[fin]
        rows.append(dict(form=f, label=LABEL[f], monotone=f in mono,
                         n_finite=int(fin.sum()),
                         zero_pred_hits=int(cv[cv.form == f].zero_pred_hits.sum()),
                         total_cv_deviance=float(v.sum()) if fin.all() else np.inf,
                         median_pct_vs_monotone_spline=float(pct.median()),
                         max_pct_vs_monotone_spline=float(pct.max()),
                         min_pct_vs_monotone_spline=float(pct.min()),
                         wins_among_monotone=int(win_mono.get(f, 0)) if f in mono else np.nan,
                         wins_among_smooth=int(win_smooth.get(f, 0))
                         if f in mono + ["spline_free"] else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(od / f"table_cv_decay_forms_{y}.csv", index=False)

    def fmt_int(x):
        return "–" if pd.isna(x) else f"{int(x)}"

    md = ["| Decay form | Monotone | Finite networks | Zero-prediction events | Total held-out deviance "
          "| Median difference from I-spline | Wins among monotone forms |",
          "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        tot = "∞" if not np.isfinite(r.total_cv_deviance) else f"{r.total_cv_deviance:,.1f}"
        med = "0 (reference)" if r.form == "monotone_spline" else (f"{r.median_pct_vs_monotone_spline:+.3f}%" if abs(r.median_pct_vs_monotone_spline) < 0.01 else f"{r.median_pct_vs_monotone_spline:+.2f}%")
        md.append(f"| {r.label} | {'yes' if r.monotone else 'no'} | {r.n_finite}/30 | "
                  f"{r.zero_pred_hits} | {tot} | {med} | {fmt_int(r.wins_among_monotone)} |")
    note = ("Five-fold household-cluster cross-validation over the 30 grade networks. Median "
            "difference is (form − I-spline) / I-spline in held-out deviance, over networks where "
            "both are finite; negative means lower deviance than the I-spline.")
    mdtxt = "\n".join(md) + "\n\n" + note + "\n"
    (od / f"table_cv_decay_forms_{y}.md").write_text(mdtxt, encoding="utf-8")
    sf = t.set_index("form")
    extra = [f"spline_free vs monotone_spline total: "
             f"{sf.loc['spline_free', 'total_cv_deviance']:.1f} vs "
             f"{sf.loc['monotone_spline', 'total_cv_deviance']:.1f} "
             f"({100 * (sf.loc['monotone_spline', 'total_cv_deviance'] - sf.loc['spline_free', 'total_cv_deviance']) / sf.loc['spline_free', 'total_cv_deviance']:.4f}% lower for spline_free); "
             f"largest cost of monotonicity in one network "
             f"{-sf.loc['spline_free', 'min_pct_vs_monotone_spline']:.3f}%"]
    txt = "\n".join([f"Household CV comparison of decay forms, SAE {y}",
                     "Script: src/30_spatial_null/37_table_cv_decay_forms.py "
                     "(reads cv_f_selection_<year>.csv)", "", mdtxt, *extra, "",
                     t.round(4).to_string(index=False)]) + "\n"
    (od / f"table_cv_decay_forms_{y}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
