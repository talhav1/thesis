"""Build the companion interactive page (Prior_Study_Plan.md Sec. 5.3).

Reads the committed outputs (data/step3|4|6|7|8.json, tables/step2_*.csv, tables/step5_prior_set.csv,
explore/e7_*.csv; Step 7 borderline cells replaced by the E6 rerun),
adds reference values computed by core.py for the page's self-check, and writes
page/index.html from page/template.html (placeholder /*__DATA__*/).

The page recomputes every closed-form quantity itself and shows "checks ✓" only if
its values agree with the reference values below to 1e-6.

Run:  python prior_study/build_page.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import core
from step2_catalog import catalog_table

HERE = Path(__file__).resolve().parent
P_GRID = np.concatenate([np.geomspace(5e-4, 0.25, 70), np.linspace(0.25, 0.75, 41)[1:-1],
                         1 - np.geomspace(0.25, 5e-4, 70)])


def r(x, k=6):
    return np.round(np.asarray(x, dtype=float), k).tolist()


def catalog_curves():
    """Standardized quantile functions (median 0, IQR 1) of the 8 catalog curves on P_GRID."""
    out = []
    for name, qf, col in config.CATALOG:
        q25, q50, q75 = qf(0.25), qf(0.5), qf(0.75)
        out.append(dict(name=name, color=col, x=r((qf(P_GRID) - q50) / (q75 - q25))))
    return out


def reference_values():
    """Closed-form values at fixed (T, S) points, from core.py, for the page's self-check."""
    rng = np.random.default_rng([config.GLOBAL_SEED, 99])
    T = np.r_[core.T0, 2.2, 3.0, 3.0, rng.uniform(2.02, 6.0, 26)]
    S = np.r_[0.0, 0.0, 0.0, 0.6, rng.uniform(-0.9, 0.9, 26)]
    delta, u = core.delta_from_T(T), np.arctanh(S)
    rat, dif, conv = core.ratios(delta, u), core.differences(1.0, delta, u), core.conversions(delta, u)
    pts = []
    for i in range(len(T)):
        rec = dict(T_in=float(T[i]), S_in=float(S[i]), delta=float(delta[i]), u=float(u[i]))
        rec.update({k: float(v[i]) for k, v in rat.items()})
        rec.update({k: float(v[i]) for k, v in dif.items()})
        rec.update({k: float(v[i]) for k, v in conv.items()})
        q = core.anchors(0.0, 1.0, delta[i] * u[i], delta[i])
        rec["anchors"] = [float(a) for a in q]
        pts.append(rec)
    const = dict(SIGMA0=float(config.SIGMA0), Z=float(core.Z), B=float(core.B), A95=float(core.A95), A99=float(core.A99), T0=float(core.T0),
                 P2=float(core.P2), R_A=float(config.R_A), R_B=float(config.R_B), R_C=float(config.R_C))
    return dict(constants=const, points=pts)


def main():
    load = lambda f: json.loads((HERE / "data" / f).read_text())
    cat = catalog_table()   # full precision (the CSV is rounded to 6 significant digits)
    paths = pd.read_csv(HERE / "tables" / "step2_family_paths.csv")
    s5 = pd.read_csv(HERE / "tables" / "step5_prior_set.csv")
    s3, s4, s6, s7, s8 = (load(f"step{k}.json") for k in (3, 4, 6, 7, 8))
    # E6 (explore/e6_output.txt): rerun of the two borderline Step 7 cells with 5 x 2,000,000 draws
    # + quadrature. The committed data/step7.json is left as is; the page shows the rerun values.
    E6 = {("R", "Cloglog"): dict(pct_R95=0.0491, pct_R95_se=0.00007),
          ("R", "Beta(5,8)"): dict(pct_R05=0.2517, pct_R05_se=0.00014, cls="central 50%")}
    for c in s7["cells"]:
        if (c["prior"], c["curve"]) in E6:
            c.update(E6[(c["prior"], c["curve"])], borderline=False, note="E6 rerun (10M draws + quadrature)")
    ex = HERE / "explore"
    e7 = dict(gaps=pd.read_csv(ex / "e7_gaps.csv").round(4).to_dict(orient="records"),
              matrix=pd.read_csv(ex / "e7_matrix.csv")[["prior", "curve", "supplementary", "cls", "borderline"]].to_dict(orient="records"),
              rws5=pd.read_csv(ex / "e7_rws_step5.csv").round(4).to_dict(orient="records")[0],
              rws6=pd.read_csv(ex / "e7_rws_step6.csv").round(4).to_dict(orient="records")[0])
    # E9 (explore/e9_summary.csv): estimation pilot — q0.95 coverage vs the Step 7 class of the truth
    e9 = pd.read_csv(ex / "e9_summary.csv")[["truth", "design", "prior", "prior_pct_R95", "step7_class",
                                            "cov_q95", "se_cov_q95", "bias_q95", "width_q95"]].round(4).to_dict(orient="records")
    data = dict(
        provenance=dict(page_build=config.provenance(), step3=s3["provenance"], step4=s4["provenance"],
                        step6=s6["provenance"], step7=s7["provenance"], step8=s8["provenance"]),
        priors={k: {kk: float(vv) for kk, vv in v.items()} for k, v in config.PRIOR_SET.items()},
        reference=reference_values(),
        step2=dict(catalog=cat.to_dict(orient="records"),
                   paths=[dict(family=f, param=g.param.iloc[0], value=r(g.value, 4), T=r(g["T"]), H=r(g.H),
                               S=r(g.S)) for f, g in paths.groupby("family", sort=False)],
                   p_grid=r(P_GRID, 8), curves=catalog_curves()),
        step3=dict(measures=s3["measures"], draws=s3["draws"]),
        step4=dict(rows=s4["rows"], grid=s4["density_grid"], densities=s4["densities"]),
        step5=s5.drop(columns=[c for c in s5.columns if c.endswith("_se")]).round(6).to_dict(orient="records"),
        step6=dict(table=s6["table"], draws=s6["display_draws"], threshold=s6["threshold"]),
        step7=dict(priors=s7["priors"], curves=s7["curves"], cells=s7["cells"]),
        step8=dict(ls=s8["ls"], table=s8["table"], conversion=s8["conversion"], draws=s8["draws"]),
        e7=e7,
        e9=e9,
    )
    js = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    tpl = (HERE / "page" / "template.html").read_text()
    assert tpl.count("/*__DATA__*/") == 1
    out = HERE / "page" / "index.html"
    out.write_text(tpl.replace("/*__DATA__*/", "const DATA=" + js + ";"))
    print(f"wrote {out.relative_to(HERE.parent)}  ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
