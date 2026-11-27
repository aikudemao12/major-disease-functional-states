#!/usr/bin/env python3
"""Aggregate observed descriptive contrasts; no outcome models and no bootstrap."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_analysis import ROOT, RESULT, CACHE, SPEC, build_design, fit_prob, COHORTS
from design_helpers import SPECS, weighted_percentiles


def mean_sd(y, w=None):
    m = np.isfinite(y)
    if w is None:
        return (
            (float(np.mean(y[m])), float(np.std(y[m], ddof=1)))
            if m.sum() > 1
            else (np.nan, np.nan)
        )
    m &= np.isfinite(w) & (w > 0)
    if not m.any():
        return np.nan, np.nan
    mu = float(np.average(y[m], weights=w[m]))
    return mu, float(np.sqrt(np.average((y[m] - mu) ** 2, weights=w[m])))


def main():
    rows = []
    descript = []
    for cohort in COHORTS:
        d = pd.read_parquet(CACHE / f"{cohort}_ge65_composite_primary.parquet")
        a = d.exposed.to_numpy()
        y = d.died_next.to_numpy(float)
        alive = y == 0
        fo = alive & d.post_adl.notna().to_numpy()
        joint = (y == 1) | fo
        cc, _ = pd.factorize(d.household_component, sort=True)
        nc = cc.max() + 1
        function = d.post_adl.to_numpy(float)
        outcomes = {
            "death": (y, np.isfinite(y), "pp", "known-vital-status observations", True),
            "dfs": (
                np.where(y == 1, 0, (function == 0).astype(float)),
                joint,
                "pp",
                "observed joint death/ADL observations",
                True,
            ),
            "alive_limited": (
                np.where(y == 1, 0, (function >= 1).astype(float)),
                joint,
                "pp",
                "observed joint death/ADL observations",
                True,
            ),
            "adl_change": (
                d.adl_change.to_numpy(float),
                fo,
                "ADL_items",
                "observed ADL among interviewed survivors",
                False,
            ),
            "wealth_change": (
                d.asinh_wealth_change.to_numpy(float),
                alive,
                "IHS_units",
                "observed wealth change among interviewed survivors",
                False,
            ),
            "care": (
                d.post_care_conservative.to_numpy(float),
                alive,
                "pp",
                "observed conservative care indicator among interviewed survivors",
                True,
            ),
            "care_explicit": (
                d.post_care_explicit.to_numpy(float),
                alive,
                "pp",
                "both care components explicitly binary among interviewed survivors",
                True,
            ),
        }
        for outcome, (yy, obs, unit, target, binary) in outcomes.items():
            obs = obs & np.isfinite(yy)
            means = {}
            scores = np.zeros(nc)
            counts = {}
            for g, gn, sign in [(1, "report", 1), (0, "control", -1)]:
                m = obs & (a == g)
                mu = float(np.mean(yy[m]))
                means[gn] = mu
                scores += np.bincount(
                    cc, weights=np.where(m, sign * (yy - mu) / m.sum(), 0), minlength=nc
                )
                counts[f"n_eligible_{gn}"] = int((a == g).sum())
                counts[f"n_observed_{gn}"] = int(m.sum())
                counts[f"n_missing_{gn}"] = int((a == g).sum() - m.sum())
                counts[f"n_unique_observed_{gn}"] = int(d.loc[m, "id"].nunique())
                counts[f"observed_events_{gn}"] = (
                    int(np.sum(yy[m])) if binary else np.nan
                )
            scale = 100 if binary else 1
            est = (means["report"] - means["control"]) * scale
            se = float(np.sqrt(scores @ scores * nc / max(nc - 1, 1))) * scale
            rows.append(
                dict(
                    cohort=cohort,
                    population="ge65",
                    domain="composite",
                    prior_adl="all",
                    outcome=outcome,
                    report_mean=means["report"] * scale,
                    control_mean=means["control"] * scale,
                    estimate=est,
                    ci_low=est - 1.95996398454 * se,
                    ci_high=est + 1.95996398454 * se,
                    unit=unit,
                    target=target,
                    method="unweighted observed descriptive contrast; corrected connected-household sandwich normal 95% CI; different denominator from eligible regression completion",
                    B_valid=0,
                    **counts,
                )
            )
        f = np.ones(len(d))
        X, _ = build_design(d, f, SPEC)
        p, _ = fit_prob(X, a.astype(float), f, C=1e6, name="descriptive PS")
        w = np.where(a == 1, 1 - p, p)
        metapath = RESULT / f"{cohort}_ge65_composite_primary_point_meta.json"
        meta = json.loads(metapath.read_text())
        # Keep fitted propensity and observed secondary sample fixed: diagnostic variance only.
        for outcome, column in [
            ("wealth_change", "asinh_wealth_change"),
            ("adl_change", "adl_change"),
            ("care", "post_care_conservative"),
        ]:
            yy = d[column].to_numpy(float)
            mask = alive & np.isfinite(yy)
            scale = 100 if outcome == "care" else 1.0
            score = np.zeros(nc)
            level = {}
            for g, sign in [(1, 1), (0, -1)]:
                mm = mask & (a == g)
                mu = float(np.average(yy[mm], weights=w[mm]))
                level[g] = mu
                ss = np.where(mm, sign * w * (yy - mu) / w[mm].sum(), 0)
                score += np.bincount(cc, weights=ss, minlength=nc)
            est = (level[1] - level[0]) * scale
            se = float(np.sqrt(score @ score * nc / max(nc - 1, 1))) * scale
            meta["_diagnostics"]["conditional"][f"all|{outcome}|difference|"] = {
                "ci_low": est - 1.95996398454 * se,
                "ci_high": est + 1.95996398454 * se,
                "estimate": est,
                "method": "fixed fitted propensity weights, observed-survivor conditional sample, connected-household sandwich diagnostic; not primary inference",
            }
        metapath.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        for g, gn in [(1, "report"), (0, "control")]:
            gm = a == g
            for var in list(
                dict.fromkeys(
                    SPECS[SPEC]["num"]
                    + [
                        "pre_adl",
                        "pre_iadl",
                        "wave",
                        "actual_interval_months",
                        "pre2_adl",
                        "post_adl",
                        "pre_care_conservative",
                        "post_care_conservative",
                    ]
                )
            ):
                yy = d[var].to_numpy(float)
                m = gm & np.isfinite(yy)
                mu, sd = mean_sd(yy[m])
                wm, ws = mean_sd(yy[m], w[m])
                q = weighted_percentiles(yy[m], [25, 50, 75], np.ones(m.sum()))
                wq = weighted_percentiles(yy[m], [25, 50, 75], w[m])
                descript.append(
                    dict(
                        cohort=cohort,
                        group=gn,
                        variable=var,
                        n=int(gm.sum()),
                        n_observed=int(m.sum()),
                        unweighted_mean=mu,
                        unweighted_sd=sd,
                        weighted_mean=wm,
                        weighted_sd=ws,
                        q1=q[0],
                        median=q[1],
                        q3=q[2],
                        weighted_q1=wq[0],
                        weighted_median=wq[1],
                        weighted_q3=wq[2],
                        weighted_sd_definition="sqrt(sum(w*(x-weighted_mean)^2)/sum(w))",
                    )
                )
            for wave, z in d[gm].groupby("wave"):
                inds = z.index.to_numpy()
                yy = z.actual_interval_months.to_numpy(float)
                m = np.isfinite(yy)
                q = weighted_percentiles(yy[m], [25, 50, 75], np.ones(m.sum()))
                wq = weighted_percentiles(yy[m], [25, 50, 75], w[inds][m])
                descript.append(
                    dict(
                        cohort=cohort,
                        group=gn,
                        variable=f"interval_wave_{wave}",
                        n=len(z),
                        n_observed=int(m.sum()),
                        q1=q[0],
                        median=q[1],
                        q3=q[2],
                        weighted_q1=wq[0],
                        weighted_median=wq[1],
                        weighted_q3=wq[2],
                    )
                )
    pd.DataFrame(rows).to_csv(
        RESULT / "unweighted_observed_descriptives.csv", index=False
    )
    pd.DataFrame(descript).to_csv(
        RESULT / "numeric_descriptive_profiles.csv", index=False
    )
    print({"observed_contrasts": len(rows), "numeric_profile_rows": len(descript)})


if __name__ == "__main__":
    main()
