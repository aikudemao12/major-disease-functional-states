#!/usr/bin/env python3
"""Create aggregate summaries of covariates, eligibility and source availability."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_analysis import (
    ROOT,
    RESULT,
    CACHE,
    SPEC,
    build_design,
    fit_prob,
    max_abs_smd,
    kish_ess,
    analysis_window,
)
from design_helpers import weighted_percentiles, SPECS


def summarize():
    contexts = []
    profiles = []
    availability = []
    strata_balance = []
    interviews = []
    support = []
    missing_patterns = []
    manifest = json.loads((RESULT / "task_manifest.json").read_text())
    for cfg in manifest:
        tid = cfg["task_id"]
        target = json.loads((RESULT / f"{tid}_target.json").read_text())
        for row in target["support_exclusions"]:
            support.append(
                dict(
                    task_id=tid,
                    cohort=cfg["cohort"],
                    population=cfg["population"],
                    domain=cfg["domain"],
                    analysis=cfg["scenario"],
                    **row,
                )
            )
        if not (
            cfg["population"] == "ge65"
            and cfg["domain"] == "composite"
            and cfg["scenario"] in ("primary", "prior_adl_support")
        ):
            continue
        d = pd.read_parquet(CACHE / f"{tid}.parquet")
        f = np.ones(len(d))
        X, _ = build_design(d, f, SPEC)
        p, _ = fit_prob(X, d.exposed.to_numpy(float), f, C=1e6, name="context PS")
        w = np.where(d.exposed.eq(1), 1 - p, p)
        if cfg["paired"]:
            for prior, sm in [
                ("none", d.pre_adl.eq(0).to_numpy()),
                ("limited", d.pre_adl.ge(1).to_numpy()),
            ]:
                ss = d[sm]
                ff = np.ones(len(ss))
                xx, _ = build_design(ss, ff, SPEC)
                pp, _ = fit_prob(
                    xx, ss.exposed.to_numpy(float), ff, C=1e6, name="stratum context PS"
                )
                ww = np.where(ss.exposed.eq(1), 1 - pp, pp)
                _, bb = max_abs_smd(ss, ww, SPEC)
                strata_balance.extend(
                    [dict(cohort=cfg["cohort"], prior_adl=prior, **x) for x in bb]
                )
            continue
        c = cfg["cohort"]
        d = d.assign(_weight=w)
        for g, gn in [(1, "report"), (0, "control")]:
            z = d[d.exposed.eq(g)]
            ww = z._weight.to_numpy()
            for tp in ("pre", "index", "post"):
                obs = z[f"{tp}_proxy"].notna()
                den = z[obs]
                contexts.append(
                    dict(
                        cohort=c,
                        group=gn,
                        kind="proxy",
                        variable=tp,
                        n=len(z),
                        n_observed=len(den),
                        count=int(den[f"{tp}_proxy"].ge(1).sum()),
                        unweighted=(
                            float(den[f"{tp}_proxy"].ge(1).mean())
                            if len(den)
                            else np.nan
                        ),
                        weighted=(
                            float(
                                np.average(
                                    den[f"{tp}_proxy"].ge(1), weights=den._weight
                                )
                            )
                            if len(den)
                            else np.nan
                        ),
                    )
                )
            for ageband, mask in [
                ("under50", z.age.lt(50)),
                ("50_64", z.age.between(50, 64.999999)),
                ("65_74", z.age.between(65, 74.999999)),
                ("75_84", z.age.between(75, 84.999999)),
                ("85plus", z.age.ge(85)),
            ]:
                contexts.append(
                    dict(
                        cohort=c,
                        group=gn,
                        kind="age_band",
                        variable=ageband,
                        n=len(z),
                        n_observed=len(z),
                        count=int(mask.sum()),
                        n_unique=int(z.loc[mask, "id"].nunique()),
                        unweighted=float(mask.mean()),
                        weighted=float(np.average(mask, weights=ww)),
                    )
                )
            for wave, zz in z.groupby("wave"):
                xx = zz.actual_interval_months.to_numpy(float)
                valid = np.isfinite(xx)
                wc = zz._weight.to_numpy()[valid]
                contexts.append(
                    dict(
                        cohort=c,
                        group=gn,
                        kind="next_wave_interval",
                        variable=str(wave),
                        n=len(zz),
                        n_observed=int(valid.sum()),
                        median=float(np.median(xx[valid])) if valid.any() else np.nan,
                        weighted_median=(
                            float(weighted_percentiles(xx[valid], [50], wc)[0])
                            if valid.any()
                            else np.nan
                        ),
                        minimum=float(xx[valid].min()) if valid.any() else np.nan,
                        maximum=float(xx[valid].max()) if valid.any() else np.nan,
                    )
                )
            xx = z.actual_interval_months.to_numpy(float)
            valid = np.isfinite(xx)
            contexts.append(
                dict(
                    cohort=c,
                    group=gn,
                    kind="next_wave_interval",
                    variable="overall",
                    n=len(z),
                    n_observed=int(valid.sum()),
                    median=float(np.median(xx[valid])),
                    weighted_median=float(
                        weighted_percentiles(xx[valid], [50], ww[valid])[0]
                    ),
                    minimum=float(xx[valid].min()),
                    maximum=float(xx[valid].max()),
                )
            )
            for var in (
                SPECS[SPEC]["num"]
                + SPECS[SPEC]["cat"]
                + [
                    "post_adl",
                    "post_care_conservative",
                    "post_care_explicit",
                    "post_wealth",
                    "post_iadl",
                    "pre2_adl",
                    "pre2_wealth",
                ]
            ):
                observed = z[var].notna()
                availability.append(
                    dict(
                        cohort=c,
                        group=gn,
                        variable=var,
                        n=len(z),
                        n_observed=int(observed.sum()),
                        n_missing=int((~observed).sum()),
                        pct_observed=float(observed.mean() * 100),
                        weighted_pct_observed=float(
                            np.average(observed, weights=ww) * 100
                        ),
                    )
                )
            cat = np.where(
                z.post_status.eq("died"),
                "died",
                np.where(
                    z.post_status.eq("alive_interviewed"), "alive_interviewed", "other"
                ),
            )
            for st in ["died", "alive_interviewed", "other"]:
                mask = cat == st
                interviews.append(
                    dict(
                        cohort=c,
                        population="ge65",
                        group=gn,
                        status=st,
                        n=int(mask.sum()),
                        pct=float(mask.mean() * 100),
                        n_denominator=len(z),
                    )
                )
        # Baseline inclusion comparison: preceding age>=65 versus analytic target; no individual records exported.
        raw = analysis_window(pd.read_parquet(CACHE / f"{c.lower()}_verified.parquet"))
        base = raw[raw.age.ge(65)].copy()
        included = set(zip(d.id, d.wave))
        flags = np.array([(i, wv) in included for i, wv in zip(base.id, base.wave)])
        for inc, label in [(True, "included"), (False, "excluded")]:
            zz = base[flags == inc]
            for g, gn in [(1, "report"), (0, "control")]:
                z = zz[zz.exposed.eq(g)]
                for var in [
                    "age",
                    "pre_adl",
                    "asinh_pre_wealth",
                    "female",
                    "education_harm",
                    "pre_mobil",
                    "pre_cog",
                    "pre_depress",
                    "pre_bmi",
                ]:
                    v = pd.to_numeric(z[var], errors="coerce")
                    profiles.append(
                        dict(
                            cohort=c,
                            inclusion=label,
                            group=gn,
                            variable=var,
                            n=len(z),
                            n_unique=z.id.nunique(),
                            n_observed=int(v.notna().sum()),
                            mean=float(v.mean()),
                            sd=float(v.std()),
                        )
                    )
        # Mutually exclusive essential-baseline missingness patterns.
        raw = raw[raw.age.ge(65)]
        for g, gn in [(1, "report"), (0, "control")]:
            z = raw[raw.exposed.eq(g)]
            patterns = np.array(
                [
                    ";".join(
                        k
                        for k, m in [
                            ("age", pd.isna(a)),
                            ("pre_adl", pd.isna(b)),
                            ("pre_wealth", pd.isna(cc)),
                        ]
                        if m
                    )
                    or "none"
                    for a, b, cc in zip(z.age, z.pre_adl, z.asinh_pre_wealth)
                ]
            )
            for pat, n in pd.Series(patterns).value_counts().items():
                missing_patterns.append(
                    dict(cohort=c, group=gn, pattern=pat, n=int(n), denominator=len(z))
                )
    for name, rows in [
        ("contextual_tables", contexts),
        ("covariate_availability", availability),
        ("included_excluded_profiles", profiles),
        ("prior_stratum_balance", strata_balance),
        ("interview_status", interviews),
        ("support_exclusions", support),
        ("essential_missing_patterns", missing_patterns),
    ]:
        columns = (
            [
                "task_id",
                "cohort",
                "population",
                "domain",
                "analysis",
                "stratum",
                "opportunity_cell",
                "reasons",
                "n_report",
                "n_control",
            ]
            if name == "support_exclusions" and not rows
            else None
        )
        pd.DataFrame(rows, columns=columns).to_csv(RESULT / f"{name}.csv", index=False)
    print(
        json.dumps(
            {
                name: len(rows)
                for name, rows in [
                    ("contextual_tables", contexts),
                    ("covariate_availability", availability),
                    ("included_excluded_profiles", profiles),
                    ("prior_stratum_balance", strata_balance),
                    ("interview_status", interviews),
                    ("support_exclusions", support),
                    ("essential_missing_patterns", missing_patterns),
                ]
            }
        )
    )


if __name__ == "__main__":
    summarize()
