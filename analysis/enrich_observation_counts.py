#!/usr/bin/env python3
"""Classify measurement missingness, death-inapplicability and unknown vital status."""

import json
import numpy as np
import pandas as pd
from run_analysis import RESULT, CACHE, atomic_json


def run():
    manifest = json.loads((RESULT / "task_manifest.json").read_text())
    points = []
    for cfg in manifest:
        tid = cfg["task_id"]
        d = pd.read_parquet(CACHE / f"{tid}.parquet")
        for suffix in ("point", "final"):
            path = RESULT / f"{tid}_{suffix}.csv"
            if not path.exists():
                continue
            t = pd.read_csv(path).fillna({"timepoint": ""})
            orig = t[["estimate", "ci_low", "ci_high"]].copy()
            for i, r in t.iterrows():
                secondary = r.outcome in (
                    "adl_change",
                    "wealth_change",
                    "care",
                    "care_explicit",
                ) or (r.outcome == "adl_mean" and r.timepoint == "post")
                sm = (
                    d.pre_adl.eq(0)
                    if r.prior_adl == "none"
                    else (
                        d.pre_adl.ge(1)
                        if r.prior_adl == "limited"
                        else pd.Series(True, index=d.index)
                    )
                )
                col = {
                    "adl_change": "post_adl",
                    "wealth_change": "asinh_wealth_change",
                    "care": "post_care_conservative",
                    "care_explicit": "post_care_explicit",
                    "adl_mean": "post_adl",
                }.get(r.outcome)
                for g, gn in [(1, "report"), (0, "control")]:
                    gg = sm & d.exposed.eq(g)
                    t.loc[i, f"n_not_applicable_death_{gn}"] = (
                        int((gg & d.died_next.eq(1)).sum()) if secondary else 0
                    )
                    t.loc[i, f"n_unknown_vital_{gn}"] = int(
                        (gg & d.died_next.isna()).sum()
                    )
                    if secondary:
                        t.loc[i, f"n_missing_{gn}"] = int(
                            (gg & d.died_next.eq(0) & d[col].isna()).sum()
                        )
                t.loc[i, "observation_count_definition"] = (
                    "secondary: n_missing counts known survivors lacking the measure; deaths not applicable and unknown vital status separate"
                    if secondary
                    else "state or timepoint observation count as defined by outcome; unknown vital count is a subset where applicable"
                )
            assert t[["estimate", "ci_low", "ci_high"]].equals(orig), tid
            t.to_csv(path, index=False)
            if suffix == "point":
                points.append(t)
        path = RESULT / f"{tid}_point_meta.json"
        meta = json.loads(path.read_text())
        for key, m in meta.items():
            if key.startswith("_") or key.count("|") != 3:
                continue
            prior, outcome, group, tp = key.split("|")
            secondary = outcome in (
                "adl_change",
                "wealth_change",
                "care",
                "care_explicit",
            ) or (outcome == "adl_mean" and tp == "post")
            if not secondary:
                continue
            sm = (
                d.pre_adl.eq(0)
                if prior == "none"
                else (
                    d.pre_adl.ge(1)
                    if prior == "limited"
                    else pd.Series(True, index=d.index)
                )
            )
            if group != "difference":
                sm &= d.exposed.eq(1 if group == "report" else 0)
            col = {
                "adl_change": "post_adl",
                "wealth_change": "asinh_wealth_change",
                "care": "post_care_conservative",
                "care_explicit": "post_care_explicit",
                "adl_mean": "post_adl",
            }[outcome]
            m["n_missing"] = int((sm & d.died_next.eq(0) & d[col].isna()).sum())
            m["n_not_applicable_death"] = int((sm & d.died_next.eq(1)).sum())
            m["n_unknown_vital"] = int((sm & d.died_next.isna()).sum())
        atomic_json(path, meta)
    pd.concat(points, ignore_index=True).to_csv(RESULT / "point_flat.csv", index=False)
    schema_path = RESULT / "schema.json"
    if schema_path.exists():
        schema = json.loads(schema_path.read_text())
        schema["columns"] = pd.concat(points, ignore_index=True).columns.tolist()
        schema["secondary_observation_counts"] = (
            "n_missing counts known survivors lacking the measurement; death-not-applicable and unknown vital status are separate fields."
        )
        schema["prior_ADL_target"] = (
            "stratum-specific eligible overlap populations within shared supported opportunity cells; paired marginal contrast"
        )
        schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2))
    p = RESULT / "unweighted_observed_descriptives.csv"
    t = pd.read_csv(p)
    for i, r in t.iterrows():
        d = pd.read_parquet(CACHE / f"{r.cohort}_ge65_composite_primary.parquet")
        secondary = r.outcome in (
            "adl_change",
            "wealth_change",
            "care",
            "care_explicit",
        )
        for g, gn in [(1, "report"), (0, "control")]:
            gg = d.exposed.eq(g)
            t.loc[i, f"n_not_applicable_death_{gn}"] = (
                int((gg & d.died_next.eq(1)).sum()) if secondary else 0
            )
            t.loc[i, f"n_unknown_vital_{gn}"] = int((gg & d.died_next.isna()).sum())
            if secondary:
                t.loc[i, f"n_missing_{gn}"] = int(
                    (gg & d.died_next.eq(0)).sum() - r[f"n_observed_{gn}"]
                )
    t.to_csv(p, index=False)
    p = RESULT / "covariate_availability.csv"
    t = pd.read_csv(p)
    for i, r in t.iterrows():
        if not str(r.variable).startswith("post_"):
            continue
        d = pd.read_parquet(CACHE / f"{r.cohort}_ge65_composite_primary.parquet")
        z = d[d.exposed.eq(1 if r.group == "report" else 0)]
        alive = z.died_next.eq(0)
        obs = alive & z[r.variable].notna()
        t.loc[i, "n_known_alive"] = int(alive.sum())
        t.loc[i, "n_missing_among_known_alive"] = int(
            (alive & ~z[r.variable].notna()).sum()
        )
        t.loc[i, "pct_observed_among_known_alive"] = float(
            obs.sum() / alive.sum() * 100
        )
    t.to_csv(p, index=False)
    print(
        "Observation-count definitions enriched; all estimate and confidence-interval values unchanged."
    )


if __name__ == "__main__":
    run()
