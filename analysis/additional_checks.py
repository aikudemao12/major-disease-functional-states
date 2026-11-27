#!/usr/bin/env python3
"""Reported fixed-weight state bounds and measured-BMI-window analysis."""

from __future__ import annotations
import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "1"
import argparse
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import run_analysis as engine

OUT = engine.RESULT / "additional"
ROOT = OUT
CACHE = engine.CACHE
for _path in (OUT, CACHE):
    _path.mkdir(parents=True, exist_ok=True)
SEED = 20261124
B = 1000
TASK = "ELSA_ge65_composite_measured_bmi_window"


def load_engine():
    return engine


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def writej(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False))


def say(x):
    print(time.strftime("%H:%M:%S"), x, flush=True)


def cfg_for(cohort, domain, tid=None):
    return dict(
        task_id=tid or f"{cohort}_ge65_{domain}_primary",
        cohort=cohort,
        population="ge65",
        domain=domain,
        scenario="primary",
        paired=False,
        statevar="adl",
        B=2000,
        secondary=False,
        plot_data=False,
        extra=False,
    )


def records_for(flat, tid):
    return flat[
        (flat.task_id == tid)
        & flat.outcome.isin(["death", "dfs", "alive_limited"])
        & flat.prior_adl.eq("all")
        & flat.timepoint.fillna("").eq("")
    ]


def calc_bounds(d, w, vals, frozen, cohort, domain):
    y = d.died_next.to_numpy(float)
    fun = d.post_adl.to_numpy(float)
    a = d.exposed.to_numpy(int)
    cats = {
        "Known survivor, observed ADL": (y == 0) & np.isfinite(fun),
        "Known death": y == 1,
        "Known survivor, missing ADL": (y == 0) & ~np.isfinite(fun),
        "Unknown vital status": ~np.isfinite(y),
    }
    if not np.all(np.column_stack(list(cats.values())).sum(axis=1) == 1):
        raise ValueError("Observation classes not exhaustive/disjoint")
    obs = []
    bd = []
    lohi = {}
    for g, group in [(1, "report"), (0, "control")]:
        gm = a == g
        den = w[gm].sum()
        one = {
            "cohort": cohort,
            "domain": domain,
            "group": group,
            "eligible_n": int(gm.sum()),
            "eligible_weight": float(den),
        }
        for name, m in cats.items():
            slug = {
                "Known survivor, observed ADL": "alive_adl_observed",
                "Known death": "death_observed",
                "Known survivor, missing ADL": "alive_adl_missing",
                "Unknown vital status": "vital_unknown",
            }[name]
            one[slug + "_n"] = int((gm & m).sum())
            one[slug + "_weighted_pct"] = float(w[gm & m].sum() / den * 100)
        obs.append(one)
    for outcome in ["death", "dfs", "alive_limited"]:
        observed = (
            np.isfinite(y)
            if outcome == "death"
            else (y == 1) | ((y == 0) & np.isfinite(fun))
        )
        yy = (
            y
            if outcome == "death"
            else np.where(
                y == 1,
                0,
                (
                    (fun == 0).astype(float)
                    if outcome == "dfs"
                    else (fun >= 1).astype(float)
                ),
            )
        )
        lo = np.where(observed, yy, 0)
        hi = np.where(observed, yy, 1)
        groups = {}
        for g, gn in [(1, "report"), (0, "control")]:
            gm = a == g
            groups[gn] = (
                float(np.average(lo[gm], weights=w[gm]) * 100),
                float(np.average(hi[gm], weights=w[gm]) * 100),
            )
        r = frozen[(frozen.outcome == outcome) & frozen.group.eq("difference")].iloc[0]
        bd.append(
            dict(
                cohort=cohort,
                domain=domain,
                state=outcome,
                eligible_report_n=int((a == 1).sum()),
                eligible_control_n=int((a == 0).sum()),
                report_lower_pct=groups["report"][0],
                report_upper_pct=groups["report"][1],
                control_lower_pct=groups["control"][0],
                control_upper_pct=groups["control"][1],
                mar_difference_pp=vals[f"all|{outcome}|difference|"],
                mar_ci_low_pp=float(r.ci_low),
                mar_ci_high_pp=float(r.ci_high),
                difference_lower_pp=groups["report"][0] - groups["control"][1],
                difference_upper_pp=groups["report"][1] - groups["control"][0],
                bounds_condition="fitted domain-specific overlap weights; marginal identification bounds, no sampling CIs",
            )
        )
    return obs, bd


def require_matching_states(values, frozen):
    if len(frozen) != 9 or frozen.duplicated(["outcome", "group"]).any():
        raise ValueError("Expected nine unique completed state records.")
    intervals = frozen[["ci_low", "ci_high"]].to_numpy(dtype=float)
    if (
        not frozen.B_valid.eq(2000).all()
        or not np.isfinite(intervals).all()
        or (intervals[:, 0] > intervals[:, 1]).any()
    ):
        raise ValueError(
            "Core state intervals must have 2,000 valid replicates and finite ordered limits."
        )
    errors = []
    for _, row in frozen.iterrows():
        key = f"all|{row.outcome}|{row.group}|"
        errors.append(abs(values[key] - float(row.estimate)))
    if len(errors) != 9 or max(errors) > 1e-8:
        raise ValueError(
            "Refitted state estimates differ from the completed core results."
        )
    return max(errors)


def prepare():
    flat = pd.read_csv(engine.RESULT / "frozen_flat.csv").fillna({"timepoint": ""})
    all_observed, all_bounds, checks = [], [], []
    primary = primary_values = primary_frozen = None
    cases = [(c, d) for c in ("HRS", "ELSA", "SHARE") for d in ("stroke", "cancer")]
    cases.append(("ELSA", "composite"))
    for cohort, domain in cases:
        task_id = f"{cohort}_ge65_{domain}_primary"
        data = pd.read_parquet(CACHE / (task_id + ".parquet"))
        values, metadata, fitted = engine.evaluate(
            data, cfg_for(cohort, domain), point=True
        )
        frozen = records_for(flat, task_id)
        error = require_matching_states(values, frozen)
        checks.append({"task_id": task_id, "max_absolute_state_error_pp": error})
        if domain != "composite":
            observed, bounds = calc_bounds(
                data, fitted["w"], values, frozen, cohort, domain
            )
            all_observed.extend(observed)
            all_bounds.extend(bounds)
        else:
            primary, primary_values, primary_frozen = data, values, frozen
    pd.DataFrame(all_observed).to_csv(
        OUT / "domain_outcome_observation.csv", index=False
    )
    pd.DataFrame(all_bounds).to_csv(
        OUT / "domain_state_identification_bounds.csv", index=False
    )

    # Use the shared-support HRS target, then refit within the limited stratum.
    task_id = "HRS_ge65_composite_prior_adl_support"
    full = pd.read_parquet(CACHE / (task_id + ".parquet"))
    limited = full.loc[full.pre_adl.ge(1)].reset_index(drop=True)
    values, metadata, fitted = engine.evaluate(
        limited, cfg_for("HRS", "composite"), point=True
    )
    frozen = flat[
        flat.task_id.eq(task_id)
        & flat.prior_adl.eq("limited")
        & flat.outcome.isin(["death", "dfs", "alive_limited"])
        & flat.timepoint.eq("")
    ]
    error = require_matching_states(values, frozen)
    observed, bounds = calc_bounds(
        limited, fitted["w"], values, frozen, "HRS", "composite_prior_adl_limited"
    )
    for row in bounds:
        row["bounds_condition"] = (
            "Fitted limited-stratum overlap weights in the shared-support HRS sample; marginal identification bounds, no sampling CIs"
        )
    pd.DataFrame(observed).to_csv(
        OUT / "hrs_prior_adl_limited_observation.csv", index=False
    )
    pd.DataFrame(bounds).to_csv(
        OUT / "hrs_prior_adl_limited_state_bounds.csv", index=False
    )
    checks.append(
        {"task_id": task_id, "stratum": "limited", "max_absolute_state_error_pp": error}
    )
    tipping, contour = missing_state_tipping(
        next(r for r in bounds if r["state"] == "alive_limited"), values
    )
    writej(OUT / "hrs_prior_adl_limited_tipping.json", tipping)
    pd.DataFrame(contour).to_csv(
        OUT / "hrs_prior_adl_limited_zero_contour.csv", index=False
    )

    availability = []
    for (pre, wave), group_data in primary.groupby(["pre_wave", "wave"]):
        for group, label in ((1, "report"), (0, "control")):
            subset = group_data[group_data.exposed.eq(group)]
            availability.append(
                dict(
                    prior_wave=int(pre),
                    index_wave=int(wave),
                    group=label,
                    n=len(subset),
                    bmi_observed_n=int(subset.pre_bmi.notna().sum()),
                    bmi_observed_pct=float(subset.pre_bmi.notna().mean() * 100),
                )
            )
    availability = pd.DataFrame(availability)
    availability.to_csv(OUT / "elsa_bmi_availability_by_wave.csv", index=False)
    candidates = [
        int(pre)
        for pre, rows in availability.groupby("prior_wave")
        if rows.bmi_observed_n.sum() > 0
    ]
    if candidates != [2]:
        raise ValueError(
            f"The measured-BMI window requires review for these input versions: {candidates}"
        )
    data = primary[primary.pre_wave.eq(2)].copy().reset_index(drop=True)
    data, support = engine.support_filter(data, "adl", False)
    if data.wave.unique().tolist() != [3] or data.post_wave.unique().tolist() != [4]:
        raise ValueError("Unexpected ELSA measured-BMI window")
    config = cfg_for("ELSA", "composite", TASK)
    config.update(scenario="measured_bmi_window", B=B)
    values, metadata, fitted = engine.evaluate(data, config, point=True)
    data.to_parquet(CACHE / (TASK + ".parquet"), index=False)
    writej(CACHE / (TASK + ".json"), config)
    pd.DataFrame(
        [dict(metric=key, estimate=value) for key, value in values.items()]
    ).to_csv(OUT / "elsa_bmi_window_point.csv", index=False)
    rows = []
    for label, subset, estimates, reference in [
        ("Primary window", primary, primary_values, primary_frozen),
        ("Measured-BMI source wave", data, values, None),
    ]:
        row = {
            "analysis": label,
            "index_waves": ",".join(str(int(v)) for v in sorted(subset.wave.unique())),
            "prior_waves": ",".join(
                str(int(v)) for v in sorted(subset.pre_wave.unique())
            ),
            "outcome_waves": ",".join(
                str(int(v)) for v in sorted(subset.post_wave.unique())
            ),
            "n_report": int(subset.exposed.eq(1).sum()),
            "n_control": int(subset.exposed.eq(0).sum()),
        }
        for group, group_label in ((1, "report"), (0, "control")):
            selected = subset[subset.exposed.eq(group)]
            row[f"bmi_observed_{group_label}_n"] = int(selected.pre_bmi.notna().sum())
            row[f"bmi_observed_{group_label}_pct"] = float(
                selected.pre_bmi.notna().mean() * 100
            )
        for outcome in ("death", "dfs", "alive_limited"):
            row[outcome + "_difference_pp"] = estimates[f"all|{outcome}|difference|"]
            if reference is not None:
                frozen_row = reference[
                    reference.outcome.eq(outcome) & reference.group.eq("difference")
                ].iloc[0]
                row[outcome + "_ci_low_pp"] = float(frozen_row.ci_low)
                row[outcome + "_ci_high_pp"] = float(frozen_row.ci_high)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "elsa_bmi_window_comparison.csv", index=False)
    writej(
        OUT / "preparation_validation.json",
        {
            "core_state_checks": checks,
            "new_target_n": len(data),
            "new_target_report_n": int(data.exposed.eq(1).sum()),
            "new_target_control_n": int(data.exposed.eq(0).sum()),
            "new_target_components": int(data.household_component.nunique()),
            "new_target_max_abs_smd": float(metadata["_diagnostics"]["max_smd"]),
            "new_target_ess_report": float(metadata["_diagnostics"]["ESS_report"]),
            "new_target_ess_control": float(metadata["_diagnostics"]["ESS_control"]),
            "new_target_support_exclusions": support,
            "bootstrap_replicates_requested": B,
            "seed": SEED,
            "fixed_weight_bounds_have_sampling_CIs": False,
        },
    )


def missing_state_tipping(row, values):
    kr, kc = row["report_lower_pct"] / 100, row["control_lower_pct"] / 100
    ur = (row["report_upper_pct"] - row["report_lower_pct"]) / 100
    uc = (row["control_upper_pct"] - row["control_lower_pct"]) / 100
    if ur <= 0 or uc <= 0:
        raise ValueError(
            "Zero unresolved mass requires a different tipping parameterisation."
        )
    pi_r_mar = (values["all|alive_limited|report|"] / 100 - kr) / ur
    pi_c_mar = (values["all|alive_limited|control|"] / 100 - kc) / uc
    intercept, slope = (kc - kr) / ur, uc / ur
    pi_c_min, pi_c_max = max(0.0, -intercept / slope), min(1.0, (1 - intercept) / slope)
    feasible = bool(pi_c_min <= pi_c_max)
    required_pi_r_at_c_mar = intercept + slope * pi_c_mar
    required_pi_c_at_r_mar = (pi_r_mar - intercept) / slope
    delta = lambda pr, pc: 100 * (kr - kc + ur * pr - uc * pc)
    if abs(delta(pi_r_mar, pi_c_mar) - row["mar_difference_pp"]) > 1e-8:
        raise ValueError("MAR tipping anchor failed")
    corners = [delta(pr, pc) for pr in (0.0, 1.0) for pc in (0.0, 1.0)]
    if (
        abs(min(corners) - row["difference_lower_pp"]) > 1e-8
        or abs(max(corners) - row["difference_upper_pp"]) > 1e-8
    ):
        raise ValueError("Tipping corners disagree with the marginal bounds")
    contour = []
    for pc in np.linspace(0.0, 1.0, 101):
        pr = intercept + slope * pc
        valid = bool(0 <= pr <= 1)
        if valid and abs(delta(pr, pc)) > 1e-10:
            raise ValueError("Zero-contour formula failed")
        contour.append(
            dict(
                pi_control_probability=float(pc),
                pi_report_required_for_zero_probability=float(pr),
                feasible_in_unit_square=valid,
            )
        )
    tipping = dict(
        k_report_probability=kr,
        k_control_probability=kc,
        u_report_probability=ur,
        u_control_probability=uc,
        mar_pi_report=pi_r_mar,
        mar_pi_control=pi_c_mar,
        zero_intercept=intercept,
        zero_slope=slope,
        zero_contour_feasible=feasible,
        feasible_pi_control_lower=pi_c_min if feasible else None,
        feasible_pi_control_upper=pi_c_max if feasible else None,
        required_pi_report_if_control_at_mar=required_pi_r_at_c_mar,
        required_pi_report_if_control_at_mar_feasible=bool(
            0 <= required_pi_r_at_c_mar <= 1
        ),
        required_pi_control_if_report_at_mar=required_pi_c_at_r_mar,
        required_pi_control_if_report_at_mar_feasible=bool(
            0 <= required_pi_c_at_r_mar <= 1
        ),
        inference="Algebraic sensitivity of point estimates; no new sampling inference",
    )
    return tipping, contour


_D = _C = _CC = _NC = _E = None


def worker_init():
    global _D, _C, _CC, _NC, _E
    _E = load_engine()
    _D = pd.read_parquet(CACHE / (TASK + ".parquet"))
    _C = json.loads((CACHE / (TASK + ".json")).read_text())
    _CC, _ = pd.factorize(_D.household_component, sort=True)
    _NC = int(_CC.max() + 1)


def worker(job):
    rep, seed = job
    t = time.time()
    try:
        count = np.random.default_rng(seed).multinomial(_NC, np.full(_NC, 1 / _NC))
        f = count[_CC].astype(float)
        v = _E.evaluate(_D, _C, f, extra=False)
        if not all(np.isfinite(x) for x in v.values()):
            raise ValueError("Nonfinite result")
        return {
            "replicate": rep,
            "seed": int(seed),
            "success": True,
            "seconds": time.time() - t,
            "values": v,
        }
    except Exception as e:
        return {
            "replicate": rep,
            "seed": int(seed),
            "success": False,
            "seconds": time.time() - t,
            "error": repr(e),
        }


def bootstrap(jobs):
    seeds = np.random.SeedSequence(SEED).generate_state(B * 2, dtype=np.uint64)
    checkpoint = ROOT / "checkpoint.jsonl"
    existing = (
        [json.loads(x) for x in checkpoint.read_text().splitlines()]
        if checkpoint.exists()
        else []
    )
    good = [x for x in existing if x["success"]]
    attempts = len(existing)
    start = time.time()
    with ProcessPoolExecutor(max_workers=jobs, initializer=worker_init) as pool:
        while len(good) < B:
            count = min(100, B - len(good))
            work = [(i, int(seeds[i])) for i in range(attempts, attempts + count)]
            results = [
                f.result() for f in as_completed([pool.submit(worker, j) for j in work])
            ]
            with checkpoint.open("a") as out:
                for x in sorted(results, key=lambda x: x["replicate"]):
                    out.write(json.dumps(x) + "\n")
            existing += results
            good = [x for x in existing if x["success"]]
            attempts += count
            failure = attempts - len(good)
            status = {
                "task_id": TASK,
                "requested": B,
                "valid": len(good),
                "attempts": attempts,
                "failures": failure,
                "elapsed_seconds": time.time() - start,
                "workers": jobs,
            }
            writej(OUT / "bootstrap_status.json", status)
            say(status)
            if failure and failure / attempts > 0.01:
                raise RuntimeError("Bootstrap failure rate >1%; stop for diagnosis")
    good = sorted(good, key=lambda x: x["replicate"])[:B]
    pd.DataFrame(
        [{"replicate": x["replicate"], "seed": x["seed"], **x["values"]} for x in good]
    ).to_csv(
        OUT / "ELSA_ge65_composite_measured_bmi_window_resampling.csv", index=False
    )
    point = pd.read_csv(OUT / "elsa_bmi_window_point.csv")
    rows = []
    for _, r in point.iterrows():
        vals = np.array([x["values"][r.metric] for x in good])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append(
            dict(
                metric=r.metric,
                estimate=float(r.estimate),
                ci_low=float(lo),
                ci_high=float(hi),
                B_valid=len(vals),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "elsa_bmi_window_results.csv", index=False)
    comp = pd.read_csv(OUT / "elsa_bmi_window_comparison.csv")
    new = comp.analysis.eq("Measured-BMI source wave")
    for row in rows:
        prior, outcome, group, tp = row["metric"].split("|")
        if group == "difference":
            comp.loc[new, outcome + "_ci_low_pp"] = row["ci_low"]
            comp.loc[new, outcome + "_ci_high_pp"] = row["ci_high"]
    comp.to_csv(OUT / "elsa_bmi_window_comparison.csv", index=False)
    vals = pd.read_csv(OUT / "ELSA_ge65_composite_measured_bmi_window_resampling.csv")
    closure = {
        g: float(
            (
                vals[[f"all|{o}|{g}|" for o in ["death", "dfs", "alive_limited"]]].sum(
                    axis=1
                )
                - (0 if g == "difference" else 100)
            )
            .abs()
            .max()
        )
        for g in ["report", "control", "difference"]
    }
    writej(
        OUT / "bootstrap_validation.json",
        {
            "status": (
                "PASS" if max(closure.values()) < 1e-8 and len(good) == B else "FAIL"
            ),
            "B": len(good),
            "attempts": attempts,
            "failures": attempts - len(good),
            "state_closure_errors": closure,
            "quantile_method": "numpy.percentile linear interpolation [2.5,97.5]",
            "primary_core_records_modified": False,
        },
    )
    say("COMPLETED BMI WINDOW 1000-RESAMPLE INFERENCE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "bootstrap"])
    parser.add_argument("--jobs", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.jobs < 1:
        parser.error("--jobs must be at least 1")
    if arguments.mode == "prepare":
        prepare()
    else:
        bootstrap(arguments.jobs)
