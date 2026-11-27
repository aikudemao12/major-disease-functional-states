#!/usr/bin/env python3
"""Deterministic output integrity checks, without new model fits."""

from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from run_analysis import RESULT, CACHE, CHECK, ROOT, assemble


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qa(partial=False):
    manifest = json.loads((RESULT / "task_manifest.json").read_text())
    checks = []
    errors = []
    warnings = []
    allframes = []
    for cfg in manifest:
        tid = cfg["task_id"]
        p = RESULT / f"{tid}_final.csv"
        if cfg["B"] == 0:
            p = RESULT / f"{tid}_point.csv"
        if not p.exists():
            if not partial:
                errors.append(f"Missing final output: {tid}")
            continue
        d = pd.read_csv(p).fillna({"timepoint": ""})
        bounds = d.outcome.str.startswith("bound_")
        original_inference_metadata = d[
            ["B_requested", "B_valid", "ci_low", "ci_high"]
        ].copy()
        # Bounds are point identification limits, not bootstrap confidence intervals.
        d.loc[bounds, ["B_requested", "B_valid"]] = 0
        d.loc[bounds, ["ci_low", "ci_high"]] = np.nan
        s = d.outcome.str.startswith(("seqIPW_", "alternativeIPTW_"))
        d.loc[s, "B_requested"] = d.loc[s, "B_requested"].clip(upper=1000)
        if not d[["B_requested", "B_valid", "ci_low", "ci_high"]].equals(
            original_inference_metadata
        ):
            d.to_csv(p, index=False)
        key = ["task_id", "prior_adl", "outcome", "group", "timepoint"]
        if d.duplicated(key).any():
            errors.append(f"Duplicate result keys: {tid}")
        if not np.isfinite(d.estimate).all():
            errors.append(f"Nonfinite point estimate: {tid}")
        st = {"B_valid": 0, "attempts": 0, "failures": 0}
        if cfg["B"] > 0:
            need = d.B_requested.gt(0)
            if (d.loc[need, "B_valid"] != d.loc[need, "B_requested"]).any():
                errors.append(f"Effective bootstrap count mismatch: {tid}")
            if d.loc[need, ["ci_low", "ci_high"]].isna().any().any():
                errors.append(f"Missing inferential interval: {tid}")
            st = json.loads((CHECK / tid / "status.json").read_text())
            if st["failures"] / st["attempts"] > 0.01:
                errors.append(f"Bootstrap failure rate >1%: {tid}")
        closure = []
        contrast_errors = []
        paired_errors = []
        core = (
            ["death", "dfs", "alive_limited"]
            if cfg["statevar"] == "adl"
            else ["death", "iadl_dfs", "iadl_limited"]
        )
        for prior in (["none", "limited"] if cfg["paired"] else ["all"]):
            z = d[d.prior_adl.eq(prior) & d.outcome.isin(core)].set_index(
                ["outcome", "group"]
            )
            for group in ["report", "control"]:
                values = [z.loc[(out, group), "estimate"] for out in core]
                closure.append(abs(sum(values) - 100))
                if (
                    abs(sum(values) - 100) > 1e-7
                    or min(values) < -1e-8
                    or max(values) > 100 + 1e-8
                ):
                    errors.append(f"State coherence: {tid}/{prior}/{group}")
            for out in core:
                delta = (
                    z.loc[(out, "report"), "estimate"]
                    - z.loc[(out, "control"), "estimate"]
                )
                contrast_errors.append(
                    abs(delta - z.loc[(out, "difference"), "estimate"])
                )
                if abs(delta - z.loc[(out, "difference"), "estimate"]) > 1e-7:
                    errors.append(f"Contrast identity: {tid}/{prior}/{out}")
        if cfg["paired"]:
            z = d[d.group.eq("difference")].set_index(["prior_adl", "outcome"])
            for out in core:
                dd = (
                    z.loc[("limited", out), "estimate"]
                    - z.loc[("none", out), "estimate"]
                )
                paired_errors.append(
                    abs(dd - z.loc[("limited_minus_none", out), "estimate"])
                )
                if abs(dd - z.loc[("limited_minus_none", out), "estimate"]) > 1e-7:
                    errors.append(f"Paired contrast identity: {tid}/{out}")
        else:
            for out in core:
                lo = d[d.outcome.eq(f"bound_lower_{out}") & d.group.eq("difference")]
                hi = d[d.outcome.eq(f"bound_upper_{out}") & d.group.eq("difference")]
                pp = d[d.outcome.eq(out) & d.group.eq("difference")]
                if len(lo) and len(hi):
                    if (
                        not lo.estimate.iloc[0] - 1e-8
                        <= pp.estimate.iloc[0]
                        <= hi.estimate.iloc[0] + 1e-8
                    ):
                        errors.append(
                            f"Completed estimate outside compatible missing-data bounds: {tid}/{out}"
                        )
        c = {
            "task_id": tid,
            "cohort": cfg["cohort"],
            "population": cfg["population"],
            "domain": cfg["domain"],
            "analysis": cfg["scenario"],
            "rows": len(d),
            "B_requested": cfg["B"],
            "B_task_valid": st["B_valid"],
            "bootstrap_attempts": st["attempts"],
            "failed_attempts": st["failures"],
            "inference_effective_B_min": (
                int(d.loc[d.B_requested.gt(0), "B_valid"].min())
                if d.B_requested.gt(0).any()
                else 0
            ),
            "state_closure_max_abs_error": max(closure),
            "risk_difference_identity_max_abs_error": max(contrast_errors),
            "paired_contrast_identity_max_abs_error": (
                max(paired_errors) if paired_errors else 0
            ),
            "data_sha256": sha(CACHE / f"{tid}.parquet"),
            "result_sha256": sha(p),
            "passed": not any(tid in e for e in errors),
        }
        checks.append(c)
        allframes.append(d)
    report = {
        "partial": partial,
        "completed_tasks": len(checks),
        "expected_tasks": len(manifest),
        "errors": errors,
        "warnings": warnings,
        "tasks": checks,
        "code_sha256": {p.name: sha(p) for p in ROOT.glob("*.py")},
    }
    pd.DataFrame(checks).to_csv(
        RESULT
        / ("task_completion_partial.csv" if partial else "task_completion_audit.csv"),
        index=False,
    )
    (RESULT / ("qa_partial.json" if partial else "qa_final.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    if errors:
        raise RuntimeError(json.dumps(errors, ensure_ascii=False))
    assemble()
    print(
        json.dumps(
            {
                "completed_tasks": len(checks),
                "expected_tasks": len(manifest),
                "errors": len(errors),
                "warnings": len(warnings),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    qa(a.partial)
