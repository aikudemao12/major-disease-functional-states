#!/usr/bin/env python3
"""Export aggregate-only numerical sources and validation summary."""

from pathlib import Path
import copy, json, hashlib
import numpy as np
import pandas as pd
from run_analysis import ROOT, RESULT, CHECK


def main():
    reference = json.loads((RESULT / "frozen_results.json").read_text())
    public = copy.deepcopy(reference)
    public.get("runtime", {}).pop("executable", None)
    public.pop("reference_execution_code_sha256", None)
    public.pop("code_sha256", None)
    manifest_path = ROOT / "SOURCE_MANIFEST.json"
    if not manifest_path.exists():
        manifest_path = ROOT / "archive_sources" / "SOURCE_MANIFEST.json"
    public["portable_source_manifest"] = json.loads(manifest_path.read_text())
    # Initial handoff correction counts are local execution history, not study results.
    for item in public.get("cache_preparation_audit", {}).values():
        item.pop("marital_rows_corrected", None)
        item["married_partnered_categories"] = [1, 2, 3]
    assert public["records"] == reference["records"]
    assert public.get("supporting_tables") == reference.get("supporting_tables")
    p = RESULT / "public_frozen_results.json"
    p.write_text(json.dumps(public, ensure_ascii=False, indent=2))
    aggregate = RESULT / "aggregate_bootstrap"
    aggregate.mkdir(exist_ok=True)
    bootstrap_files = []
    ci_errors = []
    metrics_checked = 0
    for cfg in reference["task_manifest"]:
        if cfg["B"] == 0:
            continue
        tid = cfg["task_id"]
        valid = []
        for path in sorted((CHECK / tid).glob("batch_*.json")):
            valid += [b for b in json.loads(path.read_text()) if b["success"]]
        valid = sorted(valid, key=lambda b: b["replicate"])[: cfg["B"]]
        if len(valid) != cfg["B"]:
            raise ValueError(f"Incomplete aggregate replicates: {tid}")
        df = pd.DataFrame(
            [dict(replicate=b["replicate"], **b["values"]) for b in valid]
        )
        records = [
            r
            for r in reference["records"]
            if r["task_id"] == tid and r["B_requested"] > 0
        ]
        allowed = {
            "|".join(
                [r["prior_adl"], r["outcome"], r["group"], r.get("timepoint") or ""]
            ): r
            for r in records
        }
        df = df[["replicate"] + [k for k in df.columns if k in allowed]]
        for key, r in allowed.items():
            arr = df[key].dropna().to_numpy(float)
            if len(arr) != r["B_valid"]:
                raise ValueError(f"Aggregate metric replication mismatch: {tid}/{key}")
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci_errors.extend([abs(lo - r["ci_low"]), abs(hi - r["ci_high"])])
            metrics_checked += 1
        f = aggregate / f"{tid}.csv"
        df.to_csv(f, index=False)
        bootstrap_files.append(
            {
                "name": f.name,
                "rows": len(df),
                "aggregate_metric_columns": len(df.columns) - 1,
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
        )
    qa = json.loads((RESULT / "qa_final.json").read_text())
    audit = pd.read_csv(RESULT / "task_completion_audit.csv")
    summary = {
        "all_targets_passed": not qa["errors"]
        and qa["completed_tasks"] == qa["expected_tasks"],
        "targets": qa["expected_tasks"],
        "targets_B2000": int(audit.B_requested.eq(2000).sum()),
        "targets_B1000": int(audit.B_requested.eq(1000).sum()),
        "point_only_targets": int(audit.B_requested.eq(0).sum()),
        "valid_cluster_replicates_total": int(audit.B_task_valid.sum()),
        "failed_attempts_total": int(audit.failed_attempts.sum()),
        "max_state_closure_error": float(audit.state_closure_max_abs_error.max()),
        "max_probability_difference_identity_error": float(
            audit.risk_difference_identity_max_abs_error.max()
        ),
        "max_paired_contrast_identity_error": float(
            audit.paired_contrast_identity_max_abs_error.max()
        ),
        "public_records_equal_reference_records": public["records"]
        == reference["records"],
        "public_supporting_tables_equal_reference": public.get("supporting_tables")
        == reference.get("supporting_tables"),
        "python_version": reference["runtime"]["python"].split()[0],
        "public_results_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "aggregate_bootstrap_files": bootstrap_files,
    }
    summary["aggregate_inferential_metrics_checked"] = metrics_checked
    summary["aggregate_ci_reconstruction_max_abs_error"] = (
        max(ci_errors) if ci_errors else 0
    )
    if summary["aggregate_ci_reconstruction_max_abs_error"] > 1e-8:
        raise ValueError("Aggregate bootstrap intervals disagree with frozen records")
    for filename in [
        "raw_reconstruction_verification.json",
        "portable_cache_verification.json",
        "portable_point_verification.json",
        "portable_bootstrap_equivalence.json",
    ]:
        if (RESULT / filename).exists():
            summary[filename.removesuffix(".json")] = json.loads(
                (RESULT / filename).read_text()
            )
    (RESULT / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if not isinstance(v, (list, dict))}
        )
    )


if __name__ == "__main__":
    main()
