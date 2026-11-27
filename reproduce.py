#!/usr/bin/env python3
"""Run preparation, the core analyses, or the reported additional checks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"


def call(script, *args):
    subprocess.run(
        [sys.executable, str(ANALYSIS / script), *args], cwd=ANALYSIS, check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "points", "analysis", "additional", "all"]
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Directory containing authorised input CSV exports.",
    )
    parser.add_argument(
        "--input-config",
        type=Path,
        help="JSON mapping the four input names to local filenames.",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="Number of bootstrap worker processes."
    )
    parser.add_argument(
        "--points-only",
        action="store_true",
        help="For the additional stage, prepare bounds and BMI point estimates without its bootstrap.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.points_only and args.stage != "additional":
        parser.error("--points-only is only valid with the additional stage")
    if args.data_root:
        os.environ["STUDY_DATA_ROOT"] = str(args.data_root.expanduser().resolve())
    if args.input_config:
        os.environ["STUDY_INPUT_CONFIG"] = str(args.input_config.expanduser().resolve())
    if args.stage in ("prepare", "all"):
        call("build_enriched_from_raw.py")
        call("prepare_verified_cache.py")
    if args.stage in ("points", "analysis", "all"):
        call("run_analysis.py", "points")
    if args.stage in ("analysis", "all"):
        call("run_analysis.py", "run", "--jobs", str(args.jobs))
        for script in (
            "aggregate_context_tables.py",
            "export_observed_descriptives.py",
            "enrich_observation_counts.py",
            "qa_results.py",
            "export_public_results.py",
        ):
            call(script)
    if args.stage in ("additional", "all"):
        call("additional_checks.py", "prepare")
        if not args.points_only:
            call("additional_checks.py", "bootstrap", "--jobs", str(args.jobs))


if __name__ == "__main__":
    main()
