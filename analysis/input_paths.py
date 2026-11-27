"""Resolve local, provider-authorised input files without hard-coded user paths."""

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source_files():
    root = os.environ.get("STUDY_DATA_ROOT") or os.environ.get("AA_RAW_ROOT")
    if not root:
        raise RuntimeError("Set STUDY_DATA_ROOT or pass --data-root to reproduce.py.")
    config = Path(
        os.environ.get("STUDY_INPUT_CONFIG", PROJECT_ROOT / "config/input_files.json")
    )
    mapping = json.loads(config.read_text())
    required = {"RAND", "HRS_GW", "ELSA", "SHARE"}
    if set(mapping) != required:
        raise ValueError(
            f"Input configuration must contain exactly {sorted(required)}."
        )
    return {key: Path(root).expanduser() / value for key, value in mapping.items()}
