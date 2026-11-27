"""Small synthetic checks; none of these records come from the study cohorts."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
os.environ.setdefault("STUDY_DATA_ROOT", tempfile.gettempdir())

import additional_checks as additional
import input_paths
import prepare_verified_cache as preparation
import run_analysis as analysis
from design_helpers import build_design


def synthetic_frame(n=320):
    rng = np.random.default_rng(117)
    exposed = np.arange(n) % 2
    death = (rng.random(n) < 0.22).astype(float)
    death[np.arange(n) % 17 == 0] = np.nan
    function = rng.integers(0, 4, size=n).astype(float)
    function[(death != 0) | (np.arange(n) % 13 == 0)] = np.nan
    return pd.DataFrame(
        {
            "id": [f"synthetic_{i // 2}" for i in range(n)],
            "cohort": "HRS",
            "country": 1,
            "wave": 3,
            "pre_wave": 2,
            "post_wave": 4,
            "opportunity_cell": "synthetic_wave_3",
            "household_component": [f"synthetic_household_{i // 4}" for i in range(n)],
            "exposed": exposed,
            "age": rng.integers(65, 90, size=n),
            "pre_adl": rng.integers(0, 3, size=n),
            "asinh_pre_wealth": rng.normal(10, 2, size=n),
            "education_harm": rng.integers(1, 4, size=n),
            "female": rng.integers(0, 2, size=n),
            "died_next": death,
            "post_adl": function,
            "event_observed_count": 3,
            "all_events_explicit_no": 1 - exposed,
            "asinh_wealth_change": rng.normal(0, 0.2, size=n),
            "post_care_conservative": rng.integers(0, 2, size=n).astype(float),
        }
    )


def primary_config():
    return additional.cfg_for("HRS", "composite", "synthetic_primary")


class InputAndPreparationTests(unittest.TestCase):
    def test_input_mapping_accepts_relative_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mapping = {
                "RAND": "rand.csv",
                "HRS_GW": "hrs.csv",
                "ELSA": str(root / "elsa.csv"),
                "SHARE": "share.csv",
            }
            config = root / "files.json"
            config.write_text(json.dumps(mapping))
            with patch.dict(
                os.environ,
                {"STUDY_DATA_ROOT": str(root), "STUDY_INPUT_CONFIG": str(config)},
            ):
                files = input_paths.source_files()
            self.assertEqual(files["RAND"], root / "rand.csv")
            self.assertEqual(files["ELSA"], root / "elsa.csv")

    def test_household_links_are_scoped_by_country_and_wave(self):
        frame = pd.DataFrame(
            {
                "id": ["synthetic_A", "synthetic_B", "synthetic_C", "synthetic_D"],
                "country": [1, 1, 2, 1],
                "pre_wave": [1, 0, 1, 4],
                "wave": [2, 1, 2, 5],
                "post_wave": [3, 2, 3, 6],
                "pre_household": ["H1", "BX", "H1", "H1"],
                "index_household": ["H2", "H1", "CX", "DX"],
                "post_household": ["H3", "BY", "CY", "DY"],
            }
        )
        audit = preparation.components(frame)
        self.assertEqual(
            frame.household_component.iloc[0], frame.household_component.iloc[1]
        )
        self.assertNotEqual(
            frame.household_component.iloc[0], frame.household_component.iloc[2]
        )
        self.assertNotEqual(
            frame.household_component.iloc[0], frame.household_component.iloc[3]
        )
        self.assertEqual(audit["components"], 3)

    def test_elsa_primary_and_extension_windows(self):
        frame = pd.DataFrame(
            {
                "cohort": ["ELSA", "ELSA", "HRS"],
                "wave": [4, 5, 5],
                "post_wave": [5, 6, 6],
            }
        )
        self.assertEqual(analysis.analysis_window(frame).index.tolist(), [0, 2])
        self.assertEqual(
            analysis.analysis_window(frame, "elsa_post6_extension").index.tolist(),
            [0, 1, 2],
        )

    def test_unsupported_cells_are_removed(self):
        frame = synthetic_frame()
        frame.loc[0, "opportunity_cell"] = "report_only"
        frame.loc[0, "exposed"] = 1
        result, exclusions = analysis.support_filter(frame)
        self.assertNotIn("report_only", set(result.opportunity_cell))
        self.assertTrue(exclusions)


class ModelTests(unittest.TestCase):
    def test_completion_preserves_observed_states_and_closes(self):
        frame = synthetic_frame()
        design, _ = build_design(frame, np.ones(len(frame)), analysis.SPEC)
        probabilities, _, _ = analysis.coherent_probabilities(
            frame, design, np.ones(len(frame))
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
        dead = frame.died_next.eq(1).to_numpy()
        free = (frame.died_next.eq(0) & frame.post_adl.eq(0)).to_numpy()
        limited = (frame.died_next.eq(0) & frame.post_adl.ge(1)).to_numpy()
        np.testing.assert_allclose(
            probabilities[dead], np.tile([1, 0, 0], (dead.sum(), 1))
        )
        np.testing.assert_allclose(
            probabilities[free], np.tile([0, 1, 0], (free.sum(), 1))
        )
        np.testing.assert_allclose(
            probabilities[limited], np.tile([0, 0, 1], (limited.sum(), 1))
        )

    def test_primary_state_and_contrast_identities(self):
        values = analysis.evaluate(synthetic_frame(), primary_config())
        for group in ("report", "control"):
            total = sum(
                values[f"all|{state}|{group}|"]
                for state in ("death", "dfs", "alive_limited")
            )
            self.assertAlmostEqual(total, 100.0, places=10)
        differences = [
            values[f"all|{state}|difference|"]
            for state in ("death", "dfs", "alive_limited")
        ]
        self.assertAlmostEqual(sum(differences), 0.0, places=10)

    def test_bootstrap_seed_repeats_the_same_synthetic_draw(self):
        frame = synthetic_frame()
        clusters, _ = pd.factorize(frame.household_component, sort=True)
        with patch.multiple(
            analysis,
            _D=frame,
            _CFG=primary_config(),
            _CC=clusters,
            _NC=int(clusters.max() + 1),
            create=True,
        ):
            first = analysis.bootstrap_one((0, 201, False))
            second = analysis.bootstrap_one((0, 201, False))
        self.assertTrue(first["success"], first.get("error"))
        self.assertTrue(second["success"], second.get("error"))
        self.assertEqual(first["values"], second["values"])


class BoundTests(unittest.TestCase):
    def test_incomplete_reference_intervals_are_rejected(self):
        rows = [
            {
                "outcome": state,
                "group": group,
                "estimate": 0.0,
                "ci_low": -1.0,
                "ci_high": 1.0,
                "B_valid": 2000,
            }
            for state in ("death", "dfs", "alive_limited")
            for group in ("report", "control", "difference")
        ]
        frozen = pd.DataFrame(rows)
        values = {f"all|{row['outcome']}|{row['group']}|": 0.0 for row in rows}
        self.assertEqual(additional.require_matching_states(values, frozen), 0.0)
        frozen.loc[0, "B_valid"] = 1999
        with self.assertRaises(ValueError):
            additional.require_matching_states(values, frozen)

    def test_known_and_unobserved_states_have_expected_extremes(self):
        frame = pd.DataFrame(
            {
                "exposed": [1] * 4 + [0] * 4,
                "died_next": [1, 0, 0, np.nan] * 2,
                "post_adl": [np.nan, 0, np.nan, np.nan] * 2,
            }
        )
        values = {
            f"all|{state}|difference|": 0.0
            for state in ("death", "dfs", "alive_limited")
        }
        frozen = pd.DataFrame(
            {
                "outcome": ["death", "dfs", "alive_limited"],
                "group": "difference",
                "ci_low": -1.0,
                "ci_high": 1.0,
            }
        )
        observed, bounds = additional.calc_bounds(
            frame, np.ones(8), values, frozen, "synthetic", "synthetic"
        )
        bounds = {row["state"]: row for row in bounds}
        self.assertEqual(bounds["death"]["difference_lower_pp"], -25.0)
        self.assertEqual(bounds["death"]["difference_upper_pp"], 25.0)
        self.assertEqual(bounds["dfs"]["difference_lower_pp"], -50.0)
        self.assertEqual(bounds["dfs"]["difference_upper_pp"], 50.0)
        self.assertEqual(len(observed), 2)

    def test_tipping_line_matches_its_mar_anchor(self):
        row = {
            "report_lower_pct": 10.0,
            "report_upper_pct": 30.0,
            "control_lower_pct": 20.0,
            "control_upper_pct": 40.0,
            "mar_difference_pp": -10.0,
            "difference_lower_pp": -30.0,
            "difference_upper_pp": 10.0,
        }
        values = {"all|alive_limited|report|": 20.0, "all|alive_limited|control|": 30.0}
        tipping, contour = additional.missing_state_tipping(row, values)
        self.assertEqual(len(contour), 101)
        self.assertTrue(tipping["zero_contour_feasible"])
        self.assertAlmostEqual(tipping["mar_pi_report"], 0.5)
        self.assertAlmostEqual(tipping["mar_pi_control"], 0.5)


if __name__ == "__main__":
    unittest.main()
