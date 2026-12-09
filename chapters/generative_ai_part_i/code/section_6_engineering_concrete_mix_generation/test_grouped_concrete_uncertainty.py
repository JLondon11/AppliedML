"""Original-source and fail-closed controls for grouped Yeh concrete audit."""
from __future__ import annotations
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from audit_grouped_test_uncertainty import analyze, measures, quantile_lower

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"Concrete_Data_Yeh.csv"
HELD=ROOT/"heldout_test_predictions.csv"
SUMMARY=ROOT/"benchmark_summary.json"
EXPECTED=ROOT/"grouped_holdout_science"/"original_229_grouped_age_uncertainty.json"

class GroupedYehUncertaintyTests(unittest.TestCase):
    def test_original_real_data_source_and_group_bootstrap(self):
        value=analyze(DATA,HELD,SUMMARY)
        saved=json.loads(EXPECTED.read_text(encoding="utf-8"))
        self.assertEqual(value["independent_test_mix_formulation_groups"],86)
        self.assertEqual(value["heldout_original_observations"],229)
        self.assertEqual(value["group_bootstrap"]["replicates"],3000)
        self.assertEqual(value["independently_physically_tested_generated_mix_proposals"],0)
        self.assertEqual(set(value["curing_age_error"]),set(saved["curing_age_error"]))
        for group in ("overall","original_28day","original_low_cement_screen_28day"):
            for key in ("rmse_mpa","mae_mpa","bias_predicted_minus_measured_mpa"):
                self.assertAlmostEqual(value[group][key],saved[group][key],places=9)
        for group in saved["curing_age_error"]:
            self.assertEqual(value["curing_age_error"][group]["n"],saved["curing_age_error"][group]["n"])
            self.assertAlmostEqual(value["curing_age_error"][group]["rmse_mpa"],
                                   saved["curing_age_error"][group]["rmse_mpa"],places=9)
        for key in ("rmse_mpa","mae_mpa","bias_mpa"):
            for observed,recorded in zip(value["group_bootstrap"]["percentile95_intervals"][key],
                                         saved["group_bootstrap"]["percentile95_intervals"][key]):
                self.assertAlmostEqual(observed,recorded,places=8)

    def test_simple_observed_error_math(self):
        rows=[{"strength_measured":10,"strength_predicted":11},
              {"strength_measured":20,"strength_predicted":17}]
        score=measures(rows)
        self.assertEqual(score["n"],2)
        self.assertAlmostEqual(score["rmse_mpa"],math.sqrt(5))
        self.assertAlmostEqual(score["mae_mpa"],2)
        self.assertAlmostEqual(score["bias_predicted_minus_measured_mpa"],-1)

    def test_empty_test_data_fails(self):
        with self.assertRaises(ValueError):
            measures([])

    def test_tampered_original_holdout_file_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"tampered.csv"
            original=HELD.read_text(encoding="utf-8")
            file.write_text(original.replace("42.14","94.14",1),encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze(DATA,file,SUMMARY)

    def test_missing_genuine_test_observation_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"short.csv"
            rows=HELD.read_text(encoding="utf-8").splitlines()
            file.write_text("\n".join(rows[:-1])+"\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze(DATA,file,SUMMARY)

    def test_incomplete_source_provenance_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"fake.csv"
            file.write_text("not scientific observations\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze(file,HELD,SUMMARY)

    def test_bootstrap_quantile_definition(self):
        self.assertEqual(quantile_lower([3,1,4,2,5],.5),3)
        self.assertEqual(quantile_lower([3,1,4,2,5],0),1)

if __name__=="__main__":
    unittest.main()
