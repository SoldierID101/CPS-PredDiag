"""Tests for E13 stage-1 contract; no full Petrobras Parquet download required."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import benchmark_class2_quality_hardneg as e13


def raw(n=1500):
    times = pd.date_range("2020-01-01", periods=n, freq="s")
    return pd.DataFrame({"timestamp": times,
                         "P-MON-CKP": np.arange(n, dtype=float),
                         "P-TPT": np.arange(n, dtype=float)*2 + 9e6,
                         "T-TPT": np.arange(n, dtype=float)*.04+75,
                         "class": [8]*n, "state": [8]*n})


class E13Stage1Tests(unittest.TestCase):
    def test_900s_history_five_minute_step(self):
        data = e13.normalize_parquet(raw(1500))
        self.assertEqual(e13.candidate_positions(data, max_per_file=0).tolist(), [899, 1199, 1499])

    def test_gap_resets_history(self):
        data = e13.normalize_parquet(raw(2500))
        data = data.drop(index=data.index[900:901])
        positions = e13.candidate_positions(data, max_per_file=0)
        self.assertEqual(len(positions), 4)  # 1 window + 3 windows after gap
        for pos in positions:
            window = data.iloc[pos-899:pos+1]
            self.assertTrue((np.diff(window.index.asi8) == 1_000_000_000).all())

    def test_preview_selection_deterministic(self):
        data = e13.normalize_parquet(raw(5000))
        a = e13.candidate_positions(data, 3)
        b = e13.candidate_positions(data, 3)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(a), 3)

    def test_frozen_is_only_flagged_not_replaced(self):
        d = raw(900)
        d["P-TPT"] = -8629852.0
        d["T-TPT"] = -25.0
        clean = e13.normalize_parquet(d)
        from ml_agent import features_from_history
        x, coverage = features_from_history(clean.reindex(columns=e13.SENSORS))
        q = e13.assess_quality(clean, coverage)
        self.assertTrue(q["qc_P-TPT_frozen"])
        self.assertTrue(q["qc_T-TPT_frozen"])
        self.assertTrue(q["qc_abstain"])
        self.assertEqual(x.iloc[0]["P-TPT_mean"], -8629852.0)
        self.assertEqual(x.iloc[0]["T-TPT_mean"], -25.0)

    def test_one_frozen_two_good_passes_gate(self):
        d = raw(900)
        d["P-TPT"] = 0.0
        clean = e13.normalize_parquet(d)
        from ml_agent import features_from_history
        _, coverage = features_from_history(clean)
        q = e13.assess_quality(clean, coverage)
        self.assertTrue(q["qc_gate_pass"])
        self.assertFalse(q["qc_abstain"])

    def test_labels_do_not_enter_features_or_quality(self):
        meta = {"file": "8/WELL-00025_a.parquet", "well_id": 25,
                "role": "train", "event_class_folder": 8}
        a = raw(900)
        b = a.copy()
        b["class"] = 102
        b["state"] = 102
        xa, _ = e13.prepare_one(a, meta)
        xb, _ = e13.prepare_one(b, meta)
        pd.testing.assert_frame_equal(xa, xb)
        self.assertEqual(len(xa), 1)

    def test_baseline_sensor_coverage_precedes_qc_gate(self):
        data = raw(900)
        data["P-TPT"] = np.nan
        data["T-TPT"] = np.nan
        meta = {"file": "8/WELL-00025_a.parquet", "well_id": 25,
                "role": "train", "event_class_folder": 8}
        rows, audit = e13.prepare_one(data, meta)
        self.assertTrue(rows.empty)
        self.assertEqual(audit["baseline_rejected_windows"], 1)

    def test_split_rejects_duplicate_well(self):
        rows = [(i, "train" if i <= 12 else "tune" if i <= 18 else "test") for i in range(1, 25)]
        rows[1] = rows[0]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "split.csv"
            pd.DataFrame(rows, columns=["well_id", "role"]).to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "Дубли"):
                e13.load_split(p, set(), set())

    def test_split_rejects_overlap_with_dhsv_and_e12(self):
        rows = [(i, "train" if i <= 12 else "tune" if i <= 18 else "test") for i in range(1, 25)]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "split.csv"
            pd.DataFrame(rows, columns=["well_id", "role"]).to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "Утечка"):
                e13.load_split(p, {3}, {31})

    def test_inventory_requires_class_coverage_per_role(self):
        roles = {i: "train" if i <= 12 else "tune" if i <= 18 else "test" for i in range(1, 25)}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for well in roles:
                sub = root / "8"; sub.mkdir(exist_ok=True)
                (sub / f"WELL-{well:05d}_20200101000000.parquet").touch()
            with self.assertRaisesRegex(ValueError, "нет всех классов"):
                e13.inventory(root, roles, expected_files=24)


if __name__ == "__main__":
    unittest.main()
