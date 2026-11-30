import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import shadow_research_pipeline as d23
from experiments import replay_dhsv30_saved_model as d22
from ml_agent_v02 import ShadowConfig


class Model:
    classes_ = np.array([0, 1])
    def __init__(self, score): self.score = score
    def predict_proba(self, X): return np.tile([1-self.score, self.score], (len(X), 1))


class D23Tests(unittest.TestCase):
    def setUp(self):
        x = np.arange(1800)
        self.raw = pd.DataFrame({s: 1e6+x for s in d23.SENSORS}, index=pd.date_range('2020', periods=len(x), freq='s'))
        self.raw['class'] = np.where(x >= 1700, 2, 0)
        self.raw['state'] = 1
        self.cfg = ShadowConfig(model_version='test', threshold=.8, confirmations=1)

    def test_exact_d22_and_no_coordinator_influence(self):
        model = Model(.95)
        expected, _ = d22.replay(self.raw, model, self.cfg, well_id='00001')
        _, table, high, summary = d23.combined_replay(self.raw, model, self.cfg, well_id='00001')
        _, low_table, low, _ = d23.combined_replay(self.raw, Model(.1), self.cfg, well_id='00001')
        pd.testing.assert_frame_equal(table[expected.columns], expected)
        self.assertEqual(high, low)
        self.assertTrue(table.alarm_active.all())
        self.assertFalse(low_table.alarm_active.any())
        self.assertFalse(summary['ml_influences_coordinator'])

    def test_labels_and_file_runs_isolated(self):
        _, a, base, _ = d23.combined_replay(self.raw, Model(.95), self.cfg, well_id='00001')
        raw = self.raw.assign(**{'class': 0, 'state': 999})
        _, b, base2, summary = d23.combined_replay(raw, Model(.95), self.cfg, well_id='00001')
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(base, base2)
        self.assertEqual(summary['new_alarm_starts'], 1)
        self.assertIsNone(summary['file_onset_class2'])

    def test_empty_and_abstention(self):
        _, table, base, summary = d23.combined_replay(self.raw.iloc[:899], Model(.95), self.cfg, well_id='00001')
        self.assertTrue(table.empty)
        self.assertEqual(base, [])
        self.assertEqual(summary['predictions'],0)
        raw = self.raw.copy()
        raw.loc[:, list(d22.SENSORS)] = np.nan
        _, table, _, summary = d23.combined_replay(raw, Model(.95), self.cfg, well_id='00001')
        self.assertEqual(summary['abstentions_or_errors'],4)
        self.assertTrue(d23.chart_data(table).model_score.isna().all())

    def test_file_reports_distinct_and_frozen_policy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'2'/'WELL-00001_20200101000000.parquet'
            source.parent.mkdir(); source.write_bytes(b'fake')
            info = {'training_wells':[1]}
            with patch.object(d22,'checked_model',return_value=(Model(.95),self.cfg,info)), patch.object(d22,'load_raw',return_value=self.raw):
                a = d23.run_file(source, output_root=root/'out')
                b = d23.run_file(source, output_root=root/'out')
            self.assertNotEqual(a[-1],b[-1])
            self.assertTrue(a[3]['training_well'])
            for name in ['timeline.csv','summary.json','base_decisions.jsonl']:
                self.assertTrue((a[-1]/name).is_file())
            bad = ShadowConfig(model_version='test', threshold=.7, confirmations=1)
            with patch.object(d22,'checked_model',return_value=(Model(.95),bad,info)):
                with self.assertRaisesRegex(ValueError,'0.8'):
                    d23.run_file(source, output_root=root/'out')


if __name__ == '__main__': unittest.main()
