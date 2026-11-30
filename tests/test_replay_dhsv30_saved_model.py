import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import replay_dhsv30_saved_model as d22
from ml_agent import SENSORS
from ml_agent_v02 import ShadowConfig


class ConstantModel:
    classes_ = np.array([0, 1])
    def predict_proba(self, X):
        return np.tile([0.1, 0.9], (len(X), 1))


class D22Tests(unittest.TestCase):
    def fixture(self):
        idx = pd.date_range('2020-01-01', periods=1800, freq='s').as_unit('ns')
        x = np.arange(len(idx), dtype=float)
        df = pd.DataFrame({s: 1e6 + x * 10 + np.sin(x / 10) for s in SENSORS}, index=idx)
        df['class'] = np.where(x >= 1700, 2, 0)
        df['state'] = 1
        return df

    def test_onset_label_does_not_change_predictions(self):
        df = self.fixture()
        cfg = ShadowConfig(model_version='test', threshold=.8, confirmations=1)
        a, sa = d22.replay(df, ConstantModel(), cfg, well_id='00001')
        changed = df.copy()
        changed['class'] = 0
        changed['state'] = 999
        b, sb = d22.replay(changed, ConstantModel(), cfg, well_id='00001')
        self.assertEqual(a.to_dict('records'), b.to_dict('records'))
        self.assertIsNotNone(sa['file_onset_class2'])
        self.assertIsNone(sb['file_onset_class2'])

    def test_new_alarm_and_no_future(self):
        df = self.fixture()
        cfg = ShadowConfig(model_version='test', threshold=.8, confirmations=1)
        report, summary = d22.replay(df, ConstantModel(), cfg, well_id='00001')
        self.assertEqual(summary['scheduled_decisions'], 4)
        self.assertEqual(summary['new_alarm_starts'], 1)
        self.assertEqual(summary['new_alarm_starts_in_30m_before_onset'], 1)
        self.assertEqual(summary['abstentions_or_errors'], 0)
        self.assertTrue(all(pd.Timestamp(t) <= df.index[-1] for t in report.decision_time))

    def test_bad_hash_rejected_before_joblib_load(self):
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'logreg_dhsv_h30_v1.joblib').write_bytes(b'bad')
            (folder/'manifest.json').write_text(json.dumps({
                'model_version':'logreg_dhsv_h30_v1', 'algorithm':'logreg',
                'features': list(d22.FEATURES), 'sensors':list(d22.SENSORS),
                'horizon_minutes':30,'history_seconds':900,'feature_window_seconds':300,
                'stride_seconds':300,'shadow_mode':True,'artifact':'logreg_dhsv_h30_v1.joblib',
                'artifact_sha256':'0'*64
            }), encoding='utf-8')
            with patch.object(d22.joblib, 'load', side_effect=AssertionError('joblib should not load')):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    d22.checked_model(folder)


if __name__ == '__main__':
    unittest.main()
