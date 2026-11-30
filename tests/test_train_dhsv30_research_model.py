import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
import train_dhsv30_research_model as train

class ExportTests(unittest.TestCase):
    def test_hash_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'cohort.csv'; p.write_text('invalid')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                train.load_training_cohort(p)

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                train.run(Path('missing.csv'), Path(d))

    def test_agent_smoke_real_pipeline(self):
        x = pd.DataFrame(np.arange(72, dtype=float).reshape(6,12), columns=train.FEATURES)
        fitted = train.bench.make_model('logreg').fit(x, [0,0,0,1,1,1])
        config = train.ShadowConfig(model_version='test', threshold=.7, confirmations=2)
        result = train.check_agent(fitted, config)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['short_history_status'], 'insufficient_data')
        self.assertEqual(len(result['decisions']),2)

if __name__ == '__main__':
    unittest.main()
