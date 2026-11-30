import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import compare_class2_research_baseline as baseline


class BaselineTests(unittest.TestCase):
    def test_selection_recall_gate_precedes_control_burden(self):
        data = pd.DataFrame([
            dict(model='logreg',event_recall=8/11,control_active_mean=0.01,events_with_new_start_in_horizon=8,fp_windows=1,ap=.8),
            dict(model='random_forest',event_recall=9/11,control_active_mean=.3,events_with_new_start_in_horizon=4,fp_windows=20,ap=.4)])
        self.assertEqual(baseline.select_candidate(data), ('random_forest',True))
        data.loc[1,'event_recall'] = 7/11
        self.assertEqual(baseline.select_candidate(data), ('logreg',False))
        data['event_recall'] = 1.
        self.assertEqual(baseline.select_candidate(data), ('logreg',True))

    def test_selection_tiebreaks(self):
        data = pd.DataFrame([dict(model=m,event_recall=1.,control_active_mean=.2,
                                 events_with_new_start_in_horizon=4,fp_windows=3,ap=.4) for m in baseline.MODELS])
        self.assertEqual(baseline.select_candidate(data), ('logreg',True))
        data.loc[1,'events_with_new_start_in_horizon'] = 5
        self.assertEqual(baseline.select_candidate(data), ('random_forest',True))

    def test_rejects_modified_input_before_parsing(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'input.csv'; p.write_text('wrong data')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                baseline.load_inputs(p,p,p)

    def test_same_fit_scores_both_cohorts_and_no_outer_in_training(self):
        rows = []
        for w in (2,3,9,10):
            for i in range(3):
                t = pd.Timestamp('2020-01-01') + pd.Timedelta(minutes=5*i)
                rows.append(dict(file=f'WELL-{w:05d}.parquet', well_id=w, decision_time=t,
                                 horizon_minutes=30, target=int(i==2), event_time=t+pd.Timedelta(minutes=5),
                                 **{f:float(w) for f in baseline.bench.FEATURES}))
        cohort = pd.DataFrame(rows)
        controls = pd.DataFrame([dict(file='0/WELL-00020.parquet',well_id=20,decision_time=pd.Timestamp('2020-01-01'),
                                      event_class_folder=0,control_phase='normal_only_file',
                                      **{f:20. for f in baseline.bench.FEATURES})])
        seen = []
        class Learner:
            classes_ = [0,1]
            def fit(self,X,y):
                seen.append(('fit',set(X.iloc[:,0])))
                self.assert_cols = list(X.columns)
            def predict_proba(self,X):
                seen.append(('predict',set(X.iloc[:,0])))
                assert list(X.columns)==self.assert_cols==list(baseline.bench.FEATURES)
                return np.tile([.1,.9],(len(X),1))
        selected = dict(threshold=.5, confirmations=2, inner_event_recall=1.,inner_goal_reached=True)
        with patch.object(baseline.bench,'predict_oof',return_value=pd.DataFrame()) as inner, \
             patch.object(baseline.bench,'make_model',return_value=Learner()), \
             patch.object(baseline.policy,'choose_policy',return_value=(selected,pd.DataFrame([selected]))):
            target, control, choice, _ = baseline.compare_fold(cohort,controls,'logreg',2)
        self.assertEqual(set(inner.call_args.args[0].well_id),{3,9,10})
        self.assertEqual(seen,[('fit',{3.,9.,10.}),('predict',{2.}),('predict',{20.})])
        self.assertEqual(target.alert_active.tolist(),[False,True,True])
        self.assertFalse(control.alert_active.iloc[0])
        self.assertEqual(choice['outer_well'],2)
        with self.assertRaises(ValueError):
            baseline.compare_fold(cohort,controls.assign(well_id=2),'logreg',2)

if __name__ == '__main__':
    unittest.main()
