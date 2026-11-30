import unittest
import numpy as np
import pandas as pd
from quality_agent import QualityAgent, combine_advisory, advisory_summary
from experiments.benchmark_class2_quality_hardneg import assess_quality
from ml_agent import SENSORS, features_from_history
from ml_agent_v02 import ShadowConfig
import shadow_research_pipeline as pipeline

class Model:
    classes_ = np.array([0,1])
    def predict_proba(self, X): return np.tile([.05,.95], (len(X),1))

class QualityTests(unittest.TestCase):
    def setUp(self):
        x=np.arange(1800, dtype=float)
        self.frame=pd.DataFrame({s:x.copy() for s in SENSORS}, index=pd.date_range('2020',periods=len(x),freq='s'))
        self.frame.loc[self.frame.index[900:1200],list(SENSORS)[:2]]=1.
        self.cfg=ShadowConfig(model_version='test', threshold=.8, confirmations=1)
    def test_exact_e13_and_future_excluded(self):
        past = self.frame.iloc[:1200].copy()
        past.index = past.index.as_unit("us")

        reference = past.copy()
        reference.index = reference.index.as_unit("ns")

        _, c = features_from_history(reference)
        expected=assess_quality(past,c)
        self.assertEqual(QualityAgent().assess(past,past.index[-1]),expected)
        self.assertFalse(expected['qc_gate_pass'])
        with self.assertRaises(ValueError): QualityAgent().assess(self.frame,past.index[-1])
    def test_coverage_boundary_and_constancy(self):
        past=self.frame.iloc[:900].copy()
        past.iloc[-300:-270,0]=np.nan
        past.iloc[-300:,2]=1
        self.assertTrue(QualityAgent().assess(past,past.index[-1])['qc_gate_pass'])
        past.iloc[-270,0]=np.nan
        self.assertFalse(QualityAgent().assess(past,past.index[-1])['qc_gate_pass'])
    def test_abstention_and_resumption_no_coordinator_effect(self):
        _,table,base,summary=pipeline.combined_replay(self.frame,Model(),self.cfg,well_id='test')
        self.assertEqual(table.advisory_status.tolist(),['warning','qc_abstention','warning','warning'])
        self.assertTrue(pd.isna(table.advisory_alarm_active.iloc[1]))
        self.assertTrue(table.advisory_resumption.iloc[2])
        self.assertEqual(summary['advisory']['retained_ml_starts'],1)
        self.assertEqual(summary['advisory']['active_decisions'],3)
        self.assertTrue(table.alarm_active.all())
        self.assertFalse(summary['qc_influences_coordinator'])
        raw=self.frame.assign(**{'class':2,'state':999})
        _,other,base2,_=pipeline.combined_replay(raw,Model(),self.cfg,well_id='other')
        pd.testing.assert_frame_equal(table,other)
        self.assertEqual(base,base2)
    def test_ml_unavailable_and_empty(self):
        _,table,_,summary=pipeline.combined_replay(self.frame, None,self.cfg,well_id='test')
        self.assertTrue(table.advisory_alarm_active.isna().all())
        self.assertEqual(summary['advisory']['ml_unavailable'],4)
        _,table,_,summary=pipeline.combined_replay(self.frame.iloc[:899],Model(),self.cfg,well_id='test')
        self.assertTrue(table.empty)
        self.assertIsNone(summary['advisory']['coverage'])
    def test_reject_other_confirmation_policy(self):
        with self.assertRaises(ValueError): combine_advisory(self.frame,pd.DataFrame(),confirmations=2)

if __name__=='__main__': unittest.main()
