import unittest
import numpy as np
import pandas as pd
from experiments.compare_dhsv30_quality_gate import quality_at_times, paired_policy, counts
from ml_agent import SENSORS


class D24Tests(unittest.TestCase):
    def test_quality_causal_and_frozen(self):
        index=pd.date_range('2020-01-01',periods=1200,freq='s')
        raw=pd.DataFrame({SENSORS[0]:1.,SENSORS[1]:2.,SENSORS[2]:np.arange(1200,dtype=float),'class':0},index=index)
        before=quality_at_times(raw,[index[899]])
        raw.loc[index[900]:,list(SENSORS)]=99
        raw['class']=2
        after=quality_at_times(raw,[index[899]])
        pd.testing.assert_frame_equal(before,after)
        self.assertTrue(bool(before.qc_abstain.iloc[0]))
        raw[SENSORS[0]]=np.arange(1200,dtype=float)
        self.assertTrue(bool(quality_at_times(raw,[index[899]]).qc_gate_pass.iloc[0]))

    def test_exact_time_and_gap(self):
        idx=pd.date_range('2020-01-01',periods=901,freq='s')
        raw=pd.DataFrame({s:np.arange(901,dtype=float) for s in SENSORS},index=idx)
        with self.assertRaises(ValueError):
            quality_at_times(raw,[idx[898]])
        with self.assertRaises(ValueError):
            quality_at_times(raw.drop(idx[1]),[idx[-1]])

    def test_gate_resets_confirmation_and_keeps_unknown(self):
        df=pd.DataFrame({'file':'f','well_id':2,'outer_well':2,
            'decision_time':pd.date_range('2020-01-01',periods=5,freq='5min'),
            'score':.9,'threshold':.8,'confirmations':2,
            'alert_active':[False,True,True,True,True],
            'alarm_start':[False,True,False,False,False],
            'qc_gate_pass':[True,True,False,True,True],
            'target':[0,0,1,1,1], 'event_time':[None,None,'e','e','e']})
        out=paired_policy(df)
        self.assertTrue(pd.isna(out.b_active.iloc[2]))
        self.assertEqual(out.b_active.fillna(False).tolist(),[False,True,False,False,True])
        a,b=counts(out,target=True)
        self.assertEqual(b['positive_abstentions'],1)
        self.assertEqual(b['events_total'],1)
        self.assertEqual(b['events_detected'],1)
        self.assertEqual(b['events_with_retained_original_start'],0)
        self.assertEqual(b['events_with_output_start_in_horizon'],1)
        self.assertEqual(a['windows'],b['windows'])

    def test_rejects_archive_policy_mismatch(self):
        df=pd.DataFrame({'file':['f'],'well_id':[2],'outer_well':[2], 'decision_time':[pd.Timestamp('2020-01-01')],
            'score':[.9],'threshold':[.8],'confirmations':[1],'alert_active':[False], 'alarm_start':[False],'qc_gate_pass':[True]})
        with self.assertRaises(ValueError): paired_policy(df)

if __name__=='__main__': unittest.main()
