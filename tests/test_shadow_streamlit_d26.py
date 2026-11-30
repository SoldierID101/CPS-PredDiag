import unittest
import numpy as np
import pandas as pd
from shadow_streamlit import quality_details, status_label, initial_decision, status_chart_data, sensor_view_data


class D26ViewTests(unittest.TestCase):
    def test_quality_explanation(self):
        row = {'qc_P-MON-CKP_coverage': .8, 'qc_P-MON-CKP_available': False, 'qc_P-MON-CKP_frozen': False,
               'qc_P-TPT_coverage': 1., 'qc_P-TPT_available': True, 'qc_P-TPT_frozen': True,
               'qc_T-TPT_coverage': .9, 'qc_T-TPT_available': True, 'qc_T-TPT_frozen': False}
        self.assertEqual(quality_details(row)['Результат проверки'].tolist(),
                         ['Покрытие ниже 90%', 'Постоянные значения в окне', 'Критерий выполнен'])
        self.assertTrue(quality_details({})['Результат проверки'].eq('Нет сведений QC').all())

    def test_status_distinctions(self):
        self.assertEqual(status_label('qc_abstention'), 'Отказ QC')
        self.assertEqual(status_label('ml_unavailable'), 'ML недоступен')
        self.assertEqual(status_label('other'), 'Неизвестный статус')

    def test_initial_decision_in_horizon(self):
        table = pd.DataFrame({'decision_time': pd.date_range('2020-01-01', periods=4, freq='10min'),
                              'advisory_retained_ml_start': [True, False, True, False]})
        self.assertEqual(initial_decision(table, '2020-01-01T00:35:00'), 2)
        self.assertEqual(initial_decision(table, None), 3)
        self.assertIsNone(initial_decision(table.iloc[:0], None))

    def test_status_chart_preserves_missing_and_input(self):
        table = pd.DataFrame({'decision_time': ['2020-01-01'], 'advisory_status': ['qc_abstention'], 'model_score': [np.nan]})
        before = table.copy(deep=True)
        data = status_chart_data(table)
        self.assertTrue(pd.isna(data.model_score.iloc[0]))
        self.assertEqual(data.status_ru.iloc[0], 'Отказ QC')
        pd.testing.assert_frame_equal(table, before)

    def test_sensor_medians_and_gaps(self):
        frame = pd.DataFrame({'P-TPT': [2.,4.,np.inf,8.]}, index=pd.to_datetime(['2020-01-01T00:00:00','2020-01-01T00:00:01','2020-01-01T00:01:00','2020-01-01T00:02:00']))
        before = frame.copy(deep=True)
        data = sensor_view_data(frame, 'P-TPT')
        self.assertEqual(data.value.iloc[0], 3.)
        self.assertTrue(pd.isna(data.value.iloc[1]))
        self.assertNotEqual(data.segment.iloc[0], data.segment.iloc[2])
        self.assertTrue(sensor_view_data(frame, 'P-PDG').empty)
        pd.testing.assert_frame_equal(frame, before)
