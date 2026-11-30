"""D25: causal telemetry quality and advisory ML fusion; no operational control."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.benchmark_class2_quality_hardneg import assess_quality
from ml_agent import SENSORS, features_from_history
from ml_agent_v02 import REQUIRED_HISTORY_SECONDS, STRIDE_SECONDS

QUALITY_VERSION = 'e13_exact_constancy_v1'


class QualityAgent:
    """Stateless quality conclusion using the exact E13/D24 gate, not a sensor diagnosis."""

    def assess(self, history: pd.DataFrame, decision_time: pd.Timestamp) -> dict:
        t = pd.Timestamp(decision_time)
        if not isinstance(history.index, pd.DatetimeIndex) or len(history) < REQUIRED_HISTORY_SECONDS:
            raise ValueError('QC requires 900 seconds of timestamped history')
        past = history.iloc[-REQUIRED_HISTORY_SECONDS:].reindex(columns=SENSORS).copy()
        past.index = past.index.as_unit('ns')
        if past.index[-1] != t or not np.all(np.diff(past.index.asi8) == 1_000_000_000):
            raise ValueError('QC requires continuous causal history ending at decision_time')
        past = past.apply(pd.to_numeric, errors='coerce').astype('float64')
        _, coverage = features_from_history(past)
        return assess_quality(past, coverage)


def combine_advisory(frame: pd.DataFrame, report: pd.DataFrame, *, confirmations: int) -> pd.DataFrame:
    """Preserve all original columns; combine with QC for fixed D21 one-confirmation policy.

    Missing ML or rejected QC -> unknown (not a negative). A new output segment
    following QC rejection may be a resumption, separately identified below.
    No cross-file state; caller supplies one historical replay at a time.
    """
    if confirmations != 1:
        raise ValueError('D25 advisory requires D21 confirmations=1')
    agent = QualityAgent()
    rows = []
    previous_active = False
    previous_time = None
    for row in report.itertuples(index=False):
        t = pd.Timestamp(row.decision_time)
        pos = frame.index.get_loc(t)
        qc = agent.assess(frame.iloc[max(0, pos-REQUIRED_HISTORY_SECONDS+1):pos+1], t)
        ml_valid = row.status == 'experimental_prediction' and pd.notna(row.alarm_active)
        accepted = bool(ml_valid and qc['qc_gate_pass'])
        if previous_time is None or t-previous_time != pd.Timedelta(seconds=STRIDE_SECONDS):
            previous_active = False
        active = bool(row.alarm_active) if accepted else None
        start = bool(active and not previous_active) if accepted else None
        retained = bool(start and row.alarm_new_start) if accepted else None
        status = ('warning' if active else 'below_threshold') if accepted else ('ml_unavailable' if not ml_valid else 'qc_abstention')
        rows.append({**qc, 'advisory_status': status, 'advisory_alarm_active': active,
                     'advisory_output_start': start, 'advisory_retained_ml_start': retained,
                     'advisory_resumption': bool(start and not retained) if accepted else None})
        previous_active = bool(active)
        previous_time = t
    # Preserve nullable booleans even for empty reports.
    qc_cols = [f'qc_{s}_{v}' for s in SENSORS for v in ('coverage','frozen','available')]
    cols = qc_cols + ['qc_usable_nonfrozen_sensors','qc_gate_pass','qc_abstain','advisory_status',
                       'advisory_alarm_active','advisory_output_start','advisory_retained_ml_start','advisory_resumption']
    extra = pd.DataFrame(rows, columns=cols, index=report.index)
    for col in ('advisory_alarm_active','advisory_output_start','advisory_retained_ml_start','advisory_resumption'):
        extra[col] = extra[col].astype('boolean')
    return pd.concat([report, extra], axis=1)


def advisory_summary(table: pd.DataFrame, onset: str | None) -> dict:
    valid = table.advisory_alarm_active.notna()
    start = table.advisory_output_start.fillna(False)
    retained = table.advisory_retained_ml_start.fillna(False)
    counts = dict(quality_version=QUALITY_VERSION, covered=int(valid.sum()),
                  coverage=float(valid.mean()) if len(table) else None,
                  qc_abstentions=int(table.advisory_status.eq('qc_abstention').sum()),
                  ml_unavailable=int(table.advisory_status.eq('ml_unavailable').sum()),
                  active_decisions=int(table.advisory_alarm_active.fillna(False).sum()),
                  output_starts=int(start.sum()), retained_ml_starts=int(retained.sum()),
                  resumptions=int(table.advisory_resumption.fillna(False).sum()),
                  retained_starts_in_30m_before_onset=None, first_retained_start_lead_minutes=None)
    if onset is not None:
        event = pd.Timestamp(onset)
        times = pd.to_datetime(table.decision_time)
        pre = retained & (times < event) & (times >= event-pd.Timedelta(minutes=30))
        counts['retained_starts_in_30m_before_onset'] = int(pre.sum())
        if pre.any():
            counts['first_retained_start_lead_minutes'] = round((event-times[pre].iloc[0]).total_seconds()/60, 3)
    return counts
