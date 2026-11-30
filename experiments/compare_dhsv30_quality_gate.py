"""D24: paired exploratory ablation on archived D20 LogReg predictions.
No fit, threshold tuning, or use of E13 test controls. B = E13 QC abstention
before original fold policy, with confirmations reset by missing decisions.
This is not a full-timeline or independent assessment of D21 or all agents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments import replay_dhsv30_saved_model as d22
from experiments.offline_replay_ml_v02 import telemetry_only
from experiments.benchmark_class2_quality_hardneg import assess_quality
from experiments.benchmark_class2_alert_policy import apply_policy
from ml_agent import features_from_history, SENSORS, MIN_COVERAGE

D20 = ROOT / 'outputs/research_baseline_v1_comparison'
EXPECTED = {
    'target_alerts.csv': '2e7e6d9732d46e3d1b75e4dbeaabd496aad4699b02e72df2b44c4902fb69635d',
    'control_alerts.csv': '6cbeabf93bec701070c625b38bb59fde26efe246d4eeddb869a45a9a73343d81',
}
WELLS = {2, 3, 9, 10, 11, 12, 13}
KEY = ['file', 'well_id', 'decision_time']


def load_archive(directory):
    result = []
    for name, sha in EXPECTED.items():
        path = directory / name
        if d22.digest(path) != sha:
            raise ValueError(f'SHA256 differs from archived local D20: {path}')
        frame = pd.read_csv(path)
        frame = frame.loc[frame.model.eq('logreg')].copy().reset_index(drop=True)
        frame['decision_time'] = pd.to_datetime(frame.decision_time, errors='raise').dt.as_unit('ns')
        if set(frame.outer_well) != WELLS or frame.duplicated(['outer_well', *KEY]).any():
            raise ValueError('Unexpected D20 folds or duplicate decisions')
        if not frame.score.between(0, 1).all() or not all(pd.api.types.is_bool_dtype(frame[c]) for c in ('alert_active', 'alarm_start')):
            raise ValueError('Invalid archived score/alarm')
        result.append(frame)
    t, c = result
    if (len(t), int(t.target.sum()), t.file.nunique(), t.loc[t.target.eq(1), ['file','event_time']].drop_duplicates().shape[0]) != (503, 66, 22, 11):
        raise ValueError('Unexpected target cohort')
    if not t.target.isin([0,1]).all() or not t.outer_well.eq(t.well_id).all() or t.loc[t.target.eq(1),'event_time'].isna().any():
        raise ValueError('Unexpected target metadata')
    if len(c) != 7*4056 or c[KEY].drop_duplicates().shape[0] != 4056 or c.file.nunique() != 23 or set(c.well_id) & WELLS:
        raise ValueError('Unexpected control cohort')
    if not c.groupby(KEY).outer_well.nunique().eq(7).all():
        raise ValueError('Control keys differ between folds')
    return t, c


def quality_at_times(raw, times):
    """QC uses only causal windows ending at archived timestamps; no labels."""
    sensor = telemetry_only(raw)
    sensor = sensor.apply(pd.to_numeric, errors='coerce').astype('float64')
    rows = []
    for t in pd.DatetimeIndex(times).as_unit('ns'):
        pos = sensor.index.get_indexer([t])[0]
        if pos < 899:
            raise ValueError(f'No exact 900s history at {t}')
        past = sensor.iloc[pos-899:pos+1]
        if not np.all(np.diff(past.index.asi8) == 1_000_000_000):
            raise ValueError(f'Non-continuous history at {t}')
        _, coverage = features_from_history(past)
        if sum(coverage[s] >= MIN_COVERAGE for s in SENSORS) < 2:
            raise ValueError(f'Archived baseline eligibility differs at {t}')
        rows.append({'decision_time': t, **assess_quality(past, coverage)})
    return pd.DataFrame(rows)


def attach_quality(frame, root, target):
    parts, audit = [], []
    for file, group in frame.groupby('file', sort=True):
        path = root / ('2' if target else '') / file
        q = quality_at_times(d22.load_raw(path), group.decision_time.drop_duplicates().sort_values())
        q['file'] = file
        parts.append(q)
        audit.append({'file': str(path.relative_to(root)), 'sha256': d22.digest(path), 'windows': len(q)})
        print(f'{path}: {len(q)} QC windows; abstain={int(q.qc_abstain.sum())}', flush=True)
    joined = frame.merge(pd.concat(parts, ignore_index=True), on=['file','decision_time'], how='left', validate='many_to_one')
    if len(joined) != len(frame) or joined.qc_gate_pass.isna().any():
        raise ValueError('Incomplete QC join')
    return joined, audit


def paired_policy(frame):
    """Reproduce A exactly. B abstentions remain NA, and break confirmations."""
    frame = frame.copy().reset_index(drop=True)
    frame['b_active'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    frame['b_start'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    for _, group in frame.groupby('outer_well'):
        if group[['threshold','confirmations']].drop_duplicates().shape[0] != 1:
            raise ValueError('Unexpected within-fold policy variation')
        p, n = float(group.threshold.iloc[0]), int(group.confirmations.iloc[0])
        a = apply_policy(group, p, n).sort_index()
        for col in ('alert_active','alarm_start'):
            if not np.array_equal(a[col].to_numpy(), group.sort_index()[col].to_numpy()):
                raise ValueError(f'D20 policy parity failed: {col}')
        accepted = group.loc[group.qc_gate_pass].copy()
        if len(accepted):
            b = apply_policy(accepted, p, n)
            frame.loc[b.index, 'b_active'] = b.alert_active.astype('boolean')
            frame.loc[b.index, 'b_start'] = b.alarm_start.astype('boolean')
    if (frame.b_active.fillna(False) & ~frame.alert_active).any():
        raise AssertionError('QC cannot create additional active windows')
    return frame


def counts(frame, *, target):
    out = []
    for arm, active, start in [('A_ML', 'alert_active','alarm_start'), ('B_ML_QC','b_active','b_start')]:
        covered = frame[active].notna()
        alarm = frame[active].fillna(False).astype(bool)
        starts = frame[start].fillna(False).astype(bool)
        positive = frame.target.eq(1) if target else pd.Series(False, index=frame.index)
        negative = ~positive
        n = len(frame)
        neg = int(negative.sum())
        row = dict(arm=arm, windows=n, covered=int(covered.sum()), abstentions=int((~covered).sum()),
                   coverage=float(covered.mean()), active_windows=int(alarm.sum()),
                   negative_windows=neg, negative_abstentions=int((negative & ~covered).sum()),
                   negative_active_windows=int((negative & alarm).sum()),
                   negative_active_fraction_all=float((negative & alarm).sum()/neg) if neg else None,
                   negative_active_fraction_covered=float((negative & alarm).sum()/(negative & covered).sum()) if (negative & covered).any() else None,
                   alarm_starts=int(starts.sum()))
        if target:
            keys = ['file','event_time']
            num = lambda mask: len(frame.loc[positive & mask, keys].drop_duplicates())
            total = num(positive)
            detected = num(alarm)
            row.update(positive_windows=int(positive.sum()), positive_abstentions=int((positive & ~covered).sum()),
                       positive_active_windows=int((positive & alarm).sum()), events_total=total,
                       events_detected=detected, event_recall=detected/total if total else None,
                       events_with_output_start_in_horizon=num(starts),
                       events_with_retained_original_start=num(starts & frame.alarm_start))
        out.append(row)
    return out


def run(root, archive, out):
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}')
    t,c = load_archive(archive)
    t,ta = attach_quality(t,root,True)
    c,ca = attach_quality(c,root,False)
    t,c = paired_policy(t),paired_policy(c)
    ts = counts(t,target=True)
    cs = counts(c,target=False)
    cf = [dict(outer_well=int(k),**r) for k,g in c.groupby('outer_well') for r in counts(g,target=False)]
    cc = [dict(event_class_folder=int(k),**r) for k,g in c.groupby('event_class_folder') for r in counts(g,target=False)]
    ev = [dict(file=f,event_time=str(et),**r) for (f,et),g in t[t.target.eq(1)].groupby(['file','event_time']) for r in counts(g,target=True)]
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('target_summary',ts),('control_summary',cs),('control_by_fold',cf),('control_by_class',cc),('event_summary',ev),('source_audit',ta+ca)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    t.to_csv(out/'target_paired.csv',index=False)
    c.to_csv(out/'control_paired.csv',index=False)
    manifest={'experiment':'D24_quality_gate_ablation','source_archive_hashes':EXPECTED,
              'code_sha256':{str(p.relative_to(ROOT)):d22.digest(p) for p in [Path(__file__).resolve(), ROOT/'experiments/benchmark_class2_quality_hardneg.py', ROOT/'experiments/benchmark_class2_alert_policy.py',ROOT/'ml_agent.py']},
              'quality_rule':'E13: >=2 nonconstant sensors with >=90% coverage in trailing 300s; 900s continuous history',
              'control_unique_windows':4056,'control_repeated_folds':7,'target_summary':ts,'control_summary':cs,
              'limitations':['Exploratory paired analysis of D20 OOF policies, not D21 full-fit performance; no refit',
                             'Previously studied cohorts; E13 reserved wells not used; no independent validation',
                             'Abstentions are unknown, not true negatives; all-window denominators retained',
                             'B starts may be resumptions after abstention; not necessarily new physical warnings',
                             'Archived eligible decision schedule, not continuous operational FAR',
                             'Quality gate is a hypothesis; exact constancy does not prove sensor failure',
                             'Not a test of all agents or operational Coordinator; no UI or model changes']}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('\nTARGET\n'+pd.DataFrame(ts).to_string(index=False))
    print('\nCONTROLS (7 repeated folds; not independent)\n'+pd.DataFrame(cs).to_string(index=False))
    print(f'\nReports: {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'dataset')
    p.add_argument('--archive',type=Path,default=D20)
    p.add_argument('--out',type=Path,default=ROOT/'outputs/dhsv30_quality_gate_d24')
    a=p.parse_args(); run(a.data_root,a.archive,a.out)


if __name__=='__main__':
    main()
