"""D20: fixed exploratory LogReg/RF comparison, same fit and policy on both cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import benchmark_class2_models as bench
import benchmark_class2_alert_policy as policy
import benchmark_class2_control_specificity as control

MODELS = ('logreg', 'random_forest')
HASHES = {
    'cohort': 'bc0697ddc674aa44b3b5eeea212b7474db64356c9563b73408972e9c19d10c99',
    'controls': '6014ff70ea5a6225247a1be83df0265de0d2d5a26ae15b3213ff9cc6d804d291',
    'index': '7d386378504cd85d54a31f8d79271661cfe2d8c1aee7dee57c914cc1ca69421e',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(cohort_path, controls_path, index_path):
    for key, path in zip(HASHES, (cohort_path, controls_path, index_path)):
        if digest(path) != HASHES[key]:
            raise ValueError(f'Unexpected SHA256 for {key}: {path}; stop and audit')
    cohort = bench.load_cohort(cohort_path)
    wells = set(cohort.well_id)
    events = cohort.loc[cohort.target.eq(1), ['file', 'event_time']].drop_duplicates()
    if (len(cohort), int(cohort.target.sum()), len(events), wells) != (503, 66, 11, {2,3,9,10,11,12,13}):
        raise ValueError('Unexpected DHSV cohort')
    lead = cohort.event_time - cohort.decision_time
    if not lead[cohort.target.eq(1)].between(pd.Timedelta(seconds=1), pd.Timedelta(minutes=30)).all():
        raise ValueError('Positive label outside horizon')
    index = control.load_index(index_path, expected_wells=wells)
    columns = list(control.INDEX_COLUMNS)
    controls = pd.read_csv(controls_path)
    if not set(columns + list(bench.FEATURES)).issubset(controls):
        raise ValueError('Missing control columns')
    controls = controls[columns + list(bench.FEATURES)].copy()
    controls.decision_time = pd.to_datetime(controls.decision_time, errors='raise')
    if controls[columns].isna().any().any() or controls.duplicated(['file','decision_time']).any():
        raise ValueError('Missing or duplicate control metadata')
    controls = controls.sort_values(['well_id','file','decision_time'], kind='stable').reset_index(drop=True)
    pd.testing.assert_frame_equal(index[columns], controls[columns], check_dtype=False)
    if (len(controls), controls.file.nunique(), controls.well_id.nunique()) != (4056, 23, 9):
        raise ValueError('Unexpected control cohort')
    controls[list(bench.FEATURES)] = controls[list(bench.FEATURES)].apply(pd.to_numeric, errors='raise')
    if np.isinf(controls[list(bench.FEATURES)].to_numpy(dtype=float)).any():
        raise ValueError('Infinite control features')
    return cohort, controls


def score(model, frame):
    if list(model.classes_) != [0, 1]:
        raise ValueError('Unexpected model classes')
    values = model.predict_proba(frame[list(bench.FEATURES)])[:, 1]
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError('Invalid model scores')
    return values


def compare_fold(cohort, controls, name, well):
    train = cohort.loc[cohort.well_id.ne(well)].reset_index(drop=True)
    test = cohort.loc[cohort.well_id.eq(well)].reset_index(drop=True)
    if test.empty or set(cohort.well_id) & set(controls.well_id):
        raise ValueError('Invalid outer fold or control overlap')
    inner = bench.predict_oof(train, name)
    selected, grid = policy.choose_policy(inner)
    fitted = bench.make_model(name)
    fitted.fit(train[list(bench.FEATURES)], train.target)
    target = test[list(bench.META)].copy()
    target['score'] = score(fitted, test)
    negative = controls[list(control.INDEX_COLUMNS)].copy()
    negative['score'] = score(fitted, controls)
    result = []
    for frame in (target, negative):
        frame = policy.apply_policy(frame, selected['threshold'], selected['confirmations'])
        frame['model'] = name
        frame['outer_well'] = int(well)
        frame['threshold'] = selected['threshold']
        frame['confirmations'] = selected['confirmations']
        result.append(frame)
    grid = grid.assign(model=name, outer_well=int(well))
    return *result, {'model': name, 'outer_well': int(well), **selected}, grid


def select_candidate(summary):
    """D20: 80% active event recall gate, then control burden, then tie-breaks."""
    eligible = summary.loc[summary.event_recall.ge(policy.TARGET_EVENT_RECALL)]
    reached = not eligible.empty
    if not reached:
        eligible = summary.loc[summary.event_recall.eq(summary.event_recall.max())]
    ranked = eligible.assign(simple=eligible.model.ne('logreg').astype(int)).sort_values(
        ['control_active_mean', 'events_with_new_start_in_horizon', 'fp_windows', 'ap', 'simple'],
        ascending=[True, False, True, False, True], kind='stable')
    return str(ranked.iloc[0].model), reached


def run(cohort_path, controls_path, index_path, out):
    cohort, controls = load_inputs(cohort_path, controls_path, index_path)
    # Never overwrite an earlier run (including partial output).
    out.mkdir(parents=True, exist_ok=False)
    target_frames, control_frames, choices, grids = [], [], [], []
    for name in MODELS:
        for well in sorted(cohort.well_id.unique()):
            t, c, selected, grid = compare_fold(cohort, controls, name, well)
            target_frames.append(t); control_frames.append(c)
            choices.append(selected); grids.append(grid)
            print(f'{name} WELL-{well:05d}: threshold={selected["threshold"]}, confirms={selected["confirmations"]}', flush=True)
    targets = pd.concat(target_frames, ignore_index=True)
    negatives = pd.concat(control_frames, ignore_index=True)
    folds = pd.DataFrame([{'model': name, 'outer_well': int(well), **control.control_metrics(g)}
                          for (name, well), g in negatives.groupby(['model','outer_well'])])
    summary, events = [], []
    for name in MODELS:
        t = targets.loc[targets.model.eq(name)]
        c = folds.loc[folds.model.eq(name), 'active_fraction']
        if len(t) != len(cohort) or t.duplicated(list(policy.KEYS)).any() or len(c) != cohort.well_id.nunique():
            raise AssertionError('Incomplete outer predictions')
        summary.append({'model': name, **policy.measure(t),
                        'ap': float(average_precision_score(t.target, t.score)),
                        'control_active_mean': float(c.mean()), 'control_active_min': float(c.min()),
                        'control_active_max': float(c.max()), 'control_active_std': float(c.std(ddof=0)),
                        'target_conditional_coverage': len(t)/len(cohort)})
        for (f, et), g in t.loc[t.target.eq(1)].groupby(['file','event_time']):
            active = g.loc[g.alert_active, 'decision_time']
            starts = g.loc[g.alarm_start, 'decision_time']
            events.append({'model': name, 'file': f, 'well_id': int(g.well_id.iloc[0]), 'event_time': et,
                           'detected': not active.empty, 'new_start_in_horizon': not starts.empty,
                           'lead_minutes_first_active': (et-active.min()).total_seconds()/60 if len(active) else None,
                           'lead_minutes_new_start': (et-starts.min()).total_seconds()/60 if len(starts) else None})
    summary = pd.DataFrame(summary)
    chosen, reached = select_candidate(summary)
    tables = {'comparison': summary, 'target_alerts': targets, 'control_alerts': negatives,
              'control_by_fold': folds, 'policy_by_fold': pd.DataFrame(choices),
              'inner_policy_grid': pd.concat(grids, ignore_index=True), 'event_details': pd.DataFrame(events)}
    for field in ('well_id', 'event_class_folder'):
        tables['control_by_'+field] = pd.DataFrame([
            {'model': name, 'outer_well': int(well), field: int(key), **control.control_metrics(g)}
            for (name,well,key), g in negatives.groupby(['model','outer_well',field])])
    for filename, table in tables.items():
        table.to_csv(out / (filename+'.csv'), index=False)
    manifest = {'experiment': 'D20_research_baseline_comparison', 'source_hashes': HASHES,
                'models': list(MODELS), 'features': list(bench.FEATURES), 'seed': bench.SEED,
                'model_specs': {name: repr(bench.make_model(name)) for name in MODELS},
                'threshold_grid': list(policy.THRESHOLDS), 'confirmations_grid': list(policy.CONFIRMATIONS),
                'horizon_minutes': 30, 'history_seconds': 900, 'feature_window_seconds': 300, 'stride_seconds': 300,
                'selected_candidate': chosen, 'event_recall_goal_reached': reached,
                'event_recall_goal': policy.TARGET_EVENT_RECALL, 'target_wells': sorted(map(int, cohort.well_id.unique())),
                'control_unique_windows': len(controls), 'control_repeated_fits': int(cohort.well_id.nunique()),
                'versions': {'python': platform.python_version(), **{p: version(p) for p in ('numpy','pandas','scikit-learn')}},
                'source_code_hashes': {Path(m.__file__).name: digest(Path(m.__file__)) for m in (bench,policy,control)},
                'script_sha256': digest(Path(__file__)),
                'limitations': ['Exploratory; both cohorts previously studied; no independent final validation',
                                'Controls used for candidate selection, not training or fold policy tuning',
                                'Same fitted outer model and policy on target and controls; repeated controls are not independent',
                                'Active alerts are not necessarily new warnings; sampled controls are not field FAR',
                                'Coverage conditional on preselected eligible windows, not runtime coverage',
                                'No final full-fit artifact produced in this step; scores uncalibrated']}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(summary.round(4).to_string(index=False))
    print(f'Candidate: {chosen}; event recall goal reached: {reached}; reports: {out}')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', type=Path, default=Path('outputs/class2_horizons/cohort_features.csv'))
    p.add_argument('--controls', type=Path, default=Path('outputs/class2_control_specificity_benchmark/control_features.csv'))
    p.add_argument('--index', type=Path, default=Path('reference/control_heldout_index.csv'))
    p.add_argument('--out', type=Path, default=Path('outputs/research_baseline_v1_comparison'))
    a = p.parse_args()
    run(a.cohort,a.controls,a.index,a.out)


if __name__ == '__main__':
    main()
