"""D23: совместное историческое воспроизведение, без влияния shadow ML на Coordinator."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from diagnostic_pipeline import DiagnosticPipeline
from experiments import replay_dhsv30_saved_model as d22
from experiments.offline_replay_ml_v02 import telemetry_only
from ml_agent_v02 import REQUIRED_HISTORY_SECONDS
from prognostic_agent import PrognosticAgent
from rule_config import load_rule_agent
from quality_agent import combine_advisory, advisory_summary

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset'
RULES = ROOT / 'rules/class2_dhsv.json'
OUTPUT = ROOT / 'outputs/dhsv30_quality_ui_d25'
SENSORS = ('P-PDG', 'P-TPT', 'P-MON-CKP', 'T-TPT')
CLASSES = (0, 2, 9)


class DisabledLegacyML:
    """Legacy v0.1 intentionally inactive in this mode; no new ML passed to Coordinator."""
    def predict(self, history, *, transition_102_confirmed, decision_time=None):
        return {'agent': 'ml', 'status': 'model_unavailable',
                'reason': 'Legacy ML v0.1 отключён в D23; DHSV-30 отображается отдельно'}


def list_files(event_class: int, root: Path = DATASET):
    if event_class not in CLASSES:
        raise ValueError('Поддерживаются демонстрационные классы 0, 2, 9')
    return sorted(p for p in (root / str(event_class)).glob('WELL-*.parquet') if p.is_file())


def combined_replay(raw, model, config, *, well_id, rules_file=RULES):
    """Reuse D22 exactly; evaluate base pipeline on the same causal decision times.

    Fresh local state on every file/run; labels never reach base pipeline or model.
    D22 attaches the observed onset for display only. Base decisions never consume
    the shadow scores or alarm state.
    """
    report, summary = d22.replay(raw, model, config, well_id=well_id)
    sensor_frame = raw.reindex(columns=SENSORS).copy()
    sensor_frame.index = telemetry_only(raw).index
    pipeline = DiagnosticPipeline(rule_agent=load_rule_agent(rules_file, expected_event_class=2),
                                  prognostic_agent=PrognosticAgent(), ml_agent=DisabledLegacyML())
    base_results = []
    for stamp in report['decision_time']:
        t = pd.Timestamp(stamp)
        pos = sensor_frame.index.get_loc(t)
        past = sensor_frame.iloc[pos - REQUIRED_HISTORY_SECONDS + 1:pos + 1]
        base_results.append(pipeline.run(past, decision_time=t, mode='blind'))
    table = report.copy()
    table['decision_level'] = [r['decision']['decision_level'] for r in base_results]
    table['action'] = [r['decision']['action'] for r in base_results]
    table['rule_status'] = [r['agents']['rule_based'].get('status') for r in base_results]
    table['prognostic_results'] = [len(r['agents']['prognostic']) for r in base_results]
    summary.update({'shadow_mode': True, 'ml_influences_coordinator': False,
                    'decision_levels': {str(k): int(v) for k, v in table.decision_level.value_counts().items()}})
    table = combine_advisory(sensor_frame, table, confirmations=config.confirmations)
    summary['advisory'] = advisory_summary(table, summary['file_onset_class2'])
    summary['qc_influences_coordinator'] = False
    return sensor_frame, table, base_results, summary


def run_file(file: Path, *, model_dir=d22.MODEL_DIR, rules_file=RULES, output_root=OUTPUT):
    file = Path(file)
    if file.suffix != '.parquet' or file.parent.name not in {str(c) for c in CLASSES}:
        raise ValueError('Выберите реальный WELL Parquet из каталога 0, 2 или 9')
    well = f'{d22.parse_well_id(file.name):05d}'
    model, cfg, info = d22.checked_model(Path(model_dir))
    if cfg.threshold != .8 or cfg.confirmations != 1:
        raise ValueError('D23 требует неизменную политику D21: 0.8 / 1')
    raw = d22.load_raw(file)
    frame, table, base, summary = combined_replay(raw, model, cfg, well_id=well, rules_file=rules_file)
    summary.update({'source_file': str(file), 'source_sha256': d22.digest(file),
                    'threshold': cfg.threshold, 'confirmations': cfg.confirmations,
                    'training_well': int(well) in set(info['training_wells']),
                    'source_class_folder': int(file.parent.name)})
    dest = Path(output_root) / file.parent.name / file.stem / uuid4().hex
    dest.mkdir(parents=True, exist_ok=False)
    table.to_csv(dest / 'timeline.csv', index=False)
    (dest / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    with (dest / 'base_decisions.jsonl').open('w', encoding='utf-8') as f:
        for row in base:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    return frame, table, base, summary, dest


def chart_data(table):
    """Keep missing scores as NaN, never turn abstentions into zero."""
    data = table[['decision_time', 'model_score', 'alarm_new_start']].copy()
    data['decision_time'] = pd.to_datetime(data['decision_time'])
    data['model_score'] = pd.to_numeric(data['model_score'], errors='coerce')
    # Separate segments prevent line interpolation over absent forecasts or time gaps.
    data['segment'] = (data['model_score'].isna() | data['model_score'].shift().isna()
                       | data['decision_time'].diff().ne(pd.Timedelta(seconds=300))).cumsum()
    return data


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', type=Path, required=True)
    args = parser.parse_args()
    _, _, _, summary, dest = run_file(args.file)
    print(json.dumps({**summary, 'output_dir': str(dest)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
