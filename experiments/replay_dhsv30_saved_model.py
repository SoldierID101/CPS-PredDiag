"""D22: telemetry-only replay of the frozen D21 model on one real 3W file.

No refitting, threshold search, or live control. Labels are inspected only AFTER
all predictions to describe the first observed class-2 onset, if present.
Results on previously studied wells are illustrative, NOT independent validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.offline_replay_ml_v02 import (  # existing, tested time/label handling
    decision_positions, load_raw, parse_well_id, telemetry_only,
)
from ml_agent import FEATURES, SENSORS
from ml_agent_v02 import REQUIRED_HISTORY_SECONDS, ShadowConfig, ShadowMLAgentV02

MODEL_DIR = ROOT / 'outputs/models/dhsv30_research_v1'
OUTPUT_ROOT = ROOT / 'outputs/dhsv30_real_replay'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked_model(model_dir: Path):
    info = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))
    if info.get('model_version') != 'logreg_dhsv_h30_v1' or info.get('algorithm') != 'logreg':
        raise ValueError('Неожиданный тип/версия модели')
    if info.get('features') != list(FEATURES) or info.get('sensors') != list(SENSORS):
        raise ValueError('Несовместимая схема датчиков или признаков')
    if (info.get('horizon_minutes'), info.get('history_seconds'), info.get('feature_window_seconds'),
        info.get('stride_seconds')) != (30, 900, 300, 300):
        raise ValueError('Несовместимые временные параметры')
    if info.get('shadow_mode') is not True:
        raise ValueError('Разрешён только shadow mode')
    name = info.get('artifact')
    if name != 'logreg_dhsv_h30_v1.joblib':
        raise ValueError('Неожиданный файл модели')
    artifact = model_dir / name
    if digest(artifact) != info.get('artifact_sha256'):
        raise ValueError('SHA256 модели не совпадает с манифестом')
    # joblib/pickle is unsafe for unknown sources: only load one's own trusted local artifact.
    model = joblib.load(artifact)
    if list(getattr(model, 'classes_', [])) != [0, 1]:
        raise ValueError('Некорректные классы модели')
    if list(getattr(model, 'feature_names_in_', [])) != list(FEATURES):
        raise ValueError('Схема признаков обученной модели отличается')
    cfg = ShadowConfig(model_version=info['model_version'], threshold=float(info['threshold']),
                       confirmations=int(info['confirmations']), artifact_sha256=info['artifact_sha256'])
    return model, cfg, info


def first_observed_class2(raw: pd.DataFrame, times: pd.DatetimeIndex):
    """Retrospective annotation only; never feed this into the agent/scheduler."""
    if 'class' not in raw.columns:
        return None
    cls = pd.to_numeric(raw['class'], errors='coerce')
    matches = np.flatnonzero(cls.to_numpy() == 2)
    return times[int(matches[0])] if len(matches) else None


def replay(raw: pd.DataFrame, model, config: ShadowConfig, *, well_id: str):
    data = telemetry_only(raw)  # discards class, state and every other non-sensor field
    onset = first_observed_class2(raw, data.index)
    agent = ShadowMLAgentV02(model=model, config=config)
    agent.reset(well_id)
    rows = []
    for pos in decision_positions(data.index):
        t = data.index[pos]
        past = data.iloc[pos - REQUIRED_HISTORY_SECONDS + 1:pos + 1]
        result = agent.predict(past, well_id=well_id, decision_time=t)
        rows.append({
            'decision_time': t.isoformat(), 'status': result['status'],
            'model_score': result['model_score'], 'alarm_active': result['alarm_active'],
            'alarm_new_start': result['alarm_new_start'], 'reason': result['reason'],
        })
    report = pd.DataFrame(rows, columns=['decision_time', 'status', 'model_score',
                                         'alarm_active', 'alarm_new_start', 'reason'])
    summary = {
        'well_id': well_id, 'model_version': config.model_version,
        'artifact_sha256': config.artifact_sha256, 'file_onset_class2': onset.isoformat() if onset is not None else None,
        'scheduled_decisions': len(report),
        'predictions': int(report.status.eq('experimental_prediction').sum()),
        'abstentions_or_errors': int(report.status.ne('experimental_prediction').sum()),
        'alarm_active_decisions': int(report.alarm_active.eq(True).sum()),
        'new_alarm_starts': int(report.alarm_new_start.eq(True).sum()),
        'onset_note': 'First observed class 2, not necessarily physical failure onset',
        'validation_note': 'Technical real-data replay, not an independent performance evaluation',
    }
    if onset is not None and not report.empty:
        t = pd.to_datetime(report.decision_time)
        pre = (t < onset) & (t >= onset - pd.Timedelta(minutes=30))
        new_pre = pre & report.alarm_new_start.eq(True).to_numpy()
        summary['new_alarm_starts_in_30m_before_onset'] = int(new_pre.sum())
        starts = t[new_pre]
        summary['first_new_alarm_lead_minutes'] = (
            round((onset - starts.iloc[0]).total_seconds() / 60, 3) if len(starts) else None
        )
    else:
        summary['new_alarm_starts_in_30m_before_onset'] = None
        summary['first_new_alarm_lead_minutes'] = None
    return report, summary


def run(file: Path, model_dir: Path, output_dir: Path):
    if output_dir.exists():
        raise FileExistsError(f'Папка результатов уже есть: {output_dir}; выбери новый --out')
    well = f'{parse_well_id(file.name):05d}'
    model, cfg, info = checked_model(model_dir)
    raw = load_raw(file)
    report, summary = replay(raw, model, cfg, well_id=well)
    summary.update({'source_file': str(file), 'source_sha256': digest(file),
                    'threshold': cfg.threshold, 'confirmations': cfg.confirmations,
                    'training_well': int(well) in set(info['training_wells'])})
    output_dir.mkdir(parents=True, exist_ok=False)
    report.to_csv(output_dir / 'decisions.csv', index=False)
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--file', type=Path, required=True, help='Один локальный WELL-*.parquet файл')
    ap.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    ap.add_argument('--out', type=Path, default=OUTPUT_ROOT)
    a = ap.parse_args()
    run(a.file, a.model_dir, a.out)


if __name__ == '__main__':
    main()
