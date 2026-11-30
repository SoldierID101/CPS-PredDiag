"""E13 stage 1: reproducible candidate controls and telemetry-quality pilot.

This stage DOES NOT train a model or estimate alarm specificity. It creates
historical-only candidate windows from new, well-disjoint control wells and
reports missing/frozen sensors, keeping quality-abstentions visible.

The four-arm (baseline / quality / hard negative / combined) benchmark is a
SUBSEQUENT stage and must not use these sampled windows for operational FAR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ml_agent import MIN_COVERAGE, SENSORS, features_from_history
from benchmark_class2_control_specificity import normalize_parquet

ROLES = ("train", "tune", "test")
WINDOW_ROWS = 300
HISTORY_ROWS = 900
STEP_ROWS = 300
WELL_PATTERN = re.compile(r"^WELL-(\d{5})_.*\.parquet$", re.IGNORECASE)


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        digest = hashlib.sha256()
        for data in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def load_split(path: Path, dhsv_wells: set[int], e12_wells: set[int]) -> dict[int, str]:
    frame = pd.read_csv(path, dtype={"well_id": "string", "role": "string"})
    if list(frame.columns) != ["well_id", "role"] or frame.isna().any().any():
        raise ValueError("Нужны well_id,role без пропусков")
    ids = pd.to_numeric(frame.well_id, errors="raise")
    if (ids % 1 != 0).any() or (ids < 1).any():
        raise ValueError("Некорректный WELL ID")
    frame["well_id"] = ids.astype(int)
    if frame.well_id.duplicated().any():
        raise ValueError("Дубли WELL ID в E13 split")
    if not set(frame.role).issubset(ROLES) or set(frame.role) != set(ROLES):
        raise ValueError("Ожидаются роли train/tune/test")
    by_role = frame.groupby("role").well_id.nunique().to_dict()
    if by_role != {"train": 12, "tune": 6, "test": 6}:
        raise ValueError(f"Ожидается 12/6/6 скважин, получено {by_role}")
    overlap = set(frame.well_id) & (dhsv_wells | e12_wells)
    if overlap:
        raise ValueError(f"Утечка скважин DHSV/E12 в E13: {sorted(overlap)}")
    return dict(zip(frame.well_id, frame.role))


def inventory(root: Path, roles: dict[int, str], expected_files: int = 380) -> pd.DataFrame:
    items = []
    for path in root.glob("*/*.parquet"):
        if not path.parent.name.isdigit():
            continue
        cls = int(path.parent.name)
        if cls == 2:
            continue
        m = WELL_PATTERN.fullmatch(path.name)
        if m is None:
            continue
        well = int(m.group(1))
        if well not in roles:
            continue
        items.append({"file": path.relative_to(root).as_posix(), "well_id": well,
                      "role": roles[well], "event_class_folder": cls,
                      "file_bytes": path.stat().st_size})
    result = pd.DataFrame(items)
    if result.empty:
        raise ValueError("Не обнаружены E13 Parquet для зафиксированного split")
    if result.file.duplicated().any():
        raise ValueError("Повторные имена E13 Parquet")
    if len(result) != expected_files:
        raise ValueError(f"Ожидалось {expected_files} E13 файлов, найдено {len(result)}")
    if set(result.well_id) != set(roles):
        raise ValueError("Не у каждой E13 скважины есть контрольные файлы")
    for role in ROLES:
        represented = set(result.loc[result.role.eq(role), "event_class_folder"])
        if not {0, 8, 9}.issubset(represented):
            raise ValueError(f"В роли {role} нет всех классов 0, 8, 9: {represented}")
    return result.sort_values(["role", "event_class_folder", "well_id", "file"], kind="stable").reset_index(drop=True)


def candidate_positions(frame: pd.DataFrame, max_per_file: int = 12) -> np.ndarray:
    """End positions of 900-row continuous 1 Hz histories, 300 s apart.

    max_per_file=0 selects every eligible position; positive values are a
    deterministic *pilot subsample*, never a complete operating timeline.
    """
    if max_per_file < 0:
        raise ValueError("max_per_file не может быть отрицательным")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError("Нужен корректный DatetimeIndex")
    ts = frame.index.asi8
    if len(ts) < HISTORY_ROWS:
        return np.array([], dtype=int)
    gaps = np.flatnonzero(np.diff(ts) != 1_000_000_000) + 1
    starts = np.r_[0, gaps]
    ends = np.r_[gaps, len(frame)]
    candidates = [np.arange(start + HISTORY_ROWS - 1, end, STEP_ROWS, dtype=int)
                  for start, end in zip(starts, ends) if end - start >= HISTORY_ROWS]
    if not candidates:
        return np.array([], dtype=int)
    positions = np.concatenate(candidates)
    if max_per_file and len(positions) > max_per_file:
        choice = np.linspace(0, len(positions) - 1, num=max_per_file, dtype=int)
        positions = positions[choice]
    return positions


def assess_quality(history: pd.DataFrame, coverage: dict[str, float]) -> dict:
    """Flag literally frozen values, never assuming sentinel/physical invalidity.

    Gate is a *hypothesis* for later controlled comparison. A frozen signal can
    be physically valid; quality-gate abstentions are NOT true negatives.
    """
    window = history.iloc[-WINDOW_ROWS:]
    result = {}
    usable = 0
    for sensor in SENSORS:
        values = (pd.to_numeric(window[sensor], errors="coerce").to_numpy(dtype=float)
                  if sensor in window else np.full(WINDOW_ROWS, np.nan))
        finite = values[np.isfinite(values)]
        available = float(coverage[sensor]) >= MIN_COVERAGE
        frozen = bool(available and len(finite) and np.all(finite == finite[0]))
        result[f"qc_{sensor}_coverage"] = float(coverage[sensor])
        result[f"qc_{sensor}_frozen"] = frozen
        result[f"qc_{sensor}_available"] = bool(available)
        usable += int(available and not frozen)
    result["qc_usable_nonfrozen_sensors"] = usable
    result["qc_gate_pass"] = bool(usable >= 2)
    result["qc_abstain"] = bool(usable < 2)
    return result


def prepare_one(raw: pd.DataFrame, record: dict, max_per_file: int = 12) -> tuple[pd.DataFrame, dict]:
    clean = normalize_parquet(raw)
    # Only the three sensors are passed to feature extraction; no class, state,
    # future labels or prediction horizons can enter the features.
    sensor_only = clean.reindex(columns=list(SENSORS))
    positions = candidate_positions(sensor_only, max_per_file=max_per_file)
    output = []
    skipped_baseline = 0
    for pos in positions:
        history = sensor_only.iloc[pos-HISTORY_ROWS+1:pos+1]
        features, coverage = features_from_history(history)
        if sum(coverage[s] >= MIN_COVERAGE for s in SENSORS) < 2:
            skipped_baseline += 1
            continue
        row = {k: record[k] for k in ("file", "well_id", "role", "event_class_folder")}
        row["decision_time"] = str(sensor_only.index[pos])
        row.update(features.iloc[0].to_dict())
        row.update(assess_quality(history, coverage))
        output.append(row)
    return pd.DataFrame(output), {"candidate_windows": int(len(positions)),
                                  "baseline_rejected_windows": skipped_baseline,
                                  "retained_windows": len(output)}


def run(split_path: Path, cohort_path: Path, e12_index_path: Path,
        data_root: Path, out: Path, max_per_file: int = 12,
        classes: tuple[int, ...] = (8, 9), expected_files: int = 380) -> dict:
    if not classes or 2 in classes or any(c < 0 or c > 9 for c in classes):
        raise ValueError("Неподдерживаемые контрольные классы")
    cohort = pd.read_csv(cohort_path, usecols=["well_id"])
    e12 = pd.read_csv(e12_index_path, usecols=["well_id"])
    roles = load_split(split_path, set(cohort.well_id.astype(int)), set(e12.well_id.astype(int)))
    all_files = inventory(data_root, roles, expected_files=expected_files)
    chosen = all_files.loc[all_files.event_class_folder.isin(classes)].copy()
    if chosen.empty:
        raise ValueError("Выбранные классы отсутствуют в инвентаре")

    data = []
    audits = []
    for meta in chosen.to_dict("records"):
        file_path = data_root / meta["file"]
        try:
            prepared, stats = prepare_one(pd.read_parquet(file_path), meta, max_per_file)
            audits.append({**meta, **stats, "error": ""})
            if not prepared.empty:
                data.append(prepared)
            print(f"{meta['role']:5s} cls={meta['event_class_folder']} {meta['file']}: "
                  f"{stats['retained_windows']} окон", flush=True)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            # Keep a visible audit record; no silently erased file.
            audits.append({**meta, "candidate_windows": 0, "baseline_rejected_windows": 0,
                           "retained_windows": 0, "error": f"{type(exc).__name__}: {exc}"})
            print(f"ERROR {meta['file']}: {exc}", file=sys.stderr, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    all_files.to_csv(out / "all_control_inventory.csv", index=False)
    pd.DataFrame(audits).to_csv(out / "extraction_audit.csv", index=False)
    if data:
        rows = pd.concat(data, ignore_index=True)
        if rows.duplicated(["file", "decision_time"]).any():
            raise AssertionError("Дубли решений")
        rows.to_csv(out / "candidate_control_features.csv", index=False)
        summary = (rows.groupby(["role", "event_class_folder"], as_index=False)
                   .agg(windows=("file", "size"), files=("file", "nunique"),
                        abstentions=("qc_abstain", "sum"),
                        frozen_p_tpt=("qc_P-TPT_frozen", "sum"),
                        frozen_t_tpt=("qc_T-TPT_frozen", "sum")))
        summary["abstention_fraction"] = summary.abstentions / summary.windows
        summary.to_csv(out / "quality_summary.csv", index=False)
    else:
        rows = pd.DataFrame()
        summary = pd.DataFrame()

    failed = [a["file"] for a in audits if a["error"]]
    manifest = {"experiment": "E13_stage1_quality_and_hardneg_candidates",
                "stage": "pilot_prepare_only_NO_MODEL_TRAINING",
                "pilot_only": bool(max_per_file > 0),
                "max_per_file": max_per_file,
                "control_classes_processed": list(classes),
                "split_sha256": sha256(split_path),
                "cohort_sha256": sha256(cohort_path),
                "e12_index_sha256": sha256(e12_index_path),
                "inventory_files": len(all_files),
                "files_processed": len(chosen),
                "file_errors": failed,
                "candidate_windows_retained": int(len(rows)),
                "quality_abstentions": int(rows.qc_abstain.sum()) if not rows.empty else 0,
                "limitations": [
                    "No training or four-arm comparison has been performed.",
                    "Quality flag = constant finite readings over 300 s; frozen does not prove invalid sensor.",
                    "Rows sampled sparsely when max_per_file > 0; no alarm starts or field false-alarm rate.",
                    "File inventories use path and byte size, not a content hash of all 380 Parquet.",
                    "Controls from non-DHSV folders are class-2 negatives by dataset category, not verified independent normal operation.",
                    "The six test wells must not enter hard-negative training or policy tuning.",
                ]}
    (out / "e13_stage1_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if failed:
        raise RuntimeError(f"Ошибки чтения {len(failed)} файлов; см. extraction_audit.csv")
    if rows.empty:
        raise RuntimeError("Нет подготовленных контрольных окон")
    print("\nКачество подготовленных окон (не метрики прогноза):")
    print(summary.to_string(index=False))
    print(f"\nСозданы файлы: {out}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("reference/e13_control_well_split.csv"))
    parser.add_argument("--cohort", type=Path, default=Path("outputs/class2_horizons/cohort_features.csv"))
    parser.add_argument("--e12-index", type=Path, default=Path("reference/control_heldout_index.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("outputs/class2_e13_stage1"))
    parser.add_argument("--classes", nargs="+", type=int, default=[8, 9])
    parser.add_argument("--max-per-file", type=int, default=12,
                        help="0: все подходящие 5-минутные окна; >0: пилотная подвыборка")
    parser.add_argument("--expected-files", type=int, default=380)
    args = parser.parse_args()
    run(args.split, args.cohort, args.e12_index, args.data_root, args.out,
        args.max_per_file, tuple(sorted(set(args.classes))), args.expected_files)


if __name__ == "__main__":
    main()
