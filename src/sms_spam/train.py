"""Model training, validation-based selection, and threshold tuning."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from sms_spam.config import ID_TO_LABEL, LABEL_NAMES, POSITIVE_LABEL, POSITIVE_LABEL_NAME, get_runtime_info
from sms_spam.features import build_candidate_pipeline

SMOKE_DEFAULTS = {"train": 200, "validation": 80, "test": 80}


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute binary classification metrics for rule: spam_score >= threshold."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0))
    f1 = float(fbeta_score(y_true, y_pred, beta=1.0, pos_label=POSITIVE_LABEL, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, pos_label=POSITIVE_LABEL, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "f2": round(f2, 6),
        "fpr": round(fpr, 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def sweep_validation_thresholds(y_val: np.ndarray, val_scores: np.ndarray) -> dict[str, Any]:
    """Sweep thresholds to maximize F2 with tie-breaker favoring fewer false positives."""
    grid_thresholds = [round(float(t), 4) for t in np.linspace(0.01, 0.99, 99)]
    score_thresholds = [float(s) for s in np.unique(val_scores) if 0.0 < s < 1.0]
    all_thresholds = sorted(set(grid_thresholds).union(score_thresholds))

    best_metrics: dict[str, Any] | None = None
    best_sort_key: tuple[float, int, float] | None = None

    for thr in all_thresholds:
        metrics = compute_binary_metrics(y_val, val_scores, thr)
        sort_key = (round(metrics["f2"], 12), -metrics["fp"], -abs(thr - 0.5))
        if best_sort_key is None or sort_key > best_sort_key:
            best_sort_key = sort_key
            best_metrics = metrics

    grid_curve = [compute_binary_metrics(y_val, val_scores, thr) for thr in grid_thresholds]
    assert best_metrics is not None
    return {
        "best": best_metrics,
        "grid_curve": grid_curve,
        "num_evaluated_thresholds": len(all_thresholds),
    }


def _load_split_records(dataset_dir: Path, output_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    assignments_path = output_dir / "splits" / "assignments.jsonl"
    split_meta_path = output_dir / "splits" / "split_meta.json"
    if not assignments_path.exists() or not split_meta_path.exists():
        raise FileNotFoundError(
            f"Split artifacts not found in {output_dir / 'splits'}. Run 'prepare' first."
        )

    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
    raw_text = assignments_path.read_text(encoding="utf-8")
    actual_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    if actual_sha != split_meta.get("assignments_sha256"):
        raise ValueError("assignments.jsonl checksum does not match split_meta.json.")

    ds = datasets.load_from_disk(str(dataset_dir))["train"]
    sms_col = ds["sms"]
    label_col = ds["label"]

    by_role: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        role = rec["role"]
        if role not in by_role:
            continue
        row_idx = int(rec["row_index"])
        rec["sms"] = sms_col[row_idx]
        rec["label"] = int(label_col[row_idx])
        by_role[role].append(rec)

    return by_role, split_meta


def _deterministic_subset(
    records: list[dict[str, Any]],
    max_rows: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if max_rows is None or max_rows >= len(records):
        return records
    indices = np.arange(len(records))
    labels = np.array([r["label"] for r in records], dtype=int)
    chosen, _ = train_test_split(
        indices,
        train_size=max_rows,
        stratify=labels,
        random_state=seed,
    )
    chosen_sorted = sorted(int(i) for i in chosen)
    return [records[i] for i in chosen_sorted]


def _candidate_specs() -> list[dict[str, Any]]:
    return [
        {
            "model_name": "baseline_nb_word",
            "is_baseline": True,
            "model_type": "multinomial_nb",
            "feature_mode": "word",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "alpha": 1.0,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_unweighted",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "C": 1.0,
            "class_weight": None,
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_balanced",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_char_unweighted",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word_char",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "C": 1.0,
            "class_weight": None,
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_char_balanced",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word_char",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_char_unweighted_c3",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word_char",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "C": 3.0,
            "class_weight": None,
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_char_balanced_c3",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word_char",
            "preprocess_mode": "raw",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "C": 3.0,
            "class_weight": "balanced",
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
        {
            "model_name": "logreg_word_char_balanced_tokenized",
            "is_baseline": False,
            "model_type": "logistic_regression",
            "feature_mode": "word_char",
            "preprocess_mode": "tokenized",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 1000,
            "min_df": 1,
            "sublinear_tf": True,
        },
    ]


def _save_model_bundle(
    model_path: Path,
    meta_path: Path,
    pipeline: Any,
    spec: dict[str, Any],
    threshold: float,
    default_threshold: float,
    val_ap: float,
    val_default_metrics: dict[str, Any],
    val_tuned_metrics: dict[str, Any],
    seed: int,
    split_sha256: str,
) -> None:
    classes = [int(c) for c in pipeline.named_steps["classifier"].classes_]
    pos_idx = classes.index(POSITIVE_LABEL)

    bundle = {
        "pipeline": pipeline,
        "label_names": list(LABEL_NAMES),
        "positive_label_id": POSITIVE_LABEL,
        "positive_label_name": POSITIVE_LABEL_NAME,
        "positive_proba_index": pos_idx,
        "default_threshold": float(default_threshold),
        "threshold": float(threshold),
        "comparison_rule": "spam_score >= threshold",
        "model_name": spec["model_name"],
        "score_scale": "uncalibrated_predict_proba_spam",
    }
    joblib.dump(bundle, model_path)

    meta = {
        "model_name": spec["model_name"],
        "is_baseline": bool(spec["is_baseline"]),
        "spec": spec,
        "seed": seed,
        "assignments_sha256": split_sha256,
        "label_mapping": {str(k): v for k, v in ID_TO_LABEL.items()},
        "positive_label": POSITIVE_LABEL_NAME,
        "positive_label_id": POSITIVE_LABEL,
        "positive_proba_index": pos_idx,
        "score_scale": "uncalibrated_predict_proba_spam",
        "default_threshold": float(default_threshold),
        "threshold": float(threshold),
        "comparison_rule": "spam_score >= threshold",
        "selection_metric": "validation_average_precision_for_model_and_validation_f2_for_threshold",
        "validation_ap": round(float(val_ap), 6),
        "validation_at_default_threshold": val_default_metrics,
        "validation_at_selected_threshold": val_tuned_metrics,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_train(
    dataset_dir: Path,
    output_dir: Path,
    seed: int = 42,
    smoke: bool = False,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    max_test_rows: int | None = None,
) -> dict[str, Any]:
    """Train baseline and candidate models, tune thresholds on validation, and save artifacts."""
    by_role, split_meta = _load_split_records(dataset_dir, output_dir)

    if smoke:
        max_train_rows = max_train_rows or SMOKE_DEFAULTS["train"]
        max_val_rows = max_val_rows or SMOKE_DEFAULTS["validation"]
        max_test_rows = max_test_rows or SMOKE_DEFAULTS["test"]

    train_records = _deterministic_subset(by_role["train"], max_train_rows, seed)
    val_records = _deterministic_subset(by_role["validation"], max_val_rows, seed)
    test_records = _deterministic_subset(by_role["test"], max_test_rows, seed)

    X_train = [r["sms"] for r in train_records]
    y_train = np.array([r["label"] for r in train_records], dtype=int)
    X_val = [r["sms"] for r in val_records]
    y_val = np.array([r["label"] for r in val_records], dtype=int)

    specs = _candidate_specs()
    experiment_rows: list[dict[str, Any]] = []
    fitted_results: list[dict[str, Any]] = []

    for spec in specs:
        pipeline = build_candidate_pipeline(spec, seed=seed)
        t0 = time.perf_counter()
        caught_warnings: list[str] = []
        status = "ok"
        error_msg = ""

        try:
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always")
                pipeline.fit(X_train, y_train)
                for w in w_list:
                    caught_warnings.append(f"{w.category.__name__}: {w.message}")

            duration_s = round(time.perf_counter() - t0, 4)
            classes = [int(c) for c in pipeline.named_steps["classifier"].classes_]
            pos_idx = classes.index(POSITIVE_LABEL)
            val_scores = pipeline.predict_proba(X_val)[:, pos_idx]

            val_ap = float(average_precision_score(y_val, val_scores))
            default_metrics = compute_binary_metrics(y_val, val_scores, threshold=0.5)
            sweep = sweep_validation_thresholds(y_val, val_scores)
            best_metrics = sweep["best"]

            if caught_warnings:
                status = "ok_with_warnings"

            experiment_rows.append(
                {
                    "model_name": spec["model_name"],
                    "is_baseline": spec["is_baseline"],
                    "model_type": spec["model_type"],
                    "feature_mode": spec["feature_mode"],
                    "preprocess_mode": spec["preprocess_mode"],
                    "params_json": json.dumps(
                        {
                            k: v
                            for k, v in spec.items()
                            if k not in ("model_name", "is_baseline", "model_type", "feature_mode", "preprocess_mode")
                        },
                        sort_keys=True,
                    ),
                    "train_examples": len(train_records),
                    "val_examples": len(val_records),
                    "seed": seed,
                    "duration_sec": duration_s,
                    "val_ap": round(val_ap, 6),
                    "val_default_precision": default_metrics["precision"],
                    "val_default_recall": default_metrics["recall"],
                    "val_default_f2": default_metrics["f2"],
                    "val_default_fp": default_metrics["fp"],
                    "val_default_fn": default_metrics["fn"],
                    "val_best_threshold": best_metrics["threshold"],
                    "val_best_precision": best_metrics["precision"],
                    "val_best_recall": best_metrics["recall"],
                    "val_best_f1": best_metrics["f1"],
                    "val_best_f2": best_metrics["f2"],
                    "val_best_fp": best_metrics["fp"],
                    "val_best_fn": best_metrics["fn"],
                    "val_best_fpr": best_metrics["fpr"],
                    "status": status,
                    "warnings": " | ".join(caught_warnings),
                }
            )
            fitted_results.append(
                {
                    "spec": spec,
                    "pipeline": pipeline,
                    "val_ap": val_ap,
                    "default_metrics": default_metrics,
                    "sweep": sweep,
                    "duration_sec": duration_s,
                    "warnings": caught_warnings,
                    "status": status,
                }
            )
        except Exception as exc:
            duration_s = round(time.perf_counter() - t0, 4)
            error_msg = str(exc)
            experiment_rows.append(
                {
                    "model_name": spec["model_name"],
                    "is_baseline": spec["is_baseline"],
                    "model_type": spec["model_type"],
                    "feature_mode": spec["feature_mode"],
                    "preprocess_mode": spec["preprocess_mode"],
                    "params_json": json.dumps(spec, sort_keys=True),
                    "train_examples": len(train_records),
                    "val_examples": len(val_records),
                    "seed": seed,
                    "duration_sec": duration_s,
                    "val_ap": None,
                    "val_default_precision": None,
                    "val_default_recall": None,
                    "val_default_f2": None,
                    "val_default_fp": None,
                    "val_default_fn": None,
                    "val_best_threshold": None,
                    "val_best_precision": None,
                    "val_best_recall": None,
                    "val_best_f1": None,
                    "val_best_f2": None,
                    "val_best_fp": None,
                    "val_best_fn": None,
                    "val_best_fpr": None,
                    "status": "failed",
                    "warnings": error_msg,
                }
            )

    baseline_res = next((r for r in fitted_results if r["spec"]["is_baseline"]), None)
    candidate_results = [r for r in fitted_results if not r["spec"]["is_baseline"]]
    if baseline_res is None or not candidate_results:
        raise RuntimeError("Training failed to produce both a baseline and at least one candidate model.")

    # Select candidate with highest validation AP (tie-breaker: higher validation best F2, then fewer FP)
    selected_res = max(
        candidate_results,
        key=lambda r: (
            round(r["val_ap"], 12),
            round(r["sweep"]["best"]["f2"], 12),
            -r["sweep"]["best"]["fp"],
        ),
    )

    training_dir = output_dir / "training"
    models_dir = output_dir / "models"
    training_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save experiments.csv
    exp_csv_path = training_dir / "experiments.csv"
    fieldnames = list(experiment_rows[0].keys())
    with exp_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiment_rows)

    # Save models
    _save_model_bundle(
        model_path=models_dir / "baseline.joblib",
        meta_path=models_dir / "baseline_meta.json",
        pipeline=baseline_res["pipeline"],
        spec=baseline_res["spec"],
        threshold=baseline_res["sweep"]["best"]["threshold"],
        default_threshold=0.5,
        val_ap=baseline_res["val_ap"],
        val_default_metrics=baseline_res["default_metrics"],
        val_tuned_metrics=baseline_res["sweep"]["best"],
        seed=seed,
        split_sha256=split_meta["assignments_sha256"],
    )
    _save_model_bundle(
        model_path=models_dir / "selected_model.joblib",
        meta_path=models_dir / "selected_model_meta.json",
        pipeline=selected_res["pipeline"],
        spec=selected_res["spec"],
        threshold=selected_res["sweep"]["best"]["threshold"],
        default_threshold=0.5,
        val_ap=selected_res["val_ap"],
        val_default_metrics=selected_res["default_metrics"],
        val_tuned_metrics=selected_res["sweep"]["best"],
        seed=seed,
        split_sha256=split_meta["assignments_sha256"],
    )

    # Save selection.json
    selection_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "smoke_mode": bool(smoke or max_train_rows or max_val_rows or max_test_rows),
        "subset_sizes": {
            "train": len(train_records),
            "validation": len(val_records),
            "test": len(test_records),
        },
        "selection_criteria": {
            "model_selection_metric": "validation_average_precision",
            "threshold_selection_metric": "validation_f2_spam",
            "threshold_tie_breaker": "minimum_false_positives",
            "comparison_rule": "spam_score >= threshold",
            "positive_class": POSITIVE_LABEL_NAME,
            "positive_class_id": POSITIVE_LABEL,
        },
        "baseline": {
            "model_name": baseline_res["spec"]["model_name"],
            "val_ap": round(baseline_res["val_ap"], 6),
            "val_default_metrics": baseline_res["default_metrics"],
            "val_best_metrics": baseline_res["sweep"]["best"],
        },
        "selected_model": {
            "model_name": selected_res["spec"]["model_name"],
            "spec": selected_res["spec"],
            "val_ap": round(selected_res["val_ap"], 6),
            "default_threshold": 0.5,
            "selected_threshold": selected_res["sweep"]["best"]["threshold"],
            "val_default_metrics": selected_res["default_metrics"],
            "val_selected_metrics": selected_res["sweep"]["best"],
            "threshold_sweep_grid": selected_res["sweep"]["grid_curve"],
            "num_evaluated_thresholds": selected_res["sweep"]["num_evaluated_thresholds"],
            "rationale": (
                f"Selected '{selected_res['spec']['model_name']}' with highest validation AP "
                f"({selected_res['val_ap']:.6f} vs baseline {baseline_res['val_ap']:.6f}). "
                f"Threshold tuned on validation from 0.5000 (F2={selected_res['default_metrics']['f2']:.4f}, "
                f"FP={selected_res['default_metrics']['fp']}, FN={selected_res['default_metrics']['fn']}) "
                f"to {selected_res['sweep']['best']['threshold']:.4f} "
                f"(F2={selected_res['sweep']['best']['f2']:.4f}, "
                f"FP={selected_res['sweep']['best']['fp']}, FN={selected_res['sweep']['best']['fn']})."
            ),
        },
        "all_candidates_summary": [
            {
                "model_name": row["model_name"],
                "is_baseline": row["is_baseline"],
                "val_ap": row["val_ap"],
                "val_default_f2": row["val_default_f2"],
                "val_best_threshold": row["val_best_threshold"],
                "val_best_f2": row["val_best_f2"],
                "val_best_fp": row["val_best_fp"],
                "val_best_fn": row["val_best_fn"],
                "status": row["status"],
            }
            for row in experiment_rows
        ],
    }
    selection_path = training_dir / "selection.json"
    selection_path.write_text(json.dumps(selection_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Update effective_config.json
    eff_path = output_dir / "effective_config.json"
    eff_cfg = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.exists() else {}
    is_subset = bool(smoke or max_train_rows is not None or max_val_rows is not None or max_test_rows is not None)
    eff_cfg.update(
        {
            "runtime": get_runtime_info(),
            "seed": seed,
            "smoke_mode": bool(smoke),
            "subset_mode": is_subset,
            "subset_policy": (
                "Deterministic stratified sampling within pre-deduplicated split assignments using --seed."
                if is_subset
                else "Full deduplicated splits (all retained rows)."
            ),
            "active_example_ids": {
                "train_count": len(train_records),
                "validation_count": len(val_records),
                "test_count": len(test_records),
                "train_ids": [r["example_id"] for r in train_records] if is_subset else "ALL_TRAIN_SPLIT",
                "validation_ids": [r["example_id"] for r in val_records] if is_subset else "ALL_VALIDATION_SPLIT",
                "test_ids": [r["example_id"] for r in test_records] if is_subset else "ALL_TEST_SPLIT",
            },
            "locked_selection": {
                "baseline_model": baseline_res["spec"]["model_name"],
                "selected_model": selected_res["spec"]["model_name"],
                "default_threshold": 0.5,
                "selected_threshold": selected_res["sweep"]["best"]["threshold"],
                "comparison_rule": "spam_score >= threshold",
                "positive_class": POSITIVE_LABEL_NAME,
            },
        }
    )
    eff_path.write_text(json.dumps(eff_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "experiments_csv": str(exp_csv_path),
        "selection_json": str(selection_path),
        "selected_model": selected_res["spec"]["model_name"],
        "selected_threshold": selected_res["sweep"]["best"]["threshold"],
        "selected_val_ap": round(selected_res["val_ap"], 6),
        "baseline_val_ap": round(baseline_res["val_ap"], 6),
        "subset_sizes": selection_payload["subset_sizes"],
    }
