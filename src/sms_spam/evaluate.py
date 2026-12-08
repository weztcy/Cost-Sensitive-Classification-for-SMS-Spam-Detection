"""Final evaluation on locked test split and error analysis."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from sms_spam.config import ID_TO_LABEL, POSITIVE_LABEL, POSITIVE_LABEL_NAME, detect_surface_flags, mask_pii
from sms_spam.train import compute_binary_metrics


def _load_test_records(dataset_dir: Path, output_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eff_path = output_dir / "effective_config.json"
    split_meta_path = output_dir / "splits" / "split_meta.json"
    assignments_path = output_dir / "splits" / "assignments.jsonl"

    eff_cfg = json.loads(eff_path.read_text(encoding="utf-8"))
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))

    ds = datasets.load_from_disk(str(dataset_dir))["train"]
    sms_col = ds["sms"]
    label_col = ds["label"]

    allowed_test_ids = eff_cfg.get("active_example_ids", {}).get("test_ids", "ALL_TEST_SPLIT")
    allowed_set = set(allowed_test_ids) if isinstance(allowed_test_ids, list) else None

    test_records: list[dict[str, Any]] = []
    for line in assignments_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["role"] != "test":
            continue
        if allowed_set is not None and rec["example_id"] not in allowed_set:
            continue
        row_idx = int(rec["row_index"])
        rec["sms"] = sms_col[row_idx]
        rec["label"] = int(label_col[row_idx])
        test_records.append(rec)

    return test_records, eff_cfg


def _pr_curve_points(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, list[float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score, pos_label=POSITIVE_LABEL)
    return {
        "precision": [round(float(x), 6) for x in precision],
        "recall": [round(float(x), 6) for x in recall],
        "thresholds": [round(float(x), 6) for x in thresholds],
    }


def _annotate_error_pattern(text: str) -> list[str]:
    flags = detect_surface_flags(text)
    tags: list[str] = []
    if len(" ".join(text.split())) < 50:
        tags.append("short_sms")
    if flags["has_digit"]:
        tags.append("has_digit")
    if flags["has_phone"]:
        tags.append("has_phone")
    if flags["has_url"]:
        tags.append("has_url")
    if flags["has_currency"]:
        tags.append("has_currency")
    if not tags:
        tags.append("lexical_only")
    return tags


def _select_error_examples(
    test_records: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
    limit: int = 8,
) -> dict[str, Any]:
    fp_items: list[dict[str, Any]] = []
    fn_items: list[dict[str, Any]] = []
    tp_items: list[dict[str, Any]] = []
    tn_items: list[dict[str, Any]] = []

    for rec, score in zip(test_records, scores):
        y_true = int(rec["label"])
        score_f = float(score)
        y_pred = 1 if score_f >= threshold else 0
        entry = {
            "example_id": rec["example_id"],
            "row_index": rec["row_index"],
            "true_label": ID_TO_LABEL[y_true],
            "predicted_label": ID_TO_LABEL[y_pred],
            "spam_score": round(score_f, 6),
            "char_length": len(" ".join(rec["sms"].split())),
            "pattern_tags": _annotate_error_pattern(rec["sms"]),
            "masked_sms": mask_pii(rec["sms"]),
        }
        if y_true == 0 and y_pred == 1:
            fp_items.append(entry)
        elif y_true == 1 and y_pred == 0:
            fn_items.append(entry)
        elif y_true == 1 and y_pred == 1:
            tp_items.append(entry)
        else:
            tn_items.append(entry)

    fp_items.sort(key=lambda x: (-x["spam_score"], x["row_index"]))
    fn_items.sort(key=lambda x: (x["spam_score"], x["row_index"]))
    tp_items.sort(key=lambda x: (-x["spam_score"], x["row_index"]))
    tn_items.sort(key=lambda x: (x["spam_score"], x["row_index"]))

    return {
        "selection_rule": (
            "False positives sorted by descending spam_score (most confident mistakes first); "
            "false negatives sorted by ascending spam_score (most missed spam first); "
            "all contact details masked via mask_pii()."
        ),
        "counts": {
            "fp": len(fp_items),
            "fn": len(fn_items),
            "tp": len(tp_items),
            "tn": len(tn_items),
        },
        "false_positives": fp_items[:limit],
        "false_negatives": fn_items[:limit],
        "representative_tp": tp_items[:3],
        "representative_tn": tn_items[:3],
    }


def run_evaluate(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Evaluate saved baseline and selected models on the locked test split."""
    test_records, eff_cfg = _load_test_records(dataset_dir, output_dir)
    if not test_records:
        raise RuntimeError("No test records found for evaluation.")

    models_dir = output_dir / "models"
    baseline_bundle = joblib.load(models_dir / "baseline.joblib")
    selected_bundle = joblib.load(models_dir / "selected_model.joblib")
    selection_json = json.loads((output_dir / "training" / "selection.json").read_text(encoding="utf-8"))

    X_test = [r["sms"] for r in test_records]
    y_test = np.array([r["label"] for r in test_records], dtype=int)

    n_test = len(y_test)
    n_spam = int(np.sum(y_test == POSITIVE_LABEL))
    n_ham = int(np.sum(y_test == 0))
    prevalence = float(n_spam / n_test)

    eval_rows: list[str] = []
    model_results: dict[str, Any] = {}

    for key, bundle in (("baseline", baseline_bundle), ("selected_model", selected_bundle)):
        pipeline = bundle["pipeline"]
        pos_idx = int(bundle["positive_proba_index"])
        scores = pipeline.predict_proba(X_test)[:, pos_idx]
        ap = float(average_precision_score(y_test, scores))

        default_thr = float(bundle["default_threshold"])
        tuned_thr = float(bundle["threshold"])

        at_default = compute_binary_metrics(y_test, scores, threshold=default_thr)
        at_tuned = compute_binary_metrics(y_test, scores, threshold=tuned_thr)

        model_results[key] = {
            "model_name": bundle["model_name"],
            "score_scale": bundle["score_scale"],
            "comparison_rule": bundle["comparison_rule"],
            "test_examples": n_test,
            "average_precision": round(ap, 6),
            "at_default_threshold": at_default,
            "at_selected_threshold": at_tuned,
            "pr_curve": _pr_curve_points(y_test, scores),
            "delta_tuned_vs_default": {
                "fp_change": at_tuned["fp"] - at_default["fp"],
                "fn_change": at_tuned["fn"] - at_default["fn"],
                "f2_change": round(at_tuned["f2"] - at_default["f2"], 6),
                "recall_change": round(at_tuned["recall"] - at_default["recall"], 6),
                "precision_change": round(at_tuned["precision"] - at_default["precision"], 6),
                "fpr_change": round(at_tuned["fpr"] - at_default["fpr"], 6),
            },
        }

        if key == "selected_model":
            model_results[key]["error_analysis_at_default"] = _select_error_examples(
                test_records, scores, threshold=default_thr
            )
            model_results[key]["error_analysis_at_selected"] = _select_error_examples(
                test_records, scores, threshold=tuned_thr
            )

        for rec, score in zip(test_records, scores):
            score_f = float(score)
            def_pred = 1 if score_f >= default_thr else 0
            sel_pred = 1 if score_f >= tuned_thr else 0
            eval_rows.append(
                json.dumps(
                    {
                        "example_id": rec["example_id"],
                        "source_split": rec["source_split"],
                        "row_index": rec["row_index"],
                        "model": bundle["model_name"],
                        "model_role": key,
                        "split": "test",
                        "target": int(rec["label"]),
                        "target_label": ID_TO_LABEL[int(rec["label"])],
                        "spam_score": round(score_f, 8),
                        "default_threshold": default_thr,
                        "default_predicted_label_id": def_pred,
                        "default_predicted_label": ID_TO_LABEL[def_pred],
                        "threshold": tuned_thr,
                        "predicted_label_id": sel_pred,
                        "predicted_label": ID_TO_LABEL[sel_pred],
                        "comparison_rule": bundle["comparison_rule"],
                    },
                    ensure_ascii=False,
                )
            )

    preds_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    preds_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    eval_jsonl_path = preds_dir / "evaluation.jsonl"
    eval_jsonl_path.write_text("\n".join(eval_rows) + "\n", encoding="utf-8")

    sel_default = model_results["selected_model"]["at_default_threshold"]
    sel_tuned = model_results["selected_model"]["at_selected_threshold"]
    base_default = model_results["baseline"]["at_default_threshold"]

    final_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": eff_cfg.get("seed"),
        "smoke_mode": eff_cfg.get("smoke_mode", False),
        "subset_mode": eff_cfg.get("subset_mode", False),
        "rounding_rule": "Metrics rounded to 6 decimal places in JSON; counts are exact integers.",
        "metric_definitions": {
            "positive_class": POSITIVE_LABEL_NAME,
            "fp": "Legitimate ham message falsely flagged as spam",
            "fn": "Actual spam message missed by the detector (predicted as ham)",
            "fpr": "FP / (FP + TN)",
            "f2": "F-beta score with beta=2.0 on positive class spam (weights recall 4x vs precision)",
        },
        "test_split": {
            "split_name": "test",
            "total_examples": n_test,
            "ham_count": n_ham,
            "spam_count": n_spam,
            "spam_prevalence": round(prevalence, 6),
            "test_ids_sha256_prefix": eff_cfg.get("split_reference", {}).get("assignments_sha256", "")[:16],
        },
        "validation_summary": {
            "baseline": selection_json["baseline"],
            "selected_model": {
                "model_name": selection_json["selected_model"]["model_name"],
                "val_ap": selection_json["selected_model"]["val_ap"],
                "selected_threshold": selection_json["selected_model"]["selected_threshold"],
                "val_default_metrics": selection_json["selected_model"]["val_default_metrics"],
                "val_selected_metrics": selection_json["selected_model"]["val_selected_metrics"],
            },
        },
        "models": model_results,
        "comparison_summary": {
            "selected_vs_baseline_ap_diff": round(
                model_results["selected_model"]["average_precision"]
                - model_results["baseline"]["average_precision"],
                6,
            ),
            "selected_tuned_vs_baseline_default_f2_diff": round(
                sel_tuned["f2"] - base_default["f2"], 6
            ),
            "selected_tuned_vs_selected_default_f2_diff": round(
                sel_tuned["f2"] - sel_default["f2"], 6
            ),
            "selected_beats_baseline_on_ap": (
                model_results["selected_model"]["average_precision"]
                >= model_results["baseline"]["average_precision"]
            ),
        },
    }

    final_path = metrics_dir / "final.json"
    final_path.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "final_json": str(final_path),
        "evaluation_jsonl": str(eval_jsonl_path),
        "test_examples": n_test,
        "test_spam_prevalence": round(prevalence, 6),
        "baseline_ap": model_results["baseline"]["average_precision"],
        "selected_ap": model_results["selected_model"]["average_precision"],
        "selected_default_f2": sel_default["f2"],
        "selected_tuned_f2": sel_tuned["f2"],
        "selected_threshold": sel_tuned["threshold"],
    }
