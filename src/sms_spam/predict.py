"""Batch and single-message inference from saved model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from sms_spam.config import ID_TO_LABEL


class InferenceValidationError(ValueError):
    """Raised when inference input fails schema or emptiness checks."""


def load_model_bundle(output_dir: Path, model_path: Path | None = None) -> dict[str, Any]:
    """Load saved joblib model bundle and validate required keys."""
    resolved = model_path or (output_dir / "models" / "selected_model.joblib")
    if not resolved.exists():
        raise FileNotFoundError(f"Saved model bundle not found at {resolved}. Run 'train' first.")
    bundle = joblib.load(resolved)
    required_keys = {"pipeline", "threshold", "positive_proba_index", "comparison_rule"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle {resolved} missing required keys: {sorted(missing)}")
    return bundle


def validate_sms_text(sms_value: Any, line_num: int | None = None) -> str:
    """Validate that an SMS input is a non-empty string."""
    prefix = f"Line {line_num}: " if line_num is not None else ""
    if not isinstance(sms_value, str):
        raise InferenceValidationError(
            f"{prefix}field 'sms' must be a string, got {type(sms_value).__name__}."
        )
    if not sms_value.strip():
        raise InferenceValidationError(f"{prefix}field 'sms' is empty or whitespace-only.")
    return sms_value


def predict_records(records: list[dict[str, Any]], bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Score validated records using the saved pipeline and threshold rule."""
    texts = [r["sms"] for r in records]
    pipeline = bundle["pipeline"]
    pos_idx = int(bundle["positive_proba_index"])
    threshold = float(bundle["threshold"])

    scores = pipeline.predict_proba(texts)[:, pos_idx]
    results: list[dict[str, Any]] = []
    for rec, score in zip(records, scores):
        score_val = float(score)
        pred_id = 1 if score_val >= threshold else 0
        out_row: dict[str, Any] = {}
        if "id" in rec:
            out_row["id"] = rec["id"]
        if "example_id" in rec:
            out_row["example_id"] = rec["example_id"]
        out_row["sms"] = rec["sms"]
        out_row["label"] = ID_TO_LABEL[pred_id]
        out_row["spam_score"] = round(score_val, 8)
        out_row["threshold"] = round(threshold, 6)
        results.append(out_row)
    return results


def parse_jsonl_records(input_path: Path) -> list[dict[str, Any]]:
    """Parse and strictly validate JSONL input records with line-numbered error messages."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_content = input_path.read_text(encoding="utf-8")
    if not raw_content.strip():
        raise InferenceValidationError(f"Input file '{input_path}' is empty.")

    lines = raw_content.splitlines()
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            raise InferenceValidationError(
                f"Line {idx}: empty line in '{input_path}'; expected a JSON object with field 'sms'."
            )
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InferenceValidationError(f"Line {idx}: invalid JSON ({exc.msg}).") from exc

        if not isinstance(obj, dict):
            raise InferenceValidationError(
                f"Line {idx}: expected JSON object, got {type(obj).__name__}."
            )
        if "sms" not in obj:
            raise InferenceValidationError(f"Line {idx}: missing required field 'sms'.")

        validate_sms_text(obj["sms"], line_num=idx)
        records.append(obj)

    return records


def run_predict(
    output_dir: Path,
    input_path: Path,
    output_path: Path,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run batch inference on a JSONL file and write JSONL predictions."""
    bundle = load_model_bundle(output_dir=output_dir, model_path=model_path)
    records = parse_jsonl_records(input_path)
    predictions = predict_records(records, bundle)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in predictions]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "input_count": len(records),
        "output_count": len(predictions),
        "output_path": str(output_path),
        "model_name": bundle.get("model_name"),
        "threshold": float(bundle["threshold"]),
    }
