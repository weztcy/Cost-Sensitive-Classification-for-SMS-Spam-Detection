"""Unit and CLI verification tests for inference contract, boundary rule, and metrics consistency."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from sms_spam.predict import load_model_bundle, predict_records  # noqa: E402


class DummyPipe:
    def __init__(self, score: float) -> None:
        self.score = score

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0 - self.score, self.score] for _ in texts], dtype=float)


class TestInferenceAndMetrics(unittest.TestCase):
    def test_threshold_boundary_rule(self) -> None:
        bundle = load_model_bundle(PROJECT_ROOT / "outputs")
        thr = float(bundle["threshold"])

        b_eq = dict(bundle, pipeline=DummyPipe(thr))
        res_eq = predict_records([{"sms": "Your library books are due tomorrow."}], b_eq)
        self.assertEqual(res_eq[0]["label"], "spam")
        self.assertAlmostEqual(res_eq[0]["threshold"], thr, places=6)

        b_lt = dict(bundle, pipeline=DummyPipe(thr - 1e-7))
        res_lt = predict_records([{"sms": "Your library books are due tomorrow."}], b_lt)
        self.assertEqual(res_lt[0]["label"], "ham")

    def test_case_insensitivity_and_contract(self) -> None:
        bundle = load_model_bundle(PROJECT_ROOT / "outputs")
        res = predict_records(
            [
                {"sms": "Your library books are due tomorrow."},
                {"sms": "CONGRATULATIONS! You have won a $500 gift voucher. Claim now at http://example.invalid/claim"},
                {"sms": "congratulations! you have won a $500 gift voucher. claim now at http://example.invalid/claim"},
            ],
            bundle,
        )
        self.assertEqual(res[0]["label"], "ham")
        self.assertEqual(res[1]["label"], "spam")
        self.assertEqual(res[2]["label"], "spam")
        self.assertEqual(res[1]["spam_score"], res[2]["spam_score"])
        for row in res:
            self.assertEqual(set(row.keys()), {"sms", "label", "spam_score", "threshold"})

    def test_cli_predict_error_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            empty_file = tmp_dir / "empty.jsonl"
            empty_file.write_text("", encoding="utf-8")
            r1 = subprocess.run(
                [sys.executable, "run.py", "predict", "--input", str(empty_file), "--output", str(tmp_dir / "o1.jsonl")],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("empty", r1.stderr.lower())

            bad_schema = tmp_dir / "bad_schema.jsonl"
            bad_schema.write_text(
                json.dumps({"sms": "hello"}) + "\n" + json.dumps({"text": "missing"}) + "\n",
                encoding="utf-8",
            )
            r2 = subprocess.run(
                [sys.executable, "run.py", "predict", "--input", str(bad_schema), "--output", str(tmp_dir / "o2.jsonl")],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("Line 2", r2.stderr)

            blank_sms = tmp_dir / "blank.jsonl"
            blank_sms.write_text(json.dumps({"sms": "   "}) + "\n", encoding="utf-8")
            r3 = subprocess.run(
                [sys.executable, "run.py", "predict", "--input", str(blank_sms), "--output", str(tmp_dir / "o3.jsonl")],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("Line 1", r3.stderr)

    def test_recompute_metrics_from_evaluation_jsonl(self) -> None:
        final = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "final.json").read_text(encoding="utf-8"))
        rows = [
            json.loads(line)
            for line in (PROJECT_ROOT / "outputs" / "predictions" / "evaluation.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        sel_rows = [r for r in rows if r["model_role"] == "selected_model"]
        base_rows = [r for r in rows if r["model_role"] == "baseline"]
        self.assertEqual([r["example_id"] for r in sel_rows], [r["example_id"] for r in base_rows])
        self.assertEqual(len(sel_rows), final["test_split"]["total_examples"])

        tp = sum(1 for r in sel_rows if r["target"] == 1 and r["predicted_label_id"] == 1)
        fp = sum(1 for r in sel_rows if r["target"] == 0 and r["predicted_label_id"] == 1)
        fn = sum(1 for r in sel_rows if r["target"] == 1 and r["predicted_label_id"] == 0)
        tn = sum(1 for r in sel_rows if r["target"] == 0 and r["predicted_label_id"] == 0)
        m = final["models"]["selected_model"]["at_selected_threshold"]
        self.assertEqual((tn, fp, fn, tp), (m["tn"], m["fp"], m["fn"], m["tp"]))


if __name__ == "__main__":
    unittest.main()
