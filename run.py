"""Main CLI entrypoint for the Cost-Sensitive SMS Spam Detection pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sms_spam.config import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_DIR, resolve_project_path  # noqa: E402
from sms_spam.data import run_prepare  # noqa: E402
from sms_spam.evaluate import run_evaluate  # noqa: E402
from sms_spam.predict import InferenceValidationError, run_predict  # noqa: E402
from sms_spam.train import run_train  # noqa: E402


def _add_shared_output_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Directory for pipeline artifacts (default: outputs). Can be passed globally or per subcommand.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Cost-Sensitive Classification for SMS Spam Detection CLI.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Base output directory for all artifacts (default: outputs).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to local HuggingFace dataset directory (default: dataset).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser("prepare", help="Audit local dataset and build grouped stratified splits.")
    _add_shared_output_arg(p_prep)
    p_prep.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splitting (default: 42).")

    # train
    p_train = subparsers.add_parser("train", help="Train baseline and candidate models and tune F2 threshold on validation.")
    _add_shared_output_arg(p_train)
    p_train.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_train.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke training using deterministic stratified subsets (200 train, 80 validation, 80 test).",
    )
    p_train.add_argument("--max-train-rows", type=int, default=None, help="Optional deterministic cap on train rows.")
    p_train.add_argument("--max-val-rows", type=int, default=None, help="Optional deterministic cap on validation rows.")
    p_train.add_argument("--max-test-rows", type=int, default=None, help="Optional deterministic cap on test rows.")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate saved baseline and selected model on locked test split.")
    _add_shared_output_arg(p_eval)

    # predict
    p_pred = subparsers.add_parser("predict", help="Run batch inference on a JSONL file using saved model artifacts.")
    _add_shared_output_arg(p_pred)
    p_pred.add_argument("--input", required=True, help="Path to input JSONL file with {'sms': '...'} objects.")
    p_pred.add_argument("--output", required=True, help="Path to output JSONL predictions file.")
    p_pred.add_argument("--model", default=None, help="Optional explicit path to saved .joblib model bundle.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_dir = resolve_project_path(args.output_dir)
    dataset_dir = resolve_project_path(args.dataset_dir)

    try:
        if args.command == "prepare":
            result = run_prepare(dataset_dir=dataset_dir, output_dir=output_dir, seed=args.seed)
        elif args.command == "train":
            result = run_train(
                dataset_dir=dataset_dir,
                output_dir=output_dir,
                seed=args.seed,
                smoke=args.smoke,
                max_train_rows=args.max_train_rows,
                max_val_rows=args.max_val_rows,
                max_test_rows=args.max_test_rows,
            )
        elif args.command == "evaluate":
            result = run_evaluate(dataset_dir=dataset_dir, output_dir=output_dir)
        elif args.command == "predict":
            input_path = resolve_project_path(args.input)
            output_path = resolve_project_path(args.output)
            model_path = resolve_project_path(args.model) if args.model else None
            result = run_predict(
                output_dir=output_dir,
                input_path=input_path,
                output_path=output_path,
                model_path=model_path,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (InferenceValidationError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
