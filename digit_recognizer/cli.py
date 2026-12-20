"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .model import DEFAULT_ARTIFACT_DIR, predict_digit, train_and_save


def _read_pixels(args: argparse.Namespace) -> Any:
    if args.input_file:
        return json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    if args.input:
        return json.loads(args.input)
    raise ValueError("Provide either --input or --input-file.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or use a handwritten digit recognition model")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for the trained model and metrics (default: artifacts)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Train and save the digit classifier")

    predict_parser = commands.add_parser("predict", help="Predict one 8×8 digit image")
    inputs = predict_parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="An 8×8 pixel matrix or 64-value JSON array")
    inputs.add_argument("--input-file", help="Path to a JSON pixel matrix or array")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "train":
            metrics = train_and_save(args.artifact_dir)
            print(json.dumps(metrics, indent=2))
            print(f"\nSaved model and metrics to {args.artifact_dir}")
        else:
            print(json.dumps(predict_digit(_read_pixels(args), args.artifact_dir), indent=2))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
