"""Evaluate Gemini predictions against gold labels by abstract and sentence identifiers."""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from ssc_data import LABELS, Sentence, read_csv

INVALID: str = "__INVALID_OR_MISSING__"


def read_predictions(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    """Read prediction records, rejecting duplicate or malformed identifiers."""
    predictions: dict[tuple[str, int], dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"abstract_id", "sentence_id", "prediction", "status"}.issubset(reader.fieldnames or []):
            raise ValueError("Prediction CSV must contain abstract_id, sentence_id, prediction and status.")
        for row in reader:
            position: int = int(row["sentence_id"])
            key: tuple[str, int] = (row["abstract_id"], position)
            if not key[0] or position < 1 or key in predictions:
                raise ValueError("Prediction CSV has an invalid or duplicate ID.")
            predictions[key] = row
    return predictions


def score_predictions(gold: list[Sentence], predictions: dict[tuple[str, int], dict[str, str]]) -> dict[str, Any]:
    """Score all gold rows, counting absent/invalid results as errors and reporting coverage."""
    gold_keys: set[tuple[str, int]] = {sentence.key for sentence in gold}
    if set(predictions) - gold_keys:
        raise ValueError("Predictions contain IDs absent from the gold dataset.")
    labels: list[str] = []
    predicted: list[str] = []
    valid_labels: list[str] = []
    valid_predictions: list[str] = []
    statuses: dict[str, int] = {}
    confusion: dict[str, dict[str, int]] = {label: {p: 0 for p in (*LABELS, INVALID)} for label in LABELS}
    for sentence in gold:
        label: str | None = sentence.gold_label
        if label not in LABELS:
            raise ValueError("Gold dataset contains an invalid label.")
        row: dict[str, str] | None = predictions.get(sentence.key)
        prediction: str = INVALID
        status: str = "missing" if row is None else row.get("status", "invalid")
        if status not in {"ok", "missing", "invalid", "invalid_response", "empty_response",
                          "api_error", "not_attempted"} and not re.fullmatch(r"api_error_[1-5][0-9]{2}", status or ""):
            status = "invalid_status"
        if row and status == "ok" and row.get("prediction") in LABELS:
            prediction = row["prediction"]
            valid_labels.append(label)
            valid_predictions.append(prediction)
        elif status == "ok":
            status = "invalid_label"
        statuses[status] = statuses.get(status, 0) + 1
        labels.append(label)
        predicted.append(prediction)
        confusion[label][prediction] += 1
    total: int = len(labels)
    valid: int = len(valid_labels)
    return {
        "total_sentences": total,
        "valid_predictions": valid,
        "coverage": valid / total,
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, labels=list(LABELS), average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predicted, labels=list(LABELS), average="weighted", zero_division=0)),
        "accuracy_valid_only": float(accuracy_score(valid_labels, valid_predictions)) if valid else None,
        "status_counts": statuses,
        "confusion_matrix": confusion,
    }


def main(argv: list[str] | None = None) -> None:
    """Evaluate the same gold dataset for each input condition, optionally writing JSON metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-abstracts", type=int, help="Match the classification run's first-N-abstract limit")
    args = parser.parse_args(argv)
    try:
        gold: list[Sentence] = read_csv(args.gold, require_gold=True)
        if args.limit_abstracts is not None:
            from ssc_data import group_abstracts
            if args.limit_abstracts < 1:
                raise ValueError("Limit must be positive.")
            gold = [sentence for group in group_abstracts(gold)[:args.limit_abstracts] for sentence in group]
        scores: dict[str, Any] = score_predictions(gold, read_predictions(args.predictions))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(scores, handle, indent=2)
                handle.write("\n")
        print(json.dumps(scores, indent=2))
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
