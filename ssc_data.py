"""Read and validate PubMed-style sequential sentence classification datasets."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LABELS: tuple[str, ...] = ("BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS")
DATA_FIELDS: tuple[str, ...] = ("abstract_id", "sentence_id", "text", "gold_label")


@dataclass(frozen=True)
class Sentence:
    """A sentence with a stable abstract ID and one-based position."""

    abstract_id: str
    sentence_id: int
    text: str
    gold_label: str | None = None

    @property
    def key(self) -> tuple[str, int]:
        """Return the unique identifier used to align predictions and gold labels."""
        return self.abstract_id, self.sentence_id


def validate_sentences(sentences: list[Sentence], require_gold: bool = False) -> None:
    """Reject duplicate IDs, invalid annotations and missing sentence positions."""
    if not sentences:
        raise ValueError("The dataset contains no sentences.")
    seen: set[tuple[str, int]] = set()
    positions: dict[str, list[int]] = {}
    for sentence in sentences:
        if not sentence.abstract_id.strip() or sentence.sentence_id < 1 or not sentence.text.strip():
            raise ValueError("Empty abstract ID/text or invalid sentence ID.")
        if sentence.key in seen:
            raise ValueError(f"Duplicate sentence ID: {sentence.key}.")
        seen.add(sentence.key)
        if require_gold and sentence.gold_label not in LABELS:
            raise ValueError(f"A valid gold label is required for {sentence.key}.")
        if sentence.gold_label is not None and sentence.gold_label not in LABELS:
            raise ValueError(f"Invalid gold label for {sentence.key}.")
        positions.setdefault(sentence.abstract_id, []).append(sentence.sentence_id)
    for ids in positions.values():
        if sorted(ids) != list(range(1, len(ids) + 1)):
            raise ValueError("Sentence positions must be consecutive, starting at 1 in every abstract.")


def read_pubmed(path: Path) -> list[Sentence]:
    """Parse ###abstract_id headers and TAB-separated label/text rows without re-segmenting text."""
    sentences: list[Sentence] = []
    abstract_id: str | None = None
    sentence_id: int = 0
    headers: set[str] = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, 1):
            line: str = raw.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("###"):
                abstract_id = line[3:].strip()
                if not abstract_id or abstract_id in headers:
                    raise ValueError(f"Line {line_number}: empty or repeated abstract header.")
                headers.add(abstract_id)
                sentence_id = 0
                continue
            label, separator, text = line.partition("\t")
            if abstract_id is None or not separator:
                raise ValueError(f"Line {line_number}: expected an abstract header or label<TAB>text.")
            sentence_id += 1
            sentences.append(Sentence(abstract_id, sentence_id, text.strip(), label.strip().upper()))
    validate_sentences(sentences, require_gold=True)
    return sentences


def read_csv(path: Path, require_gold: bool = False) -> list[Sentence]:
    """Load canonical UTF-8 sentence rows, accepting legacy gold-label column aliases."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields: set[str] = set(reader.fieldnames or [])
        if not {"abstract_id", "sentence_id", "text"}.issubset(fields):
            raise ValueError("CSV needs abstract_id, sentence_id and text. Rebuild old CSVs from PubMed TXT.")
        label_field: str | None = next((name for name in ("gold_label", "gold_type", "type", "label") if name in fields), None)
        sentences: list[Sentence] = []
        for line_number, row in enumerate(reader, 2):
            try:
                position: int = int(row["sentence_id"])
            except (TypeError, ValueError):
                raise ValueError(f"CSV line {line_number}: invalid sentence_id.") from None
            gold: str = (row.get(label_field) or "").strip().upper() if label_field else ""
            sentences.append(Sentence((row["abstract_id"] or "").strip(), position, (row["text"] or "").strip(), gold or None))
    validate_sentences(sentences, require_gold)
    return sentences


def group_abstracts(sentences: Iterable[Sentence]) -> list[list[Sentence]]:
    """Group rows by abstract in encounter order and sort sentences by original position."""
    abstracts: dict[str, list[Sentence]] = {}
    for sentence in sentences:
        abstracts.setdefault(sentence.abstract_id, []).append(sentence)
    return [sorted(group, key=lambda sentence: sentence.sentence_id) for group in abstracts.values()]


def write_csv(path: Path, sentences: Iterable[Sentence]) -> None:
    """Write a canonical CSV, refusing to overwrite an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DATA_FIELDS)
        writer.writeheader()
        for sentence in sentences:
            writer.writerow({**vars(sentence), "gold_label": sentence.gold_label or ""})


def main(argv: list[str] | None = None) -> None:
    """Convert the original corpus to one row per sentence while preserving abstract boundaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        sentences = read_pubmed(args.input)
        write_csv(args.output, sentences)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    print(f"Prepared {len(sentences)} sentences in {len(group_abstracts(sentences))} abstracts.")


if __name__ == "__main__":
    main()
