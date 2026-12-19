"""Compatibility entry point for sentence classification."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify import main


if __name__ == "__main__":
    main(default_mode="sentence")
