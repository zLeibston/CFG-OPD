"""Normalized adapters for locally stored math benchmarks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class BenchmarkRecord:
    identifier: str
    prompt: str
    answer: str
    source: str


def _normalize_answer(value: object, source: str) -> str:
    """Extract benchmark final answers while leaving other formats intact."""
    answer = str(value)
    if source.upper() == "GSM8K":
        # GSM8K's canonical field contains a derivation followed by
        # ``#### final-answer``.  Verifying the whole derivation as a number
        # makes every otherwise correct prediction look wrong.
        match = re.search(r"####\s*(.+?)\s*$", answer, flags=re.DOTALL)
        if match:
            return match.group(1).strip()
    return answer


class JSONLBenchmarkAdapter:
    def __init__(self, path: str | Path, *, name: str) -> None:
        self.path, self.name = Path(path), name

    def __iter__(self) -> Iterator[BenchmarkRecord]:
        with self.path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                item = json.loads(line)
                yield BenchmarkRecord(
                    identifier=str(item.get("unique_id", item.get("id", index))),
                    prompt=str(item.get("problem", item.get("question", item.get("prompt", "")))),
                    answer=_normalize_answer(item.get("answer", item.get("solution", item.get("target", ""))), self.name),
                    source=self.name,
                )


class ParquetBenchmarkAdapter:
    def __init__(self, path: str | Path, *, name: str) -> None:
        self.path, self.name = Path(path), name

    def __iter__(self) -> Iterator[BenchmarkRecord]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Install pandas and pyarrow to read parquet benchmarks.") from exc
        for index, item in pd.read_parquet(self.path).iterrows():
            row = item.to_dict()
            yield BenchmarkRecord(
                str(row.get("unique_id", row.get("id", index))),
                str(row.get("problem", row.get("question", ""))),
                _normalize_answer(row.get("answer", row.get("solution", "")), self.name),
                self.name,
            )


def load_benchmark(path: str | Path, name: str):
    return JSONLBenchmarkAdapter(path, name=name) if str(path).endswith(".jsonl") else ParquetBenchmarkAdapter(path, name=name)
