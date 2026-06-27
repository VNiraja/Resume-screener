# candidate_loader.py
"""Utility for efficient loading of candidate records from JSONL files.
Supports plain ``.jsonl`` as well as gzip‑compressed ``.jsonl.gz`` files.
Provides a ``CandidateLoader`` class that yields ``Candidate`` dataclass instances
using a memory‑efficient generator and a progress bar.
"""

import json
import sys
import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable

from tqdm import tqdm


@dataclass(frozen=True)
class Candidate:
    """Simple container for a candidate record.

    Only the ``candidate_id`` field is mandatory. All other fields are stored
    verbatim in the ``data`` dictionary for flexibility.
    """

    candidate_id: str
    data: dict


class CandidateLoader:
    """Load candidates from a JSONL (or gzipped JSONL) file.

    The loader streams the file line‑by‑line, parses each JSON object, validates
    the presence of a ``candidate_id`` (or ``id``) field and yields a
    :class:`Candidate` instance. Malformed JSON lines are skipped with a warning
    printed to ``stderr``. A ``tqdm`` progress bar displays the loading progress.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Candidate file not found: {self.path}")
        if self.path.suffix not in {".jsonl", ".gz"} and not self.path.name.endswith('.jsonl.gz'):
            raise ValueError("Supported extensions are .jsonl, .jsonl.gz (or .gz containing JSONL)")

    def _open_file(self) -> Iterable[str]:
        """Open the source file, handling gzip transparently.

        Returns an iterator over the lines of the file as strings.
        """
        if self.path.suffix == ".gz" or self.path.name.endswith('.jsonl.gz'):
            # gzip.open returns text when mode "rt" is used.
            return gzip.open(self.path, "rt", encoding="utf-8")
        else:
            return self.path.open("r", encoding="utf-8")

    def load_candidates(self) -> Generator[Candidate, None, None]:
        """Yield ``Candidate`` objects from the file.

        The function is a generator; it does **not** load the entire file into
        memory, making it suitable for large candidate pools.
        """
        line_iter = self._open_file()
        for line in tqdm(line_iter, desc="Loading candidates", unit="line"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping malformed JSON line: {e}", file=sys.stderr)
                continue
            cand_id = record.get("candidate_id") or record.get("id")
            if not cand_id:
                print("[WARN] Record missing candidate_id; skipping", file=sys.stderr)
                continue
            yield Candidate(candidate_id=cand_id, data=record)

    def __iter__(self) -> Generator[Candidate, None, None]:
        """Allow direct iteration over the loader.

        Example: ``for cand in CandidateLoader(path): ...``
        """
        return self.load_candidates()
