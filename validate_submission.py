#!/usr/bin/env python3
"""validate_submission.py

Validator for the Redrob Hackathon CSV submission.
It checks the strict format required by the spec and exits with code 0 on success,
or prints a clear error message and exits with a non‑zero code.

Usage:
    python validate_submission.py --candidates candidates.jsonl --submission submission.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Set, List

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate a Hackathon CSV submission")
    p.add_argument("--candidates", type=Path, required=True, help="Path to candidates.jsonl")
    p.add_argument("--submission", type=Path, required=True, help="Path to generated CSV")
    return p.parse_args()

def load_candidate_ids(path: Path) -> Set[str]:
    ids = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                cid = data.get("candidate_id") or data.get("id")
                if cid:
                    ids.add(cid)
            except json.JSONDecodeError:
                continue
    return ids

def read_csv(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        expected_fields = ["candidate_id", "rank", "score", "reasoning"]
        if reader.fieldnames != expected_fields:
            raise ValueError(f"CSV header must be exactly {expected_fields}, got {reader.fieldnames}")
        for row in reader:
            rows.append(row)
    return rows

def main() -> None:
    args = parse_args()
    try:
        candidate_ids = load_candidate_ids(args.candidates)
        rows = read_csv(args.submission)
    except Exception as e:
        print(f"[ERROR] Failed to load files: {e}", file=sys.stderr)
        sys.exit(1)

    # 1. Exactly 100 data rows + header
    if len(rows) != 100:
        print(f"[ERROR] CSV must contain exactly 100 data rows, found {len(rows)}", file=sys.stderr)
        sys.exit(1)

    # 2. Unique ranks 1-100 and unique candidate_ids
    ranks = set()
    ids_seen = set()
    for r in rows:
        try:
            rank = int(r["rank"])
        except ValueError:
            print(f"[ERROR] Rank '{r['rank']}' is not an integer", file=sys.stderr)
            sys.exit(1)
        if rank < 1 or rank > 100:
            print(f"[ERROR] Rank {rank} out of allowed range 1-100", file=sys.stderr)
            sys.exit(1)
        if rank in ranks:
            print(f"[ERROR] Duplicate rank {rank}", file=sys.stderr)
            sys.exit(1)
        ranks.add(rank)
        cid = r["candidate_id"]
        if cid in ids_seen:
            print(f"[ERROR] Duplicate candidate_id {cid}", file=sys.stderr)
            sys.exit(1)
        ids_seen.add(cid)
        if cid not in candidate_ids:
            print(f"[ERROR] candidate_id {cid} not found in candidates.jsonl", file=sys.stderr)
            sys.exit(1)
        # score must be a float
        try:
            float(r["score"])
        except ValueError:
            print(f"[ERROR] Score '{r['score']}' is not a valid float", file=sys.stderr)
            sys.exit(1)

    # 3. Ranks must be a perfect permutation 1..100 (already checked range+dup)
    if ranks != set(range(1, 101)):
        missing = set(range(1, 101)) - ranks
        print(f"[ERROR] Missing rank values: {sorted(missing)}", file=sys.stderr)
        sys.exit(1)

    # 4. Monotonic non‑increasing scores
    # Sort rows by rank to verify order
    rows_by_rank = sorted(rows, key=lambda x: int(x["rank"]))
    prev_score = None
    for row in rows_by_rank:
        score = float(row["score"])
        if prev_score is not None and score > prev_score + 1e-9:
            print(f"[ERROR] Score increased from rank {int(row['rank'])-1} to {row['rank']}: {prev_score} -> {score}", file=sys.stderr)
            sys.exit(1)
        prev_score = score

    # All checks passed
    print("Validation successful: CSV conforms to the specification.")
    sys.exit(0)

if __name__ == "__main__":
    main()
