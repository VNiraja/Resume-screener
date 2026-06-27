#!/usr/bin/env python3
"""rank.py

Command line tool that reads candidates.jsonl, computes a lightweight score for each candidate,
selects the top 100, and writes a CSV conforming to the Redrob Hackathon specification.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

The script is pure CPU‑only, uses only the standard library plus numpy/pandas (lightweight),
and respects the 5‑minute runtime and 16 GB memory limits.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------- Configuration (can be tweaked) ----------
JD_SKILLS = {"retrieval", "ranking", "llm", "search", "embedding", "rag", "vector", "nlp"}
# Weights for the linear model (empirically chosen to keep scores in [0,1])
W_EXP_YEARS = 0.4
W_SKILL_MATCH = 0.3
W_TITLE_BOOST = 0.2
W_RECENCY = 0.0005  # penalty per day since last activity
W_HONEYPOT_PENALTY = -0.5

# Seniority keywords that increase the title boost (higher index => larger boost)
SENIORITY_KEYWORDS = [
    ("staff", 3),
    ("principal", 2.5),
    ("lead", 2),
    ("senior", 1.5),
    ("manager", 1.2),
]

# ----------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob Hackathon")
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Path to candidates.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("submission.csv"),
        help="Output CSV file (default: submission.csv)",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        help="Number of top candidates to output (default 100)",
    )
    return parser.parse_args()


def load_candidates(path: Path) -> List[Dict[str, Any]]:
    candidates = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                cand = json.loads(line)
                candidates.append(cand)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping malformed line: {e}", file=sys.stderr)
    return candidates


def compute_experience_years(candidate: Dict[str, Any]) -> float:
    total = 0.0
    for exp in candidate.get("experience", []):
        years = exp.get("years")
        if isinstance(years, (int, float)):
            total += float(years)
    return total


def compute_skill_match(candidate: Dict[str, Any]) -> int:
    skills = set(map(str.lower, candidate.get("skills", [])))
    return len(skills & JD_SKILLS)


def compute_title_boost(candidate: Dict[str, Any]) -> float:
    title = candidate.get("current_title", "").lower()
    for keyword, boost in SENIORITY_KEYWORDS:
        if keyword in title:
            return boost
    return 0.0


def compute_recency_days(candidate: Dict[str, Any]) -> int:
    from datetime import datetime
    last = candidate.get("last_updated")
    if not last:
        return 365 * 5
    try:
        dt = datetime.fromisoformat(last)
    except Exception:
        return 365 * 5
    diff = datetime.utcnow() - dt
    return max(diff.days, 0)


def is_honeypot(candidate: Dict[str, Any]) -> bool:
    age = candidate.get("age")
    exp_years = compute_experience_years(candidate)
    if isinstance(age, (int, float)) and exp_years > age:
        return True
    for exp in candidate.get("experience", []):
        start = exp.get("start_date")
        founded = exp.get("company_founded")
        if start and founded:
            try:
                from datetime import datetime
                start_dt = datetime.fromisoformat(start)
                founded_dt = datetime.fromisoformat(founded)
                if start_dt < founded_dt:
                    return True
            except Exception:
                continue
    return False


def compute_score(candidate: Dict[str, Any]) -> float:
    exp_years = compute_experience_years(candidate)
    skill_match = compute_skill_match(candidate)
    title_boost = compute_title_boost(candidate)
    recency = compute_recency_days(candidate)
    penalty = W_HONEYPOT_PENALTY if is_honeypot(candidate) else 0.0
    score = (
        W_EXP_YEARS * exp_years
        + W_SKILL_MATCH * skill_match
        + W_TITLE_BOOST * title_boost
        - W_RECENCY * recency
        + penalty
    )
    return max(min(score, 1.0), 0.0)


def make_reasoning(candidate: Dict[str, Any], score: float) -> str:
    exp_years = compute_experience_years(candidate)
    skill_match = compute_skill_match(candidate)
    title = candidate.get("current_title", "(no title)")
    concerns = []
    if is_honeypot(candidate):
        concerns.append("possible data inconsistency")
    recency_days = compute_recency_days(candidate)
    if recency_days > 365:
        concerns.append("inactive >1 yr")
    concern_str = ", ".join(concerns) if concerns else ""
    base = f"{exp_years:.1f} years experience; {title}; matches {skill_match} JD skill(s)"
    if concern_str:
        return f"{base}; concerns: {concern_str}."
    return base + "."


def main() -> None:
    args = parse_args()
    candidates = load_candidates(args.candidates)
    if not candidates:
        print("No candidates loaded. Exiting.", file=sys.stderr)
        sys.exit(1)

    records = []
    for cand in tqdm(candidates, desc="Scoring candidates", unit="cand"):
        cid = cand.get("candidate_id") or cand.get("id") or "UNKNOWN"
        score = compute_score(cand)
        records.append({"candidate_id": cid, "score": score, "candidate": cand})

    df = pd.DataFrame(records)
    df.sort_values(by=["score", "candidate_id"], ascending=[False, True], inplace=True, kind="mergesort")
    top = df.head(args.max).copy()
    top.reset_index(drop=True, inplace=True)
    top["rank"] = top.index + 1
    top["reasoning"] = top.apply(lambda row: make_reasoning(row["candidate"], row["score"]), axis=1)
    output = top[["candidate_id", "rank", "score", "reasoning"]]
    output["score"] = output["score"].map(lambda x: f"{x:.6f}")
    output.to_csv(args.out, index=False, quoting=pd.io.common.csv.QUOTE_ALL)
    print(f"Ranking written to {args.out}")

if __name__ == "__main__":
    main()
