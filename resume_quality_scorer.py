import re
from typing import List, Tuple

# -----------------------------------------------------------------------------
# ResumeQualityScorer
# -----------------------------------------------------------------------------
# This module provides a lightweight heuristic scorer that evaluates a resume (or a
# free‑form text such as a candidate "summary") for the presence of high‑value
# signals that are commonly associated with strong engineering resumes.
#
# Signals detected:
#   1. Action verbs (e.g. led, designed, built, optimized, created, …)
#   2. Quantified achievements – any number followed by a unit or a %
#   3. Percentages (e.g. 30%, 85%)
#   4. Revenue mentions – $X, X million, XB, etc.
#   5. Latency – numbers with ms, µs, seconds, etc.
#   6. Accuracy – "accuracy" with a numeric value or %
#   7. Users served – "users", "customers", "clients" with a numeric value
#   8. Scale – words such as "scale", "scalable", "scale to" plus a number
#   9. Research – the word "research"
#  10. Patents – the word "patent"
#  11. Publications – the word "publication"
#
# The scorer returns a float in the range [0, 1] where a higher value indicates a
# richer, more impact‑driven resume. The implementation is deliberately simple
# and CPU‑only so it can be run on the hackathon hardware (no external models).
# -----------------------------------------------------------------------------

# A small curated list of strong action verbs that recruiters look for.
_ACTION_VERBS = [
    "led", "managed", "directed", "coordinated", "designed", "architected",
    "implemented", "built", "developed", "created", "launched", "delivered",
    "optimized", "improved", "automated", "scaled", "reduced", "increased",
    "boosted", "generated", "engineered", "produced", "orchestrated",
]

# Pre‑compiled regex patterns for each signal type.
_QUANTIFIED_REGEX = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(%|percent|k|m|b|million|billion|thousand|hours?|days?|years?)\b", re.IGNORECASE)
_PERCENTAGE_REGEX = re.compile(r"\b\d+(?:\.\d+)?%\b")
_REVENUE_REGEX = re.compile(r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(million|billion|m|b)?\b", re.IGNORECASE)
_LATENCY_REGEX = re.compile(r"\b\d+(?:\.\d+)?\s*(ms|µs|us|seconds?|sec)\b", re.IGNORECASE)
_ACCURACY_REGEX = re.compile(r"\baccuracy\b[^\n]{0,30}\b\d+(?:\.\d+)?%?\b", re.IGNORECASE)
_USERS_REGEX = re.compile(r"\b\d+(?:,\d{3})*\s+(users|customers|clients)\b", re.IGNORECASE)
_SCALE_REGEX = re.compile(r"\bscale(?:d|able| to)?\b[^\n]{0,30}\b\d+(?:,\d{3})*\b", re.IGNORECASE)
_RESEARCH_REGEX = re.compile(r"\bresearch\b", re.IGNORECASE)
_PATENT_REGEX = re.compile(r"\bpatent\b", re.IGNORECASE)
_PUBLICATION_REGEX = re.compile(r"\bpublication\b", re.IGNORECASE)

# Weights for each signal (adjustable).
_WEIGHTS = {
    "action_verbs": 1.0,
    "quantified": 1.0,
    "percentage": 0.8,
    "revenue": 1.2,
    "latency": 0.7,
    "accuracy": 0.9,
    "users": 1.0,
    "scale": 0.9,
    "research": 0.8,
    "patent": 1.0,
    "publication": 0.8,
}

def _count_action_verbs(text: str) -> int:
    """Count occurrences of curated action verbs in *text*."""
    count = 0
    for verb in _ACTION_VERBS:
        pattern = re.compile(r"\\b" + re.escape(verb) + r"\\b", re.IGNORECASE)
        count += len(pattern.findall(text))
    return count

def _detect(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text))

def score_resume(text: str) -> float:
    """Return a quality score between 0 and 1 for the supplied resume text.
    The score is a weighted sum of detected signals.
    """
    if not text:
        return 0.0
    normalized = " ".join(text.split()).lower()
    verb_score = min(_count_action_verbs(normalized), 10) / 10.0
    signals: List[Tuple[str, bool]] = [
        ("quantified", _detect(_QUANTIFIED_REGEX, normalized)),
        ("percentage", _detect(_PERCENTAGE_REGEX, normalized)),
        ("revenue", _detect(_REVENUE_REGEX, normalized)),
        ("latency", _detect(_LATENCY_REGEX, normalized)),
        ("accuracy", _detect(_ACCURACY_REGEX, normalized)),
        ("users", _detect(_USERS_REGEX, normalized)),
        ("scale", _detect(_SCALE_REGEX, normalized)),
        ("research", _detect(_RESEARCH_REGEX, normalized)),
        ("patent", _detect(_PATENT_REGEX, normalized)),
        ("publication", _detect(_PUBLICATION_REGEX, normalized)),
    ]
    total_weight = _WEIGHTS["action_verbs"] + sum(_WEIGHTS[name] for name, _ in signals)
    weighted_sum = verb_score * _WEIGHTS["action_verbs"]
    for name, present in signals:
        weighted_sum += (1.0 if present else 0.0) * _WEIGHTS[name]
    return round(weighted_sum / total_weight, 4)

if __name__ == "__main__":
    sample = (
        "Led a team of 5 engineers to build a latency‑critical service that reduced "
        "response time by 35% and increased revenue by $2.5M. Published 3 research papers and filed 2 patents."
    )
    print(f"Sample score: {score_resume(sample)}")
