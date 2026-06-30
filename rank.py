#!/usr/bin/env python3
"""rank.py
Command line tool that reads candidates.jsonl, computes scores (linear + semantic similarity), applies honeypot risk, and outputs top candidates per Redrob Hackathon spec.

Features:
- Offline sentence‑transformers embedding (all‑MiniLM‑L6‑v2)
- Caching of candidate embeddings (pickle in workspace)
- Honeypot detector with risk scoring
- Linear scoring model (experience, skill match, title boost, recency, honeypot penalty)
- Final ranking of top N candidates (default 100)
"""

import argparse
import json
import sys
from pathlib import Path
import pickle
import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Semantic matching utilities (offline, CPU only)
# ---------------------------------------------------------------------------
_MODEL = None
_CACHE_PATH = Path('embeddings_cache.pkl')

def _load_model() -> "SentenceTransformer":
    """Lazy‑load the SentenceTransformer model.
    The model is downloaded the first time this function runs; subsequent calls reuse the same instance.
    """
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return _MODEL

def embed_text(text: str) -> np.ndarray:
    """Return a normalized embedding for *text*.
    For empty strings a zero vector of appropriate dimension is returned.
    """
    if not text:
        dim = _load_model().get_sentence_embedding_dimension()
        return np.zeros(dim, dtype=np.float32)
    model = _load_model()
    vec = model.encode([text], normalize_embeddings=True)[0]
    return np.asarray(vec, dtype=np.float32)

def _load_cache() -> Dict[str, np.ndarray]:
    if _CACHE_PATH.is_file():
        try:
            with open(_CACHE_PATH, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return {}
    return {}

def _save_cache(cache: Dict[str, np.ndarray]) -> None:
    with open(_CACHE_PATH, 'wb') as f:
        pickle.dump(cache, f)

_candidate_cache = _load_cache()

def get_candidate_embedding(candidate: Dict) -> np.ndarray:
    """Create or retrieve a cached embedding for *candidate*.
    The cache key is the candidate ID if present, otherwise a hash of the candidate JSON.
    """
    cid = candidate.get('candidate_id') or candidate.get('id')
    if cid is None:
        cid = str(hash(json.dumps(candidate, sort_keys=True)))
    if cid in _candidate_cache:
        return _candidate_cache[cid]
    parts: List[str] = []
    title = candidate.get('current_title')
    if title:
        parts.append(str(title))
    skills = candidate.get('skills')
    if isinstance(skills, list):
        parts.append(' '.join(map(str, skills)))
    for exp in candidate.get('experience', []):
        if isinstance(exp, dict):
            desc = exp.get('description') or exp.get('role')
            if desc:
                parts.append(str(desc))
    txt = ' '.join(parts)
    emb = embed_text(txt)
    _candidate_cache[cid] = emb
    return emb

def compute_semantic_scores(job_emb: np.ndarray, candidates: List[Dict]) -> List[float]:
    """Cosine similarity (dot product of L2‑normalized vectors) between job and each candidate."""
    scores: List[float] = []
    for cand in candidates:
        cand_emb = get_candidate_embedding(cand)
        scores.append(float(np.dot(job_emb, cand_emb)))
    _save_cache(_candidate_cache)
    return scores

# ---------------------------------------------------------------------------
# Honeypot detector (risk scoring)
# ---------------------------------------------------------------------------
class HoneypotDetector:
    """Detect suspicious patterns in candidate histories. Returns risk in [0, 1]."""

    def __init__(self, max_expert_skills: int = 12, max_keywords: int = 20):
        self.max_expert_skills = max_expert_skills
        self.max_keywords = max_keywords

    def _parse_date(self, date_str: str):
        try:
            return datetime.datetime.fromisoformat(date_str).date()
        except Exception:
            return None

    def impossible_timelines(self, candidate: Dict) -> bool:
        today = datetime.date.today()
        for exp in candidate.get('experience', []):
            if not isinstance(exp, dict):
                continue
            start = self._parse_date(exp.get('start_date', ''))
            end = self._parse_date(exp.get('end_date', ''))
            if start and start > today:
                return True
            if start and end and start > end:
                return True
        return False

    def experience_exceeds_age(self, candidate: Dict) -> bool:
        age = candidate.get('age')
        if not isinstance(age, (int, float)):
            return False
        total = 0.0
        for exp in candidate.get('experience', []):
            if not isinstance(exp, dict):
                continue
            years = exp.get('years')
            if isinstance(years, (int, float)):
                total += float(years)
        return total > age

    def overlapping_jobs(self, candidate: Dict) -> bool:
        periods: List[tuple] = []
        for exp in candidate.get('experience', []):
            if not isinstance(exp, dict):
                continue
            start = self._parse_date(exp.get('start_date', ''))
            end = self._parse_date(exp.get('end_date', '')) or datetime.date.today()
            if start and end:
                periods.append((start, end))
        periods.sort()
        for i in range(1, len(periods)):
            if periods[i][0] <= periods[i - 1][1]:
                return True
        return False

    def keyword_stuffing(self, candidate: Dict) -> bool:
        skills = candidate.get('skills', [])
        if not isinstance(skills, list):
            return False
        return len(skills) > self.max_keywords and len(set(skills)) < len(skills) / 2

    def unsupported_skills(self, candidate: Dict, allowed: set) -> bool:
        skills = set(map(str.lower, candidate.get('skills', [])))
        if not skills:
            return False
        unsupported = skills - allowed
        return len(unsupported) / len(skills) > 0.5

    def too_many_expert_skills(self, candidate: Dict) -> bool:
        count = 0
        for skill in candidate.get('skills', []):
            s = str(skill).lower()
            if 'expert' in s or 'senior' in s:
                count += 1
        return count > self.max_expert_skills

    def timeline_inconsistencies(self, candidate: Dict) -> bool:
        return self.impossible_timelines(candidate) or self.overlapping_jobs(candidate)

    def compute_risk(self, candidate: Dict, allowed_skills: set) -> float:
        flags = [
            self.impossible_timelines(candidate),
            self.experience_exceeds_age(candidate),
            self.overlapping_jobs(candidate),
            self.keyword_stuffing(candidate),
            self.unsupported_skills(candidate, allowed_skills),
            self.too_many_expert_skills(candidate),
            self.timeline_inconsistencies(candidate),
        ]
        return sum(1 for f in flags if f) / len(flags)

# ---------------------------------------------------------------------------
# Scoring helpers (linear model)
# ---------------------------------------------------------------------------
JD_SKILLS = {"retrieval", "ranking", "llm", "search", "embedding", "rag", "vector", "nlp"}

W_EXP_YEARS = 0.4
W_SKILL_MATCH = 0.3
W_TITLE_BOOST = 0.2
W_RECENCY = 0.0005  # penalty per day
W_HONEYPOT_PENALTY = -0.5

SENIORITY_KEYWORDS = [
    ("staff", 3),
    ("principal", 2.5),
    ("lead", 2),
    ("senior", 1.5),
    ("manager", 1.2),
]

def compute_experience_years(candidate: Dict) -> float:
    total = 0.0
    for exp in candidate.get('experience', []):
        years = exp.get('years')
        if isinstance(years, (int, float)):
            total += float(years)
    return total

def compute_skill_match(candidate: Dict) -> int:
    skills = set(map(str.lower, candidate.get('skills', [])))
    return len(skills & JD_SKILLS)

def compute_title_boost(candidate: Dict) -> float:
    title = candidate.get('current_title', '').lower()
    for keyword, boost in SENIORITY_KEYWORDS:
        if keyword in title:
            return boost
    return 0.0

def compute_recency_days(candidate: Dict) -> int:
    last = candidate.get('last_updated')
    if not last:
        return 365 * 5
    try:
        dt = datetime.datetime.fromisoformat(last)
    except Exception:
        return 365 * 5
    diff = datetime.datetime.utcnow() - dt
    return max(diff.days, 0)

def is_honeypot(candidate: Dict) -> bool:
    age = candidate.get('age')
    exp_years = compute_experience_years(candidate)
    if isinstance(age, (int, float)) and exp_years > age:
        return True
    for exp in candidate.get('experience', []):
        start = exp.get('start_date')
        founded = exp.get('company_founded')
        if start and founded:
            try:
                start_dt = datetime.datetime.fromisoformat(start)
                founded_dt = datetime.datetime.fromisoformat(founded)
                if start_dt < founded_dt:
                    return True
            except Exception:
                continue
    return False

def compute_score(candidate: Dict) -> float:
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
    """Generate a concise 1‑2 sentence reasoning string.
    Includes years of experience, strongest skills (up to two), a project name if available,
    a brief behavior note, and any weakness.
    """
    years = compute_experience_years(candidate)
    # strongest skills: first two (or fewer) from the candidate's skill list
    skills = candidate.get("skills", [])
    strong_skills = []
    if isinstance(skills, list):
        strong_skills = [str(s) for s in skills[:2]]
    # project name if present
    projects = candidate.get("projects", [])
    project_part = ""
    if isinstance(projects, list) and projects:
        first_proj = projects[0]
        if isinstance(first_proj, dict):
            # try common keys
            name = first_proj.get("title") or first_proj.get("name") or ""
        else:
            name = str(first_proj)
        project_part = name
    # behavior note based on honeypot detection
    behavior = "good" if not is_honeypot(candidate) else "flagged risk"
    # weakness handling
    concerns = []
    if is_honeypot(candidate):
        concerns.append("possible data inconsistency")
    recency_days = compute_recency_days(candidate)
    if recency_days > 365:
        concerns.append("inactive >1 yr")
    weakness = ", ".join(concerns) if concerns else "none"
    # Assemble sentence
    parts = [f"{years:.1f} years experience"]
    if strong_skills:
        parts.append(f"strongest skills: {', '.join(strong_skills)}")
    if project_part:
        parts.append(f"project: {project_part}")
    parts.append(f"behavior: {behavior}")
    if weakness != "none":
        parts.append(f"weakness: {weakness}")
    return "; ".join(parts) + "."

# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob Hackathon")
    parser.add_argument('--candidates', type=Path, required=True, help='Path to candidates.jsonl')
    parser.add_argument('--out', type=Path, default=Path('submission.csv'), help='Output CSV file')
    parser.add_argument('--max', type=int, default=100, help='Number of top candidates to output')
    return parser.parse_args()

def load_candidates(path: Path) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                cand = json.loads(line)
                candidates.append(cand)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping malformed line: {e}", file=sys.stderr)
    return candidates

def main() -> None:
    args = parse_args()
    candidates = load_candidates(args.candidates)
    if not candidates:
        print('No candidates loaded. Exiting.', file=sys.stderr)
        sys.exit(1)

    # Load job description (docx) once.
    job_desc_path = Path('job_description.docx')
    try:
        from docx import Document
    except ImportError:
        raise ImportError('python-docx is required to read job description. Install via requirements.')
    def read_job_description_docx(path: Path) -> str:
        if not path.exists():
            return ''
        doc = Document(path)
        return '\n'.join(p.text for p in doc.paragraphs)
    job_text = read_job_description_docx(job_desc_path)
    job_emb = embed_text(job_text) if job_text else None

    # Semantic scores
    if job_emb is not None:
        semantic_scores = compute_semantic_scores(job_emb, candidates)
    else:
        semantic_scores = [0.0] * len(candidates)

    honeypot = HoneypotDetector()
    records: List[Dict[str, Any]] = []
    for cand, sem_score in tqdm(zip(candidates, semantic_scores), total=len(candidates), desc='Scoring candidates'):
        cid = cand.get('candidate_id') or cand.get('id') or 'UNKNOWN'
        linear_score = compute_score(cand)
        combined_score = 0.5 * linear_score + 0.5 * sem_score
        risk = honeypot.compute_risk(cand, JD_SKILLS)
        final_score = combined_score * (1 - risk * 0.3)  # up to 30% reduction
        records.append({
            'candidate_id': cid,
            'score': final_score,
            'linear_score': linear_score,
            'semantic_score': sem_score,
            'candidate': cand,
        })

    df = pd.DataFrame(records)
    df.sort_values(by=['score', 'candidate_id'], ascending=[False, True], inplace=True, kind='mergesort')
    top = df.head(args.max).copy()
    top.reset_index(drop=True, inplace=True)
    top['rank'] = top.index + 1
    top['reasoning'] = top.apply(lambda row: make_reasoning(row['candidate'], row['score']), axis=1)
    output = top[['candidate_id', 'rank', 'score', 'reasoning']].copy()
    output['score'] = output['score'].map(lambda x: f"{x:.6f}")
    output.to_csv(args.out, index=False, encoding='utf-8', quoting=pd.io.common.csv.QUOTE_ALL)
    print(f'Ranking wrote to {args.out}')

if __name__ == '__main__':
    main()
