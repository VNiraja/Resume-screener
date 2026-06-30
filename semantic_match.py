import os
import pickle
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

# Lazy import of heavy libraries
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("sentence-transformers package is required for semantic matching. Please ensure it is installed.")

_MODEL = None

def _load_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return _MODEL

# Cache file location (workspace root)
CACHE_PATH = Path(__file__).parent / "embeddings_cache.pkl"

def _load_cache() -> Dict[str, np.ndarray]:
    if CACHE_PATH.is_file():
        try:
            with open(CACHE_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}
    return {}

def _save_cache(cache: Dict[str, np.ndarray]):
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)

def load_job_description(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""

def embed_text(text: str) -> np.ndarray:
    model = _load_model()
    return model.encode([text], normalize_embeddings=True)[0]

def get_candidate_embedding(candidate: Dict[str, Any], cache: Dict[str, np.ndarray]) -> np.ndarray:
    cand_id = candidate.get("candidate_id") or candidate.get("id") or str(candidate.get("index"))
    if cand_id in cache:
        return cache[cand_id]
    # Build text to embed
    if "summary" in candidate:
        txt = candidate["summary"]
    else:
        parts = []
        if "current_title" in candidate:
            parts.append(candidate["current_title"])
        if "skills" in candidate:
            parts.append(" ".join(candidate["skills"]))
        if "experience" in candidate:
            exp_titles = [exp.get("title", "") for exp in candidate["experience"] if isinstance(exp, dict)]
            parts.append(" ".join(exp_titles))
        txt = " ".join(parts)
    emb = embed_text(txt)
    cache[cand_id] = emb
    return emb

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))

def compute_semantic_scores(job_emb: np.ndarray, candidates: List[Dict[str, Any]]) -> List[float]:
    cache = _load_cache()
    scores = []
    for cand in candidates:
        cand_emb = get_candidate_embedding(cand, cache)
        scores.append(cosine_similarity(job_emb, cand_emb))
    _save_cache(cache)
    return scores
