"""
TalentLens AI - Semantic Matching Engine

Features:
- Sentence Transformer embeddings
- Semantic similarity scoring
- Skill relationship understanding
- Explainable AI output
- Embedding caching
"""


import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np

from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Model Loader
# --------------------------------------------------

_MODEL = None


def load_model():

    global _MODEL

    if _MODEL is None:
        _MODEL = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    return _MODEL



# --------------------------------------------------
# Cache Management
# --------------------------------------------------

CACHE_PATH = Path(__file__).parent / "embeddings_cache.pkl"



def load_cache() -> Dict[str, np.ndarray]:

    if CACHE_PATH.exists():

        try:

            with open(
                CACHE_PATH,
                "rb"
            ) as file:

                return pickle.load(file)

        except Exception:

            return {}

    return {}



def save_cache(cache):

    with open(
        CACHE_PATH,
        "wb"
    ) as file:

        pickle.dump(
            cache,
            file
        )



# --------------------------------------------------
# Skill Semantic Knowledge Base
# --------------------------------------------------

SKILL_MAP = {


    "tensorflow":
    [
        "deep learning",
        "machine learning",
        "neural networks",
        "ai"
    ],


    "pytorch":
    [
        "deep learning",
        "machine learning",
        "computer vision"
    ],


    "numpy":
    [
        "python ecosystem",
        "data science",
        "numerical computing"
    ],


    "react":
    [
        "frontend development",
        "web development",
        "javascript"
    ],


    "node":
    [
        "backend development",
        "api development"
    ],


    "docker":
    [
        "containerization",
        "devops"
    ],


    "aws":
    [
        "cloud computing",
        "cloud infrastructure"
    ]

}



# --------------------------------------------------
# Text Processing
# --------------------------------------------------


def normalize_text(text:str)->str:

    if not text:
        return ""

    return (
        text
        .lower()
        .replace("\n"," ")
        .strip()
    )



def enrich_skills(skills:List[str])->str:

    enriched=[]


    for skill in skills:

        skill_lower=skill.lower()

        enriched.append(skill)


        if skill_lower in SKILL_MAP:

            enriched.extend(
                SKILL_MAP[skill_lower]
            )


    return " ".join(enriched)



# --------------------------------------------------
# Embedding Generation
# --------------------------------------------------


def embed_text(text:str)->np.ndarray:

    model=load_model()


    embedding=model.encode(
        normalize_text(text),
        normalize_embeddings=True
    )


    return embedding




# --------------------------------------------------
# Candidate Text Builder
# --------------------------------------------------


def build_candidate_text(candidate:Dict[str,Any])->str:


    parts=[]


    if candidate.get("summary"):

        parts.append(
            candidate["summary"]
        )


    if candidate.get("current_title"):

        parts.append(
            candidate["current_title"]
        )


    skills=candidate.get(
        "skills",
        []
    )


    if skills:

        parts.append(
            enrich_skills(skills)
        )


    experience=candidate.get(
        "experience",
        []
    )


    for exp in experience:

        if isinstance(exp,dict):

            parts.append(
                exp.get("title","")
            )

            parts.append(
                exp.get("description","")
            )


    projects=candidate.get(
        "projects",
        []
    )


    for project in projects:

        if isinstance(project,dict):

            parts.append(
                project.get("description","")
            )


    return " ".join(parts)




# --------------------------------------------------
# Candidate Embedding
# --------------------------------------------------


def get_candidate_embedding(
        candidate,
        cache
):


    candidate_id = (
        candidate.get("candidate_id")
        or candidate.get("id")
        or str(candidate.get("index"))
    )


    if candidate_id in cache:

        return cache[candidate_id]


    text=build_candidate_text(candidate)


    embedding=embed_text(text)


    cache[candidate_id]=embedding


    return embedding




# --------------------------------------------------
# Similarity
# --------------------------------------------------


def cosine_similarity(
        a,
        b
):

    return float(
        np.dot(a,b)
    )



# --------------------------------------------------
# Skill Analysis
# --------------------------------------------------


def analyze_skills(
        job_skills,
        candidate_skills
)->Tuple[List[str],List[str]]:


    matched=[]
    missing=[]


    candidate_text=" ".join(
        candidate_skills
    ).lower()



    for skill in job_skills:


        if skill.lower() in candidate_text:

            matched.append(skill)


        else:

            related = SKILL_MAP.get(
                skill.lower(),
                []
            )


            found=False


            for r in related:

                if r.lower() in candidate_text:

                    matched.append(skill)

                    found=True

                    break


            if not found:

                missing.append(skill)



    return matched,missing



# --------------------------------------------------
# Main Semantic Matching Engine
# --------------------------------------------------


def compute_semantic_scores(
        job_description:str,
        candidates:List[Dict[str,Any]]
):


    cache=load_cache()



    job_embedding=embed_text(
        job_description
    )


    results=[]



    for candidate in candidates:


        candidate_embedding=get_candidate_embedding(
            candidate,
            cache
        )


        similarity=cosine_similarity(
            job_embedding,
            candidate_embedding
        )


        score=round(
            similarity*100,
            2
        )


        results.append(

            {
                "candidate_id":
                    candidate.get(
                        "candidate_id"
                    ),

                "semantic_score":
                    score,


                "confidence":
                    round(
                        min(score+5,99),
                        2
                    )

            }

        )



    save_cache(cache)


    return results




# --------------------------------------------------
# Explainability Layer
# --------------------------------------------------


def generate_explanation(
        job_skills,
        candidate_skills,
        semantic_score
):


    matched,missing = analyze_skills(
        job_skills,
        candidate_skills
    )


    return {


        "semantic_score":
            semantic_score,


        "matched_skills":
            matched,


        "missing_skills":
            missing,


        "reason":

            (
                "Strong semantic match"
                if semantic_score >=75

                else

                "Partial skill alignment"
            )


    }