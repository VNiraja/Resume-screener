#!/usr/bin/env python3

"""
TalentLens AI - Candidate Ranking Engine

Features:
- Semantic AI matching using Sentence Transformers
- Skill intelligence
- Experience scoring
- Project relevance scoring
- Explainable ranking
- Resume fraud detection
- Confidence score generation

Usage:

python rank.py --candidates candidates.jsonl

"""


import argparse
import json
import sys
import pickle
import datetime
import re

from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from tqdm import tqdm



# =====================================================
# MODEL
# =====================================================


_MODEL = None

CACHE_PATH = Path("embeddings_cache.pkl")



def load_model():

    global _MODEL

    if _MODEL is None:

        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    return _MODEL



# =====================================================
# EMBEDDINGS
# =====================================================


def embed_text(text:str):

    model = load_model()

    if not text:

        dim = model.get_sentence_embedding_dimension()

        return np.zeros(
            dim,
            dtype=np.float32
        )


    embedding = model.encode(
        text,
        normalize_embeddings=True
    )


    return np.asarray(
        embedding,
        dtype=np.float32
    )



def load_cache():

    if CACHE_PATH.exists():

        try:

            with open(
                CACHE_PATH,
                "rb"
            ) as f:

                return pickle.load(f)

        except:

            pass


    return {}



def save_cache(cache):

    with open(
        CACHE_PATH,
        "wb"
    ) as f:

        pickle.dump(
            cache,
            f
        )



CACHE = load_cache()



# =====================================================
# SKILL INTELLIGENCE
# =====================================================


SKILL_RELATIONS = {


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
"computer vision",
"machine learning"
],


"numpy":
[
"python ecosystem",
"data science"
],


"react":
[
"frontend",
"javascript",
"web development"
],


"node":
[
"backend",
"api development"
],


"docker":
[
"devops",
"containerization"
],


"aws":
[
"cloud",
"cloud computing"
],


"kubernetes":
[
"devops",
"container orchestration"
]

}



COMMON_SKILLS = {

"python",
"java",
"javascript",
"react",
"node",
"tensorflow",
"pytorch",
"aws",
"docker",
"kubernetes",
"sql",
"mongodb",
"nlp",
"llm",
"rag",
"embedding",
"machine learning",
"deep learning"

}



# =====================================================
# TEXT HELPERS
# =====================================================


def clean_text(text):

    if not text:

        return ""


    return (
        text.lower()
        .replace("\n"," ")
        .strip()
    )



def extract_skills(text):

    text = clean_text(text)

    found=[]


    for skill in COMMON_SKILLS:

        if skill in text:

            found.append(skill)


    return found



def expand_skill(skill):

    result=[skill]


    if skill in SKILL_RELATIONS:

        result.extend(
            SKILL_RELATIONS[skill]
        )


    return result



# =====================================================
# CANDIDATE EMBEDDING
# =====================================================


def candidate_text(candidate):

    parts=[]


    if candidate.get("current_title"):

        parts.append(
            candidate["current_title"]
        )


    skills = candidate.get(
        "skills",
        []
    )


    if skills:

        parts.append(
            " ".join(skills)
        )


    for exp in candidate.get(
        "experience",
        []
    ):

        if isinstance(exp,dict):

            parts.append(
                exp.get(
                    "description",
                    ""
                )
            )

            parts.append(
                exp.get(
                    "role",
                    ""
                )
            )



    for project in candidate.get(
        "projects",
        []
    ):

        if isinstance(project,dict):

            parts.append(
                project.get(
                    "description",
                    ""
                )
            )


    return " ".join(parts)



def get_embedding(candidate):

    cid = (
        candidate.get("candidate_id")
        or candidate.get("id")
        or str(hash(str(candidate)))
    )


    if cid in CACHE:

        return CACHE[cid]


    emb = embed_text(
        candidate_text(candidate)
    )


    CACHE[cid]=emb


    return emb



# =====================================================
# SEMANTIC MATCHING
# =====================================================


def semantic_score(
        job_embedding,
        candidate_embedding
):


    score=float(
        np.dot(
            job_embedding,
            candidate_embedding
        )
    )


    # convert -1,1 into 0,100

    return round(
        ((score+1)/2)*100,
        2
    )



# =====================================================
# EXPERIENCE
# =====================================================


def experience_years(candidate):

    total=0


    for exp in candidate.get(
        "experience",
        []
    ):

        if isinstance(exp,dict):

            years=exp.get(
                "years",
                0
            )

            if isinstance(years,(int,float)):

                total+=years


    return total



def experience_score(candidate):

    years=experience_years(candidate)


    return min(
        years/8,
        1
    )



# =====================================================
# SKILL MATCH
# =====================================================


def skill_match(
        required_skills,
        candidate
):


    candidate_skills=[
        str(x).lower()
        for x in candidate.get(
            "skills",
            []
        )
    ]


    matched=[]

    missing=[]



    for skill in required_skills:


        skill=skill.lower()


        if skill in candidate_skills:

            matched.append(skill)

            continue



        found=False


        for related in expand_skill(skill):

            if related in candidate_skills:

                matched.append(skill)

                found=True

                break



        if not found:

            missing.append(skill)



    score=0


    if required_skills:

        score=len(matched)/len(required_skills)



    return score,matched,missing
# =====================================================
# PROJECT RELEVANCE
# =====================================================


def project_score(candidate, job_text):

    projects = candidate.get(
        "projects",
        []
    )


    if not projects:

        return 0



    project_text=""


    for project in projects:

        if isinstance(project,dict):

            project_text += " "

            project_text += project.get(
                "description",
                ""
            )

            project_text += " "

            project_text += project.get(
                "title",
                ""
            )


        else:

            project_text += str(project)



    if not project_text:

        return 0



    job_emb = embed_text(job_text)

    project_emb = embed_text(project_text)


    similarity = float(
        np.dot(
            job_emb,
            project_emb
        )
    )


    return max(
        0,
        min(
            (similarity+1)/2,
            1
        )
    )



# =====================================================
# HONEYPOT / FRAUD DETECTION
# =====================================================


class HoneypotDetector:


    def parse_date(self,date):

        try:

            return datetime.datetime.fromisoformat(
                date
            )

        except:

            return None



    def impossible_timeline(self,candidate):

        for exp in candidate.get(
            "experience",
            []
        ):

            if not isinstance(exp,dict):

                continue


            start=self.parse_date(
                exp.get(
                    "start_date",
                    ""
                )
            )


            end=self.parse_date(
                exp.get(
                    "end_date",
                    ""
                )
            )


            if start and end:

                if start>end:

                    return True


        return False



    def overlapping_jobs(self,candidate):

        dates=[]


        for exp in candidate.get(
            "experience",
            []
        ):

            if not isinstance(exp,dict):

                continue


            start=self.parse_date(
                exp.get(
                    "start_date",
                    ""
                )
            )


            end=self.parse_date(
                exp.get(
                    "end_date",
                    ""
                )
            )


            if start and end:

                dates.append(
                    (start,end)
                )


        dates.sort()


        for i in range(1,len(dates)):

            if dates[i][0] < dates[i-1][1]:

                return True


        return False



    def skill_inflation(self,candidate):

        skills=candidate.get(
            "skills",
            []
        )


        if len(skills)>30:

            return True


        return False



    def risk_score(self,candidate):

        checks=[

            self.impossible_timeline(candidate),

            self.overlapping_jobs(candidate),

            self.skill_inflation(candidate)

        ]


        return sum(checks)/len(checks)





# =====================================================
# CONFIDENCE ENGINE
# =====================================================


def confidence_score(
        semantic,
        skill,
        experience
):


    confidence=(

        semantic*0.5

        +

        skill*100*0.3

        +

        experience*100*0.2

    )


    return round(
        min(confidence,99),
        2
    )





# =====================================================
# EXPLANATION GENERATOR
# =====================================================


def generate_reason(
        semantic,
        matched,
        missing,
        experience,
        confidence
):


    reason=[]


    if semantic>=75:

        reason.append(
            "Strong semantic similarity with job requirements"
        )


    if matched:

        reason.append(
            "Matched skills: "
            +
            ", ".join(matched[:5])
        )


    if experience>=0.7:

        reason.append(
            "Relevant professional experience"
        )


    if missing:

        reason.append(
            "Missing skills: "
            +
            ", ".join(missing[:5])
        )


    reason.append(
        f"AI confidence: {confidence}%"
    )


    return ". ".join(reason)





# =====================================================
# FINAL TALENTLENS SCORING
# =====================================================


def final_score(
        semantic,
        skill,
        experience,
        project,
        risk
):


    score=(

        semantic*0.35

        +

        skill*100*0.25

        +

        experience*100*0.20

        +

        project*100*0.10

        +

        10

    )


    # fraud penalty

    score*=(
        1-(risk*0.3)
    )


    return round(
        min(score,100),
        2
    )





# =====================================================
# FILE HANDLING
# =====================================================


def load_candidates(path):

    candidates=[]


    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:


        for line in file:


            if line.strip():

                candidates.append(
                    json.loads(line)
                )


    return candidates





def read_job_description():

    path=Path(
        "job_description.docx"
    )


    if not path.exists():

        return ""



    try:

        from docx import Document


        doc=Document(path)


        return "\n".join(
            p.text
            for p in doc.paragraphs
        )


    except:

        return ""





# =====================================================
# ARGUMENTS
# =====================================================


def parse_args():

    parser=argparse.ArgumentParser()


    parser.add_argument(
        "--candidates",
        required=True
    )


    parser.add_argument(
        "--out",
        default="submission.csv"
    )


    parser.add_argument(
        "--max",
        default=100,
        type=int
    )


    return parser.parse_args()





# =====================================================
# MAIN PIPELINE
# =====================================================


def main():

    args=parse_args()



    candidates=load_candidates(
        args.candidates
    )


    if not candidates:

        print(
            "No candidates found"
        )

        sys.exit(1)



    job_text=read_job_description()



    job_skills=extract_skills(
        job_text
    )



    job_embedding=embed_text(
        job_text
    )



    detector=HoneypotDetector()



    results=[]



    for candidate in tqdm(
        candidates,
        desc="Analysing candidates"
    ):



        candidate_embedding=get_embedding(
            candidate
        )


        semantic=semantic_score(

            job_embedding,

            candidate_embedding

        )



        skill,matched,missing=skill_match(

            job_skills,

            candidate

        )



        exp_score=experience_score(
            candidate
        )



        proj_score=project_score(

            candidate,

            job_text

        )



        risk=detector.risk_score(
            candidate
        )



        final=final_score(

            semantic,

            skill,

            exp_score,

            proj_score,

            risk

        )



        confidence=confidence_score(

            semantic,

            skill,

            exp_score

        )



        results.append(

            {

            "candidate_id":
            candidate.get(
                "candidate_id",
                candidate.get(
                    "id",
                    "unknown"
                )
            ),


            "score":
            final,


            "semantic_score":
            semantic,


            "skill_score":
            round(skill*100,2),


            "experience_score":
            round(exp_score*100,2),


            "project_score":
            round(proj_score*100,2),


            "confidence":
            confidence,


            "matched_skills":
            ", ".join(matched),


            "missing_skills":
            ", ".join(missing),


            "reasoning":
            generate_reason(

                semantic,

                matched,

                missing,

                exp_score,

                confidence

            )

            }

        )




    save_cache(
        CACHE
    )



    df=pd.DataFrame(results)



    df.sort_values(

        by="score",

        ascending=False,

        inplace=True

    )



    df=df.head(
        args.max
    )



    df.insert(
        0,
        "rank",
        range(
            1,
            len(df)+1
        )
    )



    df.to_csv(

        args.out,

        index=False

    )



    print(
        f"Ranking completed: {args.out}"
    )





if __name__=="__main__":

    main()