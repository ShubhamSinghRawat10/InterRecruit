#!/usr/bin/env python3
"""
CPU-only ranker for the Redrob Senior AI Engineer challenge.

The scorer is deliberately transparent: career evidence dominates, skills support
the decision, and behavioral availability modifies the final score. It avoids
hosted APIs and heavy dependencies so the full 100K pool can be ranked inside the
challenge compute budget.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any


EVAL_DATE = date(2026, 6, 15)

SERVICE_COMPANIES = {
    "TCS",
    "Infosys",
    "Wipro",
    "Accenture",
    "Cognizant",
    "Capgemini",
    "HCL",
    "Tech Mahindra",
    "Mindtree",
    "Mphasis",
}

PRODUCT_COMPANIES = {
    "Swiggy",
    "Zomato",
    "Flipkart",
    "Meesho",
    "CRED",
    "Razorpay",
    "PhonePe",
    "Paytm",
    "Dream11",
    "Freshworks",
    "Zoho",
    "InMobi",
    "Nykaa",
    "Ola",
    "Unacademy",
    "BYJU'S",
    "upGrad",
    "PolicyBazaar",
    "PharmEasy",
    "Sarvam AI",
    "Krutrim",
    "Haptik",
    "Yellow.ai",
    "Wysa",
    "Niramai",
    "Saarthi.ai",
    "Verloop.io",
    "Mad Street Den",
    "Locobuzz",
    "Observe.AI",
    "Rephrase.ai",
    "Aganitha",
    "Apple",
    "Meta",
    "Google",
    "Amazon",
    "Microsoft",
    "Netflix",
    "Adobe",
    "Uber",
    "Salesforce",
}

PRODUCT_INDUSTRIES = {
    "AI/ML",
    "Conversational AI",
    "HealthTech AI",
    "Voice AI",
    "SaaS",
    "Software",
    "Fintech",
    "Food Delivery",
    "E-commerce",
    "AdTech",
    "Gaming",
    "Transportation",
    "Internet",
    "Media",
    "Consumer Electronics",
}

# Conservative founding years used only for a small honeypot penalty.
FOUNDED_YEAR = {
    "Sarvam AI": 2023,
    "Krutrim": 2023,
    "Observe.AI": 2017,
    "Rephrase.ai": 2019,
    "Niramai": 2016,
    "Yellow.ai": 2016,
    "Haptik": 2013,
    "Wysa": 2015,
    "Saarthi.ai": 2017,
    "Verloop.io": 2015,
    "Mad Street Den": 2016,
}

TIER1_CITY_HINTS = (
    "pune",
    "noida",
    "hyderabad",
    "mumbai",
    "delhi",
    "gurgaon",
    "bangalore",
)

ROLE_PATTERNS = [
    ("rag-based ranking pipeline", 13.0, "RAG ranking pipeline"),
    ("candidate-jd matching", 12.0, "candidate-JD matching"),
    ("end-to-end ranking pipeline", 12.0, "end-to-end ranking pipeline"),
    ("large-scale semantic search system", 11.0, "large-scale semantic search"),
    ("keyword-based to embedding-based search", 10.5, "embedding-based search migration"),
    ("hybrid retrieval", 10.0, "hybrid retrieval"),
    ("learning-to-rank", 8.5, "learning-to-rank"),
    ("offline-online evaluation harness", 8.0, "offline/online ranking evaluation"),
    ("offline evaluation framework", 7.5, "offline ranking evaluation"),
    ("ndcg", 5.0, "NDCG evaluation"),
    ("mrr", 4.5, "MRR evaluation"),
    ("ranking metrics", 5.5, "ranking metrics"),
    ("ranking models", 6.5, "ranking models"),
    ("discovery feed", 5.5, "discovery-feed ranking"),
    ("semantic search feature", 6.0, "semantic search"),
    ("search-relevance improvement", 5.0, "search relevance gains"),
    ("production recommendation system", 7.0, "production recommendation system"),
    ("content recommendation system", 7.0, "content recommendation system"),
    ("recommendations-heavy consumer product", 6.5, "recommendations platform"),
    ("behavioral re-ranking", 5.0, "behavioral re-ranking"),
    ("embedding generation", 4.5, "embedding pipeline"),
    ("dense retrieval", 4.5, "dense retrieval"),
    ("bm25", 3.0, "BM25"),
    ("faiss", 3.0, "FAISS"),
    ("pinecone retrieval", 3.0, "Pinecone retrieval"),
    ("embedding drift", 4.0, "embedding drift monitoring"),
    ("incremental index refresh", 4.0, "index refresh operations"),
    ("search and discovery experience", 6.0, "search and discovery ownership"),
    ("personalization infrastructure", 5.5, "personalization infrastructure"),
    ("surface relevant content", 5.0, "relevance infrastructure"),
    ("connect users with relevant information", 5.0, "relevance systems"),
    ("explicit modeling and evaluation", 4.5, "explicit matching evaluation"),
    ("recruiter-facing search product", 6.0, "recruiter-facing search"),
    ("model monitoring stack", 2.5, "model monitoring"),
    ("feature store", 2.0, "feature store"),
    ("production ml pipelines", 2.5, "production ML pipelines"),
    ("recommendation-style features", 2.8, "recommendation-style features"),
    ("nlp pipelines", 2.0, "NLP pipelines"),
    ("sentiment analysis and document classification", 1.2, "NLP classification"),
]

SUMMARY_PATTERNS = [
    ("senior ai engineer", 10.0, "senior AI engineering profile"),
    ("search, retrieval, and ranking", 9.0, "search/retrieval/ranking focus"),
    ("embedding model selection", 6.0, "embedding model ownership"),
    ("behavioral-signal integration", 5.0, "behavioral-signal ranking"),
    ("offline/online evaluation", 5.0, "offline/online eval"),
    ("building systems that connect users with relevant information", 7.0, "plain-language relevance systems"),
    ("ranking and retrieval systems that decide what to show", 7.0, "ranking/retrieval ownership"),
    ("machine learning engineer", 4.0, "ML engineer profile"),
    ("ml-powered features in production", 4.5, "production ML features"),
    ("keyword-search-based product to embedding-based retrieval", 5.5, "embedding retrieval migration"),
    ("recommendation systems", 3.0, "recommendation systems"),
    ("evaluation rigor", 2.5, "evaluation rigor"),
    ("debugging production ranking issues", 2.5, "production ranking debugging"),
]

NEGATIVE_TEXT_PATTERNS = [
    ("technical depth in ai is limited", 0.35, "limited AI depth"),
    ("limited professional experience", 0.20, "limited professional exposure"),
    ("career has been entirely in qa", 0.30, "QA-only career"),
    ("career has been entirely on mobile", 0.20, "mobile-only career"),
    ("not the model itself", 0.15, "model-adjacent only"),
    ("production deployment was handled by the platform team", 0.15, "deployment handled elsewhere"),
    ("computer vision", 0.08, "CV-heavy background"),
    ("speech", 0.05, "speech-heavy background"),
    ("robotics", 0.10, "robotics-heavy background"),
    ("marketing manager", 0.25, "non-technical profile"),
    ("ai-assisted content production", 0.25, "AI-tool user rather than builder"),
    ("chatgpt", 0.12, "consumer AI tooling"),
]

SKILL_WEIGHTS = {
    "Python": 1.25,
    "Information Retrieval": 1.25,
    "Information Retrieval Systems": 1.25,
    "Search & Discovery": 1.25,
    "Ranking Systems": 1.25,
    "Learning to Rank": 1.25,
    "Semantic Search": 1.15,
    "Search Backend": 1.05,
    "Recommendation Systems": 1.05,
    "Embeddings": 1.00,
    "Vector Search": 1.00,
    "Vector Representations": 1.00,
    "Sentence Transformers": 0.95,
    "Text Encoders": 0.90,
    "BM25": 0.85,
    "FAISS": 0.85,
    "Pinecone": 0.75,
    "Weaviate": 0.75,
    "Qdrant": 0.75,
    "Milvus": 0.75,
    "OpenSearch": 0.75,
    "Elasticsearch": 0.70,
    "pgvector": 0.70,
    "RAG": 0.80,
    "NLP": 0.80,
    "Natural Language Processing": 0.80,
    "Machine Learning": 0.75,
    "Feature Engineering": 0.65,
    "MLOps": 0.60,
    "MLflow": 0.55,
    "Kubeflow": 0.55,
    "BentoML": 0.55,
    "PyTorch": 0.65,
    "TensorFlow": 0.55,
    "scikit-learn": 0.55,
    "Fine-tuning LLMs": 0.65,
    "LoRA": 0.55,
    "QLoRA": 0.55,
    "PEFT": 0.55,
    "Hugging Face Transformers": 0.55,
    "Data Science": 0.35,
    "Haystack": 0.45,
}

PROFICIENCY_WEIGHT = {
    "beginner": 0.35,
    "intermediate": 0.65,
    "advanced": 0.90,
    "expert": 1.10,
}


@dataclass
class RankedCandidate:
    candidate_id: str
    rank: int = 0
    raw_score: float = 0.0
    display_score: float = 0.0
    reasoning: str = ""
    candidate: dict[str, Any] = field(default_factory=dict)
    components: dict[str, float] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    top_skills: list[str] = field(default_factory=list)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def duration_factor(months: int | None) -> float:
    if months is None:
        return 0.75
    if months <= 0:
        return 0.20
    return clamp(0.45 + months / 48.0, 0.35, 1.15)


def phrase_score(text: str, patterns: list[tuple[str, float, str]], cap: float) -> tuple[float, list[str]]:
    text_l = text.lower()
    total = 0.0
    hits: list[tuple[float, str]] = []
    for phrase, weight, label in patterns:
        if phrase in text_l:
            total += weight
            hits.append((weight, label))
    hits.sort(reverse=True)
    labels: list[str] = []
    for _, label in hits:
        if label not in labels:
            labels.append(label)
    return min(total, cap), labels


def title_score(title: str) -> float:
    t = title.lower()
    if any(x in t for x in ("senior ai engineer", "lead ai engineer", "staff machine learning")):
        return 1.00
    if any(x in t for x in ("senior machine learning", "senior nlp", "senior applied scientist")):
        return 0.95
    if "search" in t and "engineer" in t:
        return 0.92
    if "recommendation" in t and "engineer" in t:
        return 0.90
    if "machine learning engineer" in t or "applied ml engineer" in t:
        return 0.86
    if t == "ai engineer":
        return 0.84
    if "senior software engineer (ml)" in t:
        return 0.78
    if t == "ml engineer":
        return 0.68
    if "data scientist" in t:
        return 0.58
    if "ai research engineer" in t:
        return 0.45
    if "nlp engineer" in t:
        return 0.62
    if "junior ml engineer" in t:
        return 0.40
    if "ai specialist" in t:
        return 0.35
    if "computer vision" in t:
        return 0.22
    if any(x in t for x in ("software engineer", "data engineer", "backend engineer")):
        return 0.18
    return 0.02


def experience_score(years: float) -> float:
    if 5.0 <= years <= 9.0:
        return 1.0
    if 4.0 <= years < 5.0:
        return 0.78 + (years - 4.0) * 0.18
    if 9.0 < years <= 10.5:
        return 0.92 - (years - 9.0) * 0.12
    if 3.0 <= years < 4.0:
        return 0.55 + (years - 3.0) * 0.18
    if 10.5 < years <= 12.0:
        return 0.62 - (years - 10.5) * 0.12
    return clamp(0.30 - abs(years - 7.0) * 0.025, 0.05, 0.45)


def location_score(profile: dict[str, Any], signals: dict[str, Any]) -> float:
    location = profile.get("location", "").lower()
    country = profile.get("country", "")
    base = 0.20
    if country == "India":
        base = 0.50
        if "pune" in location or "noida" in location:
            base = 0.95
        elif any(city in location for city in TIER1_CITY_HINTS):
            base = 0.78
    elif signals.get("willing_to_relocate"):
        base = 0.48
    if signals.get("willing_to_relocate"):
        base += 0.10
    if signals.get("preferred_work_mode") in {"hybrid", "flexible"}:
        base += 0.05
    return clamp(base)


def company_score(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    profile = candidate["profile"]
    histories = candidate["career_history"]
    companies = [h.get("company", "") for h in histories]
    industries = [h.get("industry", "") for h in histories]
    current_company = profile.get("current_company", "")
    current_industry = profile.get("current_industry", "")
    score = 0.35
    notes: list[str] = []

    if current_company in PRODUCT_COMPANIES:
        score += 0.28
        notes.append(f"product company ({current_company})")
    if current_industry in PRODUCT_INDUSTRIES:
        score += 0.18
        notes.append(f"{current_industry} domain")
    if any(c in PRODUCT_COMPANIES for c in companies):
        score += 0.12
    if any(i in PRODUCT_INDUSTRIES for i in industries):
        score += 0.08

    all_service = bool(companies) and all(c in SERVICE_COMPANIES for c in companies)
    mostly_service = sum(c in SERVICE_COMPANIES for c in companies) >= max(2, len(companies) - 1)
    if all_service:
        score -= 0.45
        notes.append("services-only career")
    elif mostly_service:
        score -= 0.20
        notes.append("services-heavy career")
    if current_industry in {"IT Services", "Consulting"}:
        score -= 0.08

    return clamp(score), notes[:2]


def education_score(candidate: dict[str, Any]) -> float:
    schools = candidate.get("education", [])
    if not schools:
        return 0.35
    tier_best = min((e.get("tier", "unknown") for e in schools), default="unknown")
    tier_map = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.50, "tier_4": 0.32, "unknown": 0.40}
    score = max(tier_map.get(e.get("tier", "unknown"), 0.40) for e in schools)
    ai_fields = ("computer", "data", "artificial intelligence", "statistics", "mathematics", "information")
    if any(any(f in e.get("field_of_study", "").lower() for f in ai_fields) for e in schools):
        score += 0.10
    return clamp(score)


def behavior_score(signals: dict[str, Any]) -> tuple[float, list[str]]:
    concerns: list[str] = []
    last_active = parse_date(signals.get("last_active_date"))
    days_since_active = 999
    if last_active:
        days_since_active = max(0, (EVAL_DATE - last_active).days)
    recency = clamp(math.exp(-days_since_active / 75.0))
    if days_since_active > 120:
        concerns.append(f"inactive {days_since_active}d")

    response_rate = clamp(float(signals.get("recruiter_response_rate", 0.0)))
    if response_rate < 0.25:
        concerns.append(f"low response rate {response_rate:.2f}")

    response_hours = float(signals.get("avg_response_time_hours", 999.0))
    response_speed = clamp(1.0 - response_hours / 240.0)
    if response_hours > 168:
        concerns.append(f"slow replies {response_hours:.0f}h")

    notice_days = int(signals.get("notice_period_days", 180))
    if notice_days <= 30:
        notice = 1.0
    elif notice_days <= 45:
        notice = 0.82
    elif notice_days <= 60:
        notice = 0.68
    elif notice_days <= 90:
        notice = 0.45
    elif notice_days <= 120:
        notice = 0.25
    else:
        notice = 0.06
    if notice_days > 90:
        concerns.append(f"{notice_days}d notice")

    completeness = clamp(float(signals.get("profile_completeness_score", 0.0)) / 100.0)
    github_raw = float(signals.get("github_activity_score", -1))
    github = 0.20 if github_raw < 0 else clamp(github_raw / 100.0)
    saved = clamp(math.log1p(float(signals.get("saved_by_recruiters_30d", 0))) / math.log(12))
    search = clamp(math.log1p(float(signals.get("search_appearance_30d", 0))) / math.log(350))
    interview = clamp(float(signals.get("interview_completion_rate", 0.0)))
    offer_raw = float(signals.get("offer_acceptance_rate", -1.0))
    offer = 0.45 if offer_raw < 0 else clamp(offer_raw)
    verified = (
        0.34 * bool(signals.get("verified_email"))
        + 0.33 * bool(signals.get("verified_phone"))
        + 0.33 * bool(signals.get("linkedin_connected"))
    )
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.35
    if not signals.get("open_to_work_flag"):
        concerns.append("not marked open to work")

    score = (
        0.22 * recency
        + 0.20 * response_rate
        + 0.11 * open_to_work
        + 0.10 * response_speed
        + 0.12 * notice
        + 0.06 * completeness
        + 0.06 * github
        + 0.05 * ((saved + search) / 2.0)
        + 0.05 * ((interview + offer) / 2.0)
        + 0.03 * verified
    )
    return clamp(score), concerns[:4]


def skill_score(candidate: dict[str, Any]) -> tuple[float, list[str], float]:
    signals = candidate["redrob_signals"]
    assessments = signals.get("skill_assessment_scores", {}) or {}
    raw = 0.0
    top: list[tuple[float, str]] = []
    trap = 0.0
    expert_tiny = 0
    advanced_tiny = 0

    for skill in candidate.get("skills", []):
        name = skill.get("name", "")
        weight = SKILL_WEIGHTS.get(name, 0.0)
        prof = PROFICIENCY_WEIGHT.get(skill.get("proficiency", "beginner"), 0.35)
        months = int(skill.get("duration_months", 0) or 0)
        endorsements = int(skill.get("endorsements", 0) or 0)
        if skill.get("proficiency") == "expert" and months <= 2:
            expert_tiny += 1
        if skill.get("proficiency") in {"advanced", "expert"} and months <= 2:
            advanced_tiny += 1
        if weight <= 0:
            continue
        dur = duration_factor(months)
        endorsement_bonus = clamp(math.log1p(endorsements) / math.log(75), 0.0, 1.0)
        assessment = float(assessments.get(name, 55.0))
        assessment_bonus = clamp(assessment / 100.0, 0.35, 1.05)
        value = weight * prof * (0.75 + 0.25 * dur) * (0.92 + 0.16 * endorsement_bonus) * (
            0.88 + 0.16 * assessment_bonus
        )
        raw += value
        top.append((value, name))

    if expert_tiny >= 4:
        trap += 0.16
    if advanced_tiny >= 8:
        trap += 0.12

    top.sort(reverse=True)
    top_names = []
    for _, name in top:
        if name not in top_names:
            top_names.append(name)
        if len(top_names) == 4:
            break
    return clamp(raw / 13.5), top_names, trap


def consistency_penalty(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    profile = candidate["profile"]
    histories = candidate.get("career_history", [])
    years = float(profile.get("years_of_experience", 0.0))
    concerns: list[str] = []
    penalty = 0.0

    total_months = sum(int(h.get("duration_months", 0) or 0) for h in histories)
    total_years = total_months / 12.0
    if total_years and abs(total_years - years) > 1.35:
        penalty += clamp(abs(total_years - years) / 8.0, 0.10, 0.32)
        concerns.append("experience total mismatch")

    summary = profile.get("summary", "")
    match = re.search(r"(\d+(?:\.\d+)?)\+?\s+years?", summary.lower())
    if match:
        summary_years = float(match.group(1))
        if abs(summary_years - years) > 1.0:
            penalty += clamp(abs(summary_years - years) / 10.0, 0.08, 0.22)
            concerns.append("summary years mismatch")

    title = profile.get("current_title", "").lower()
    if any(word in title for word in ("senior", "lead", "staff")) and years < 4.0:
        penalty += 0.22
        concerns.append("senior title with low stated experience")

    for h in histories:
        company = h.get("company", "")
        start = parse_date(h.get("start_date"))
        founded = FOUNDED_YEAR.get(company)
        if founded and start and start.year < founded:
            penalty += 0.42
            concerns.append(f"{company} date inconsistency")
            break
        if parse_date(h.get("start_date")) and parse_date(h.get("end_date")):
            if parse_date(h.get("end_date")) < parse_date(h.get("start_date")):
                penalty += 0.20
                concerns.append("role date order issue")

    return clamp(penalty, 0.0, 0.65), concerns[:3]


def availability_penalty(signals: dict[str, Any]) -> float:
    penalty = 0.0
    last_active = parse_date(signals.get("last_active_date"))
    if last_active:
        days_since_active = max(0, (EVAL_DATE - last_active).days)
        if days_since_active > 180:
            penalty += 0.18
        elif days_since_active > 120:
            penalty += 0.08

    response_rate = float(signals.get("recruiter_response_rate", 0.0))
    if response_rate < 0.10:
        penalty += 0.20
    elif response_rate < 0.20:
        penalty += 0.09

    if not signals.get("open_to_work_flag") and response_rate < 0.30:
        penalty += 0.06
    return penalty


def text_penalty(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    text = " ".join(
        [
            candidate["profile"].get("headline", ""),
            candidate["profile"].get("summary", ""),
            " ".join(h.get("description", "") for h in candidate.get("career_history", [])),
        ]
    ).lower()
    total = 0.0
    concerns: list[str] = []
    for phrase, weight, label in NEGATIVE_TEXT_PATTERNS:
        if phrase in text:
            total += weight
            if label not in concerns:
                concerns.append(label)
    return clamp(total, 0.0, 0.55), concerns[:3]


def evidence_score(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    profile = candidate["profile"]
    summary_raw, summary_hits = phrase_score(profile.get("summary", ""), SUMMARY_PATTERNS, 22.0)
    career_total = 0.0
    career_hits: list[str] = []

    for role in candidate.get("career_history", []):
        role_text = " ".join([role.get("title", ""), role.get("description", "")])
        role_raw, role_hits = phrase_score(role_text, ROLE_PATTERNS, 14.0)
        if role.get("is_current"):
            role_raw *= 1.08
        role_raw *= duration_factor(int(role.get("duration_months", 0) or 0))
        career_total += role_raw
        for hit in role_hits:
            if hit not in career_hits:
                career_hits.append(hit)

    total = min(summary_raw + min(career_total, 34.0), 48.0)
    labels = []
    for label in career_hits + summary_hits:
        if label not in labels:
            labels.append(label)
    return clamp(total / 42.0), labels[:8]


def score_candidate(candidate: dict[str, Any]) -> RankedCandidate:
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    candidate_id = candidate["candidate_id"]

    evidence, evidence_hits = evidence_score(candidate)
    skills, top_skills, skill_trap = skill_score(candidate)
    title = title_score(profile.get("current_title", ""))
    experience = experience_score(float(profile.get("years_of_experience", 0.0)))
    location = location_score(profile, signals)
    company, company_notes = company_score(candidate)
    education = education_score(candidate)
    behavior, behavior_concerns = behavior_score(signals)
    consistency, consistency_concerns = consistency_penalty(candidate)
    text_neg, text_concerns = text_penalty(candidate)
    unavailable = availability_penalty(signals)

    core = (
        0.42 * evidence
        + 0.16 * skills
        + 0.13 * title
        + 0.09 * experience
        + 0.08 * company
        + 0.04 * location
        + 0.03 * education
    )
    behavior_multiplier = 0.78 + 0.44 * behavior
    raw = core * behavior_multiplier - consistency - text_neg - skill_trap - unavailable

    concerns = []
    for concern in behavior_concerns + consistency_concerns + text_concerns:
        if concern not in concerns:
            concerns.append(concern)
    for note in company_notes:
        if "services" in note and note not in concerns:
            concerns.append(note)

    components = {
        "evidence": evidence,
        "skills": skills,
        "title": title,
        "experience": experience,
        "company": company,
        "location": location,
        "education": education,
        "behavior": behavior,
        "penalty": clamp(consistency + text_neg + skill_trap + unavailable),
    }

    return RankedCandidate(
        candidate_id=candidate_id,
        raw_score=raw,
        candidate=candidate,
        components=components,
        evidence=evidence_hits,
        concerns=concerns[:5],
        top_skills=top_skills,
    )


def normalize_scores(rows: list[RankedCandidate]) -> None:
    top = rows[:100]
    if not top:
        return
    max_score = max(r.raw_score for r in top)
    min_score = min(r.raw_score for r in top)
    span = max(max_score - min_score, 1e-9)
    for i, row in enumerate(top, start=1):
        row.rank = i
        normalized = 0.55 + 0.44 * ((row.raw_score - min_score) / span)
        row.display_score = max(0.200000, min(0.999000, normalized - i * 0.000001))
        row.reasoning = build_reasoning(row)


def build_reasoning(row: RankedCandidate) -> str:
    c = row.candidate
    p = c["profile"]
    s = c["redrob_signals"]
    title = p.get("current_title", "Candidate")
    years = float(p.get("years_of_experience", 0.0))
    location = p.get("location", "unknown location")
    generic = {"senior AI engineering profile", "ML engineer profile", "production ML features"}
    specific_evidence = [label for label in row.evidence if label not in generic]
    evidence_labels = (specific_evidence or row.evidence)[:2]
    evidence = "; ".join(evidence_labels) if evidence_labels else "applied ML evidence"
    skills = ", ".join(row.top_skills[:3]) if row.top_skills else "limited explicit core-skill signal"
    availability = (
        f"active {s.get('last_active_date')}, response {float(s.get('recruiter_response_rate', 0.0)):.2f}, "
        f"notice {int(s.get('notice_period_days', 0))}d"
    )
    concern = ""
    if row.concerns:
        concern = f" Concern: {row.concerns[0]}."
    return (
        f"{title} with {years:.1f} yrs in {location}; strongest evidence is {evidence}. "
        f"Core skills include {skills}; {availability}.{concern}"
    )


def read_candidates(path: Path) -> list[RankedCandidate]:
    ranked: list[RankedCandidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ranked.append(score_candidate(json.loads(line)))
    ranked.sort(key=lambda r: (-r.raw_score, r.candidate_id))
    normalize_scores(ranked)
    return ranked


def write_submission(rows: list[RankedCandidate], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for row in rows[:100]:
            writer.writerow([row.candidate_id, row.rank, f"{row.display_score:.6f}", row.reasoning])


def dashboard_payload(rows: list[RankedCandidate]) -> dict[str, Any]:
    shortlist = []
    for row in rows[:100]:
        p = row.candidate["profile"]
        s = row.candidate["redrob_signals"]
        shortlist.append(
            {
                "rank": row.rank,
                "candidate_id": row.candidate_id,
                "score": round(row.display_score, 6),
                "raw_score": round(row.raw_score, 6),
                "name": p.get("anonymized_name"),
                "title": p.get("current_title"),
                "company": p.get("current_company"),
                "industry": p.get("current_industry"),
                "location": p.get("location"),
                "country": p.get("country"),
                "years": p.get("years_of_experience"),
                "summary": p.get("summary"),
                "skills": row.top_skills,
                "evidence": row.evidence,
                "concerns": row.concerns,
                "components": {k: round(v, 4) for k, v in row.components.items()},
                "signals": {
                    "last_active_date": s.get("last_active_date"),
                    "open_to_work_flag": s.get("open_to_work_flag"),
                    "recruiter_response_rate": s.get("recruiter_response_rate"),
                    "avg_response_time_hours": s.get("avg_response_time_hours"),
                    "notice_period_days": s.get("notice_period_days"),
                    "github_activity_score": s.get("github_activity_score"),
                    "preferred_work_mode": s.get("preferred_work_mode"),
                    "willing_to_relocate": s.get("willing_to_relocate"),
                },
                "reasoning": row.reasoning,
            }
        )
    top10 = shortlist[:10]
    metrics = {
        "count": len(shortlist),
        "top_score": shortlist[0]["score"] if shortlist else 0,
        "median_score": round(shortlist[len(shortlist) // 2]["score"], 4) if shortlist else 0,
        "top10_response": round(
            sum(float(c["signals"]["recruiter_response_rate"]) for c in top10) / max(1, len(top10)), 3
        ),
        "india_share": round(sum(c["country"] == "India" for c in shortlist) / max(1, len(shortlist)), 2),
        "open_to_work_share": round(
            sum(bool(c["signals"]["open_to_work_flag"]) for c in shortlist) / max(1, len(shortlist)), 2
        ),
    }
    return {"metrics": metrics, "candidates": shortlist}


def write_json(rows: list[RankedCandidate], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dashboard_payload(rows), handle, indent=2)


def write_dashboard(rows: list[RankedCandidate], path: Path) -> None:
    payload = dashboard_payload(rows)
    data = json.dumps(payload)
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Redrob Senior AI Engineer Shortlist</title>
  <style>
    :root {{
      --ink: #172033;
      --muted: #607086;
      --line: #d8dee8;
      --paper: #f7f8fb;
      --white: #ffffff;
      --teal: #087f7a;
      --teal-soft: #d9f3ef;
      --blue: #2456a6;
      --blue-soft: #dfeaff;
      --amber: #a65f00;
      --amber-soft: #fff1d7;
      --rose: #a13d4d;
      --rose-soft: #ffe4e8;
      --green: #377a2b;
      --green-soft: #e5f4df;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
    }}
    header {{
      background: linear-gradient(135deg, #ffffff 0%, #edf5ff 54%, #f6efe4 100%);
      border-bottom: 1px solid var(--line);
      padding: 28px clamp(18px, 4vw, 52px) 22px;
    }}
    .title-row {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 20px;
      align-items: end;
      max-width: 1440px;
      margin: 0 auto;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(28px, 4vw, 48px);
      line-height: 1.04;
      letter-spacing: 0;
    }}
    .subtitle {{
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 840px;
      font-size: 16px;
      line-height: 1.55;
    }}
    .status-pill {{
      border: 1px solid rgba(8, 127, 122, .25);
      background: var(--teal-soft);
      color: #07524f;
      padding: 9px 12px;
      border-radius: 8px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .metrics {{
      max-width: 1440px;
      margin: 22px auto 0;
      display: grid;
      grid-template-columns: repeat(5, minmax(140px, 1fr));
      gap: 12px;
    }}
    .metric {{
      background: rgba(255,255,255,.78);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: .06em;
    }}
    .metric strong {{
      display: block;
      margin-top: 6px;
      font-size: 24px;
      letter-spacing: 0;
    }}
    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 22px clamp(18px, 4vw, 52px) 44px;
    }}
    .toolbar {{
      display: grid;
      grid-template-columns: minmax(220px, 1fr) 190px 190px 190px;
      gap: 10px;
      align-items: center;
      margin-bottom: 16px;
    }}
    input, select {{
      width: 100%;
      min-height: 42px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--white);
      color: var(--ink);
      padding: 0 12px;
      font: inherit;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 14px;
    }}
    .candidate {{
      background: var(--white);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      min-height: 330px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      box-shadow: 0 10px 30px rgba(23, 32, 51, .05);
    }}
    .candidate.hidden {{ display: none; }}
    .candidate-top {{
      display: grid;
      grid-template-columns: auto 1fr auto;
      gap: 12px;
      align-items: start;
    }}
    .rank {{
      width: 42px;
      height: 42px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      background: var(--ink);
      color: white;
      font-weight: 800;
    }}
    h2 {{
      margin: 0;
      font-size: 17px;
      line-height: 1.25;
      letter-spacing: 0;
    }}
    .meta {{
      color: var(--muted);
      margin-top: 4px;
      font-size: 13px;
      line-height: 1.35;
    }}
    .score {{
      text-align: right;
      font-weight: 800;
      color: var(--teal);
      font-size: 20px;
    }}
    .score span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: .05em;
    }}
    .chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .chip {{
      border-radius: 8px;
      padding: 5px 8px;
      font-size: 12px;
      font-weight: 700;
      color: #123;
      background: var(--blue-soft);
      border: 1px solid rgba(36, 86, 166, .18);
    }}
    .chip.skill {{ background: var(--teal-soft); border-color: rgba(8,127,122,.18); }}
    .chip.concern {{ background: var(--rose-soft); border-color: rgba(161,61,77,.18); }}
    .signals {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }}
    .signal {{
      background: #f5f7fb;
      border: 1px solid #e8edf5;
      border-radius: 8px;
      padding: 8px;
      min-height: 58px;
    }}
    .signal span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: .05em;
      font-weight: 700;
    }}
    .signal strong {{
      display: block;
      margin-top: 4px;
      font-size: 14px;
    }}
    .bars {{
      display: grid;
      gap: 7px;
      margin-top: auto;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 86px 1fr 38px;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }}
    .bar {{
      height: 8px;
      background: #e8edf5;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar > i {{
      display: block;
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--teal), var(--blue));
    }}
    .reasoning {{
      color: #2f3b4f;
      line-height: 1.48;
      font-size: 13px;
      border-top: 1px solid var(--line);
      padding-top: 12px;
    }}
    .empty {{
      display: none;
      border: 1px dashed var(--line);
      background: var(--white);
      border-radius: 8px;
      padding: 30px;
      text-align: center;
      color: var(--muted);
    }}
    .empty.visible {{ display: block; }}
    @media (max-width: 980px) {{
      .title-row, .toolbar {{ grid-template-columns: 1fr; }}
      .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 520px) {{
      header, main {{ padding-left: 14px; padding-right: 14px; }}
      .metrics, .grid, .signals {{ grid-template-columns: 1fr; }}
      .candidate {{ min-height: 0; }}
      .candidate-top {{ grid-template-columns: auto 1fr; }}
      .score {{ grid-column: 1 / -1; text-align: left; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="title-row">
      <div>
        <h1>Redrob Senior AI Engineer Shortlist</h1>
        <p class="subtitle">Top candidates ranked for production search, retrieval, ranking, evaluation rigor, product-company fit, and real availability signals.</p>
      </div>
      <div class="status-pill">CPU-only ranker</div>
    </div>
    <section class="metrics" id="metrics"></section>
  </header>
  <main>
    <section class="toolbar">
      <input id="search" type="search" placeholder="Search candidates, skills, evidence, locations">
      <select id="band">
        <option value="all">All ranks</option>
        <option value="top10">Top 10</option>
        <option value="top25">Top 25</option>
        <option value="top50">Top 50</option>
      </select>
      <select id="availability">
        <option value="all">All availability</option>
        <option value="open">Open to work</option>
        <option value="fast">Notice <= 30 days</option>
        <option value="responsive">Response >= 0.70</option>
      </select>
      <select id="location">
        <option value="all">All locations</option>
        <option value="preferred">Pune / Noida</option>
        <option value="tier1">Tier-1 India</option>
        <option value="india">India</option>
      </select>
    </section>
    <section class="grid" id="grid"></section>
    <section class="empty" id="empty">No candidates match the current filters.</section>
  </main>
  <script>
    const DATA = {data};
    const metricLabels = [
      ["Shortlist", DATA.metrics.count],
      ["Top Score", DATA.metrics.top_score.toFixed(3)],
      ["Median Score", DATA.metrics.median_score.toFixed(3)],
      ["Top-10 Response", DATA.metrics.top10_response.toFixed(2)],
      ["Open To Work", Math.round(DATA.metrics.open_to_work_share * 100) + "%"],
    ];
    document.getElementById("metrics").innerHTML = metricLabels.map(([k, v]) =>
      `<article class="metric"><span>${{k}}</span><strong>${{v}}</strong></article>`
    ).join("");

    const componentLabels = ["evidence", "skills", "behavior", "company"];
    const grid = document.getElementById("grid");
    function chipList(items, cls = "") {{
      return (items || []).slice(0, 4).map(item => `<span class="chip ${{cls}}">${{escapeHtml(item)}}</span>`).join("");
    }}
    function escapeHtml(value) {{
      return String(value ?? "").replace(/[&<>"']/g, ch => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#039;"}}[ch]));
    }}
    function pct(value) {{ return Math.round((Number(value) || 0) * 100); }}
    function render() {{
      grid.innerHTML = DATA.candidates.map(c => {{
        const bars = componentLabels.map(name => `
          <div class="bar-row"><span>${{name}}</span><div class="bar"><i style="width:${{pct(c.components[name])}}%"></i></div><b>${{pct(c.components[name])}}</b></div>
        `).join("");
        const textBlob = [
          c.candidate_id, c.name, c.title, c.company, c.industry, c.location, c.country,
          (c.skills || []).join(" "), (c.evidence || []).join(" "), (c.concerns || []).join(" "), c.reasoning
        ].join(" ").toLowerCase();
        return `
          <article class="candidate" data-rank="${{c.rank}}" data-open="${{c.signals.open_to_work_flag}}" data-notice="${{c.signals.notice_period_days}}" data-response="${{c.signals.recruiter_response_rate}}" data-location="${{escapeHtml((c.location || '').toLowerCase())}}" data-country="${{escapeHtml(c.country || '')}}" data-text="${{escapeHtml(textBlob)}}">
            <div class="candidate-top">
              <div class="rank">${{c.rank}}</div>
              <div>
                <h2>${{escapeHtml(c.name)}} <span class="meta">(${{escapeHtml(c.candidate_id)}})</span></h2>
                <div class="meta">${{escapeHtml(c.title)}} at ${{escapeHtml(c.company)}} | ${{Number(c.years).toFixed(1)}} yrs | ${{escapeHtml(c.location)}}</div>
              </div>
              <div class="score"><span>Score</span>${{Number(c.score).toFixed(3)}}</div>
            </div>
            <div class="chips">${{chipList(c.evidence)}}${{chipList(c.skills, "skill")}}${{chipList(c.concerns, "concern")}}</div>
            <div class="signals">
              <div class="signal"><span>Active</span><strong>${{escapeHtml(c.signals.last_active_date)}}</strong></div>
              <div class="signal"><span>Response</span><strong>${{Number(c.signals.recruiter_response_rate).toFixed(2)}}</strong></div>
              <div class="signal"><span>Notice</span><strong>${{c.signals.notice_period_days}} days</strong></div>
            </div>
            <div class="bars">${{bars}}</div>
            <div class="reasoning">${{escapeHtml(c.reasoning)}}</div>
          </article>
        `;
      }}).join("");
      applyFilters();
    }}
    function applyFilters() {{
      const query = document.getElementById("search").value.trim().toLowerCase();
      const band = document.getElementById("band").value;
      const availability = document.getElementById("availability").value;
      const location = document.getElementById("location").value;
      let visible = 0;
      document.querySelectorAll(".candidate").forEach(card => {{
        const rank = Number(card.dataset.rank);
        const notice = Number(card.dataset.notice);
        const response = Number(card.dataset.response);
        const loc = card.dataset.location || "";
        const country = card.dataset.country || "";
        let ok = true;
        if (query && !card.dataset.text.includes(query)) ok = false;
        if (band === "top10" && rank > 10) ok = false;
        if (band === "top25" && rank > 25) ok = false;
        if (band === "top50" && rank > 50) ok = false;
        if (availability === "open" && card.dataset.open !== "true") ok = false;
        if (availability === "fast" && notice > 30) ok = false;
        if (availability === "responsive" && response < 0.70) ok = false;
        if (location === "preferred" && !(loc.includes("pune") || loc.includes("noida"))) ok = false;
        if (location === "tier1" && !["pune","noida","hyderabad","mumbai","delhi","gurgaon","bangalore"].some(city => loc.includes(city))) ok = false;
        if (location === "india" && country !== "India") ok = false;
        card.classList.toggle("hidden", !ok);
        if (ok) visible += 1;
      }});
      document.getElementById("empty").classList.toggle("visible", visible === 0);
    }}
    ["search", "band", "availability", "location"].forEach(id => {{
      document.getElementById(id).addEventListener("input", applyFilters);
      document.getElementById(id).addEventListener("change", applyFilters);
    }});
    render();
  </script>
</body>
</html>
"""
    path.write_text(page, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the Senior AI Engineer JD.")
    parser.add_argument("--candidates", default="candidates.jsonl", type=Path, help="Path to candidates.jsonl")
    parser.add_argument("--out", default="team_interrecruit.csv", type=Path, help="Submission CSV path")
    parser.add_argument("--json-out", default="shortlist.json", type=Path, help="Dashboard data JSON path")
    parser.add_argument("--dashboard-out", default="dashboard.html", type=Path, help="Static dashboard HTML path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_candidates(args.candidates)
    write_submission(rows, args.out)
    write_json(rows, args.json_out)
    write_dashboard(rows, args.dashboard_out)
    print(f"Ranked {len(rows)} candidates.")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.json_out}")
    print(f"Wrote {args.dashboard_out}")


if __name__ == "__main__":
    main()
