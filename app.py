import csv
import io
import json
from pathlib import Path

import streamlit as st

from rank import normalize_scores, score_candidate


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "sample_candidates.json"


def load_sample_candidates():
    with SAMPLE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_uploaded_candidates(uploaded_file):
    raw = uploaded_file.read().decode("utf-8")
    if uploaded_file.name.lower().endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return parsed
    raise ValueError("Upload a JSON array or JSONL file.")


def rank_candidates(candidates):
    rows = [score_candidate(candidate) for candidate in candidates]
    rows.sort(key=lambda row: (-row.raw_score, row.candidate_id))
    normalize_scores(rows)
    return rows[:100]


def rows_for_table(ranked_rows):
    table = []
    for row in ranked_rows:
        profile = row.candidate["profile"]
        signals = row.candidate["redrob_signals"]
        table.append(
            {
                "rank": row.rank,
                "candidate_id": row.candidate_id,
                "score": f"{row.display_score:.6f}",
                "title": profile["current_title"],
                "location": profile["location"],
                "experience": profile["years_of_experience"],
                "response_rate": signals["recruiter_response_rate"],
                "notice_days": signals["notice_period_days"],
                "reasoning": row.reasoning,
            }
        )
    return table


def csv_bytes(ranked_rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for row in ranked_rows:
        writer.writerow([row.candidate_id, row.rank, f"{row.display_score:.6f}", row.reasoning])
    return buffer.getvalue().encode("utf-8")


st.set_page_config(page_title="InterRecruit Ranker", layout="wide")

st.title("InterRecruit Candidate Ranker")
st.caption("CPU-only Senior AI Engineer ranking demo using transparent profile, skill, and Redrob signal scoring.")

uploaded = st.file_uploader("Upload a small JSON or JSONL candidate sample", type=["json", "jsonl"])

try:
    candidates = parse_uploaded_candidates(uploaded) if uploaded else load_sample_candidates()
except Exception as exc:
    st.error(f"Could not read candidates: {exc}")
    st.stop()

if not candidates:
    st.warning("No candidates found.")
    st.stop()

ranked = rank_candidates(candidates)
table = rows_for_table(ranked)

top = ranked[0]
top_profile = top.candidate["profile"]
top_signals = top.candidate["redrob_signals"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Candidates ranked", len(candidates))
col2.metric("Shortlist shown", len(ranked))
col3.metric("Top score", f"{top.display_score:.3f}")
col4.metric("Top response", f"{top_signals['recruiter_response_rate']:.2f}")

st.subheader("Top recommendation")
st.write(
    f"**{top.candidate_id}** - {top_profile['current_title']} in {top_profile['location']} "
    f"with {top_profile['years_of_experience']} years of experience."
)
st.write(top.reasoning)

st.subheader("Ranked shortlist")
st.dataframe(table, use_container_width=True, hide_index=True)

st.download_button(
    "Download CSV",
    data=csv_bytes(ranked),
    file_name="interrecruit_demo_submission.csv",
    mime="text/csv",
)
