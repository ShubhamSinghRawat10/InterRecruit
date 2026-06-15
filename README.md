# InterRecruit Redrob Ranker

CPU-only ranking solution for the Redrob Intelligent Candidate Discovery challenge. It produces a valid top-100 submission CSV for the Senior AI Engineer JD and a self-contained shortlist dashboard.

## Reproduce

Place the official `candidates.jsonl` file in the repo root, then run:

```bash
python rank.py --candidates ./candidates.jsonl --out ./team_interrecruit.csv
python validate_submission.py ./team_interrecruit.csv
```

The full 100,000-candidate run completed locally in about 25-33 seconds on CPU. No network calls, hosted LLMs, GPUs, or precomputed embeddings are required.

## Demo

Run the Streamlit demo on the included sample candidates:

```bash
streamlit run app.py
```

The demo also accepts a small uploaded `.json` or `.jsonl` candidate sample and returns a ranked CSV.

## Outputs

- `team_interrecruit.csv` - final valid top-100 CSV with grounded reasoning.
- `shortlist.json` - scored shortlist data with component scores and signals.
- `dashboard.html` - self-contained recruiter dashboard for inspecting the shortlist.

## Methodology

The ranker is a transparent feature scorer tuned to the JD's actual intent rather than keyword volume.

Core scoring components:

- Career evidence: production ranking, retrieval, semantic search, recommendation systems, evaluation frameworks, index refresh, embedding drift, recruiter-facing search, and behavioral reranking.
- Skill support: Python, information retrieval, learning-to-rank, embeddings, vector search, BM25, FAISS, vector databases, NLP, recommendation systems, MLOps, and fine-tuning.
- Role fit: senior/lead/staff ML, AI, NLP, search, recommendation, and applied ML titles.
- Product fit: product-company and product-domain experience is rewarded; services-only careers are penalized.
- Availability: recency, recruiter response rate, response time, open-to-work flag, notice period, GitHub activity, saved/search activity, and verification signals.
- Honeypot resistance: penalties for inconsistent years of experience, impossible startup dates, senior titles with low stated experience, and suspicious skill-duration patterns.

The final score is a weighted core fit multiplied by behavioral availability, minus consistency and trap penalties. The reasoning column is generated directly from candidate facts used by the scorer.

## Dashboard

Open `dashboard.html` in a browser to review the shortlist with filters for rank band, availability, location, search text, evidence chips, signal cards, and component bars.
