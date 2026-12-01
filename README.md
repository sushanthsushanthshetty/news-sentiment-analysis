# news-sentiment-analysis

## Problem Statement

Readers, analysts, and researchers have no simple way to see whether news tone about key topics is getting better or worse over time. This project collects live headlines, scores their sentiment with an AI model, and shows which topics, sources, and terms drive the change.

## Research Goal

To track how news sentiment across major categories (technology & AI, economy & markets, climate & environment, health, politics & policy) evolves day by day and identify which topics, sources, and keywords drive shifts in tone.

## Who Uses the Output

- **Readers** who want a quick sense of whether coverage on a topic is trending positive or negative
- **Analysts and researchers** who need data on media tone by topic and source
- **Editors and communications teams** monitoring how their sector is being covered

## Data Used

- **Source:** Public Google News RSS search feeds (no API key required)
- **Queries (5 categories):**
  1. Technology & AI: "artificial intelligence technology news"
  2. Economy & Markets: "stock market economy news"
  3. Climate & Environment: "climate change environment news"
  4. Health: "public health news"
  5. Politics & Policy: "government policy news"
- **Stored fields:** title, source, category, query, link, published_at, fetched_at, sentiment_engine, sentiment_score, sentiment_label
- **Notes:** News sites' terms of service apply. The app stores only headlines and links — no full article text.

## Sentiment

- **Primary engine:** `cardiffnlp/twitter-roberta-base-sentiment-latest` via `transformers` (optional install)
- **Fallback engine:** VADER (`vaderSentiment`) — always works without extra dependencies
- Score ranges from -1 (negative) to +1 (positive)

## Setup

```bash
python -m venv .venv
# Activate the virtual environment
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Optional: to use the transformer sentiment model instead of VADER:
```bash
pip install transformers torch
```

## Run

```bash
python fetch.py              # fetch live headlines and write data/news.csv
streamlit run app.py         # launch the Streamlit app
```

## Offline Option

```bash
python fetch.py --demo       # add demo rows from synthetic headlines
python fetch.py --demo 7     # backfill 7 days of synthetic rows
```

## Limitations

- Sentiment scores are estimates; headlines are short and context is limited
- Sarcasm and nuanced tone are often missed by automated models
- Google News may return a limited number of items per query
- Demo data is synthetic and not real news

## The 5 Analyses

1. **Sentiment Trend:** How is the tone of news changing day by day?
2. **Topic Comparison:** Which topics receive the most negative coverage?
3. **Coverage Spikes:** When did news volume surge above normal?
4. **Rising Keywords:** Which terms appear more in the last 3 days than in the 3 days before?
5. **Source Comparison:** Which news sources are the most positive or negative, and how much do they publish?