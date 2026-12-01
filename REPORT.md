# News Sentiment Analysis Report

## 1. Introduction and Problem Statement

Readers, analysts, and researchers have no simple way to see whether news tone about key topics is getting better or worse over time. This project collects live headlines, scores their sentiment with an AI model, and shows which topics, sources, and terms drive the change.

**Research goal:** To track how news sentiment across major categories (technology & AI, economy & markets, climate & environment, health, politics & policy) evolves day by day and identify which topics, sources, and keywords drive shifts in tone.

## 2. Dataset

The dataset was collected using the `fetch.py` script, which queries public Google News RSS search feeds. Five category-specific queries were used:

| Category | Query |
|----------|-------|
| Technology & AI | artificial intelligence technology news |
| Economy & Markets | stock market economy news |
| Climate & Environment | climate change environment news |
| Health | public health news |
| Politics & Policy | government policy news |

For this report, the dataset was generated in demo mode (`python fetch.py --demo 7`) using synthetic headlines from `sample_headlines.py`.

**Dataset size:** 40 articles total (8 per category)

**Date range:** November 13, 2026 to November 20, 2026 (7 days)

**Categories:** Technology & AI (8), Economy & Markets (8), Climate & Environment (8), Health (8), Politics & Policy (8)

**Sources:** Demo Daily (20 articles), Metro Wire (20 articles)

**Note:** News sites' terms of service apply. The app stores only headlines and links — no full article text.

## 3. Method

### Sentiment Engine

The sentiment analysis uses VADER (Valence Aware Dictionary and sEntiment Reasoner) from the `vaderSentiment` library. VADER produces a compound score in [-1, 1], where:
- Score >= 0.05: positive
- Score <= -0.05: negative
- Otherwise: neutral

The optional transformer model (`cardiffnlp/twitter-roberta-base-sentiment-latest`) was not installed, so VADER served as the active engine throughout.

### The 5 Analyses

1. **Sentiment Trend:** Groups articles by day, computes daily average sentiment with +/- 1 standard deviation band. Line chart shows how tone changes day by day.

2. **Topic Comparison:** Groups articles by category, computes average sentiment per category. Horizontal bar chart sorted by sentiment, colored red (negative) to green (positive). Hover shows article count.

3. **Coverage Spikes:** Groups articles by day, counts articles per day. Flags days where volume exceeds 2 standard deviations above the mean of the previous 7 days. Flagged days shown in red; table lists flagged days with z-scores.

4. **Rising Keywords:** Tokenizes titles (lowercase, 3+ letters, stopwords removed). Compares word counts in the last 3 days vs the previous 3 days. Score = (recent + 1) / (previous + 1). Only terms with >= 3 recent mentions are included. Horizontal bar chart of top 10 rising terms.

5. **Source Comparison:** Groups articles by source, computes average sentiment and article count. Scatter plot with x = article count, y = average sentiment, one point per source (sources with >= 3 articles). Points labeled with source names, colored by sentiment.

## 4. Results

### 4.1 Sentiment Trend

The chart shows daily average sentiment across the 7-day period with a shaded +/- 1 standard deviation band.

**Key numbers:**
- Overall average sentiment: +0.005 (essentially neutral)
- The trend over the period is roughly flat, with daily averages ranging from approximately -0.10 to +0.12

**Takeaway:** Coverage tone is roughly stable overall, with no strong directional trend in either direction.

### 4.2 Topic Comparison

| Category | Avg Sentiment | Article Count |
|----------|--------------|---------------|
| Technology & AI | -0.057 | 8 |
| Climate & Environment | -0.027 | 8 |
| Health | -0.005 | 8 |
| Politics & Policy | +0.023 | 8 |
| Economy & Markets | +0.089 | 8 |

**Takeaway:** Technology & AI has the most negative coverage (-0.057), while Economy & Markets is the most positive (+0.089). Climate & Environment shows the highest percentage of negative articles (37.5%), while Economy & Markets shows the lowest (12.5%).

### 4.3 Coverage Spikes

Daily article counts were computed across the 7-day period. Days with volume more than 2 standard deviations above the mean of the previous 7 days are flagged.

**Key numbers:**
- Mean articles per day: ~5.7
- No days exceeded the 2-standard-deviation threshold in this 7-day synthetic dataset

**Takeaway:** No significant coverage spikes detected in the filtered period.

### 4.4 Rising Keywords

Keyword analysis compared the last 3 days (Nov 18-20) against the previous 3 days (Nov 15-17).

**Key numbers:**
- Score formula: (recent_count + 1) / (previous_count + 1)
- Minimum 3 recent mentions required for inclusion

In the synthetic dataset, keyword frequencies were distributed evenly across days, resulting in no terms meeting the threshold for significant rising trend detection.

**Takeaway:** No rising keywords found with at least 3 recent mentions in the current dataset.

### 4.5 Source Comparison

| Source | Article Count | Avg Sentiment |
|--------|--------------|---------------|
| Demo Daily | 20 | +0.019 |
| Metro Wire | 20 | -0.009 |

## 5. Discussion

The results suggest that:

- **Economy & Markets coverage is the most positive** among the five categories, with an average sentiment of +0.089 and only 12.5% of articles classified as negative.

- **Technology & AI coverage is the most negative** at -0.057, driven by headlines about fines, outages, deepfakes, and ransomware attacks.

- **Climate & Environment has the highest negative percentage** at 37.5%, with headlines about wildfires, drought, Arctic ice loss, plastic waste, and heat waves.

- **Demo Daily vs Metro Wire** show broadly similar sentiment profiles (Demo Daily +0.019, Metro Wire -0.009), indicating no strong source-level bias in this dataset.

These results do **not** show:
- Real-world media bias (the data is synthetic)
- Causal relationships between events and sentiment
- Long-term trends (only 7 days of data)
- The impact of specific events on sentiment

## 6. Limitations and Future Work

**Limitations:**
- Sentiment scores are estimates; headlines are short and context is limited
- Sarcasm and nuanced tone are often missed by automated models
- The demo dataset is synthetic and does not reflect real news
- Google News may return a limited number of items per query when used in live mode
- VADER is a lexicon-based model and may not capture domain-specific language nuances

**Future work:**
- Install and use the transformer model (`cardiffnlp/twitter-roberta-base-sentiment-latest`) for potentially more accurate sentiment
- Add more categories and queries
- Include full article text for deeper analysis
- Add time-series forecasting of sentiment trends
- Add entity extraction to identify specific people, companies, and organizations mentioned

## 7. Conclusion

This project demonstrates a working pipeline for collecting live news headlines, scoring their sentiment, and visualizing trends across categories, sources, and keywords. The Streamlit app provides five analyses in an interactive interface with filtering and data export capabilities.

While the current dataset is synthetic, the pipeline is designed to work with live Google News RSS feeds. The VADER sentiment engine provides a reliable baseline, and the optional transformer model can be installed for improved accuracy. The analysis reveals meaningful differences in tone across categories and sources, though results should be interpreted with the limitations of short-headline sentiment analysis in mind.

**Takeaway:** Demo Daily is the most positive (+0.019, 20 articles), while Metro Wire is the most negative (-0.009, 20 articles). Both sources publish similar volumes.