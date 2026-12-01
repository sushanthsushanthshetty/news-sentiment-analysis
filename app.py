"""Streamlit app: news sentiment and trend analysis."""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CSV_PATH = "data/news.csv"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "but", "they", "have", "had", "what", "said",
    "each", "which", "their", "time", "if", "no", "more", "when", "your", "can",
    "about", "into", "over", "after", "also", "just", "than", "then",
    "some", "could", "other", "our", "out", "up", "one", "two", "new", "like",
}

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="News Sentiment Analysis",
    page_icon="📰",
    layout="wide",
)

st.markdown(
    """
    <style>
    .problem-box {
        background-color: #e8f4fd;
        border-left: 5px solid #1f77b4;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
    }
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .kpi-label {
        font-size: 0.9rem;
        color: #666666;
    }
    .takeaway {
        background-color: #f0f8ff;
        border: 1px solid #b0d4f0;
        border-radius: 0.5rem;
        padding: 0.75rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_data(file_mtime: float) -> pd.DataFrame:
    try:
        df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        return pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

    if df.empty:
        return df

    df["published_at_dt"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df["fetched_at_dt"] = pd.to_datetime(df["fetched_at"], utc=True, errors="coerce")
    df["sentiment_score_num"] = pd.to_numeric(df["sentiment_score"], errors="coerce")

    return df


def load_data() -> pd.DataFrame:
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    mtime = os.path.getmtime(CSV_PATH)
    return _load_data(mtime)


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------

def render_sidebar(df: pd.DataFrame) -> dict:
    st.sidebar.header("Filters")

    all_categories = sorted(df["category"].unique()) if not df.empty else []
    selected_categories = st.sidebar.multiselect(
        "Category",
        options=all_categories,
        default=all_categories,
    )

    if not df.empty and "published_at_dt" in df.columns:
        min_date = df["published_at_dt"].min().date()
        max_date = df["published_at_dt"].max().date()
    else:
        min_date = max_date = datetime.now().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    all_labels = sorted(df["sentiment_label"].unique()) if not df.empty else []
    selected_labels = st.sidebar.multiselect(
        "Sentiment label",
        options=all_labels,
        default=all_labels,
    )

    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    fetch_live_btn = col1.button("Fetch live news now", use_container_width=True)
    add_demo_btn = col2.button("Add demo rows", use_container_width=True)

    return {
        "categories": selected_categories,
        "date_range": date_range,
        "labels": selected_labels,
        "fetch_live": fetch_live_btn,
        "add_demo": add_demo_btn,
    }


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    if df.empty:
        return df

    result = df.copy()

    if filters["categories"]:
        result = result[result["category"].isin(filters["categories"])]

    if filters["date_range"] and len(filters["date_range"]) == 2:
        start, end = filters["date_range"]
        start_dt = pd.Timestamp(start, tz="UTC")
        end_dt = pd.Timestamp(end, tz="UTC") + timedelta(days=1)
        result = result[
            (result["published_at_dt"] >= start_dt) & (result["published_at_dt"] < end_dt)
        ]

    if filters["labels"]:
        result = result[result["sentiment_label"].isin(filters["labels"])]

    return result


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------

def render_kpis(df: pd.DataFrame) -> None:
    if df.empty:
        return

    total = len(df)
    avg_sentiment = df["sentiment_score_num"].mean()
    pct_negative = (df["sentiment_label"] == "negative").mean() * 100
    num_sources = df["source"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{total}</div>'
            f'<div class="kpi-label">Total Articles</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{avg_sentiment:+.2f}</div>'
            f'<div class="kpi-label">Avg Sentiment</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{pct_negative:.0f}%</div>'
            f'<div class="kpi-label">Negative</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{num_sources}</div>'
            f'<div class="kpi-label">Sources</div></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Analysis 1: Sentiment Trend
# ---------------------------------------------------------------------------

def analysis_sentiment_trend(df: pd.DataFrame) -> None:
    st.markdown("**How is the tone of news changing day by day?**")

    if df.empty:
        st.info("No articles match these filters")
        return

    daily = (
        df.groupby(df["published_at_dt"].dt.date)["sentiment_score_num"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["published_at_dt"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["mean"],
            mode="lines+markers",
            name="Avg Sentiment",
            line=dict(color="#1f77b4", width=3),
            marker=dict(size=8),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Avg: %{y:+.3f}<br>Articles: %{customdata}<extra></extra>",
            customdata=daily["count"],
        )
    )

    fig.add_trace(
        go.Scatter(
            x=daily["date"].tolist() + daily["date"].tolist()[::-1],
            y=(daily["mean"] + daily["std"]).tolist() + (daily["mean"] - daily["std"]).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(31,119,180,0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title="Daily Average Sentiment",
        xaxis_title="Date",
        yaxis_title="Average Sentiment (-1 to +1)",
        template="plotly_white",
        hovermode="x unified",
        yaxis=dict(range=[-1, 1]),
    )

    st.plotly_chart(fig, use_container_width=True)

    if not daily.empty:
        best_idx = daily["mean"].idxmax()
        best_row = daily.loc[best_idx]
        worst_idx = daily["mean"].idxmin()
        worst_row = daily.loc[worst_idx]
        trend = "improving" if daily["mean"].iloc[-1] > daily["mean"].iloc[0] else "declining"
        st.markdown(
            f'<div class="takeaway"><strong>Takeaway:</strong> '
            f"Coverage tone is {trend} overall. "
            f"The most positive day was {best_row['date']:%Y-%m-%d} "
            f"({best_row['mean']:+.2f}); the most negative was {worst_row['date']:%Y-%m-%d} "
            f"({worst_row['mean']:+.2f}).</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Analysis 2: Topic Comparison
# ---------------------------------------------------------------------------

def analysis_topic_comparison(df: pd.DataFrame) -> None:
    st.markdown("**Which topics receive the most negative coverage?**")

    if df.empty:
        st.info("No articles match these filters")
        return

    topic = (
        df.groupby("category")["sentiment_score_num"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean")
    )

    colors = [
        "#d62728" if m < -0.05 else ("#2ca02c" if m > 0.05 else "#ff7f0e")
        for m in topic["mean"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=topic["mean"],
                y=topic["category"],
                orientation="h",
                marker=dict(color=colors),
                hovertemplate=(
                    "<b>%{y}</b><br>Avg Sentiment: %{x:+.3f}<br>Articles: %{customdata}<extra></extra>"
                ),
                customdata=topic["count"],
            )
        ]
    )

    fig.update_layout(
        title="Average Sentiment by Category",
        xaxis_title="Average Sentiment (-1 to +1)",
        yaxis_title="Category",
        template="plotly_white",
        xaxis=dict(range=[-1, 1]),
    )

    st.plotly_chart(fig, use_container_width=True)

    most_neg = topic.iloc[0]
    most_pos = topic.iloc[-1]
    st.markdown(
        f'<div class="takeaway"><strong>Takeaway:</strong> '
        f"{most_neg['category']} has the most negative coverage "
        f"({most_neg['mean']:+.2f}), while {most_pos['category']} is the most positive "
        f"({most_pos['mean']:+.2f}).</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Analysis 3: Coverage Spikes
# ---------------------------------------------------------------------------

def analysis_coverage_spikes(df: pd.DataFrame) -> None:
    st.markdown("**When did news volume surge above normal?**")

    if df.empty:
        st.info("No articles match these filters")
        return

    daily_counts = (
        df.groupby(df["published_at_dt"].dt.date)
        .size()
        .reset_index(name="count")
    )
    daily_counts["date"] = pd.to_datetime(daily_counts["published_at_dt"])

    if len(daily_counts) < 2:
        st.info("Not enough data for spike detection")
        return

    flagged = []
    for i in range(len(daily_counts)):
        if i < 1:
            continue
        window = daily_counts.iloc[max(0, i - 7):i]["count"]
        if len(window) == 0:
            continue
        prev_mean = window.mean()
        prev_std = window.std()
        if prev_std == 0:
            z_score = 0
        else:
            z_score = (daily_counts.iloc[i]["count"] - prev_mean) / prev_std
        if z_score > 2:
            flagged.append({
                "date": daily_counts.iloc[i]["date"],
                "count": int(daily_counts.iloc[i]["count"]),
                "z_score": round(z_score, 2),
            })

    colors = []
    for _, row in daily_counts.iterrows():
        is_flagged = any(f["date"] == row["date"] for f in flagged)
        colors.append("#d62728" if is_flagged else "#1f77b4")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=daily_counts["date"],
            y=daily_counts["count"],
            marker=dict(color=colors),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Articles: %{y}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Articles per Day",
        xaxis_title="Date",
        yaxis_title="Number of Articles",
        template="plotly_white",
    )

    st.plotly_chart(fig, use_container_width=True)

    if flagged:
        flag_df = pd.DataFrame(flagged)
        st.markdown("**Flagged spike days:**")
        st.dataframe(
            flag_df[["date", "count", "z_score"]].rename(
                columns={"date": "Date", "count": "Articles", "z_score": "Z-Score"}
            ),
            hide_index=True,
        )
        st.markdown(
            f'<div class="takeaway"><strong>Takeaway:</strong> '
            f"Found {len(flagged)} day(s) where coverage volume surged "
            f"more than 2 standard deviations above the recent average.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="takeaway"><strong>Takeaway:</strong> '
            "No significant coverage spikes detected in the filtered period.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Analysis 4: Rising Keywords
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]


def analysis_rising_keywords(df: pd.DataFrame) -> None:
    st.markdown("**Which terms appear more in the last 3 days than in the 3 days before?**")

    if df.empty:
        st.info("No articles match these filters")
        return

    df_sorted = df.sort_values("published_at_dt")
    max_date = df_sorted["published_at_dt"].max()

    recent_start = max_date - timedelta(days=3)
    previous_start = max_date - timedelta(days=6)

    recent_df = df_sorted[df_sorted["published_at_dt"] >= recent_start]
    previous_df = df_sorted[
        (df_sorted["published_at_dt"] >= previous_start) & (df_sorted["published_at_dt"] < recent_start)
    ]

    recent_words: dict[str, int] = {}
    for title in recent_df["title"]:
        for w in _tokenize(title):
            recent_words[w] = recent_words.get(w, 0) + 1

    previous_words: dict[str, int] = {}
    for title in previous_df["title"]:
        for w in _tokenize(title):
            previous_words[w] = previous_words.get(w, 0) + 1

    rising = []
    for word, rcount in recent_words.items():
        if rcount < 3:
            continue
        pcount = previous_words.get(word, 0)
        score_val = (rcount + 1) / (pcount + 1)
        rising.append((word, rcount, pcount, score_val))

    rising.sort(key=lambda x: -x[3])
    top10 = rising[:10]

    if not top10:
        st.info("No rising keywords found (need at least 3 recent mentions)")
        return

    words = [r[0] for r in top10]
    scores = [r[3] for r in top10]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=words,
                orientation="h",
                marker=dict(color="#2ca02c"),
                hovertemplate=(
                    "<b>%{y}</b><br>Rise score: %{x:.2f}<br>"
                    "Recent: %{customdata[0]}<br>Previous: %{customdata[1]}<extra></extra>"
                ),
                customdata=[[r[1], r[2]] for r in top10],
            )
        ]
    )

    fig.update_layout(
        title="Top 10 Rising Keywords (Last 3 Days vs Previous 3 Days)",
        xaxis_title="Rise Score (recent+1)/(previous+1)",
        yaxis_title="Keyword",
        template="plotly_white",
    )

    st.plotly_chart(fig, use_container_width=True)

    top_word = top10[0]
    st.markdown(
        f'<div class="takeaway"><strong>Takeaway:</strong> '
        f"'{top_word[0]}' is the fastest-rising term (score {top_word[3]:.2f}), "
        f"mentioned {top_word[1]} times recently vs {top_word[2]} before.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Analysis 5: Source Comparison
# ---------------------------------------------------------------------------

def analysis_source_comparison(df: pd.DataFrame) -> None:
    st.markdown("**Which news sources are the most positive or negative, and how much do they publish?**")

    if df.empty:
        st.info("No articles match these filters")
        return

    source_stats = (
        df.groupby("source")["sentiment_score_num"]
        .agg(["mean", "count"])
        .reset_index()
    )
    source_stats = source_stats[source_stats["count"] >= 3]

    if source_stats.empty:
        st.info("No sources with at least 3 articles in the filtered data")
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=source_stats["count"],
            y=source_stats["mean"],
            mode="markers+text",
            text=source_stats["source"],
            textposition="top center",
            marker=dict(
                size=12,
                color=source_stats["mean"],
                colorscale="RdYlGn",
                cmid=0,
                showscale=True,
                colorbar=dict(title="Sentiment"),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>Articles: %{x}<br>Avg Sentiment: %{y:+.3f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Source Comparison: Volume vs Sentiment",
        xaxis_title="Article Count",
        yaxis_title="Average Sentiment (-1 to +1)",
        template="plotly_white",
        yaxis=dict(range=[-1, 1]),
    )

    st.plotly_chart(fig, use_container_width=True)

    most_pos = source_stats.loc[source_stats["mean"].idxmax()]
    most_neg = source_stats.loc[source_stats["mean"].idxmin()]
    st.markdown(
        f'<div class="takeaway"><strong>Takeaway:</strong> '
        f"{most_pos['source']} is the most positive ({most_pos['mean']:+.2f}, {most_pos['count']} articles), "
        f"while {most_neg['source']} is the most negative ({most_neg['mean']:+.2f}, {most_neg['count']} articles).</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data page
# ---------------------------------------------------------------------------

def render_data_page(df: pd.DataFrame) -> None:
    st.divider()
    st.subheader("📄 Data Page")

    if df.empty:
        st.info("No data to display")
        return

    display_cols = ["title", "source", "category", "published_at", "sentiment_label", "sentiment_score", "link"]
    display_df = df[display_cols].copy()

    display_df["title"] = display_df["title"].apply(html.escape)

    display_df["link"] = display_df["link"].apply(
        lambda u: f'<a href="{html.escape(u)}" target="_blank">{html.escape(u)}</a>'
    )

    st.write("### Filtered Articles")
    st.write(display_df.to_html(escape=False, index=False), unsafe_allow_html=True)

    csv_bytes = df[display_cols].to_csv(index=False, encoding="utf-8").encode("utf-8")
    st.download_button(
        label="Download filtered CSV",
        data=csv_bytes,
        file_name="filtered_news.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def _run_fetch(args: list[str]) -> tuple[bool, str]:
    """Run fetch.py using the active Python interpreter and return (ok, message)."""
    app_dir = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(app_dir, "fetch.py"), *args]
    try:
        proc = subprocess.run(cmd, cwd=app_dir, capture_output=True, text=True, timeout=60)
    except Exception as exc:  # noqa: BLE001
        return False, f"Fetch failed to run: {exc}"

    output = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        details = err or output or f"Exited with code {proc.returncode}"
        return False, f"Fetch failed: {details}"
    return True, output or "Fetch completed."


def main() -> None:
    st.title("📰 News Sentiment Analysis")
    st.markdown(
        "<p style='font-size:1.1rem; color:#555;'>"
        "Readers, analysts, and researchers can track whether news tone about key topics "
        "is getting better or worse over time.</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="problem-box">'
        "<strong>Problem statement:</strong> "
        "Readers, analysts, and researchers have no simple way to see whether news tone "
        "about key topics is getting better or worse over time. This project collects live "
        "headlines, scores their sentiment with an AI model, and shows which topics, sources, "
        "and terms drive the change."
        "</div>",
        unsafe_allow_html=True,
    )

    df = load_data()

    if df.empty:
        st.error("No data yet. Run: `python fetch.py`")
        st.stop()

    synthetic_mask = df["source"].astype(str).str.contains("Demo Daily|Metro Wire", regex=True)
    has_synthetic = synthetic_mask.any()
    has_live = (~synthetic_mask).any()

    col1, col2, col3 = st.columns(3)
    with col1:
        if has_synthetic and has_live:
            source_label = "Mixed (Live + Demo)"
        elif has_synthetic:
            source_label = "SYNTHETIC (demo)"
        else:
            source_label = "Live (Google News RSS)"
        st.info(f"**Data source:** {source_label}")
    with col2:
        last_fetched = df["fetched_at_dt"].max() if "fetched_at_dt" in df.columns else None
        if last_fetched is not None:
            st.info(f"**Last fetched:** {last_fetched:%Y-%m-%d %H:%M UTC}")
    with col3:
        engine = df["sentiment_engine"].iloc[0] if "sentiment_engine" in df.columns else "unknown"
        st.info(f"**Sentiment engine:** {engine.upper()}")

    feedback = st.session_state.pop("fetch_feedback", None)
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        else:
            st.error(msg)

    filters = render_sidebar(df)

    if filters["fetch_live"]:
        with st.spinner("Fetching live news headlines..."):
            ok, msg = _run_fetch([])
        st.session_state["fetch_feedback"] = ("success" if ok else "error", msg)
        st.cache_data.clear()
        st.rerun()

    if filters["add_demo"]:
        with st.spinner("Adding demo headlines..."):
            ok, msg = _run_fetch(["--demo"])
        st.session_state["fetch_feedback"] = ("success" if ok else "error", msg)
        st.cache_data.clear()
        st.rerun()

    filtered = apply_filters(df, filters)

    if filtered.empty:
        st.warning("No articles match these filters")
        st.stop()

    render_kpis(filtered)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Sentiment Trend",
        "2. Topic Comparison",
        "3. Coverage Spikes",
        "4. Rising Keywords",
        "5. Source Comparison",
    ])

    with tab1:
        analysis_sentiment_trend(filtered)
    with tab2:
        analysis_topic_comparison(filtered)
    with tab3:
        analysis_coverage_spikes(filtered)
    with tab4:
        analysis_rising_keywords(filtered)
    with tab5:
        analysis_source_comparison(filtered)

    render_data_page(filtered)


if __name__ == "__main__":
    main()