"""Live news headline collector.

Fetches headlines from Google News RSS feeds, scores sentiment, and appends
new rows to data/news.csv with deduplication.

Usage:
    python fetch.py                 # live: fetch all 5 feeds
    python fetch.py --demo          # offline: add rows from sample_headlines.py
    python fetch.py --demo 7        # offline: backfill 7 days of synthetic rows
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import feedparser

from sentiment import score
from sample_headlines import get_headlines

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "news.csv")
TMP_PATH = os.path.join(DATA_DIR, "news.csv.tmp")

CSV_HEADER = [
    "title",
    "source",
    "category",
    "query",
    "link",
    "published_at",
    "fetched_at",
    "sentiment_engine",
    "sentiment_score",
    "sentiment_label",
]

FEEDS = [
    ("Technology & AI", "artificial intelligence technology news"),
    ("Economy & Markets", "stock market economy news"),
    ("Climate & Environment", "climate change environment news"),
    ("Health", "public health news"),
    ("Politics & Policy", "government policy news"),
]

FEED_URL_TEMPLATE = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)

REQUEST_TIMEOUT = 10  # seconds
MAX_RETRIES = 1
DAYS_TO_KEEP = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _fetch_feed(url: str):
    """Fetch an RSS feed with REQUEST_TIMEOUT and parse it with feedparser."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; news-sentiment-analysis/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as response:
        raw = response.read()
    return feedparser.parse(raw)


def _build_feed_url(query: str) -> str:
    encoded = query.replace(" ", "+")
    return FEED_URL_TEMPLATE.format(query=encoded)


def _parse_date(date_str: str | None) -> datetime | None:
    """Parse an RFC 2822 / RSS date string into a timezone-aware UTC datetime."""
    if not date_str:
        return None
    try:
        parsed = feedparser._parse_date(date_str)  # type: ignore[attr-defined]
        if parsed is None:
            return None
        return datetime(*parsed[:6], tzinfo=timezone.utc)
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_existing_keys() -> set[tuple[str, str]]:
    """Load existing (normalized_title, source) keys from the CSV."""
    keys: set[tuple[str, str]] = set()
    if not os.path.exists(CSV_PATH):
        return keys
    try:
        with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = (row.get("title") or "").strip().lower()
                source = (row.get("source") or "").strip()
                if title or source:
                    keys.add((title, source))
    except Exception:
        return keys
    return keys


def _write_csv(rows: list[dict]) -> None:
    """Write rows to news.csv.tmp then atomically replace news.csv."""
    _ensure_data_dir()
    existing_rows: list[dict] = []
    if os.path.exists(CSV_PATH):
        try:
            with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_rows.append(row)
        except Exception:
            existing_rows = []

    all_rows = existing_rows + rows

    with open(TMP_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow({col: row.get(col, "") for col in CSV_HEADER})

    os.replace(TMP_PATH, CSV_PATH)


def _count_total_rows() -> int:
    if not os.path.exists(CSV_PATH):
        return 0
    try:
        with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return sum(1 for _ in reader)
    except Exception:
        return 0


def _process_entry(entry, category: str, query: str, cutoff: datetime) -> dict | None:
    """Process a single feed entry into a row dict, or None if it should be skipped."""
    title = (entry.get("title") or "").strip()
    link = (entry.get("link") or "").strip()

    if not title or not link:
        print(f"WARNING: Skipping entry with missing title or link in {category}")
        return None

    source = "Unknown"
    src = entry.get("source")
    if src:
        if isinstance(src, dict):
            source = src.get("title", "Unknown") or "Unknown"
        else:
            source = str(src) or "Unknown"

    published_at = _parse_date(entry.get("published"))
    if published_at is None:
        published_at = _parse_date(entry.get("updated"))
    if published_at is None:
        published_at = datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    if published_at < cutoff:
        return None

    return {
        "title": title,
        "source": source,
        "category": category,
        "query": query,
        "link": link,
        "published_at": published_at.isoformat(),
    }


def fetch_live() -> dict:
    """Fetch all live feeds, score sentiment, and append new rows to CSV."""
    _ensure_data_dir()
    existing_keys = _load_existing_keys()

    feeds_ok = 0
    feeds_failed = 0
    rows_added = 0
    duplicates_skipped = 0
    new_rows: list[dict] = []

    fetched_at = _now_iso()
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS_TO_KEEP)

    for category, query in FEEDS:
        url = _build_feed_url(query)
        feed = None
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                feed = _fetch_feed(url)
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < MAX_RETRIES:
                    time.sleep(0.5)

        if last_exc is not None or feed is None:
            print(f"WARNING: Feed failed ({category}): {url} — {last_exc}")
            feeds_failed += 1
            continue

        if feed.bozo and not feed.entries:
            print(f"WARNING: Feed parse error ({category}): {url} — {feed.bozo_exception}")
            feeds_failed += 1
            continue

        feeds_ok += 1

        for entry in feed.entries:
            row = _process_entry(entry, category, query, cutoff)
            if row is None:
                continue

            dedup_key = (row["title"].lower(), row["source"])
            if dedup_key in existing_keys:
                duplicates_skipped += 1
                continue
            existing_keys.add(dedup_key)

            row["fetched_at"] = fetched_at
            new_rows.append(row)

    # Score all new rows at once
    if new_rows:
        titles = [row["title"] for row in new_rows]
        engine, results = score(titles)
        for row, (label, sc) in zip(new_rows, results):
            row["sentiment_engine"] = engine
            row["sentiment_score"] = f"{sc:.4f}"
            row["sentiment_label"] = label

        _write_csv(new_rows)
        rows_added = len(new_rows)

    total_rows = _count_total_rows()

    summary = {
        "feeds_ok": feeds_ok,
        "feeds_failed": feeds_failed,
        "rows_added": rows_added,
        "duplicates_skipped": duplicates_skipped,
        "total_rows": total_rows,
    }

    print(
        f"Summary: feeds OK={feeds_ok}, feeds failed={feeds_failed}, "
        f"rows added={rows_added}, duplicates skipped={duplicates_skipped}, "
        f"total rows={total_rows}"
    )

    return summary


def fetch_demo(days: int | None = None) -> dict:
    """Add demo rows from sample_headlines.py."""
    _ensure_data_dir()
    existing_keys = _load_existing_keys()

    if days is not None:
        rows = get_headlines(seed=42, days=days)
    else:
        rows = get_headlines(seed=42, days=1)

    fetched_at = _now_iso()
    new_rows: list[dict] = []
    duplicates_skipped = 0

    for row in rows:
        dedup_key = (row["title"].lower(), row["source"])
        if dedup_key in existing_keys:
            duplicates_skipped += 1
            continue
        existing_keys.add(dedup_key)

        new_rows.append({
            "title": row["title"],
            "source": row["source"],
            "category": row["category"],
            "query": row["query"],
            "link": row["link"],
            "published_at": row["published_at"],
            "fetched_at": fetched_at,
        })

    if new_rows:
        titles = [row["title"] for row in new_rows]
        engine, results = score(titles)
        for row, (label, sc) in zip(new_rows, results):
            row["sentiment_engine"] = engine
            row["sentiment_score"] = f"{sc:.4f}"
            row["sentiment_label"] = label

        _write_csv(new_rows)

    total_rows = _count_total_rows()
    rows_added = len(new_rows)

    print(
        f"Demo summary: rows added={rows_added}, duplicates skipped={duplicates_skipped}, "
        f"total rows={total_rows}"
    )

    return {
        "feeds_ok": 0,
        "feeds_failed": 0,
        "rows_added": rows_added,
        "duplicates_skipped": duplicates_skipped,
        "total_rows": total_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch news headlines and score sentiment")
    parser.add_argument("--demo", nargs="?", const=1, default=None, type=int,
                        help="Use demo mode. Optionally specify number of days to backfill")
    args = parser.parse_args()

    if args.demo is not None:
        fetch_demo(days=args.demo)
    else:
        summary = fetch_live()
        if summary["feeds_ok"] == 0 and summary["feeds_failed"] > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()