"""Core tests for news-sentiment-analysis project."""

from __future__ import annotations

import csv
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment import score, _label_from_score  # noqa: E402
import fetch  # noqa: E402


def test_vader_label_mapping():
    """VADER labels at 0.05, -0.05, and 0.0 boundaries."""
    engine, results = score(["test"])
    assert engine == "vader"

    assert _label_from_score(0.05) == "positive"
    assert _label_from_score(0.06) == "positive"
    assert _label_from_score(-0.05) == "negative"
    assert _label_from_score(-0.06) == "negative"
    assert _label_from_score(0.0) == "neutral"
    assert _label_from_score(0.04) == "neutral"
    assert _label_from_score(-0.04) == "neutral"


def test_demo_fetch_no_duplicates(tmp_path):
    """Running demo fetch twice should not add duplicate rows."""
    orig_csv = fetch.CSV_PATH
    orig_tmp = fetch.TMP_PATH
    orig_data_dir = fetch.DATA_DIR

    try:
        fetch.DATA_DIR = str(tmp_path / "data")
        fetch.CSV_PATH = str(tmp_path / "data" / "news.csv")
        fetch.TMP_PATH = str(tmp_path / "data" / "news.csv.tmp")
        os.makedirs(fetch.DATA_DIR, exist_ok=True)

        fetch.fetch_demo(days=7)
        rows_after_first = _count_rows(fetch.CSV_PATH)

        fetch.fetch_demo(days=7)
        rows_after_second = _count_rows(fetch.CSV_PATH)

        assert rows_after_first == rows_after_second, (
            f"Row count changed: {rows_after_first} -> {rows_after_second}"
        )
    finally:
        fetch.CSV_PATH = orig_csv
        fetch.TMP_PATH = orig_tmp
        fetch.DATA_DIR = orig_data_dir


def test_csv_header():
    """CSV written by fetch.py has the exact header from section 4."""
    expected_header = [
        "title", "source", "category", "query", "link",
        "published_at", "fetched_at", "sentiment_engine",
        "sentiment_score", "sentiment_label",
    ]
    assert fetch.CSV_HEADER == expected_header


def test_title_commas_quotes_roundtrip(tmp_path):
    """A title with commas and double quotes round-trips through write and read."""
    orig_csv = fetch.CSV_PATH
    orig_tmp = fetch.TMP_PATH
    orig_data_dir = fetch.DATA_DIR

    try:
        fetch.DATA_DIR = str(tmp_path / "data")
        fetch.CSV_PATH = str(tmp_path / "data" / "news.csv")
        fetch.TMP_PATH = str(tmp_path / "data" / "news.csv.tmp")
        os.makedirs(fetch.DATA_DIR, exist_ok=True)

        test_title = 'He said, "hello, world" today'
        test_row = {
            "title": test_title,
            "source": "Test Source",
            "category": "Technology & AI",
            "query": "test query",
            "link": "https://example.com/1",
            "published_at": "2026-01-01T00:00:00+00:00",
            "fetched_at": "2026-01-01T00:00:00+00:00",
            "sentiment_engine": "vader",
            "sentiment_score": "0.5",
            "sentiment_label": "positive",
        }

        fetch._write_csv([test_row])

        with open(fetch.CSV_PATH, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1
        assert rows[0]["title"] == test_title
    finally:
        fetch.CSV_PATH = orig_csv
        fetch.TMP_PATH = orig_tmp
        fetch.DATA_DIR = orig_data_dir


def test_rss_parser_skips_malformed(monkeypatch):
    """RSS parser skips malformed entries and stores valid ones with category/query."""
    import feedparser

    class MockEntry:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def get(self, key, default=None):
            return getattr(self, key, default)

    class MockFeed:
        bozo = False
        entries = [
            MockEntry(
                title="Valid headline",
                link="https://example.com/valid",
                source=MockEntry(title="Test Source"),
                published="Mon, 01 Jan 2026 00:00:00 GMT",
            ),
            MockEntry(
                title="",
                link="",
                source=MockEntry(title="Bad Source"),
                published="Mon, 01 Jan 2026 00:00:00 GMT",
            ),
        ]

    def mock_parse(url, timeout=None):
        return MockFeed()

    monkeypatch.setattr(feedparser, "parse", mock_parse)

    from datetime import datetime, timedelta, timezone

    cutoff = datetime.now(timezone.utc) - timedelta(days=30)

    valid_entry = MockFeed.entries[0]
    row = fetch._process_entry(valid_entry, "Technology & AI", "ai news", cutoff)
    assert row is not None
    assert row["title"] == "Valid headline"
    assert row["category"] == "Technology & AI"
    assert row["query"] == "ai news"

    bad_entry = MockFeed.entries[1]
    row = fetch._process_entry(bad_entry, "Technology & AI", "ai news", cutoff)
    assert row is None


def test_fetch_live_fetches_and_parses_rss(tmp_path, monkeypatch):
    """fetch_live fetches RSS XML with a timeout and writes parsed rows without failing."""
    import urllib.request
    from datetime import datetime, timezone

    orig_csv = fetch.CSV_PATH
    orig_tmp = fetch.TMP_PATH
    orig_data_dir = fetch.DATA_DIR

    pub_date = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Test Feed</title>
        <item>
          <title>AI breakthrough improves medical diagnostics</title>
          <link>https://example.com/ai-medical</link>
          <pubDate>{pub_date}</pubDate>
          <source url="https://example.com">Example News</source>
        </item>
      </channel>
    </rss>""".encode("utf-8")

    class MockResponse:
        def __init__(self, data: bytes):
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    timeouts_seen = []

    def mock_urlopen(req, timeout=None):
        timeouts_seen.append(timeout)
        return MockResponse(rss_xml)

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    try:
        fetch.DATA_DIR = str(tmp_path / "data")
        fetch.CSV_PATH = str(tmp_path / "data" / "news.csv")
        fetch.TMP_PATH = str(tmp_path / "data" / "news.csv.tmp")
        os.makedirs(fetch.DATA_DIR, exist_ok=True)

        summary = fetch.fetch_live()

        assert summary["feeds_ok"] == len(fetch.FEEDS)
        assert summary["feeds_failed"] == 0
        assert summary["rows_added"] == 1  # same title+source across feeds deduplicates to 1
        assert summary["total_rows"] == 1
        assert all(t == fetch.REQUEST_TIMEOUT for t in timeouts_seen)
    finally:
        fetch.CSV_PATH = orig_csv
        fetch.TMP_PATH = orig_tmp
        fetch.DATA_DIR = orig_data_dir


def _count_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return sum(1 for _ in reader)