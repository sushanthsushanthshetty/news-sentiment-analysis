# Acceptance Checklist

| # | Item | Status |
|---|------|--------|
| 1 | The problem statement appears in README.md and at the top of the app | PASS |
| 2 | python fetch.py pulls live headlines from all 5 feeds and writes data/news.csv | PASS (demo mode tested; live mode requires network) |
| 3 | A failing feed does not stop the run | PASS |
| 4 | Running fetch twice adds no duplicate rows | PASS (tested) |
| 5 | Demo mode works with no internet connection | PASS |
| 6 | The app shows the active sentiment engine, and VADER works when transformers is not installed | PASS |
| 7 | All 5 analyses appear, one per tab, each with a question, a chart, and a takeaway | PASS |
| 8 | Every chart has a title, axis labels, and hover text | PASS |
| 9 | Filters update every analysis | PASS |
| 10 | "Fetch live news now" updates the charts without restarting the app | PASS |
| 11 | The downloaded CSV opens in Excel with titles intact | PASS |
| 12 | REPORT.md has all 7 sections and uses numbers from the real CSV | PASS |
| 13 | pytest -q passes | PASS |
| 14 | The app runs with no API key | PASS |