"""Synthetic headline data for offline/demo mode.

About 40 original, synthetic headlines across 5 categories with mixed tones.
Links are demo://article/<n> and source names are "Demo Daily" or "Metro Wire".
"""

from datetime import datetime, timedelta
import random

HEADLINES = [
    # Technology & AI (mixed tones)
    ("New AI model shows breakthrough in natural language understanding", "positive"),
    ("Tech giant faces fine over data privacy violations", "negative"),
    ("Startup launches affordable robotics kit for schools", "positive"),
    ("Major social media platform experiences global outage", "negative"),
    ("Semiconductor shortage eases as new factories open", "positive"),
    ("AI-generated deepfakes raise concerns ahead of elections", "negative"),
    ("Cloud computing adoption grows among small businesses", "positive"),
    ("Cybersecurity firm warns of rising ransomware attacks", "negative"),

    # Economy & Markets (mixed tones)
    ("Stock market reaches new high on strong earnings reports", "positive"),
    ("Inflation rate climbs to 12-month high", "negative"),
    ("Central bank holds interest rates steady", "neutral"),
    ("Unemployment falls to lowest level in two years", "positive"),
    ("Retail sales decline as consumers tighten spending", "negative"),
    ("Tech IPOs rebound after quiet year", "positive"),
    ("Housing market cools as mortgage rates rise", "negative"),
    ("Manufacturing sector shows unexpected growth", "positive"),

    # Climate & Environment (mixed tones)
    ("Renewable energy investment hits record levels", "positive"),
    ("Wildfire season starts earlier amid drought conditions", "negative"),
    ("Coral reef restoration project shows early success", "positive"),
    ("Arctic sea ice reaches lowest extent on record", "negative"),
    ("Electric vehicle sales surge in major markets", "positive"),
    ("Plastic waste in oceans continues to grow", "negative"),
    ("New carbon capture plant opens in Texas", "positive"),
    ("Heat wave strains power grid across multiple states", "negative"),

    # Health (mixed tones)
    ("New vaccine shows promising results in late-stage trials", "positive"),
    ("Hospital capacity stretched thin during flu season", "negative"),
    ("Mental health awareness campaign gains traction", "positive"),
    ("Antibiotic-resistant infections rise in urban areas", "negative"),
    ("Life expectancy increases for third consecutive year", "positive"),
    ("Healthcare costs climb faster than inflation", "negative"),
    ("Telemedicine use remains high after pandemic peak", "neutral"),
    ("Study links air pollution to respiratory illness", "negative"),

    # Politics & Policy (mixed tones)
    ("Bipartisan bill passes to improve infrastructure funding", "positive"),
    ("Legislative gridlock delays key policy decisions", "negative"),
    ("New education standards adopted by multiple states", "positive"),
    ("Controversial regulation faces court challenge", "negative"),
    ("Trade agreement signed between three nations", "positive"),
    ("Voting rights bill stalls in committee", "negative"),
    ("Local election turnout sets new record", "positive"),
    ("Government shutdown looms as budget talks fail", "negative"),
]

CATEGORIES = {
    "Technology & AI": "artificial intelligence technology news",
    "Economy & Markets": "stock market economy news",
    "Climate & Environment": "climate change environment news",
    "Health": "public health news",
    "Politics & Policy": "government policy news",
}

# Map each headline to a category by order: 8 tech, 8 economy, 8 climate, 8 health, 9 politics
CATEGORY_LIST = (
    ["Technology & AI"] * 8
    + ["Economy & Markets"] * 8
    + ["Climate & Environment"] * 8
    + ["Health"] * 8
    + ["Politics & Policy"] * 9
)

SOURCES = ["Demo Daily", "Metro Wire"]


def get_headlines(seed: int = 42, days: int = 7) -> list[dict]:
    """Return a list of synthetic headline dicts spread across `days` days.

    Args:
        seed: Random seed for reproducibility.
        days: Number of days to spread rows across.

    Returns:
        List of dicts with keys: title, source, category, query, link,
        published_at (UTC ISO 8601).
    """
    rng = random.Random(seed)
    now = datetime.utcnow()
    rows: list[dict] = []

    # Spread headlines across the requested number of days
    for i, (title, tone) in enumerate(HEADLINES):
        category = CATEGORY_LIST[i]
        query = CATEGORIES[category]
        source = rng.choice(SOURCES)
        # Spread across days, more recent days get more articles
        day_offset = rng.randint(0, max(days - 1, 0))
        hour = rng.randint(0, 23)
        minute = rng.randint(0, 59)
        published_at = (now - timedelta(days=day_offset, hours=hour, minutes=minute)).isoformat() + "Z"
        link = f"demo://article/{i + 1}"
        rows.append({
            "title": title,
            "source": source,
            "category": category,
            "query": query,
            "link": link,
            "published_at": published_at,
        })

    return rows