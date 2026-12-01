"""Sentiment scoring module.

Provides a single function `score(texts)` that returns a list of (label, score)
tuples where score is in [-1, 1] and label is one of "positive", "negative", "neutral".

Preferred engine: cardiffnlp/twitter-roberta-base-sentiment-latest (transformers)
Fallback engine: VADER (vaderSentiment)

Also returns the engine name so callers can store it.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_TRANSFORMERS_MODEL = None
_TRANSFORMERS_TOKENIZER = None
_TRANSFORMERS_AVAILABLE = None
_VADER = None
_VADER_AVAILABLE = None


def _try_transformers():
    """Try to load the transformer model. Returns True if available."""
    global _TRANSFORMERS_MODEL, _TRANSFORMERS_TOKENIZER, _TRANSFORMERS_AVAILABLE
    if _TRANSFORMERS_AVAILABLE is not None:
        return _TRANSFORMERS_AVAILABLE
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        _TRANSFORMERS_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _TRANSFORMERS_MODEL = AutoModelForSequenceClassification.from_pretrained(model_name)
        _TRANSFORMERS_AVAILABLE = True
        logger.info("Transformer sentiment model loaded: %s", model_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transformer model not available, falling back to VADER: %s", exc)
        _TRANSFORMERS_MODEL = None
        _TRANSFORMERS_TOKENIZER = None
        _TRANSFORMERS_AVAILABLE = False
    return _TRANSFORMERS_AVAILABLE


def _try_vader():
    """Try to initialize VADER. Returns True if available."""
    global _VADER, _VADER_AVAILABLE
    if _VADER_AVAILABLE is not None:
        return _VADER_AVAILABLE
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

        _VADER = SentimentIntensityAnalyzer()
        _VADER_AVAILABLE = True
    except Exception as exc:  # noqa: BLE001
        logger.error("VADER sentiment not available: %s", exc)
        _VADER = None
        _VADER_AVAILABLE = False
    return _VADER_AVAILABLE


def _label_from_score(score: float) -> str:
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def _score_transformers(texts: list[str]) -> tuple[str, list[tuple[str, float]]]:
    """Score texts using the transformer model."""
    import torch  # type: ignore

    labels: list[str] = []
    scores: list[float] = []

    # Process in batches for efficiency
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = _TRANSFORMERS_TOKENIZER(
            batch, padding=True, truncation=True, return_tensors="pt", max_length=512
        )
        with torch.no_grad():
            outputs = _TRANSFORMERS_MODEL(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        # Model classes: 0=negative, 1=neutral, 2=positive
        neg = probs[:, 0].cpu().numpy()
        pos = probs[:, 2].cpu().numpy()
        # Score = P(positive) - P(negative)
        batch_scores = (pos - neg).tolist()
        # Label = highest-probability class
        batch_labels = probs.argmax(dim=-1).cpu().numpy().tolist()
        for lbl, sc in zip(batch_labels, batch_scores):
            label_map = {0: "negative", 1: "neutral", 2: "positive"}
            labels.append(label_map[int(lbl)])
            scores.append(float(sc))

    return "transformers", list(zip(labels, scores))


def _score_vader(texts: list[str]) -> tuple[str, list[tuple[str, float]]]:
    """Score texts using VADER."""
    labels: list[str] = []
    scores: list[float] = []
    for text in texts:
        vs = _VADER.polarity_scores(text)
        compound = float(vs["compound"])
        labels.append(_label_from_score(compound))
        scores.append(compound)
    return "vader", list(zip(labels, scores))


def score(texts: list[str]) -> tuple[str, list[tuple[str, float]]]:
    """Score a list of text strings.

    Returns:
        (engine_name, [(label, score), ...]) where score is in [-1, 1].
    """
    if not texts:
        return "vader", []

    if _try_transformers():
        try:
            return _score_transformers(texts)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Transformer scoring failed, falling back to VADER: %s", exc)

    if not _try_vader():
        raise RuntimeError("No sentiment engine available (transformers and VADER both failed)")

    return _score_vader(texts)