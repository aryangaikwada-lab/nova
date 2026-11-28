"""Emotion & Sentiment Detection for NOVA.

Works fully OFFLINE:
  - Text sentiment uses a fast keyword analyser instantly.
  - If the HuggingFace DistilBERT model is already cached it uses that instead.
  - Face emotion uses DeepFace (runs locally, no internet needed after first use).

Usage:
    from nova.ml_emotion import EmotionDetector
    ed = EmotionDetector()

    result = ed.analyse_text("I am so happy today!")
    # → {"label": "POSITIVE", "score": 0.85}

    result = ed.analyse_face(frame)   # frame = OpenCV BGR numpy array
    # → {"dominant_emotion": "happy", "emotions": {...}}
"""

from __future__ import annotations

import os
import threading
from typing import Any

# Tell HuggingFace NOT to contact the network — use cache only.
# Keyword fallback handles the "model not cached" case gracefully.
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
_lock = threading.Lock()
_pipeline_cache: dict = {}

# ── Offline keyword-based fallback ────────────────────────────────────────────
_POSITIVE_WORDS = {
    "happy", "great", "love", "awesome", "excellent", "good", "wonderful",
    "fantastic", "amazing", "joy", "joyful", "glad", "pleased", "excited",
    "brilliant", "perfect", "best", "nice", "cool", "thanks", "thank",
    "beautiful", "superb", "proud", "blessed", "grateful", "fun", "laugh",
    "yes", "yay", "win", "won", "success", "like", "enjoy",
}
_NEGATIVE_WORDS = {
    "hate", "bad", "terrible", "awful", "horrible", "sad", "angry", "upset",
    "frustrated", "annoyed", "disappointed", "depressed", "boring", "bored",
    "useless", "stupid", "worst", "ugly", "disgusting", "wrong", "broken",
    "fail", "failed", "error", "problem", "issue", "hurt", "pain", "scared",
    "afraid", "worried", "anxious", "stressed", "tired", "exhausted",
    "dislike", "hate", "cant", "cannot", "wont", "dont",
}


def _keyword_sentiment(text: str) -> dict:
    """Instant offline keyword-based sentiment — no model needed."""
    words = set(text.lower().replace("'", "").split())
    neg = words & _NEGATIVE_WORDS
    pos = words & _POSITIVE_WORDS
    if neg and not pos:
        return {"label": "NEGATIVE", "score": 0.85}
    if pos and not neg:
        return {"label": "POSITIVE", "score": 0.85}
    if pos and neg:
        return {"label": "NEUTRAL",  "score": 0.60}
    return {"label": "NEUTRAL", "score": 0.70}


def _get_pipeline(task: str, model: str):
    key = (task, model)
    with _lock:
        if key not in _pipeline_cache:
            try:
                from transformers import pipeline
                print(f"[Emotion] Loading cached model '{model}' …")
                _pipeline_cache[key] = pipeline(task, model=model)
                print("[Emotion] Neural model ready ✓")
            except Exception as e:
                print(f"[Emotion] Neural model unavailable; using keyword fallback. ({e})")
                _pipeline_cache[key] = None
        return _pipeline_cache[key]


class EmotionDetector:
    """Detect emotion/sentiment from text or webcam face frame.

    Text analysis works instantly offline (keyword fallback).
    When the HuggingFace model is locally cached it uses DistilBERT instead.
    """

    # ── Text sentiment ────────────────────────────────────────────────────────

    def analyse_text(self, text: str) -> dict[str, Any]:
        """Return sentiment for *text*.

        Always returns a valid dict — never raises.
        Returns ``{"label": "POSITIVE"|"NEGATIVE"|"NEUTRAL", "score": float}``.
        """
        if not text.strip():
            return {"label": "NEUTRAL", "score": 1.0}
        try:
            pipe = _get_pipeline("sentiment-analysis", _SENTIMENT_MODEL)
            if pipe is not None:
                results = pipe(text[:512])
                return results[0] if results else _keyword_sentiment(text)
        except Exception:
            pass
        return _keyword_sentiment(text)

    # ── Face emotion (DeepFace) ───────────────────────────────────────────────

    def analyse_face(self, frame) -> dict[str, Any]:
        """Analyse emotion from an OpenCV BGR numpy array.

        Returns ``{"dominant_emotion": str, "emotions": dict}`` or ``{}``.
        """
        try:
            from deepface import DeepFace
            results = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            if results:
                r = results[0]
                return {
                    "dominant_emotion": r.get("dominant_emotion", ""),
                    "emotions": r.get("emotion", {}),
                }
        except Exception as exc:
            print(f"[Emotion] Face analysis error: {exc}")
        return {}

    # ── Convenience helper ────────────────────────────────────────────────────

    def label_to_emoji(self, label: str) -> str:
        """Map a sentiment/emotion label to an emoji."""
        mapping = {
            "positive": "😊", "negative": "😟", "neutral": "😐",
            "happy":    "😊", "sad":      "😢", "angry":   "😠",
            "fear":     "😨", "surprise": "😮", "disgust": "🤢",
        }
        return mapping.get(label.lower(), "🤖")
