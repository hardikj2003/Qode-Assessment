"""Text-to-signal conversion: lexicon, features, vectorisers, signals."""

from src.analysis.features import FEATURE_COLUMNS, FeatureExtractor, minmax_scale, robust_scale
from src.analysis.lexicon import LexiconScorer, SentimentScore, score_texts
from src.analysis.signals import (
    SignalResult,
    aggregate_signals,
    bootstrap_ci,
    compute_composite_signal,
    summarize,
)
from src.analysis.vectorizers import TextVectorizer, VectorizerArtifacts, hashing_vectorize

__all__ = [
    "FEATURE_COLUMNS",
    "FeatureExtractor",
    "LexiconScorer",
    "SentimentScore",
    "SignalResult",
    "TextVectorizer",
    "VectorizerArtifacts",
    "aggregate_signals",
    "bootstrap_ci",
    "compute_composite_signal",
    "hashing_vectorize",
    "minmax_scale",
    "robust_scale",
    "score_texts",
    "summarize",
]
