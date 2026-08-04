"""Lexicon-based directional sentiment for market text.

**Why a domain lexicon rather than a general sentiment model.** Off-the-shelf
sentiment (VADER, generic transformers) is trained on product reviews and
social pleasantries, and it is actively wrong on market text. "Crash" scores
strongly negative in general English and is strongly *bearish* here — those
happen to agree. But "short" is neutral-to-positive generally and firmly
bearish here; "correction" is mildly negative generally and is a specific
bearish market term; "bear"/"bull" are animals to a general model. The
polarity that matters for a trading signal is **directional** (bullish/bearish),
not **emotional** (positive/negative), and those axes diverge often enough that
a general model adds noise rather than information.

The scorer handles three things a naive keyword count gets wrong:

**Negation.** "not bullish" must not score bullish. A term's polarity is
flipped when a negator appears within a small window before it.

**Intensity weighting.** "bullish" commits the author far more than "buy",
which is frequently a question ("should I buy?"). Terms carry weights in
:data:`BULLISH_TERMS` / :data:`BEARISH_TERMS` reflecting that.

**Length normalisation.** A 60-word thread should not outscore a 10-word call
purely for being longer. Scores are normalised by matched-term count, not by
document length, so a tweet making one confident claim is not diluted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

import numpy as np

from src.config.constants import (
    BEARISH_TERMS,
    BULLISH_TERMS,
    NEGATION_TERMS,
    PROMOTIONAL_TERMS,
)
from src.utils.text import tokenize

__all__ = ["SentimentScore", "LexiconScorer", "score_texts"]

#: Tokens a negator can reach forward. Three covers "not really bullish" and
#: "no sign of a rally" without letting a negation at the start of a tweet
#: invert an unrelated clause at the end.
NEGATION_WINDOW: Final[int] = 3

#: Multi-word lexicon entries have to be matched against the raw string; single
#: words are matched against the token list, which is far cheaper. Splitting
#: them at import keeps the per-document work minimal.
_BULLISH_PHRASES: Final[dict[str, float]] = {
    term: weight for term, weight in BULLISH_TERMS.items() if " " in term
}
_BULLISH_WORDS: Final[dict[str, float]] = {
    term: weight for term, weight in BULLISH_TERMS.items() if " " not in term
}
_BEARISH_PHRASES: Final[dict[str, float]] = {
    term: weight for term, weight in BEARISH_TERMS.items() if " " in term
}
_BEARISH_WORDS: Final[dict[str, float]] = {
    term: weight for term, weight in BEARISH_TERMS.items() if " " not in term
}

#: One alternation per polarity, longest-first so "gap up" wins over "up".
def _phrase_pattern(phrases: dict[str, float]) -> re.Pattern[str]:
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile("|".join(re.escape(phrase) for phrase in ordered))


_BULLISH_PHRASE_RE: Final[re.Pattern[str]] = _phrase_pattern(_BULLISH_PHRASES)
_BEARISH_PHRASE_RE: Final[re.Pattern[str]] = _phrase_pattern(_BEARISH_PHRASES)

#: Weight retained by a term whose polarity was flipped by a negator. Below 1.0
#: because "not bearish" is a weaker bullish claim than "bullish" is.
_NEGATION_DAMPING: Final[float] = 0.7

#: Multiplier applied to promotional tweets. They are real chatter but their
#: direction is a sales pitch, not a view.
_PROMOTIONAL_DAMPING: Final[float] = 0.4


@dataclass(frozen=True, slots=True)
class SentimentScore:
    """Directional sentiment for one document."""

    polarity: float
    """Net direction in ``[-1, 1]``; positive is bullish."""

    intensity: float
    """Total matched weight, unnormalised. A proxy for conviction."""

    bullish_hits: int
    bearish_hits: int
    negations: int
    is_promotional: bool

    @property
    def direction(self) -> str:
        if self.polarity > 0.15:
            return "bullish"
        if self.polarity < -0.15:
            return "bearish"
        return "neutral"


class LexiconScorer:
    """Scores documents against the bullish/bearish lexicons.

    Stateless and therefore safe to share across threads and processes — which
    matters, because feature extraction is parallelised.
    """

    def score(self, text: str) -> SentimentScore:
        """Score one lower-cased, cleaned document.

        Complexity is O(t + p) for t tokens and p phrase-pattern matches: one
        pass over the tokens plus two regex sweeps. No per-term scan of the
        lexicon, which would be O(t · |lexicon|) and is the naive approach's
        undoing at 20k documents.
        """
        if not text:
            return SentimentScore(0.0, 0.0, 0, 0, 0, False)

        tokens = tokenize(text)
        token_count = len(tokens)
        bullish_total = 0.0
        bearish_total = 0.0
        bullish_hits = 0
        bearish_hits = 0
        negations = 0

        # Precompute negator positions once; membership test per term is O(1).
        negator_positions = {
            index for index, token in enumerate(tokens) if token in NEGATION_TERMS
        }

        def negated(index: int) -> bool:
            return any(
                (index - offset) in negator_positions
                for offset in range(1, NEGATION_WINDOW + 1)
            )

        for index, token in enumerate(tokens):
            bull_weight = _BULLISH_WORDS.get(token)
            bear_weight = _BEARISH_WORDS.get(token)
            if bull_weight is None and bear_weight is None:
                continue

            flipped = negated(index)
            if flipped:
                negations += 1

            if bull_weight is not None:
                if flipped:
                    bearish_total += bull_weight * _NEGATION_DAMPING
                    bearish_hits += 1
                else:
                    bullish_total += bull_weight
                    bullish_hits += 1
            if bear_weight is not None:
                if flipped:
                    bullish_total += bear_weight * _NEGATION_DAMPING
                    bullish_hits += 1
                else:
                    bearish_total += bear_weight
                    bearish_hits += 1

        # Phrases: matched on the raw string because they span tokens. Negation
        # is not applied to phrases — "not target achieved" is not idiomatic,
        # and the added complexity would not pay for itself.
        for match in _BULLISH_PHRASE_RE.finditer(text):
            bullish_total += _BULLISH_PHRASES[match.group(0)]
            bullish_hits += 1
        for match in _BEARISH_PHRASE_RE.finditer(text):
            bearish_total += _BEARISH_PHRASES[match.group(0)]
            bearish_hits += 1

        promotional = any(term in text for term in PROMOTIONAL_TERMS)

        total = bullish_total + bearish_total
        if total <= 0:
            return SentimentScore(0.0, 0.0, 0, 0, negations, promotional)

        polarity = (bullish_total - bearish_total) / total
        if promotional:
            polarity *= _PROMOTIONAL_DAMPING

        # Conviction rises with matched weight but saturates: a tweet stuffed
        # with twenty bullish words is not twenty times more informative than
        # one making a single clear call. The log keeps keyword-spam from
        # dominating the aggregate.
        intensity = float(np.log1p(total) / np.log1p(max(token_count, 1)))

        return SentimentScore(
            polarity=float(np.clip(polarity, -1.0, 1.0)),
            intensity=float(np.clip(intensity, 0.0, 1.0)),
            bullish_hits=bullish_hits,
            bearish_hits=bearish_hits,
            negations=negations,
            is_promotional=promotional,
        )


def score_texts(texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised-ish scoring of a corpus.

    Returns four float32 arrays: ``(polarity, intensity, bullish_hits,
    bearish_hits)``. float32 rather than float64 halves the memory for what is
    a bounded, low-precision quantity — nothing downstream needs 15 significant
    digits of a score in ``[-1, 1]``.
    """
    scorer = LexiconScorer()
    count = len(texts)
    polarity = np.zeros(count, dtype=np.float32)
    intensity = np.zeros(count, dtype=np.float32)
    bullish = np.zeros(count, dtype=np.int16)
    bearish = np.zeros(count, dtype=np.int16)

    for index, text in enumerate(texts):
        score = scorer.score(text)
        polarity[index] = score.polarity
        intensity[index] = score.intensity
        bullish[index] = min(score.bullish_hits, 32_767)
        bearish[index] = min(score.bearish_hits, 32_767)

    return polarity, intensity, bullish, bearish
