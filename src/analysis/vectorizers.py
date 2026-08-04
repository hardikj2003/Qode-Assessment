"""Text-to-vector conversion: TF-IDF, LSA embeddings, and hashed features.

Three representations, each earning its place:

**TF-IDF** — sparse, interpretable, and the right default. Every dimension is a
literal n-gram, so a term that moves the signal can be named in a post-mortem.
Kept sparse throughout: a 20k × 20k dense float64 matrix is 3.2 GB, while the
same data as CSR at ~0.1% density is roughly 5 MB. Densifying a TF-IDF matrix
is the single most common way to OOM a text pipeline.

**LSA embeddings** — TruncatedSVD over the TF-IDF matrix. This is the "word
embeddings" requirement, satisfied without a pretrained model, and that choice
is deliberate rather than a shortcut: pretrained embeddings are trained on
general text and have no vector for "banknifty", "finnifty" or "CE/PE", which
are precisely the tokens carrying information here. SVD learns the corpus's own
co-occurrence structure, so domain jargon and Hinglish get real vectors. It
also runs in seconds on CPU with no download. ``TruncatedSVD`` — not ``PCA`` —
because it accepts sparse input without centring it, and centring is what would
densify the matrix.

**Hashing** — a fixed-width alternative with no vocabulary. Used for the
streaming/scale path: it needs one pass instead of two, has bounded memory
regardless of corpus size, and lets a distributed worker vectorise a shard
without coordinating a shared vocabulary. The cost is losing the inverse
mapping from dimension to term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from src.config.settings import AnalysisConfig
from src.utils.logging_config import get_logger, log_context
from src.utils.timing import timer

__all__ = ["TextVectorizer", "VectorizerArtifacts"]

logger = get_logger(__name__)

#: Domain stop words. Standard English lists do not contain these, and left in
#: they occupy the top of every TF-IDF ranking while conveying nothing — every
#: document in a ``#nifty50`` search contains "nifty".
MARKET_STOP_WORDS: frozenset[str] = frozenset(
    {
        "rt", "https", "http", "co", "amp", "com", "www",
        "market", "stock", "stocks", "share", "shares", "trading", "trade",
        "today", "tomorrow", "yesterday", "day", "week", "time",
        "please", "thanks", "thank", "sir", "ji", "hai", "ka", "ke", "ki",
        "se", "me", "mein", "aur", "kya", "hi", "ho", "na",
    }
)


@dataclass(slots=True)
class VectorizerArtifacts:
    """Everything a vectorisation pass produces."""

    tfidf_matrix: sparse.csr_matrix
    embeddings: np.ndarray
    vocabulary_size: int
    explained_variance: float
    top_terms: list[tuple[str, float]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "documents": int(self.tfidf_matrix.shape[0]),
            "vocabulary_size": self.vocabulary_size,
            "tfidf_nonzero": int(self.tfidf_matrix.nnz),
            "tfidf_density": round(
                self.tfidf_matrix.nnz
                / max(self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1], 1),
                6,
            ),
            "tfidf_memory_mb": round(
                (
                    self.tfidf_matrix.data.nbytes
                    + self.tfidf_matrix.indices.nbytes
                    + self.tfidf_matrix.indptr.nbytes
                )
                / (1024 * 1024),
                3,
            ),
            "embedding_dims": int(self.embeddings.shape[1]) if self.embeddings.size else 0,
            "embedding_memory_mb": round(self.embeddings.nbytes / (1024 * 1024), 3),
            "explained_variance": round(self.explained_variance, 4),
            "top_terms": self.top_terms[:25],
        }


class TextVectorizer:
    """Fits TF-IDF and derives dense LSA embeddings.

    The fitted vectoriser is retained so that new documents can be transformed
    with the *same* vocabulary and IDF weights. Re-fitting per batch would make
    vectors from different batches incomparable, which quietly breaks any
    downstream model — a subtle bug worth designing out.
    """

    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._lsa_pipeline: Any = None

    # -- fitting ------------------------------------------------------------- #
    def fit_transform(self, texts: list[str]) -> VectorizerArtifacts:
        """Fit on a corpus and return its vectors.

        Raises:
            ValueError: if the corpus is empty.
        """
        if not texts:
            raise ValueError("cannot vectorise an empty corpus")

        tfidf_config = self._config.tfidf
        # min_df must not exceed the corpus size, or sklearn prunes the entire
        # vocabulary and raises an opaque error. Small runs and tests hit this.
        effective_min_df = min(tfidf_config.min_df, max(len(texts) // 10, 1))

        self._tfidf = TfidfVectorizer(
            max_features=tfidf_config.max_features,
            min_df=effective_min_df,
            max_df=tfidf_config.max_df,
            ngram_range=(tfidf_config.ngram_range[0], tfidf_config.ngram_range[1]),
            sublinear_tf=tfidf_config.sublinear_tf,
            stop_words=list(MARKET_STOP_WORDS),
            # Tokens of 2+ word characters: keeps "ce"/"pe" (real derivative
            # shorthand) while dropping single stray letters.
            token_pattern=r"(?u)\b\w\w+\b",
            strip_accents=None,  # Devanagari must not be stripped to ASCII
            lowercase=True,
            dtype=np.float32,  # half the memory of the float64 default
        )

        with timer("vectorize.tfidf", context={"documents": len(texts)}):
            matrix = self._tfidf.fit_transform(texts)

        matrix = sparse.csr_matrix(matrix)
        vocabulary_size = len(self._tfidf.vocabulary_)
        logger.info(
            "TF-IDF: %d documents x %d terms, %d non-zero (%.4f%% dense)",
            matrix.shape[0],
            matrix.shape[1],
            matrix.nnz,
            100.0 * matrix.nnz / max(matrix.shape[0] * matrix.shape[1], 1),
            **log_context(documents=matrix.shape[0], vocabulary=vocabulary_size),
        )

        embeddings, explained = self._fit_embeddings(matrix)
        return VectorizerArtifacts(
            tfidf_matrix=matrix,
            embeddings=embeddings,
            vocabulary_size=vocabulary_size,
            explained_variance=explained,
            top_terms=self.top_terms(matrix),
        )

    def _fit_embeddings(self, matrix: sparse.csr_matrix) -> tuple[np.ndarray, float]:
        """Reduce TF-IDF to dense LSA vectors.

        The component count is clamped below ``min(n_samples, n_features)``;
        TruncatedSVD raises otherwise, and a small run would crash the pipeline
        for no good reason.
        """
        requested = self._config.embeddings.n_components
        limit = min(matrix.shape[0], matrix.shape[1]) - 1
        components = max(min(requested, limit), 1)

        if components < requested:
            logger.info(
                "reducing SVD components from %d to %d for a %dx%d matrix",
                requested, components, matrix.shape[0], matrix.shape[1],
            )

        self._svd = TruncatedSVD(
            n_components=components,
            random_state=self._config.embeddings.random_state,
            # Randomised SVD: O(n · k) rather than the O(n · min(n,m)) of an
            # exact decomposition, and the accuracy loss is irrelevant when the
            # output feeds a downstream aggregate.
            algorithm="randomized",
            n_iter=5,
        )
        # L2 normalisation after SVD is what makes the dot product a cosine
        # similarity, which is the only meaningful metric in LSA space.
        self._lsa_pipeline = make_pipeline(self._svd, Normalizer(copy=False))

        with timer("vectorize.svd", context={"components": components}):
            embeddings = self._lsa_pipeline.fit_transform(matrix).astype(np.float32)

        explained = float(self._svd.explained_variance_ratio_.sum())
        logger.info(
            "LSA embeddings: %d dims capturing %.1f%% of variance",
            components, 100.0 * explained,
            **log_context(components=components, explained_variance=round(explained, 4)),
        )
        return embeddings, explained

    # -- reuse --------------------------------------------------------------- #
    def transform(self, texts: list[str]) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Vectorise new documents with the already-fitted vocabulary."""
        if self._tfidf is None or self._lsa_pipeline is None:
            raise RuntimeError("fit_transform must be called before transform")
        matrix = sparse.csr_matrix(self._tfidf.transform(texts))
        return matrix, self._lsa_pipeline.transform(matrix).astype(np.float32)

    def top_terms(
        self, matrix: sparse.csr_matrix, *, limit: int = 40
    ) -> list[tuple[str, float]]:
        """Highest aggregate TF-IDF mass terms in the corpus.

        Summing a sparse matrix along axis 0 stays sparse-aware and never
        materialises the dense form — the whole point of keeping it sparse.
        """
        if self._tfidf is None or matrix.nnz == 0:
            return []
        totals = np.asarray(matrix.sum(axis=0)).ravel()
        names = self._tfidf.get_feature_names_out()
        top_indices = np.argsort(totals)[::-1][:limit]
        return [(str(names[i]), round(float(totals[i]), 4)) for i in top_indices]

    def term_polarity_table(
        self, matrix: sparse.csr_matrix, polarity: np.ndarray, *, limit: int = 25
    ) -> pd.DataFrame:
        """Associate each term with the mean sentiment of documents using it.

        Computed as a single sparse matrix-vector product — ``Xᵀ · polarity``
        divided by the per-term document count — rather than looping over
        terms. That is one BLAS-backed operation instead of a Python loop over
        20,000 columns.
        """
        if self._tfidf is None or matrix.nnz == 0:
            return pd.DataFrame(columns=["term", "documents", "mean_polarity", "weight"])

        binary = matrix.copy()
        binary.data = np.ones_like(binary.data)
        document_counts = np.asarray(binary.sum(axis=0)).ravel()
        polarity_sums = binary.T @ np.asarray(polarity, dtype=np.float64)

        with np.errstate(invalid="ignore", divide="ignore"):
            mean_polarity = np.where(
                document_counts > 0, polarity_sums / document_counts, 0.0
            )

        names = self._tfidf.get_feature_names_out()
        weights = np.asarray(matrix.sum(axis=0)).ravel()
        order = np.argsort(weights)[::-1][:limit]

        return pd.DataFrame(
            {
                "term": [str(names[i]) for i in order],
                "documents": document_counts[order].astype(int),
                "mean_polarity": np.round(mean_polarity[order], 4),
                "weight": np.round(weights[order], 4),
            }
        )

    @property
    def vocabulary_size(self) -> int:
        return len(self._tfidf.vocabulary_) if self._tfidf else 0


def hashing_vectorize(
    texts: list[str], *, n_features: int = 2**18, ngram_range: tuple[int, int] = (1, 2)
) -> sparse.csr_matrix:
    """Vectorise with the hashing trick — the scale-out path.

    No vocabulary is built or stored, so this is single-pass, has memory bounded
    by ``n_features`` regardless of corpus size, and is embarrassingly
    parallel: independent workers produce vectors in the same space without
    exchanging anything. That is what makes distributed vectorisation possible.

    The tradeoff is interpretability — dimension 91,337 cannot be mapped back
    to a term — and a small collision rate. At 2^18 features with a ~20k-term
    vocabulary the collision probability is under 8%, and the affected
    dimensions are the rare terms that contribute least.
    """
    vectorizer = HashingVectorizer(
        n_features=n_features,
        ngram_range=ngram_range,
        alternate_sign=False,  # keep values non-negative for TF-IDF-like use
        norm="l2",
        stop_words=list(MARKET_STOP_WORDS),
        dtype=np.float32,
    )
    with timer("vectorize.hashing", context={"documents": len(texts)}):
        return sparse.csr_matrix(vectorizer.transform(texts))
