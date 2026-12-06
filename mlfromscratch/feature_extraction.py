"""Turning raw text into numeric features (bag of words)."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .base import BaseEstimator, check_is_fitted


class CountVectorizer(BaseEstimator):
    """Convert documents into a matrix of token counts ("bag of words").

    Each column is one vocabulary word; entry ``[i, j]`` counts how often word ``j``
    occurs in document ``i``. Word order is ignored.

    Parameters
    ----------
    lowercase : bool
        Lower-case the text before tokenising.
    token_pattern : str
        Regex that defines a token. The default keeps words of 2+ letters/digits.
    min_df : int
        Ignore words that appear in fewer than ``min_df`` documents (removes typos and rare noise).
    max_features : int or None
        Keep only the ``max_features`` most frequent words.
    stop_words : iterable of str or None
        Words to drop entirely (e.g. "the", "and").
    dtype : NumPy dtype
        Dtype of the returned count matrix.
    """

    def __init__(self, lowercase: bool = True, token_pattern: str = r"(?u)\b\w\w+\b",
                 min_df: int = 1, max_features=None, stop_words=None, dtype=np.int32):
        self.lowercase = lowercase
        self.token_pattern = token_pattern
        self.min_df = min_df
        self.max_features = max_features
        self.stop_words = stop_words
        self.dtype = dtype

    def _tokenize(self, doc: str) -> list[str]:
        if self.lowercase:
            doc = doc.lower()
        tokens = re.findall(self.token_pattern, doc)
        if self.stop_words:
            stop = set(self.stop_words)
            tokens = [t for t in tokens if t not in stop]
        return tokens

    def fit(self, documents, y=None):
        doc_freq: Counter = Counter()
        term_freq: Counter = Counter()
        for doc in documents:
            tokens = self._tokenize(doc)
            term_freq.update(tokens)
            doc_freq.update(set(tokens))
        words = [w for w, df in doc_freq.items() if df >= self.min_df]
        if self.max_features is not None:
            # Most frequent first; ties broken alphabetically for reproducibility.
            words = sorted(words, key=lambda w: (-term_freq[w], w))[: self.max_features]
        self.vocabulary_ = {w: i for i, w in enumerate(sorted(words))}
        return self

    def transform(self, documents) -> np.ndarray:
        check_is_fitted(self, "vocabulary_")
        documents = list(documents)
        counts = np.zeros((len(documents), len(self.vocabulary_)), dtype=self.dtype)
        for i, doc in enumerate(documents):
            for token in self._tokenize(doc):
                j = self.vocabulary_.get(token)
                if j is not None:  # words not seen during fit are ignored
                    counts[i, j] += 1
        return counts

    def fit_transform(self, documents, y=None) -> np.ndarray:
        documents = list(documents)
        return self.fit(documents).transform(documents)

    def get_feature_names_out(self) -> np.ndarray:
        check_is_fitted(self, "vocabulary_")
        return np.array(sorted(self.vocabulary_, key=self.vocabulary_.get))
