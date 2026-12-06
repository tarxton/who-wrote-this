"""Feature extractors. All are sklearn transformers, so inside a Pipeline they are fitted on the
training part of each fold only (vocabularies, most-frequent-word lists, scaling)."""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

WORD = re.compile(r"\w+")
SENTENCE_END = re.compile(r"[.!?…]+")
PUNCTUATION = {"comma": ",", "period": ".", "semicolon": ";", "colon": ":", "exclamation": "!",
               "question": "?", "dash": "–", "hyphen": "-", "quote": '"', "paren": "(", "ellipsis": "..."}


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class FunctionWords(BaseEstimator, TransformerMixin):
    """Relative frequencies of the n most frequent words in the training passages."""

    def __init__(self, n: int = 200):
        self.n = n

    def fit(self, X, y=None):
        self.vectorizer_ = CountVectorizer(tokenizer=words, lowercase=False, token_pattern=None,
                                           max_features=self.n).fit(X)
        return self

    def transform(self, X):
        counts = self.vectorizer_.transform(X).toarray().astype(float)
        totals = np.array([len(words(t)) for t in X], dtype=float)[:, None]
        return counts / np.maximum(totals, 1)

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()


def char_ngrams(max_features: int = 5000, ngram_range=(3, 4)) -> TfidfVectorizer:
    """Character 3- and 4-grams across word boundaries, so spaces and punctuation are part of the
    n-grams; restricted to the most frequent ones in the training passages."""
    return TfidfVectorizer(analyzer="char", ngram_range=ngram_range, max_features=max_features,
                           lowercase=False, sublinear_tf=True)


class StyleFeatures(BaseEstimator, TransformerMixin):
    """Handcrafted style measures: sentence and word length, punctuation per word,
    vocabulary richness."""

    def fit(self, X, y=None):
        return self

    def _one(self, text: str) -> list[float]:
        ws = words(text)
        n = max(len(ws), 1)
        sentences = [s for s in SENTENCE_END.split(text) if WORD.search(s)]
        sent_len = [len(WORD.findall(s)) for s in sentences] or [0]
        word_len = [len(w) for w in ws] or [0]
        counts = {}
        for w in ws:
            counts[w] = counts.get(w, 0) + 1
        return [
            np.mean(sent_len), np.std(sent_len), len(sentences) / n,
            np.mean(word_len), np.std(word_len), np.mean([l >= 7 for l in word_len]),
            len(counts) / n,                                   # type-token ratio (passages have equal length)
            sum(c == 1 for c in counts.values()) / n,          # hapax legomena
            sum(w[:1].isupper() for w in WORD.findall(text)) / n,
            *[text.count(p) / n for p in PUNCTUATION.values()],
        ]

    def transform(self, X):
        return np.array([self._one(t) for t in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(["sent_len_mean", "sent_len_std", "sentences_per_word", "word_len_mean",
                         "word_len_std", "long_word_share", "type_token_ratio", "hapax_ratio",
                         "capitalised_share", *[f"punct_{k}" for k in PUNCTUATION]])
