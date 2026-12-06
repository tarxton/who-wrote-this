"""Classic models and their tuning grids.

Each entry of MODELS builds (pipeline, param_grid). The pipeline takes raw passage strings, so
feature extraction and scaling are refitted inside every training fold.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .features import FunctionWords, StyleFeatures, char_ngrams


class BurrowsDelta(BaseEstimator, ClassifierMixin):
    """Burrows' Delta: z-score word frequencies with the training mean and standard deviation,
    then assign each passage to the author whose mean z-score profile is closest in mean absolute
    difference (Manhattan distance divided by the number of words)."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        Z = (X - self.mean_) / self.std_
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack([Z[y == c].mean(axis=0) for c in self.classes_])
        return self

    def delta(self, X):
        Z = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return np.abs(Z[:, None, :] - self.centroids_[None, :, :]).mean(axis=2)

    def decision_function(self, X):
        return -self.delta(X)

    def predict(self, X):
        return self.classes_[self.delta(X).argmin(axis=1)]


def _text_features(char_max: int = 5000, fw_n: int = 200) -> FeatureUnion:
    """Character n-grams + function words; the inputs of logistic regression, SVM and the probe."""
    return FeatureUnion([
        ("char", char_ngrams(char_max)),
        ("fw", Pipeline([("freq", FunctionWords(fw_n)), ("scale", StandardScaler())])),
    ])


def majority(seed: int = 0):
    return Pipeline([("fw", FunctionWords(10)), ("clf", DummyClassifier(strategy="most_frequent"))]), {}


def delta(seed: int = 0):
    return (Pipeline([("fw", FunctionWords(200)), ("clf", BurrowsDelta())]),
            {"fw__n": [100, 200, 300, 500, 1000]})


def logreg(seed: int = 0):
    pipe = Pipeline([("features", _text_features()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed))])
    return pipe, {"features__char__max_features": [1000, 2000, 5000], "clf__C": [0.01, 0.1, 1.0]}


def svm(seed: int = 0):
    pipe = Pipeline([("features", _text_features()),
                     ("clf", LinearSVC(class_weight="balanced", random_state=seed))])
    return pipe, {"features__char__max_features": [1000, 2000, 5000], "clf__C": [0.001, 0.01, 0.1]}


def forest(seed: int = 0):
    pipe = Pipeline([
        ("features", FeatureUnion([("style", StyleFeatures()), ("fw", FunctionWords(200))])),
        ("clf", RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed)),
    ])
    return pipe, {"features__fw__n": [100, 300, 500], "clf__min_samples_leaf": [1, 5]}


# the country-group probe uses the logistic regression pipeline with country_group as the target
MODELS = {"majority": majority, "delta": delta, "logreg": logreg, "svm": svm, "forest": forest,
          "probe": logreg}
