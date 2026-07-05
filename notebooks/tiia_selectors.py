import numpy as np

from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectorMixin, f_classif
from sklearn.utils.validation import check_X_y, check_is_fitted

class NewFeatureSelector(SelectorMixin, BaseEstimator):
    def __init__(self, k=50, score_func=f_classif):
        self.k = k
        self.score_func = score_func

    def fit(self, X, y):
        X_checked, y_checked = check_X_y(X, y, accept_sparse=False)
        self.feature_names_in_ = np.asarray(X.columns if hasattr(X, "columns") else np.arange(X_checked.shape[1]))
        self.n_features_in_ = X_checked.shape[1]

        scores = self.score_func(X_checked, y_checked)
        if isinstance(scores, tuple):
            scores = scores[0]
        scores = np.asarray(scores, dtype=float)
        scores = np.nan_to_num(scores, nan=-np.inf)

        k = min(int(self.k), self.n_features_in_)
        order = np.argsort(scores)[::-1]
        support = np.zeros(self.n_features_in_, dtype=bool)
        support[order[:k]] = True

        self.scores_ = scores
        self.support_ = support
        self.selected_features_ = list(self.feature_names_in_[self.support_])
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(input_features)[self.support_]
