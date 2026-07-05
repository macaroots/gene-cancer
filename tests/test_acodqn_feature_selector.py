import numpy as np
from sklearn.datasets import make_classification

from notebooks.aco_ql_feature_selector import ACODQNFeatureSelector


def test_acodqn_selector_fit_and_support_mask(tmp_path):
    X, y = make_classification(
        n_samples=120,
        n_features=40,
        n_informative=6,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=7,
    )

    selector = ACODQNFeatureSelector(
        n_features_to_select=5,
        n_ants=6,
        n_iterations=2,
        candidate_pool_size=12,
        seed_feature_sets=[np.array([0, 1, 2, 3])],
        scoring="macro_f1",
        cv=2,
        dqn_enabled=False,
        random_state=7,
        n_jobs=1,
        verbose=0,
        subset_results_path=tmp_path / "subsets.csv",
    )

    selector.fit(X, y)

    mask = selector._get_support_mask()

    assert mask.dtype == bool
    assert mask.sum() == 5
    assert selector.support_.shape == (40,)
    assert selector.selected_features_.shape[0] == 5
    assert selector.best_score_ >= -1.0
    assert selector.best_subset_.shape[0] == 5
    assert len(selector.history_) == 2


def test_acodqn_selector_saves_and_reuses_subset_cache(tmp_path):
    X, y = make_classification(
        n_samples=80,
        n_features=30,
        n_informative=5,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=11,
    )
    results_path = tmp_path / "subset_results.csv"

    selector = ACODQNFeatureSelector(
        n_features_to_select=4,
        n_ants=3,
        n_iterations=1,
        candidate_pool_size=10,
        seed_feature_sets=[np.array([0, 1, 2, 3])],
        scoring="macro_f1",
        cv=2,
        dqn_enabled=False,
        random_state=11,
        n_jobs=1,
        verbose=0,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    lines = results_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "subset_size,macro_f1_mean,macro_f1_std,genes"
    assert len(lines) > 1

    cached_selector = ACODQNFeatureSelector(
        n_features_to_select=4,
        n_ants=1,
        n_iterations=1,
        candidate_pool_size=10,
        seed_feature_sets=[np.array([0, 1, 2, 3])],
        scoring="macro_f1",
        cv=2,
        dqn_enabled=False,
        random_state=11,
        n_jobs=1,
        verbose=0,
        subset_results_path=results_path,
    )
    cached_selector.fit(X, y)

    assert len(cached_selector.evaluation_cache_) >= len(selector.evaluation_cache_)
    assert cached_selector._cache_hits_ >= 1
