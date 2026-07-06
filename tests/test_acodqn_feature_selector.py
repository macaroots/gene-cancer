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
    assert 1 <= mask.sum() <= 5
    assert selector.support_.shape == (40,)
    assert 1 <= selector.selected_features_.shape[0] <= 5
    assert selector.best_score_ >= -1.0
    assert 1 <= selector.best_subset_.shape[0] <= 5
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
    assert lines[0] == (
        "selector,subset_size,macro_f1_mean,macro_f1_std,genes,fitness,suggested_by"
    )
    assert len(lines) > 1
    assert lines[1].startswith("acodqn,")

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
    original_subsets = set(selector.evaluation_cache_)
    cached_selector.fit(X, y)

    assert len(cached_selector.evaluation_cache_) >= len(selector.evaluation_cache_)
    assert original_subsets.issubset(set(cached_selector.evaluation_cache_))


def test_acodqn_selector_searches_below_best_cached_size(tmp_path):
    X, y = make_classification(
        n_samples=80,
        n_features=40,
        n_informative=5,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=17,
    )
    results_path = tmp_path / "subset_results.csv"
    genes = ",".join(str(index) for index in range(20))
    results_path.write_text(
        "selector,subset_size,macro_f1_mean,macro_f1_std,genes,fitness,suggested_by\n"
        f'acodqn,20,0.99,0.01,"{genes}",,ACODQN\n',
        encoding="utf-8",
    )

    selector = ACODQNFeatureSelector(
        n_features_to_select=50,
        n_ants=3,
        n_iterations=1,
        candidate_pool_size=30,
        scoring="macro_f1",
        cv=2,
        dqn_enabled=False,
        random_state=17,
        n_jobs=1,
        verbose=0,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    assert selector.max_features_to_select_ == 19
    evaluated_sizes = {
        metrics["n_features"]
        for subset, metrics in selector.evaluation_cache_.items()
        if subset != tuple(range(20))
    }
    assert evaluated_sizes
    assert max(evaluated_sizes) < 20


def test_acodqn_selector_ignores_other_selectors_in_shared_subset_cache(tmp_path):
    X, y = make_classification(
        n_samples=80,
        n_features=40,
        n_informative=5,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=23,
    )
    results_path = tmp_path / "subset_results.csv"
    gaql_genes = ",".join(str(index) for index in range(5))
    acodqn_genes = ",".join(str(index) for index in range(20))
    results_path.write_text(
        "selector,subset_size,macro_f1_mean,macro_f1_std,genes,fitness,suggested_by\n"
        f'gaql,5,1.0,0.0,"{gaql_genes}",0.99,GA+QL\n'
        f'acodqn,20,0.99,0.01,"{acodqn_genes}",,ACODQN\n',
        encoding="utf-8",
    )

    selector = ACODQNFeatureSelector(
        n_features_to_select=50,
        n_ants=3,
        n_iterations=1,
        candidate_pool_size=30,
        scoring="macro_f1",
        cv=2,
        dqn_enabled=False,
        random_state=23,
        n_jobs=1,
        verbose=0,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    assert tuple(range(5)) not in selector.evaluation_cache_
    assert tuple(range(20)) in selector.evaluation_cache_
    assert selector.max_features_to_select_ == 19
