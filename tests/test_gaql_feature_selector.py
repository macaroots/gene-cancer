import csv

from sklearn.datasets import make_classification

from notebooks.ga_ql_feature_selector import GAQLFeatureSelector


def test_gaql_selector_saves_subset_results_with_sources(tmp_path):
    X, y = make_classification(
        n_samples=70,
        n_features=24,
        n_informative=6,
        n_redundant=0,
        n_classes=2,
        random_state=23,
    )
    results_path = tmp_path / "subset_results.csv"

    selector = GAQLFeatureSelector(
        scoring="accuracy",
        cv=2,
        population_size=6,
        generations=2,
        min_features=2,
        max_features=6,
        mutation_rate=1.0,
        random_state=23,
        n_jobs=1,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    with results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows
    assert set(rows[0]) == {
        "selector",
        "subset_size",
        "macro_f1_mean",
        "macro_f1_std",
        "fitness",
        "suggested_by",
        "genes",
    }
    assert {row["selector"] for row in rows} == {"gaql"}
    assert {row["suggested_by"] for row in rows}.issubset({"GA", "QL", "GA+QL"})
    assert "GA" in {row["suggested_by"] for row in rows}
    assert any("QL" in row["suggested_by"] for row in rows)


def test_gaql_selector_updates_subset_source_when_ga_and_ql_suggest_same_subset(tmp_path):
    X, y = make_classification(
        n_samples=50,
        n_features=10,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        random_state=31,
    )
    results_path = tmp_path / "subset_results.csv"
    selector = GAQLFeatureSelector(
        scoring="accuracy",
        cv=2,
        population_size=4,
        generations=1,
        min_features=2,
        max_features=4,
        random_state=31,
        n_jobs=1,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    subset = next(iter(selector.evaluation_cache_))
    selector._evaluate_individual(set(subset), X, y, suggested_by="QL")

    with results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    genes = ",".join(str(index) for index in subset)
    matching = [row for row in rows if row["selector"] == "gaql" and row["genes"] == genes]

    assert matching
    assert matching[0]["suggested_by"] == "GA+QL"


def test_gaql_selector_reuses_subset_results_csv_cache_without_duplicate_rows(tmp_path):
    X, y = make_classification(
        n_samples=50,
        n_features=10,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        random_state=37,
    )
    results_path = tmp_path / "subset_results.csv"
    results_path.write_text(
        "selector,subset_size,macro_f1_mean,macro_f1_std,genes\n"
        'acodqn,2,0.88,0.03,"0,1"\n',
        encoding="utf-8",
    )

    selector = GAQLFeatureSelector(
        scoring="accuracy",
        cv=2,
        population_size=2,
        generations=1,
        min_features=2,
        max_features=3,
        initial_subsets=[[0, 1]],
        random_state=37,
        n_jobs=1,
        subset_results_path=results_path,
    )
    selector.fit(X, y)

    with results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    matching = [row for row in rows if row["genes"] == "0,1"]

    assert selector._loaded_evaluations_ == 1
    assert selector.evaluation_cache_[(0, 1)]["score"] == 0.88
    assert len(matching) == 1
    assert matching[0]["selector"] == "acodqn"
    assert matching[0]["suggested_by"] == "GA"
