"""Genetic Algorithm + Q-Learning feature selector.

This module provides ``GAQLFeatureSelector``, a scikit-learn compatible
selector for high-dimensional classification tasks such as gene-expression
cancer datasets. The genetic algorithm explores feature subsets globally,
while Q-learning learns which mutation/local-search operators are useful for
the current search state.
"""

from __future__ import annotations

import csv
from numbers import Integral
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class GAQLFeatureSelector(SelectorMixin, BaseEstimator):
    """Select features with a Genetic Algorithm guided by Q-learning.

    Parameters
    ----------
    estimator : estimator object, default=None
        Supervised estimator used inside cross-validation. If ``None``, a
        ``LinearSVC`` is used.
    scoring : str or callable, default="accuracy"
        Scikit-learn scoring strategy passed to ``cross_val_score``.
    cv : int or cross-validation splitter, default=5
        Cross-validation strategy.
    population_size : int, default=40
        Number of subsets kept in each generation.
    generations : int, default=50
        Number of generations evaluated.
    min_features : int, default=3
        Minimum number of selected features in any individual.
    max_features : int, default=80
        Maximum number of selected features in any individual.
    lambda_features : float, default=0.001
        Penalty strength for larger subsets.
    initial_subsets : list of iterables, default=None
        Prior feature subsets used to seed the population and gene frequency.
        Each feature can be given as a positional index or, when ``X`` has
        column names, as the exact feature name.
    initial_subset_sample_sizes : iterable of int, default=(3, 5, 8, 12)
        Small subset sizes sampled from ``initial_subsets`` during population
        initialization. This adds pressure toward compact solutions from the
        start instead of only perturbing large prior subsets.
    candidate_pool : iterable, default=None
        Feature indices or names preferred by random and local-search operators.
    allow_outside_pool : bool, default=False
        Whether operators may sample features outside ``candidate_pool``.
    n_jobs : int, default=None
        Parallel jobs passed to ``cross_val_score``.
    random_state : int, RandomState instance or None, default=None
        Random seed.
    subset_results_path : str or path-like, default="subset_results.csv"
        CSV file where evaluated subsets are appended. The ``suggested_by``
        column indicates whether each subset was proposed by the genetic
        algorithm (``GA``), Q-learning local search (``QL``), or both.

    Notes
    -----
    Q-learning actions do not choose genes directly. They choose compact
    mutation operators such as ``add_frequent_gene``, ``remove_redundant`` and
    ``swap_from_pool``. This keeps the action space small even when the input
    has tens of thousands of genes.
    """

    ACTIONS = (
        "add_random",
        "add_from_pool",
        "add_frequent_gene",
        "remove_random",
        "remove_low_importance",
        "remove_redundant",
        "swap_random",
        "swap_from_pool",
        "shrink",
        "expand",
    )

    def __init__(
        self,
        estimator=None,
        scoring="accuracy",
        cv=5,
        population_size=40,
        generations=50,
        min_features=3,
        max_features=80,
        lambda_features=0.001,
        initial_subsets=None,
        initial_subset_sample_sizes=(3, 5, 8, 12),
        candidate_pool=None,
        allow_outside_pool=False,
        n_jobs=None,
        random_state=None,
        q_alpha=0.1,
        q_gamma=0.9,
        q_epsilon=0.2,
        q_epsilon_decay=0.99,
        q_min_epsilon=0.02,
        elite_fraction=0.15,
        tournament_size=3,
        mutation_rate=1.0,
        use_redundancy=False,
        score_tolerance=1e-4,
        shrink_bonus=0.002,
        expand_penalty=0.001,
        outside_pool_fraction=0.1,
        subset_results_path="subset_results.csv",
    ):
        self.estimator = estimator
        self.scoring = scoring
        self.cv = cv
        self.population_size = population_size
        self.generations = generations
        self.min_features = min_features
        self.max_features = max_features
        self.lambda_features = lambda_features
        self.initial_subsets = initial_subsets
        self.initial_subset_sample_sizes = initial_subset_sample_sizes
        self.candidate_pool = candidate_pool
        self.allow_outside_pool = allow_outside_pool
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.q_alpha = q_alpha
        self.q_gamma = q_gamma
        self.q_epsilon = q_epsilon
        self.q_epsilon_decay = q_epsilon_decay
        self.q_min_epsilon = q_min_epsilon
        self.elite_fraction = elite_fraction
        self.tournament_size = tournament_size
        self.mutation_rate = mutation_rate
        self.use_redundancy = use_redundancy
        self.score_tolerance = score_tolerance
        self.shrink_bonus = shrink_bonus
        self.expand_penalty = expand_penalty
        self.outside_pool_fraction = outside_pool_fraction
        self.subset_results_path = subset_results_path

    def fit(self, X, y):
        """Run the GA + Q-learning search and store the best subset."""
        X_checked, y_checked = check_X_y(X, y, accept_sparse=False)
        self.feature_names_in_ = np.asarray(
            X.columns if hasattr(X, "columns") else np.arange(X_checked.shape[1])
        )
        self.n_features_in_ = X_checked.shape[1]
        self._build_feature_lookup()
        self._rng = check_random_state(self.random_state)
        self._validate_search_params()

        self._estimator_template_ = (
            LinearSVC(max_iter=5000, dual=False)
            if self.estimator is None
            else clone(self.estimator)
        )
        self._all_features_ = np.arange(self.n_features_in_, dtype=int)
        self.candidate_pool_ = self._sanitize_pool(self.candidate_pool)
        self.initial_subsets_ = self._sanitize_initial_subsets(self.initial_subsets)
        self.initial_subset_sample_sizes_ = self._sanitize_sample_sizes(
            self.initial_subset_sample_sizes
        )
        self.gene_frequency_ = self._compute_gene_frequency(self.initial_subsets_)

        self.evaluation_cache_ = {}
        self._importance_cache_ = {}
        self.q_table_ = {}
        self.q_epsilon_ = float(self.q_epsilon)
        self.history_ = []
        self.best_subset_ = tuple()
        self.best_score_ = -np.inf
        self.best_fitness_ = -np.inf
        self._loaded_evaluations_ = 0
        self._saved_evaluations_ = 0
        self._ql_suggested_subsets_ = set()
        self.subset_results_path_ = (
            Path(self.subset_results_path) if self.subset_results_path is not None else None
        )
        self._load_evaluation_cache_from_csv()

        population = self._initialize_population()

        for generation in range(1, self.generations_ + 1):
            evaluated = self._evaluate_population(population, X_checked, y_checked)
            self._record_history(generation, evaluated)

            if generation == self.generations_:
                break

            population = self._next_generation(evaluated, X_checked, y_checked)
            self.q_epsilon_ = max(
                float(self.q_min_epsilon),
                self.q_epsilon_ * float(self.q_epsilon_decay),
            )

        if not self.best_subset_:
            first = self._repair_individual(set())
            metrics = self._evaluate_individual(
                first, X_checked, y_checked, suggested_by="GA"
            )
            self._update_best(first, metrics)

        self.support_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_mask_[list(self.best_subset_)] = True
        self.selected_features_ = list(self.feature_names_in_[self.support_mask_])
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_mask_")
        return self.support_mask_

    def transform(self, X):
        """Reduce X to the selected feature columns."""
        check_is_fitted(self, "support_mask_")
        X_checked = check_array(X, accept_sparse=False)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_checked.shape[1]} features, but this selector was "
                f"fit with {self.n_features_in_} features."
            )
        return X_checked[:, self.support_mask_]

    def get_selected_features(self):
        """Return selected feature names when available, otherwise indices."""
        check_is_fitted(self, "support_mask_")
        return list(self.selected_features_)

    def get_history(self):
        """Return a copy of the per-generation search history."""
        check_is_fitted(self, "history_")
        return [dict(row) for row in self.history_]

    def get_feature_names_out(self, input_features=None):
        """Return output feature names for scikit-learn compatibility."""
        check_is_fitted(self, "support_mask_")
        if input_features is None:
            input_features = self.feature_names_in_
        input_features = np.asarray(input_features)
        if input_features.shape[0] != self.n_features_in_:
            raise ValueError(
                f"input_features has length {input_features.shape[0]}, expected "
                f"{self.n_features_in_}."
            )
        return input_features[self.support_mask_]

    def _validate_search_params(self):
        if int(self.population_size) < 2:
            raise ValueError("population_size must be at least 2.")
        if int(self.generations) < 1:
            raise ValueError("generations must be at least 1.")
        if int(self.min_features) < 1:
            raise ValueError("min_features must be at least 1.")

        self.population_size_ = int(self.population_size)
        self.generations_ = int(self.generations)
        self.min_features_ = int(self.min_features)
        raw_max_features = (
            self.n_features_in_ if self.max_features is None else int(self.max_features)
        )
        self.max_features_ = min(raw_max_features, self.n_features_in_)

        if self.min_features_ > self.n_features_in_:
            raise ValueError("min_features cannot exceed the number of features.")
        if self.max_features_ < self.min_features_:
            raise ValueError("max_features must be >= min_features.")
        if float(self.lambda_features) < 0:
            raise ValueError("lambda_features must be non-negative.")
        if not 0 < float(self.elite_fraction) <= 1:
            raise ValueError("elite_fraction must be in the interval (0, 1].")
        if int(self.tournament_size) < 2:
            raise ValueError("tournament_size must be at least 2.")
        if not 0 <= float(self.mutation_rate) <= 1:
            raise ValueError("mutation_rate must be in the interval [0, 1].")
        if not 0 < float(self.q_alpha) <= 1:
            raise ValueError("q_alpha must be in the interval (0, 1].")
        if not 0 <= float(self.q_gamma) <= 1:
            raise ValueError("q_gamma must be in the interval [0, 1].")
        if not 0 <= float(self.q_epsilon) <= 1:
            raise ValueError("q_epsilon must be in the interval [0, 1].")
        if not 0 < float(self.q_epsilon_decay) <= 1:
            raise ValueError("q_epsilon_decay must be in the interval (0, 1].")
        if not 0 <= float(self.q_min_epsilon) <= 1:
            raise ValueError("q_min_epsilon must be in the interval [0, 1].")
        if float(self.score_tolerance) < 0:
            raise ValueError("score_tolerance must be non-negative.")
        if not 0 <= float(self.outside_pool_fraction) <= 1:
            raise ValueError("outside_pool_fraction must be in the interval [0, 1].")

    def _sanitize_sample_sizes(self, sizes):
        if sizes is None:
            return []
        clean_sizes = []
        for size in sizes:
            size = int(size)
            if self.min_features_ <= size <= self.max_features_:
                clean_sizes.append(size)
        return sorted(set(clean_sizes))

    def _sanitize_pool(self, candidate_pool):
        if candidate_pool is None:
            return self._all_features_.copy()

        pool = self._sanitize_feature_refs(candidate_pool, context="candidate_pool")
        if pool.size == 0:
            warnings.warn(
                "candidate_pool has no valid feature references; falling back to all features.",
                RuntimeWarning,
            )
            return self._all_features_.copy()

        if pool.size < self.min_features_ and not self.allow_outside_pool:
            warnings.warn(
                "candidate_pool has fewer entries than min_features; outside "
                "features will be used only when needed to keep individuals valid.",
                RuntimeWarning,
            )
        return pool

    def _sanitize_initial_subsets(self, initial_subsets):
        if initial_subsets is None:
            return []

        subsets = self._as_reference_list(initial_subsets)
        if all(self._is_scalar_feature_ref(item) for item in subsets):
            subsets = [subsets]

        clean_subsets = []
        for subset in subsets:
            indices = self._sanitize_feature_refs(subset, context="initial_subsets")
            if indices.size:
                clean_subsets.append(tuple(indices.tolist()))
        return clean_subsets

    def _build_feature_lookup(self):
        lookup = {}
        duplicated = set()
        for index, name in enumerate(self.feature_names_in_):
            keys = tuple(dict.fromkeys((name, str(name))))
            for key in keys:
                if key in lookup:
                    duplicated.add(key)
                else:
                    lookup[key] = index

        for key in duplicated:
            lookup.pop(key, None)

        self._feature_index_by_name_ = lookup
        self._ambiguous_feature_names_ = duplicated

    def _sanitize_feature_refs(self, refs, context="feature references"):
        if refs is None:
            return np.array([], dtype=int)

        indices = []
        invalid_count = 0
        ambiguous_count = 0
        for ref in self._as_reference_list(refs):
            index, status = self._feature_ref_to_index(ref)
            if status == "ok":
                indices.append(index)
            elif status == "ambiguous":
                ambiguous_count += 1
            else:
                invalid_count += 1

        if invalid_count:
            warnings.warn(
                f"{context} contains {invalid_count} unknown or out-of-range "
                "feature reference(s); they were ignored.",
                RuntimeWarning,
            )
        if ambiguous_count:
            warnings.warn(
                f"{context} contains {ambiguous_count} ambiguous duplicated "
                "feature name(s); they were ignored.",
                RuntimeWarning,
            )

        return np.unique(np.asarray(indices, dtype=int))

    def _feature_ref_to_index(self, ref):
        if isinstance(ref, Integral) and not isinstance(ref, bool):
            index = int(ref)
            if 0 <= index < self.n_features_in_:
                return index, "ok"
            return None, "invalid"

        try:
            is_ambiguous = ref in self._ambiguous_feature_names_
        except TypeError:
            is_ambiguous = False

        if is_ambiguous or str(ref) in self._ambiguous_feature_names_:
            return None, "ambiguous"

        try:
            index = self._feature_index_by_name_.get(ref)
        except TypeError:
            index = None
        if index is not None:
            return int(index), "ok"

        ref_as_text = str(ref)
        if ref_as_text in self._feature_index_by_name_:
            return int(self._feature_index_by_name_[ref_as_text]), "ok"

        return None, "invalid"

    def _as_reference_list(self, refs):
        if refs is None:
            return []
        if self._is_scalar_feature_ref(refs):
            return [refs]
        return list(refs)

    def _is_scalar_feature_ref(self, value):
        return isinstance(value, (str, bytes)) or (
            isinstance(value, Integral) and not isinstance(value, bool)
        )

    def _compute_gene_frequency(self, initial_subsets):
        frequency = np.zeros(self.n_features_in_, dtype=float)
        for subset in initial_subsets:
            frequency[list(subset)] += 1.0
        if frequency.max() > 0:
            frequency /= frequency.max()
        return frequency

    def _initialize_population(self):
        population = []
        seen = set()

        for subset in self.initial_subsets_:
            individual = self._repair_individual(set(subset))
            self._append_individual(population, seen, individual)
            if len(population) >= self.population_size_:
                return population

        for subset in self.initial_subsets_:
            for size in self.initial_subset_sample_sizes_:
                individual = self._sample_from_initial_subset(subset, size)
                self._append_individual(population, seen, individual)
                if len(population) >= self.population_size_:
                    return population

        perturbation_budget = min(
            self.population_size_ - len(population),
            max(len(self.initial_subsets_) * 2, self.population_size_ // 3),
        )
        for _ in range(perturbation_budget):
            if not self.initial_subsets_:
                break
            base = set(self.initial_subsets_[self._rng.randint(len(self.initial_subsets_))])
            individual = self._perturb_initial_subset(base)
            self._append_individual(population, seen, individual)
            if len(population) >= self.population_size_:
                return population

        max_attempts = self.population_size_ * 30
        attempts = 0
        while len(population) < self.population_size_ and attempts < max_attempts:
            attempts += 1
            individual = self._random_individual()
            self._append_individual(population, seen, individual)

        while len(population) < self.population_size_:
            population.append(self._random_individual())

        return population

    def _sample_from_initial_subset(self, subset, size):
        subset = np.array(sorted(set(subset)), dtype=int)
        size = min(max(int(size), self.min_features_), self.max_features_, subset.size)
        if size <= 0:
            return self._random_individual()

        weights = self.gene_frequency_[subset]
        if np.any(weights > 0):
            weights = weights / weights.sum()
            selected = self._rng.choice(subset, size=size, replace=False, p=weights)
        else:
            selected = self._rng.choice(subset, size=size, replace=False)
        return self._repair_individual(set(selected.tolist()))

    def _append_individual(self, population, seen, individual):
        key = tuple(sorted(individual))
        if key not in seen:
            population.append(set(key))
            seen.add(key)

    def _perturb_initial_subset(self, subset):
        individual = set(subset)
        n_changes = max(1, int(np.ceil(0.1 * max(len(individual), self.min_features_))))
        for _ in range(n_changes):
            action = self._rng.choice(
                ["add_from_pool", "remove_random", "swap_from_pool", "add_frequent_gene"]
            )
            individual = self._apply_action(individual, action, X=None, y=None)
        return self._repair_individual(individual)

    def _random_individual(self):
        max_size = self._max_random_size()
        size = self._rng.randint(self.min_features_, max_size + 1)

        use_outside = (
            self.allow_outside_pool
            and self.candidate_pool_.size < self.n_features_in_
            and self._rng.rand() < float(self.outside_pool_fraction)
        )
        if use_outside:
            pool = self._all_features_
        else:
            pool = self.candidate_pool_

        if pool.size < size:
            pool = self._all_features_
        selected = self._rng.choice(pool, size=size, replace=False)
        return self._repair_individual(set(selected.tolist()))

    def _max_random_size(self):
        if (
            self.candidate_pool is not None
            and not self.allow_outside_pool
            and self.candidate_pool_.size >= self.min_features_
        ):
            return min(self.max_features_, self.candidate_pool_.size)
        return self.max_features_

    def _repair_individual(self, individual):
        repaired = set(int(i) for i in individual if 0 <= int(i) < self.n_features_in_)

        if (
            self.candidate_pool is not None
            and not self.allow_outside_pool
            and self.candidate_pool_.size >= self.min_features_
        ):
            pool_set = set(self.candidate_pool_.tolist())
            repaired = repaired.intersection(pool_set)

        if len(repaired) > self.max_features_:
            repaired = set(
                self._rng.choice(
                    np.array(sorted(repaired), dtype=int),
                    size=self.max_features_,
                    replace=False,
                ).tolist()
            )

        while len(repaired) < self.min_features_:
            added = self._add_gene(repaired, source="pool")
            if added == repaired:
                added = self._add_gene(repaired, source="all")
            if added == repaired:
                break
            repaired = added

        return set(sorted(repaired))

    def _evaluate_population(self, population, X, y):
        evaluated = []
        for individual in population:
            repaired = self._repair_individual(individual)
            key = tuple(sorted(repaired))
            suggested_by = "QL" if key in self._ql_suggested_subsets_ else "GA"
            metrics = self._evaluate_individual(
                repaired, X, y, suggested_by=suggested_by
            )
            self._update_best(repaired, metrics)
            evaluated.append((repaired, metrics))
        evaluated.sort(key=lambda item: item[1]["fitness"], reverse=True)
        return evaluated

    def _evaluate_individual(self, individual, X, y, suggested_by="GA"):
        repaired = self._repair_individual(individual)
        key = tuple(sorted(repaired))
        if "QL" in self._source_set(suggested_by):
            self._ql_suggested_subsets_.add(key)
        if key in self.evaluation_cache_:
            self._register_evaluation_source(key, suggested_by)
            return self.evaluation_cache_[key]

        if not key:
            metrics = {
                "score": -np.inf,
                "score_std": 0.0,
                "fitness": -np.inf,
                "n_features": 0,
                "suggested_by": self._normalize_source(suggested_by),
            }
            self.evaluation_cache_[key] = metrics
            self._append_evaluation_result(key, metrics)
            return metrics

        X_subset = X[:, list(key)]
        try:
            scores = cross_val_score(
                clone(self._estimator_template_),
                X_subset,
                y,
                scoring=self.scoring,
                cv=self.cv,
                n_jobs=self.n_jobs,
                error_score=np.nan,
            )
            score = float(np.nanmean(scores))
            score_std = float(np.nanstd(scores))
            if not np.isfinite(score):
                score = -np.inf
            if not np.isfinite(score_std):
                score_std = 0.0
        except Exception:
            score = -np.inf
            score_std = 0.0

        penalty = float(self.lambda_features) * (len(key) / self.max_features_)
        fitness = score - penalty if np.isfinite(score) else -np.inf
        metrics = {
            "score": score,
            "score_std": score_std,
            "fitness": fitness,
            "n_features": len(key),
            "suggested_by": self._normalize_source(suggested_by),
        }
        self.evaluation_cache_[key] = metrics
        self._append_evaluation_result(key, metrics)
        return metrics

    def _update_best(self, individual, metrics):
        fitness = metrics["fitness"]
        best_size = len(self.best_subset_) if self.best_subset_ else np.inf
        is_first_valid_subset = not self.best_subset_
        is_better = fitness > self.best_fitness_
        is_tie_smaller = (
            np.isfinite(fitness)
            and np.isclose(fitness, self.best_fitness_)
            and metrics["n_features"] < best_size
        )
        if is_first_valid_subset or is_better or is_tie_smaller:
            self.best_subset_ = tuple(sorted(individual))
            self.best_score_ = float(metrics["score"])
            self.best_fitness_ = float(metrics["fitness"])

    def _record_history(self, generation, evaluated):
        fitness_values = np.array([item[1]["fitness"] for item in evaluated], dtype=float)
        finite_fitness = fitness_values[np.isfinite(fitness_values)]
        mean_fitness = float(finite_fitness.mean()) if finite_fitness.size else -np.inf
        best_individual, best_metrics = evaluated[0]
        self.history_.append(
            {
                "generation": int(generation),
                "best_fitness": float(best_metrics["fitness"]),
                "best_score": float(best_metrics["score"]),
                "best_n_features": int(len(best_individual)),
                "mean_fitness": mean_fitness,
                "epsilon": float(self.q_epsilon_),
            }
        )

    def _next_generation(self, evaluated, X, y):
        next_population = []
        elite_count = max(1, int(round(float(self.elite_fraction) * self.population_size_)))
        elite_count = min(elite_count, self.population_size_ - 1)

        for individual, _ in evaluated[:elite_count]:
            next_population.append(set(individual))

        while len(next_population) < self.population_size_:
            parent1 = self._tournament_select(evaluated)
            parent2 = self._tournament_select(evaluated)
            child = self._crossover(parent1, parent2)

            if self._rng.rand() < float(self.mutation_rate):
                old_metrics = self._evaluate_individual(
                    child, X, y, suggested_by="GA"
                )
                state = self._state_for(child, old_metrics["score"], 0.0, X)
                action = self._choose_q_action(state)
                mutated = self._apply_action(child, action, X, y)
                new_metrics = self._evaluate_individual(
                    mutated, X, y, suggested_by="QL"
                )
                improvement = self._safe_difference(
                    new_metrics["fitness"], old_metrics["fitness"]
                )
                next_state = self._state_for(mutated, new_metrics["score"], improvement, X)
                reward = self._reward(old_metrics, new_metrics)
                self._update_q(state, action, reward, next_state)
                self._update_best(mutated, new_metrics)
                child = mutated

            next_population.append(self._repair_individual(child))

        return next_population

    def _tournament_select(self, evaluated):
        tournament_size = min(int(self.tournament_size), len(evaluated))
        choices = self._rng.choice(len(evaluated), size=tournament_size, replace=False)
        winner_index = max(choices, key=lambda idx: evaluated[idx][1]["fitness"])
        return set(evaluated[winner_index][0])

    def _crossover(self, parent1, parent2):
        parent1 = set(parent1)
        parent2 = set(parent2)
        union = np.array(sorted(parent1.union(parent2)), dtype=int)
        common = set(parent1.intersection(parent2))

        if union.size == 0:
            return self._random_individual()

        max_size = min(self.max_features_, max(self.min_features_, union.size))
        target_size = self._rng.randint(self.min_features_, max_size + 1)
        child = set()

        if common:
            common_arr = np.array(sorted(common), dtype=int)
            keep_common = min(common_arr.size, target_size)
            mask = self._rng.rand(common_arr.size) < 0.7
            selected_common = common_arr[mask]
            if selected_common.size > keep_common:
                selected_common = self._rng.choice(
                    selected_common, size=keep_common, replace=False
                )
            child.update(selected_common.tolist())

        remaining = np.array([gene for gene in union if gene not in child], dtype=int)
        needed = max(0, target_size - len(child))
        if remaining.size and needed:
            chosen = self._rng.choice(
                remaining, size=min(needed, remaining.size), replace=False
            )
            child.update(chosen.tolist())

        return self._repair_individual(child)

    def _choose_q_action(self, state):
        self._ensure_q_state(state)
        if self._rng.rand() < self.q_epsilon_:
            return self.ACTIONS[self._rng.randint(len(self.ACTIONS))]
        action_index = int(np.argmax(self.q_table_[state]))
        return self.ACTIONS[action_index]

    def _update_q(self, state, action, reward, next_state):
        self._ensure_q_state(state)
        self._ensure_q_state(next_state)
        action_index = self.ACTIONS.index(action)
        old_value = self.q_table_[state][action_index]
        next_best = float(np.max(self.q_table_[next_state]))
        self.q_table_[state][action_index] = old_value + float(self.q_alpha) * (
            reward + float(self.q_gamma) * next_best - old_value
        )

    def _ensure_q_state(self, state):
        if state not in self.q_table_:
            self.q_table_[state] = np.zeros(len(self.ACTIONS), dtype=float)

    def _apply_action(self, individual, action, X=None, y=None):
        individual = self._repair_individual(set(individual))

        if action == "add_random":
            mutated = self._add_gene(individual, source="all")
        elif action == "add_from_pool":
            mutated = self._add_gene(individual, source="pool")
        elif action == "add_frequent_gene":
            mutated = self._add_gene(individual, source="frequent")
        elif action == "remove_random":
            mutated = self._remove_random(individual)
        elif action == "remove_low_importance":
            mutated = self._remove_low_importance(individual, X, y)
        elif action == "remove_redundant":
            mutated = self._remove_redundant(individual, X)
        elif action == "swap_random":
            mutated = self._swap_gene(individual, add_source="all")
        elif action == "swap_from_pool":
            mutated = self._swap_gene(individual, add_source="pool")
        elif action == "shrink":
            mutated = self._shrink(individual, X, y)
        elif action == "expand":
            mutated = self._expand(individual)
        else:
            mutated = individual

        return self._repair_individual(mutated)

    def _add_gene(self, individual, source="pool"):
        individual = set(individual)
        if len(individual) >= self.max_features_:
            return individual

        available = self._available_additions(individual, source=source)
        if available.size == 0:
            return individual

        if source == "frequent":
            weights = self.gene_frequency_[available]
            if np.any(weights > 0):
                weights = weights / weights.sum()
                gene = int(self._rng.choice(available, p=weights))
            else:
                gene = int(self._rng.choice(available))
        else:
            gene = int(self._rng.choice(available))

        individual.add(gene)
        return individual

    def _available_additions(self, individual, source="pool"):
        selected = set(individual)

        if source in {"pool", "frequent"}:
            pool = self.candidate_pool_
            if pool.size == 0:
                pool = self._all_features_
        else:
            if self.allow_outside_pool or self.candidate_pool is None:
                pool = self._all_features_
            else:
                pool = self.candidate_pool_

        available = np.array([gene for gene in pool if gene not in selected], dtype=int)
        if available.size == 0 and (
            self.allow_outside_pool or self.candidate_pool_.size < self.min_features_
        ):
            available = np.array(
                [gene for gene in self._all_features_ if gene not in selected],
                dtype=int,
            )
        return available

    def _remove_random(self, individual):
        individual = set(individual)
        if len(individual) <= self.min_features_:
            return individual
        gene = int(self._rng.choice(np.array(sorted(individual), dtype=int)))
        individual.remove(gene)
        return individual

    def _remove_low_importance(self, individual, X, y):
        individual = set(individual)
        if len(individual) <= self.min_features_:
            return individual
        selected = np.array(sorted(individual), dtype=int)
        importances = self._selected_importances(selected, X, y)
        gene = int(selected[int(np.argmin(importances))])
        individual.remove(gene)
        return individual

    def _remove_redundant(self, individual, X):
        individual = set(individual)
        if len(individual) <= self.min_features_ or X is None or not self.use_redundancy:
            return self._remove_random(individual)

        selected = np.array(sorted(individual), dtype=int)
        if selected.size < 2:
            return individual

        X_subset = X[:, selected]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X_subset, rowvar=False)
        corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
        if corr.ndim != 2:
            return self._remove_random(individual)

        np.fill_diagonal(corr, 0.0)
        mean_corr = corr.mean(axis=0)
        gene = int(selected[int(np.argmax(mean_corr))])
        individual.remove(gene)
        return individual

    def _swap_gene(self, individual, add_source="pool"):
        individual = set(individual)
        if len(individual) > self.min_features_:
            individual = self._remove_random(individual)
        individual = self._add_gene(individual, source=add_source)
        return individual

    def _shrink(self, individual, X, y):
        individual = set(individual)
        if len(individual) <= self.min_features_:
            return individual
        n_remove = max(1, int(np.ceil(0.1 * len(individual))))
        n_remove = min(n_remove, len(individual) - self.min_features_)
        for _ in range(n_remove):
            individual = self._remove_low_importance(individual, X, y)
        return individual

    def _expand(self, individual):
        individual = set(individual)
        if len(individual) >= self.max_features_:
            return individual
        n_add = max(1, int(np.ceil(0.1 * len(individual))))
        n_add = min(n_add, self.max_features_ - len(individual))
        for _ in range(n_add):
            source = "frequent" if self._rng.rand() < 0.7 else "pool"
            individual = self._add_gene(individual, source=source)
        return individual

    def _selected_importances(self, selected, X, y):
        key = tuple(selected.tolist())
        if key in self._importance_cache_:
            return self._importance_cache_[key]

        fallback = self.gene_frequency_[selected].astype(float)
        if not np.any(fallback > 0):
            fallback = self._rng.rand(selected.size)

        if X is None or y is None:
            self._importance_cache_[key] = fallback
            return fallback

        importances = None
        try:
            estimator = clone(self._estimator_template_)
            estimator.fit(X[:, selected], y)
            if hasattr(estimator, "coef_"):
                coef = np.asarray(estimator.coef_, dtype=float)
                importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            elif hasattr(estimator, "feature_importances_"):
                importances = np.asarray(estimator.feature_importances_, dtype=float)
        except Exception:
            importances = None

        if importances is None or importances.shape[0] != selected.size:
            importances = fallback

        importances = np.nan_to_num(importances, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.any(importances > 0):
            importances = fallback

        self._importance_cache_[key] = importances
        return importances

    def _state_for(self, individual, score, improvement, X):
        size = len(individual)
        size_ratio = size / max(1, self.max_features_)
        if size_ratio < 0.33:
            size_bin = "small"
        elif size_ratio < 0.67:
            size_bin = "medium"
        else:
            size_bin = "large"

        if not np.isfinite(score):
            score_bin = "invalid"
        elif score < 0.75:
            score_bin = "low"
        elif score < 0.9:
            score_bin = "medium"
        else:
            score_bin = "high"

        tolerance = float(self.score_tolerance)
        if improvement > tolerance:
            improvement_bin = "improved"
        elif improvement < -tolerance:
            improvement_bin = "worse"
        else:
            improvement_bin = "stable"

        redundancy = self._mean_abs_correlation(individual, X)
        if not self.use_redundancy:
            redundancy_bin = "off"
        elif redundancy < 0.3:
            redundancy_bin = "low"
        elif redundancy < 0.7:
            redundancy_bin = "medium"
        else:
            redundancy_bin = "high"

        return (size_bin, score_bin, improvement_bin, redundancy_bin)

    def _mean_abs_correlation(self, individual, X):
        if not self.use_redundancy or X is None or len(individual) < 2:
            return 0.0
        selected = np.array(sorted(individual), dtype=int)
        X_subset = X[:, selected]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X_subset, rowvar=False)
        corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
        if corr.ndim != 2:
            return 0.0
        upper = corr[np.triu_indices_from(corr, k=1)]
        return float(upper.mean()) if upper.size else 0.0

    def _reward(self, old_metrics, new_metrics):
        reward = self._safe_difference(new_metrics["fitness"], old_metrics["fitness"])
        old_score = old_metrics["score"]
        new_score = new_metrics["score"]
        old_size = old_metrics["n_features"]
        new_size = new_metrics["n_features"]

        score_preserved = (
            np.isfinite(old_score)
            and np.isfinite(new_score)
            and new_score >= old_score - float(self.score_tolerance)
        )
        if score_preserved and new_size < old_size:
            reward += float(self.shrink_bonus)
        if new_size > old_size and np.isfinite(new_score) and new_score <= old_score:
            reward -= float(self.expand_penalty)
        return float(reward)

    def _register_evaluation_source(self, subset, suggested_by):
        metrics = self.evaluation_cache_.get(tuple(sorted(subset)))
        if metrics is None:
            return

        previous = self._source_set(metrics.get("suggested_by"))
        current = self._source_set(suggested_by)
        combined = previous.union(current)
        normalized = self._format_source(combined)
        if normalized == metrics.get("suggested_by"):
            return

        metrics["suggested_by"] = normalized
        self._update_evaluation_result(tuple(sorted(subset)), metrics)

    def _load_evaluation_cache_from_csv(self):
        if self.subset_results_path_ is None or not self.subset_results_path_.exists():
            return
        if self.subset_results_path_.stat().st_size == 0:
            return

        loaded = 0
        try:
            self._ensure_subset_results_header()
            _, rows = self._read_subset_results()
            for row in rows:
                subset = self._row_to_subset(row)
                if not subset or subset in self.evaluation_cache_:
                    continue

                metrics = self._row_to_metrics(row, subset)
                self.evaluation_cache_[subset] = metrics
                self._update_best(subset, metrics)
                if "QL" in self._source_set(metrics.get("suggested_by")):
                    self._ql_suggested_subsets_.add(subset)
                loaded += 1
        except Exception as exc:
            warnings.warn(
                f"Could not load GAQL subset cache from {self.subset_results_path_}: {exc}",
                RuntimeWarning,
            )
            return

        self._loaded_evaluations_ = loaded

    def _row_to_subset(self, row):
        genes = str(row.get("genes", "")).strip()
        if not genes:
            return tuple()

        refs = [token.strip() for token in genes.split(",") if token.strip()]
        indices = self._csv_feature_refs_to_indices(refs)
        try:
            expected_size = int(row.get("subset_size", len(indices)))
        except Exception:
            expected_size = len(indices)

        if indices.size != expected_size:
            return tuple()
        return tuple(sorted(int(index) for index in indices))

    def _row_to_metrics(self, row, subset):
        score = self._safe_float(row.get("macro_f1_mean"), default=-np.inf)
        score_std = self._safe_float(row.get("macro_f1_std"), default=0.0)
        fitness = self._safe_float(row.get("fitness"), default=np.nan)
        if not np.isfinite(fitness):
            penalty = float(self.lambda_features) * (len(subset) / self.max_features_)
            fitness = score - penalty if np.isfinite(score) else -np.inf

        return {
            "score": score,
            "score_std": score_std,
            "fitness": fitness,
            "n_features": len(subset),
            "suggested_by": self._normalize_source(row.get("suggested_by"), default=""),
        }

    def _csv_feature_refs_to_indices(self, refs):
        indices = []
        for ref in refs:
            index, status = self._feature_ref_to_index(ref)
            if status == "ok":
                indices.append(index)
        return np.unique(np.asarray(indices, dtype=int))

    def _safe_float(self, value, default):
        try:
            result = float(value)
        except Exception:
            return default
        return result if np.isfinite(result) else default

    def _append_evaluation_result(self, subset, metrics):
        if self.subset_results_path_ is None:
            return
        try:
            self._ensure_subset_results_header()
            write_header = (
                not self.subset_results_path_.exists()
                or self.subset_results_path_.stat().st_size == 0
            )
            fieldnames = self._subset_result_fieldnames_for_write()
            with self.subset_results_path_.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=fieldnames, extrasaction="ignore"
                )
                if write_header:
                    writer.writeheader()
                writer.writerow(self._evaluation_result_row(subset, metrics))
                handle.flush()
                os.fsync(handle.fileno())
            self._saved_evaluations_ += 1
        except Exception as exc:
            warnings.warn(
                f"Could not save GAQL subset result to {self.subset_results_path_}: {exc}",
                RuntimeWarning,
            )

    def _update_evaluation_result(self, subset, metrics):
        if self.subset_results_path_ is None or not self.subset_results_path_.exists():
            return
        try:
            fieldnames, rows = self._read_subset_results()
            if not fieldnames:
                return
            target_subset = tuple(sorted(subset))
            updated = False
            for row in rows:
                if self._row_to_subset(row) == target_subset:
                    updated_row = self._evaluation_result_row(subset, metrics)
                    updated_row["selector"] = row.get("selector", updated_row["selector"])
                    row.update(updated_row)
                    updated = True
            if updated:
                self._write_subset_results(fieldnames, rows)
        except Exception as exc:
            warnings.warn(
                f"Could not update GAQL subset result in {self.subset_results_path_}: {exc}",
                RuntimeWarning,
            )

    def _ensure_subset_results_header(self):
        if self.subset_results_path_ is None:
            return
        self.subset_results_path_.parent.mkdir(parents=True, exist_ok=True)
        if not self.subset_results_path_.exists() or self.subset_results_path_.stat().st_size == 0:
            return

        fieldnames, rows = self._read_subset_results()
        desired = self._subset_result_fieldnames()
        if not fieldnames:
            return
        missing = [field for field in desired if field not in fieldnames]
        if not missing:
            return

        updated_fieldnames = list(fieldnames) + missing
        for row in rows:
            for field in missing:
                row.setdefault(field, "")
        self._write_subset_results(updated_fieldnames, rows)

    def _read_subset_results(self):
        with self.subset_results_path_.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = [dict(row) for row in reader]
        return fieldnames, rows

    def _write_subset_results(self, fieldnames, rows):
        with self.subset_results_path_.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())

    def _evaluation_result_row(self, subset, metrics):
        return {
            "selector": "gaql",
            "subset_size": int(len(subset)),
            "macro_f1_mean": float(metrics["score"]),
            "macro_f1_std": float(metrics.get("score_std", 0.0)),
            "fitness": float(metrics["fitness"]),
            "suggested_by": self._normalize_source(metrics.get("suggested_by")),
            "genes": self._format_subset_genes(subset),
        }

    def _subset_result_fieldnames(self):
        return [
            "selector",
            "subset_size",
            "macro_f1_mean",
            "macro_f1_std",
            "fitness",
            "suggested_by",
            "genes",
        ]

    def _subset_result_fieldnames_for_write(self):
        if (
            self.subset_results_path_ is not None
            and self.subset_results_path_.exists()
            and self.subset_results_path_.stat().st_size > 0
        ):
            fieldnames, _ = self._read_subset_results()
            if fieldnames:
                return fieldnames
        return self._subset_result_fieldnames()

    def _format_subset_genes(self, subset):
        return ",".join(str(self.feature_names_in_[int(index)]) for index in subset)

    def _normalize_source(self, suggested_by, default="GA"):
        return self._format_source(self._source_set(suggested_by), default=default)

    def _source_set(self, suggested_by):
        if suggested_by is None:
            return set()
        if isinstance(suggested_by, str):
            tokens = suggested_by.replace("+", ",").replace(";", ",").split(",")
        else:
            tokens = list(suggested_by)
        sources = {str(token).strip().upper() for token in tokens if str(token).strip()}
        return {source for source in sources if source in {"GA", "QL"}}

    def _format_source(self, sources, default="GA"):
        ordered = [source for source in ("GA", "QL") if source in sources]
        return "+".join(ordered) if ordered else default

    def _safe_difference(self, new_value, old_value):
        if np.isfinite(new_value) and np.isfinite(old_value):
            return float(new_value - old_value)
        if np.isfinite(new_value) and not np.isfinite(old_value):
            return 1.0
        if not np.isfinite(new_value) and np.isfinite(old_value):
            return -1.0
        return -0.1


if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.svm import LinearSVC

    X, y = make_classification(
        n_samples=160,
        n_features=300,
        n_informative=15,
        n_redundant=10,
        n_classes=2,
        random_state=42,
    )
    X = pd.DataFrame(X, columns=[f"gene_{index}" for index in range(X.shape[1])])

    prior_subsets = [
        [f"gene_{index}" for index in range(0, 20)],
        [f"gene_{index}" for index in range(10, 35)],
        [f"gene_{index}" for index in range(40, 65)],
    ]
    candidate_pool = sorted(set().union(*map(set, prior_subsets)))

    selector = GAQLFeatureSelector(
        estimator=LinearSVC(max_iter=5000, dual=False),
        scoring="accuracy",
        cv=3,
        population_size=12,
        generations=5,
        min_features=3,
        max_features=30,
        lambda_features=0.001,
        initial_subsets=prior_subsets,
        candidate_pool=candidate_pool,
        allow_outside_pool=True,
        random_state=42,
    )
    selector.fit(X, y)

    print("Selected indices:", selector.get_support(indices=True))
    print("Selected names:", selector.get_selected_features())
    print("Best score:", selector.best_score_)
    print("Best fitness:", selector.best_fitness_)
