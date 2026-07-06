from __future__ import annotations

import csv
from numbers import Integral
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectorMixin, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import LinearSVC
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class FeatureSelectionEnv:
    """Minimal gym-like environment for feature subset local search."""

    def __init__(
        self,
        selector: "ACODQNFeatureSelector",
        X: np.ndarray,
        y: np.ndarray,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
    ):
        self.selector = selector
        self.X = X
        self.y = y
        self.rng = check_random_state(random_state)
        self.action_space = list(selector.DQN_ACTIONS)
        self.current_subset: set[int] = set()
        self.current_metrics: Dict[str, Any] = {}
        self.current_state: np.ndarray = np.zeros(selector.dqn_state_dim_, dtype=float)
        self.steps = 0

    def reset(self, subset: Optional[Iterable[int]] = None) -> np.ndarray:
        if subset is None:
            subset_size = self.selector._sample_subset_size()
            subset = self.rng.choice(
                self.selector.candidate_features_,
                size=subset_size,
                replace=False,
            )
        self.current_subset = set(int(x) for x in subset)
        self.current_subset = self.selector._repair_to_target(self.current_subset)
        self.current_metrics = self.selector._evaluate_subset(self.X, self.y, self.current_subset)
        self.current_state = self.selector._encode_state(
            self.current_subset, self.current_metrics["score"], self.X
        )
        self.steps = 0
        return self.current_state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        action_name = self.action_space[action]
        next_subset = self.selector._apply_dqn_action(
            self.current_subset, action_name, self.X, self.y
        )
        next_subset = self.selector._repair_to_target(next_subset)
        next_metrics = self.selector._evaluate_subset(self.X, self.y, next_subset)
        redundancy = self.selector._mean_abs_correlation(next_subset, self.X)
        reward = float(next_metrics["score"] - self.current_metrics["score"])
        reward -= 0.005 * float(redundancy)

        self.current_subset = next_subset
        self.current_metrics = next_metrics
        self.current_state = self.selector._encode_state(
            self.current_subset, self.current_metrics["score"], self.X
        )
        self.steps += 1
        done = self.steps >= self.selector.local_steps_
        return self.current_state, reward, done, {}


class SimpleDQNAgent:
    """Simplified DQN agent using a small numpy neural network."""

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dims: Sequence[int],
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        replay_buffer_size: int = 5000,
        batch_size: int = 64,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
    ):
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.rng = check_random_state(random_state)

        self._build_network()
        self.replay_buffer: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
        self.replay_buffer_size = int(replay_buffer_size)

    def _build_network(self) -> None:
        dims = [self.state_dim, *self.hidden_dims, self.n_actions]
        self.weights = [
            self.rng.normal(
                loc=0.0,
                scale=np.sqrt(2.0 / (dims[i] + dims[i + 1])),
                size=(dims[i], dims[i + 1]),
            )
            for i in range(len(dims) - 1)
        ]
        self.biases = [np.zeros(shape=(dims[i + 1],), dtype=float) for i in range(len(dims) - 1)]

    def predict(self, state: np.ndarray) -> np.ndarray:
        X = np.asarray(state, dtype=float).reshape(1, -1)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            X = np.maximum(0.0, X @ weight + bias)
        return (X @ self.weights[-1] + self.biases[-1]).ravel()

    def predict_batch(self, states: np.ndarray) -> List[np.ndarray]:
        X = np.asarray(states, dtype=float)
        activations = [X]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            X = np.maximum(0.0, X @ weight + bias)
            activations.append(X)
        output = X @ self.weights[-1] + self.biases[-1]
        activations.append(output)
        return activations

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if self.rng.rand() < epsilon:
            return int(self.rng.randint(self.n_actions))
        return int(np.argmax(self.predict(state)))

    def store(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        if len(self.replay_buffer) >= self.replay_buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((state, action, float(reward), next_state, bool(done)))

    def train(self, batch_size: Optional[int] = None) -> None:
        if batch_size is None:
            batch_size = self.batch_size
        if len(self.replay_buffer) < batch_size:
            return
        indices = self.rng.choice(len(self.replay_buffer), size=batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in indices]
        states = np.vstack([item[0] for item in batch])
        actions = np.array([item[1] for item in batch], dtype=int)
        rewards = np.array([item[2] for item in batch], dtype=float)
        next_states = np.vstack([item[3] for item in batch])
        dones = np.array([item[4] for item in batch], dtype=float)

        activations = self.predict_batch(states)
        q_values = activations[-1]
        next_q = np.max(self.predict_batch(next_states)[-1], axis=1)
        targets = q_values.copy()
        targets[np.arange(batch_size), actions] = rewards + self.gamma * next_q * (1.0 - dones)

        deltas = (q_values - targets) / float(batch_size)
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        delta = deltas
        grads_w[-1] = activations[-2].T @ delta
        grads_b[-1] = np.sum(delta, axis=0)

        for layer in range(len(self.weights) - 2, -1, -1):
            hidden = activations[layer + 1]
            delta = (delta @ self.weights[layer + 1].T) * (hidden > 0)
            grads_w[layer] = activations[layer].T @ delta
            grads_b[layer] = np.sum(delta, axis=0)

        for idx in range(len(self.weights)):
            self.weights[idx] -= self.lr * grads_w[idx]
            self.biases[idx] -= self.lr * grads_b[idx]

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train_on_env(self, env: FeatureSelectionEnv, episodes: int, max_steps: int, verbose: bool = False) -> None:
        for episode in range(int(episodes)):
            state = env.reset()
            for step in range(int(max_steps)):
                action = self.act(state, self.epsilon)
                next_state, reward, done, _ = env.step(action)
                self.store(state, action, reward, next_state, done)
                self.train()
                state = next_state
                if done:
                    break
            self.decay_epsilon()
            if verbose and episode % 10 == 0:
                print(f"SimpleDQNAgent episode {episode + 1}/{episodes}, epsilon={self.epsilon:.4f}")


class ACODQNFeatureSelector(BaseEstimator, SelectorMixin):
    """Hybrid Ant Colony Optimization and DQN selector for high-dimensional data.

    The search is performed over a reduced candidate pool of features. An ACO
    population explores promising subsets, while a lightweight DQN-based local
    search refines candidates during training.
    """

    DQN_ACTIONS = (
        "add_best_candidate",
        "remove_worst_feature",
        "swap_random",
        "swap_low_heuristic_for_high_heuristic",
        "swap_high_redundancy_feature",
        "do_nothing",
    )

    def __init__(
        self,
        estimator=None,
        n_features_to_select=50,
        n_ants=20,
        n_iterations=50,
        candidate_pool_size=500,
        seed_feature_sets=None,
        scoring="macro_f1",
        cv=3,
        holdout_size=None,
        alpha=1.0,
        beta=1.0,
        evaporation_rate=0.2,
        pheromone_init=1.0,
        pheromone_min=1e-6,
        pheromone_max=10.0,
        dqn_enabled=True,
        dqn_state_dim=None,
        dqn_hidden_dims=(128, 64),
        dqn_lr=1e-3,
        dqn_gamma=0.95,
        dqn_epsilon_start=1.0,
        dqn_epsilon_end=0.05,
        dqn_epsilon_decay=0.995,
        replay_buffer_size=5000,
        batch_size=64,
        local_steps=5,
        random_state=None,
        n_jobs=None,
        verbose=1,
        subset_results_path="subset_results.csv",
    ):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.candidate_pool_size = candidate_pool_size
        self.seed_feature_sets = seed_feature_sets
        self.scoring = scoring
        self.cv = cv
        self.holdout_size = holdout_size
        self.alpha = alpha
        self.beta = beta
        self.evaporation_rate = evaporation_rate
        self.pheromone_init = pheromone_init
        self.pheromone_min = pheromone_min
        self.pheromone_max = pheromone_max
        self.dqn_enabled = dqn_enabled
        self.dqn_state_dim = dqn_state_dim
        self.dqn_hidden_dims = dqn_hidden_dims
        self.dqn_lr = dqn_lr
        self.dqn_gamma = dqn_gamma
        self.dqn_epsilon_start = dqn_epsilon_start
        self.dqn_epsilon_end = dqn_epsilon_end
        self.dqn_epsilon_decay = dqn_epsilon_decay
        self.replay_buffer_size = replay_buffer_size
        self.batch_size = batch_size
        self.local_steps = local_steps
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.subset_results_path = subset_results_path

    def fit(self, X, y):
        X_checked, y_checked = check_X_y(X, y, accept_sparse=False)
        self.feature_names_in_ = np.asarray(
            X.columns if hasattr(X, "columns") else np.arange(X_checked.shape[1])
        )
        self.n_features_in_ = X_checked.shape[1]
        self._build_feature_lookup()
        self._rng = check_random_state(self.random_state)
        self._validate_params()

        self._estimator_template_ = (
            LinearSVC(max_iter=5000, dual=False, random_state=self.random_state)
            if self.estimator is None
            else clone(self.estimator)
        )
        self.n_features_to_select_ = min(int(self.n_features_to_select), self.n_features_in_)
        self.min_features_to_select_ = 1
        self.max_features_to_select_ = self.n_features_to_select_
        self.candidate_pool_size_ = min(int(self.candidate_pool_size), self.n_features_in_)
        self.holdout_size_ = self._normalize_holdout_size(self.holdout_size, y_checked.shape[0])
        self.dqn_state_dim_ = int(self.dqn_state_dim or 9)
        self.local_steps_ = max(0, int(self.local_steps))

        if isinstance(self.scoring, str):
            if self.scoring == "macro_f1":
                self._scoring = make_scorer(f1_score, average="macro")
            elif self.scoring == "accuracy":
                self._scoring = make_scorer(accuracy_score)
            else:
                self._scoring = self.scoring
        else:
            self._scoring = self.scoring

        self.seed_feature_sets_ = self._load_seed_feature_sets(self.seed_feature_sets)
        self.candidate_features_ = self._prepare_candidate_pool(X_checked, y_checked)
        self._candidate_index_ = {
            feature: idx for idx, feature in enumerate(self.candidate_features_)
        }
        self.pheromone_ = self._initialize_pheromone()
        self._univariate_scores_ = self._univariate_scores(X_checked, y_checked)
        self._seed_feature_set_ = set(np.concatenate(self.seed_feature_sets_)) if self.seed_feature_sets_ else set()

        self.evaluation_cache_: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self.history_: List[Dict[str, Any]] = []
        self.best_subset_: np.ndarray = np.array([], dtype=int)
        self.best_score_ = -np.inf
        self._dqn_epsilon_ = float(self.dqn_epsilon_start)
        self._cache_hits_ = 0
        self._cache_misses_ = 0
        self._saved_evaluations_ = 0
        self.subset_results_path_ = (
            Path(self.subset_results_path) if self.subset_results_path is not None else None
        )
        self._load_evaluation_cache_from_csv()
        self._set_search_size_bounds_from_cache()

        self._print_progress(
            "Starting ACODQN feature selection: "
            f"iterations={int(self.n_iterations)}, ants={int(self.n_ants)}, "
            f"feature_size_range={self.min_features_to_select_}-{self.max_features_to_select_}, "
            f"cached_subsets={len(self.evaluation_cache_)}"
        )

        for iteration in range(1, int(self.n_iterations) + 1):
            start_time = time.time()
            ants = []
            self._current_iteration_ = iteration
            self._print_progress(
                f"Iteration {iteration}/{int(self.n_iterations)} started "
                f"(best={self._format_score(self.best_score_)}, "
                f"best_size={len(self.best_subset_)}, "
                f"cache_hits={self._cache_hits_}, new_evals={self._cache_misses_})"
            )
            for ant_index in range(int(self.n_ants)):
                base_subset = None
                if self.seed_feature_sets_ and ant_index < len(self.seed_feature_sets_):
                    base_subset = self.seed_feature_sets_[ant_index]
                subset = self._construct_ant_subset(base_subset)
                metrics = self._evaluate_subset(X_checked, y_checked, subset)
                ants.append((subset, metrics))
                self._update_best(subset, metrics)
                self._print_progress(
                    f"  Ant {ant_index + 1}/{int(self.n_ants)}: "
                    f"score={self._format_score(metrics['score'])}, "
                    f"size={metrics['n_features']}, "
                    f"best={self._format_score(self.best_score_)}",
                    level=2,
                )

            if self.dqn_enabled and self.local_steps_ > 0:
                self._print_progress(
                    f"Iteration {iteration}/{int(self.n_iterations)}: running DQN local search"
                )
                subsets = [subset for subset, _ in ants]
                improved = self._local_search_dqn(X_checked, y_checked, subsets)
                ants = [
                    (subset, self._evaluate_subset(X_checked, y_checked, subset))
                    for subset in improved
                ]
                for subset, metrics in ants:
                    self._update_best(subset, metrics)

            self._update_pheromone(ants)
            self._record_history(iteration, ants, time.time() - start_time)
            last_history = self.history_[-1]
            self._print_progress(
                f"Iteration {iteration}/{int(self.n_iterations)} finished in "
                f"{last_history['duration']:.1f}s | "
                f"iteration_best={self._format_score(last_history['best_score_iteration'])} | "
                f"global_best={self._format_score(self.best_score_)} | "
                f"best_size={len(self.best_subset_)} | "
                f"cached={len(self.evaluation_cache_)} | "
                f"cache_hits={self._cache_hits_} | new_evals={self._cache_misses_}"
            )

        self.selected_features_ = np.array(sorted(self.best_subset_), dtype=int)
        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[self.selected_features_] = True
        self._print_progress(
            "ACODQN feature selection finished: "
            f"best_score={self._format_score(self.best_score_)}, "
            f"selected_features={len(self.selected_features_)}, "
            f"results_path={self.subset_results_path_}"
        )
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        if input_features is None:
            input_features = self.feature_names_in_
        input_features = np.asarray(input_features)
        if input_features.shape[0] != self.n_features_in_:
            raise ValueError(
                f"input_features has length {input_features.shape[0]}, expected "
                f"{self.n_features_in_}."
            )
        return input_features[self.support_]

    def _validate_params(self):
        if int(self.n_features_to_select) < 1:
            raise ValueError("n_features_to_select must be at least 1.")
        if int(self.n_ants) < 1:
            raise ValueError("n_ants must be at least 1.")
        if int(self.n_iterations) < 1:
            raise ValueError("n_iterations must be at least 1.")
        if int(self.candidate_pool_size) < 1:
            raise ValueError("candidate_pool_size must be at least 1.")
        if float(self.alpha) < 0 or float(self.beta) < 0:
            raise ValueError("alpha and beta must be non-negative.")
        if not 0 <= float(self.evaporation_rate) < 1:
            raise ValueError("evaporation_rate must be in [0, 1).")
        if float(self.pheromone_min) < 0 or float(self.pheromone_max) <= 0:
            raise ValueError("pheromone_min must be non-negative and pheromone_max positive.")
        if float(self.pheromone_min) >= float(self.pheromone_max):
            raise ValueError("pheromone_min must be smaller than pheromone_max.")
        if float(self.dqn_epsilon_start) < 0 or float(self.dqn_epsilon_end) < 0:
            raise ValueError("DQN epsilon values must be non-negative.")
        if not 0 <= float(self.dqn_epsilon_end) <= float(self.dqn_epsilon_start):
            raise ValueError("dqn_epsilon_end must be between 0 and dqn_epsilon_start.")
        if int(self.local_steps) < 0:
            raise ValueError("local_steps must be non-negative.")
        if float(self.dqn_gamma) < 0 or float(self.dqn_gamma) > 1:
            raise ValueError("dqn_gamma must be in [0, 1].")

    def _normalize_holdout_size(self, holdout_size, n_samples):
        if holdout_size is None:
            return None
        if isinstance(holdout_size, float):
            if not 0 < holdout_size < 1:
                raise ValueError("holdout_size as float must be between 0 and 1.")
            return float(holdout_size)
        holdout_size = int(holdout_size)
        if not 1 <= holdout_size < n_samples:
            raise ValueError("holdout_size as int must be between 1 and n_samples - 1.")
        return holdout_size

    def _build_feature_lookup(self) -> None:
        lookup: Dict[Any, int] = {}
        for index, name in enumerate(self.feature_names_in_):
            if name not in lookup:
                lookup[name] = index
        self._feature_index_by_name_ = lookup

    def _load_seed_feature_sets(self, seed_feature_sets):
        if seed_feature_sets is None:
            return []
        if self._is_scalar_feature_ref(seed_feature_sets):
            seed_feature_sets = [seed_feature_sets]
        if isinstance(seed_feature_sets, (list, tuple, np.ndarray)) and all(
            self._is_scalar_feature_ref(item) for item in seed_feature_sets
        ):
            seed_feature_sets = [seed_feature_sets]

        cleaned: List[np.ndarray] = []
        for item in seed_feature_sets:
            if isinstance(item, (str, Path)) and Path(item).exists():
                indices = self._load_seed_file(Path(item))
            else:
                indices = self._feature_refs_to_indices(item)
            if indices.size:
                cleaned.append(indices)
        return cleaned

    def _load_seed_file(self, path: Path) -> np.ndarray:
        try:
            if path.suffix.lower() == ".npy":
                data = np.load(path, allow_pickle=True)
            else:
                data = np.loadtxt(path, dtype=str, ndmin=1, delimiter=",")
        except Exception:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                data = np.array(
                    [token for line in handle for token in line.strip().split(",") if token],
                    dtype=str,
                )
        if np.isscalar(data):
            data = np.atleast_1d(data)
        if data.ndim > 1:
            data = data.flatten()
        return self._feature_refs_to_indices(data)

    def _feature_refs_to_indices(self, refs) -> np.ndarray:
        refs = np.asarray(list(refs), dtype=object).flatten()
        indices: List[int] = []
        for ref in refs:
            index, status = self._feature_ref_to_index(ref)
            if status == "ok":
                indices.append(index)
        return np.unique(np.asarray(indices, dtype=int))

    def _is_scalar_feature_ref(self, value) -> bool:
        return isinstance(value, (str, bytes)) or (
            isinstance(value, Integral) and not isinstance(value, bool)
        )

    def _feature_ref_to_index(self, ref) -> Tuple[Optional[int], str]:
        if isinstance(ref, Integral) and not isinstance(ref, bool):
            index = int(ref)
            if 0 <= index < self.n_features_in_:
                return index, "ok"
            return None, "invalid"
        ref_key = str(ref)
        if ref_key in self._feature_index_by_name_:
            return self._feature_index_by_name_[ref_key], "ok"
        try:
            index = int(ref_key)
            if 0 <= index < self.n_features_in_:
                return index, "ok"
        except Exception:
            pass
        return None, "invalid"

    def _prepare_candidate_pool(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        scores = self._univariate_scores(X, y)
        seed_indices = set(np.concatenate(self.seed_feature_sets_)) if self.seed_feature_sets_ else set()
        ordered: List[int] = []
        seen = set()

        for feature in sorted(seed_indices):
            if feature not in seen:
                ordered.append(feature)
                seen.add(feature)

        for feature in np.argsort(scores)[::-1]:
            if feature not in seen:
                ordered.append(int(feature))
                seen.add(feature)
            if len(ordered) >= self.candidate_pool_size_:
                break

        if len(ordered) < self.candidate_pool_size_:
            importances = self._linear_importance_scores(X, y)
            for feature in np.argsort(importances)[::-1]:
                if feature not in seen:
                    ordered.append(int(feature))
                    seen.add(feature)
                if len(ordered) >= self.candidate_pool_size_:
                    break

        if len(ordered) < self.candidate_pool_size_:
            remaining = [i for i in range(self.n_features_in_) if i not in seen]
            self._rng.shuffle(remaining)
            ordered.extend(remaining[: self.candidate_pool_size_ - len(ordered)])

        ordered = ordered[: self.candidate_pool_size_]
        candidate_features = np.asarray(ordered, dtype=int)

        if candidate_features.size == 0:
            candidate_features = np.arange(self.n_features_in_, dtype=int)

        self._candidate_univariate_scores_ = scores
        return candidate_features

    def _univariate_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            scores, _ = f_classif(X, y)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray(scores, dtype=float)

    def _linear_importance_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        try:
            estimator = LogisticRegression(
                solver="liblinear",
                penalty="l2",
                max_iter=2000,
                random_state=self.random_state,
            )
            estimator.fit(X, y)
            coef = np.asarray(estimator.coef_, dtype=float)
            importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        except Exception:
            importances = np.zeros(X.shape[1], dtype=float)
        importances = np.nan_to_num(importances, nan=0.0, posinf=0.0, neginf=0.0)
        return importances

    def _initialize_pheromone(self) -> np.ndarray:
        pheromone = np.full(
            len(self.candidate_features_), float(self.pheromone_init), dtype=float
        )
        if self.seed_feature_sets_:
            seed_mask = np.isin(self.candidate_features_, np.concatenate(self.seed_feature_sets_))
            pheromone[seed_mask] += float(self.pheromone_init)
        return np.clip(pheromone, float(self.pheromone_min), float(self.pheromone_max))

    def _construct_ant_subset(self, base_subset=None) -> np.ndarray:
        target_size = self._sample_subset_size()
        if base_subset is None:
            subset = set()
        else:
            subset = set(int(x) for x in base_subset if 0 <= int(x) < self.n_features_in_)
        subset = self._repair_to_target(subset, target_size=target_size)

        while len(subset) < target_size:
            candidate = self._select_candidate(subset)
            if candidate is None:
                break
            subset.add(candidate)
        return self._repair_to_target(subset, target_size=target_size)

    def _repair_to_target(self, subset: set[int], target_size: Optional[int] = None) -> set[int]:
        subset = set(int(i) for i in subset if 0 <= int(i) < self.n_features_in_)
        subset = subset.intersection(set(self.candidate_features_)) if len(self.candidate_features_) else subset
        max_size = self.max_features_to_select_
        min_size = self.min_features_to_select_
        if target_size is not None:
            target_size = int(np.clip(target_size, min_size, max_size))
            max_size = target_size
            min_size = target_size
        if len(subset) > max_size:
            while len(subset) > max_size:
                subset.remove(self._worst_feature(subset))
        while len(subset) < min_size:
            candidate = self._select_candidate(subset)
            if candidate is None:
                break
            subset.add(candidate)
        return set(sorted(subset))

    def _sample_subset_size(self) -> int:
        low = int(self.min_features_to_select_)
        high = int(self.max_features_to_select_)
        if high <= low:
            return low

        progress = getattr(self, "_current_iteration_", 1) / max(1, int(self.n_iterations))
        downward_pressure = min(0.95, max(0.05, progress))
        if self._rng.rand() < downward_pressure:
            raw = self._rng.beta(1.0, 2.0 + 4.0 * progress)
        else:
            raw = self._rng.rand()
        return int(low + np.floor(raw * (high - low + 1)))

    def _set_search_size_bounds_from_cache(self) -> None:
        self.min_features_to_select_ = 1
        cached_best_size = int(self.best_subset_.size)
        self.max_features_to_select_ = min(
            self.n_features_to_select_,
            len(self.candidate_features_),
        )
        if cached_best_size > self.min_features_to_select_:
            self.max_features_to_select_ = min(
                self.max_features_to_select_,
                cached_best_size - 1,
            )
        self.max_features_to_select_ = max(
            self.min_features_to_select_,
            int(self.max_features_to_select_),
        )
        if cached_best_size > self.max_features_to_select_:
            self._recompute_best_within_size_bounds()

    def _recompute_best_within_size_bounds(self) -> None:
        self.best_subset_ = np.array([], dtype=int)
        self.best_score_ = -np.inf
        for subset, metrics in self.evaluation_cache_.items():
            if self.min_features_to_select_ <= len(subset) <= self.max_features_to_select_:
                self._update_best(subset, metrics)

    def _select_candidate(self, subset: set[int]) -> Optional[int]:
        chosen = None
        available_positions = [
            pos
            for pos, feature in enumerate(self.candidate_features_)
            if feature not in subset
        ]
        if available_positions:
            weights = (
                self.pheromone_[available_positions] ** float(self.alpha)
                * self._candidate_heuristic()[available_positions] ** float(self.beta)
            )
            if not np.any(weights):
                weights = np.ones_like(weights, dtype=float)
            weights = weights / float(weights.sum())
            chosen_pos = int(self._rng.choice(available_positions, p=weights))
            chosen = int(self.candidate_features_[chosen_pos])
        else:
            remaining = [i for i in range(self.n_features_in_) if i not in subset]
            if remaining:
                chosen = int(self._rng.choice(np.asarray(remaining, dtype=int)))
        return chosen

    def _candidate_heuristic(self) -> np.ndarray:
        feature_scores = self._candidate_univariate_scores_[self.candidate_features_]
        normalized = feature_scores - float(np.nanmin(feature_scores))
        normalized = normalized / float(np.nanmax(normalized) + 1e-9)
        seed_features = (
            np.concatenate(self.seed_feature_sets_)
            if self.seed_feature_sets_
            else np.array([], dtype=int)
        )
        seed_bonus = np.isin(self.candidate_features_, seed_features)
        return np.clip(0.7 * normalized + 0.3 * seed_bonus.astype(float), 1e-6, None)

    def _worst_feature(self, subset: set[int]) -> int:
        evaluated = [(feature, self._feature_importance(feature)) for feature in subset]
        return int(min(evaluated, key=lambda item: item[1])[0])

    def _feature_importance(self, feature: int) -> float:
        if feature in self._candidate_index_:
            idx = self._candidate_index_[feature]
            return float(self._candidate_heuristic()[idx])
        return 0.0

    def _update_pheromone(self, ants: List[Tuple[np.ndarray, Dict[str, Any]]]) -> None:
        self.pheromone_ *= 1.0 - float(self.evaporation_rate)
        ranked = sorted(ants, key=lambda item: self._subset_rank_key(item[0], item[1]), reverse=True)
        for subset, metrics in ranked[: min(5, len(ranked))]:
            if not np.isfinite(metrics["score"]):
                continue
            bonus = max(0.0, metrics["score"])
            for feature in subset:
                if feature in self._candidate_index_:
                    self.pheromone_[self._candidate_index_[feature]] += 1.0 + bonus
        self.pheromone_ = np.clip(
            self.pheromone_, float(self.pheromone_min), float(self.pheromone_max)
        )

    def _local_search_dqn(
        self,
        X: np.ndarray,
        y: np.ndarray,
        subsets: List[np.ndarray],
    ) -> List[np.ndarray]:
        if not self.dqn_enabled or self.local_steps_ <= 0 or not subsets:
            return subsets

        env = FeatureSelectionEnv(self, X, y, random_state=self._rng.randint(2**31))
        agent = SimpleDQNAgent(
            state_dim=self.dqn_state_dim_,
            n_actions=len(self.DQN_ACTIONS),
            hidden_dims=self.dqn_hidden_dims,
            lr=self.dqn_lr,
            gamma=self.dqn_gamma,
            epsilon_start=self.dqn_epsilon_start,
            epsilon_end=self.dqn_epsilon_end,
            epsilon_decay=self.dqn_epsilon_decay,
            replay_buffer_size=self.replay_buffer_size,
            batch_size=self.batch_size,
            random_state=self._rng.randint(2**31),
        )
        agent.train_on_env(env, episodes=max(4, self.local_steps_ * 2), max_steps=self.local_steps_, verbose=self.verbose > 1)

        improved: List[np.ndarray] = []
        for subset in subsets:
            env.reset(subset)
            best_subset = set(self._repair_to_target(set(subset)))
            best_score = env.current_metrics["score"]
            state = env.current_state
            for _ in range(self.local_steps_):
                action = agent.act(state, agent.epsilon)
                next_state, _, done, _ = env.step(action)
                state = next_state
                if env.current_metrics["score"] > best_score:
                    best_score = env.current_metrics["score"]
                    best_subset = set(env.current_subset)
                if done:
                    break
            improved.append(np.array(sorted(best_subset), dtype=int))
        self._dqn_epsilon_ = float(agent.epsilon)
        return improved

    def _encode_state(self, subset: Iterable[int], score: float, X: np.ndarray) -> np.ndarray:
        selected = np.asarray(sorted(set(int(i) for i in subset if 0 <= int(i) < self.n_features_in_)), dtype=int)
        size_norm = len(selected) / max(1, self.max_features_to_select_)
        score_norm = 0.0 if not np.isfinite(score) else float(score)

        if selected.size:
            candidate_scores = self._univariate_scores_[selected]
            mean_score = float(np.mean(candidate_scores))
            max_score = float(np.max(candidate_scores))
            min_score = float(np.min(candidate_scores))
            std_score = float(np.std(candidate_scores))
        else:
            mean_score = max_score = min_score = std_score = 0.0

        redundancy = self._mean_abs_correlation(set(selected), X)
        percent_seed = (
            float(np.isin(selected, list(self._seed_feature_set_)).sum())
            / max(1, selected.size)
            if selected.size
            else 0.0
        )
        pheromone_values = np.array(
            [
                self.pheromone_[self._candidate_index_[feature]]
                for feature in selected
                if feature in self._candidate_index_
            ],
            dtype=float,
        )
        mean_pheromone = float(np.mean(pheromone_values)) if pheromone_values.size else 0.0
        return np.asarray(
            [
                size_norm,
                score_norm,
                mean_score,
                max_score,
                min_score,
                std_score,
                redundancy,
                percent_seed,
                mean_pheromone,
            ],
            dtype=float,
        )

    def _apply_dqn_action(self, subset: Iterable[int], action: str, X: np.ndarray, y: np.ndarray) -> set[int]:
        subset_set = set(self._repair_to_target(set(subset)))
        if action == "do_nothing":
            return subset_set
        if action == "add_best_candidate":
            subset_set = self._swap_low_for_high(subset_set)
        elif action == "remove_worst_feature":
            subset_set = self._remove_worst_feature(subset_set)
        elif action == "swap_random":
            subset_set = self._swap_random(subset_set)
        elif action == "swap_low_heuristic_for_high_heuristic":
            subset_set = self._swap_low_for_high(subset_set)
        elif action == "swap_high_redundancy_feature":
            subset_set = self._swap_high_redundancy(subset_set, X)
        return self._repair_to_target(subset_set)

    def _remove_worst_feature(self, subset: set[int]) -> set[int]:
        if len(subset) <= self.min_features_to_select_:
            return subset
        subset.discard(self._worst_feature(subset))
        return subset

    def _remove_worst_and_replace(self, subset: set[int]) -> set[int]:
        if len(subset) <= 1:
            return subset
        remove_feature = self._worst_feature(subset)
        subset.discard(remove_feature)
        candidate = self._select_candidate(subset)
        if candidate is not None:
            subset.add(candidate)
        return subset

    def _swap_random(self, subset: set[int]) -> set[int]:
        if len(subset) == 0:
            candidate = self._select_candidate(subset)
            if candidate is not None:
                subset.add(candidate)
            return subset
        remove_feature = int(self._rng.choice(np.asarray(sorted(subset), dtype=int)))
        subset.discard(remove_feature)
        candidate = self._select_candidate(subset)
        if candidate is not None:
            subset.add(candidate)
        return subset

    def _swap_low_for_high(self, subset: set[int]) -> set[int]:
        if len(subset) == 0:
            candidate = self._select_candidate(subset)
            if candidate is not None:
                subset.add(candidate)
            return subset
        remove_feature = self._worst_feature(subset)
        subset.discard(remove_feature)
        candidate = self._select_candidate(subset)
        if candidate is not None:
            subset.add(candidate)
        return subset

    def _swap_high_redundancy(self, subset: set[int], X: np.ndarray) -> set[int]:
        if len(subset) <= 1:
            return self._swap_random(subset)
        selected = np.asarray(sorted(subset), dtype=int)
        if selected.size < 2:
            return subset
        X_subset = X[:, selected]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X_subset, rowvar=False)
        corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
        if corr.ndim != 2:
            return self._swap_random(subset)
        np.fill_diagonal(corr, 0.0)
        redundancy = corr.mean(axis=0)
        remove_feature = int(selected[int(np.argmax(redundancy))])
        subset.discard(remove_feature)
        candidate = self._select_candidate(subset)
        if candidate is not None:
            subset.add(candidate)
        return subset

    def _evaluate_subset(self, X: np.ndarray, y: np.ndarray, subset: Iterable[int]) -> Dict[str, Any]:
        subset = tuple(sorted(int(i) for i in set(subset) if 0 <= int(i) < self.n_features_in_))
        if subset in self.evaluation_cache_:
            self._cache_hits_ += 1
            return self.evaluation_cache_[subset]
        if not subset:
            metrics = {"score": -np.inf, "score_std": 0.0, "n_features": 0}
            self.evaluation_cache_[subset] = metrics
            return metrics

        X_subset = X[:, list(subset)]
        score = -np.inf
        score_std = 0.0
        try:
            if self.holdout_size_ is not None:
                train_X, holdout_X, train_y, holdout_y = train_test_split(
                    X_subset,
                    y,
                    test_size=self.holdout_size_,
                    stratify=y,
                    random_state=self._rng,
                )
                train_scores = cross_val_score(
                    clone(self._estimator_template_),
                    train_X,
                    train_y,
                    scoring=self._scoring,
                    cv=self.cv,
                    n_jobs=self.n_jobs,
                    error_score=np.nan,
                )
                train_mean = float(np.nanmean(train_scores))
                score_std = float(np.nanstd(train_scores))
                estimator = clone(self._estimator_template_)
                estimator.fit(train_X, train_y)
                predictions = estimator.predict(holdout_X)
                holdout_score = self._holdout_score(
                    holdout_y,
                    predictions,
                    estimator=estimator,
                    X_holdout=holdout_X,
                    y_holdout=holdout_y,
                )
                score = 0.5 * train_mean + 0.5 * holdout_score
            else:
                scores = cross_val_score(
                    clone(self._estimator_template_),
                    X_subset,
                    y,
                    scoring=self._scoring,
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

        metrics = {"score": score, "score_std": score_std, "n_features": len(subset)}
        self.evaluation_cache_[subset] = metrics
        self._cache_misses_ += 1
        self._append_evaluation_result(subset, metrics)
        return metrics

    def _load_evaluation_cache_from_csv(self) -> None:
        if self.subset_results_path_ is None or not self.subset_results_path_.exists():
            return
        loaded = 0
        try:
            with self.subset_results_path_.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    subset = self._row_to_subset(row)
                    if not subset:
                        continue
                    try:
                        score = float(row.get("macro_f1_mean", -np.inf))
                    except Exception:
                        score = -np.inf
                    try:
                        score_std = float(row.get("macro_f1_std", 0.0))
                    except Exception:
                        score_std = 0.0
                    if not np.isfinite(score):
                        score = -np.inf
                    if not np.isfinite(score_std):
                        score_std = 0.0
                    metrics = {
                        "score": score,
                        "score_std": score_std,
                        "n_features": len(subset),
                    }
                    self.evaluation_cache_[subset] = metrics
                    self._update_best(subset, metrics)
                    loaded += 1
        except Exception as exc:
            warnings.warn(
                f"Could not load ACODQN subset cache from {self.subset_results_path_}: {exc}",
                RuntimeWarning,
            )
            return
        if loaded:
            self._print_progress(
                f"Loaded {loaded} cached subset evaluations from {self.subset_results_path_}"
            )

    def _row_to_subset(self, row: Dict[str, Any]) -> Tuple[int, ...]:
        genes = str(row.get("genes", "")).strip()
        if not genes:
            return tuple()
        refs = [token.strip() for token in genes.split(",") if token.strip()]
        indices = self._feature_refs_to_indices(refs)
        try:
            expected_size = int(row.get("subset_size", len(indices)))
        except Exception:
            expected_size = len(indices)
        if indices.size != expected_size:
            return tuple()
        return tuple(sorted(int(i) for i in indices))

    def _append_evaluation_result(
        self,
        subset: Tuple[int, ...],
        metrics: Dict[str, Any],
    ) -> None:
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
                    handle,
                    fieldnames=fieldnames,
                    extrasaction="ignore",
                )
                if write_header:
                    writer.writeheader()
                writer.writerow(self._evaluation_result_row(subset, metrics))
                handle.flush()
                os.fsync(handle.fileno())
            self._saved_evaluations_ += 1
        except Exception as exc:
            warnings.warn(
                f"Could not save ACODQN subset result to {self.subset_results_path_}: {exc}",
                RuntimeWarning,
            )

    def _ensure_subset_results_header(self) -> None:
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

    def _read_subset_results(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        with self.subset_results_path_.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = [dict(row) for row in reader]
        return fieldnames, rows

    def _write_subset_results(
        self,
        fieldnames: Sequence[str],
        rows: Sequence[Dict[str, Any]],
    ) -> None:
        with self.subset_results_path_.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())

    def _evaluation_result_row(
        self,
        subset: Tuple[int, ...],
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "selector": "acodqn",
            "subset_size": int(len(subset)),
            "macro_f1_mean": float(metrics["score"]),
            "macro_f1_std": float(metrics.get("score_std", 0.0)),
            "genes": self._format_subset_genes(subset),
            "fitness": "",
            "suggested_by": "ACODQN",
        }

    def _subset_result_fieldnames(self) -> List[str]:
        return [
            "selector",
            "subset_size",
            "macro_f1_mean",
            "macro_f1_std",
            "genes",
            "fitness",
            "suggested_by",
        ]

    def _subset_result_fieldnames_for_write(self) -> List[str]:
        if (
            self.subset_results_path_ is not None
            and self.subset_results_path_.exists()
            and self.subset_results_path_.stat().st_size > 0
        ):
            fieldnames, _ = self._read_subset_results()
            if fieldnames:
                return fieldnames
        return self._subset_result_fieldnames()

    def _format_subset_genes(self, subset: Iterable[int]) -> str:
        return ",".join(str(self.feature_names_in_[int(index)]) for index in subset)

    def _format_score(self, score: float) -> str:
        return f"{float(score):.4f}" if np.isfinite(score) else "-inf"

    def _print_progress(self, message: str, level: int = 1) -> None:
        if int(self.verbose) >= int(level):
            print(f"[ACODQN] {message}", flush=True)

    def _holdout_score(
        self,
        y_true,
        y_pred,
        estimator=None,
        X_holdout=None,
        y_holdout=None,
    ) -> float:
        if self.scoring == "macro_f1":
            return float(f1_score(y_true, y_pred, average="macro"))
        if self.scoring == "accuracy":
            return float(accuracy_score(y_true, y_pred))
        if callable(self.scoring) and estimator is not None and X_holdout is not None and y_holdout is not None:
            try:
                return float(self.scoring(estimator, X_holdout, y_holdout))
            except Exception:
                pass
        return float(accuracy_score(y_true, y_pred))

    def _record_history(
        self,
        iteration: int,
        ants: List[Tuple[np.ndarray, Dict[str, Any]]],
        duration: float,
    ) -> None:
        scores = np.array([metrics["score"] for _, metrics in ants], dtype=float)
        finite_scores = scores[np.isfinite(scores)]
        mean_score = float(finite_scores.mean()) if finite_scores.size else -np.inf
        best_score = float(np.max(finite_scores)) if finite_scores.size else -np.inf
        best_subset = (
            np.asarray(
                list(max(ants, key=lambda item: self._subset_rank_key(item[0], item[1]))[0]),
                dtype=int,
            )
            if finite_scores.size
            else np.array([], dtype=int)
        )
        self.history_.append(
            {
                "iteration": int(iteration),
                "best_score_iteration": best_score,
                "best_score_global": float(self.best_score_),
                "subset_size": int(len(best_subset)),
                "mean_score": mean_score,
                "epsilon": float(self._dqn_epsilon_ if self.dqn_enabled else 0.0),
                "duration": float(duration),
            }
        )

    def _update_best(self, subset: Iterable[int], metrics: Dict[str, Any]) -> None:
        if not np.isfinite(metrics["score"]):
            return
        subset_array = np.asarray(sorted(set(int(i) for i in subset)), dtype=int)
        if self._is_better_subset(subset_array, metrics):
            self.best_score_ = float(metrics["score"])
            self.best_subset_ = subset_array

    def _is_better_subset(self, subset: np.ndarray, metrics: Dict[str, Any]) -> bool:
        score = float(metrics["score"])
        if not np.isfinite(self.best_score_):
            return True
        if score > self.best_score_:
            return True
        tolerance = max(1e-12, 0.01 * max(1.0, abs(self.best_score_)))
        return score >= self.best_score_ - tolerance and subset.size < self.best_subset_.size

    def _subset_rank_key(
        self,
        subset: Iterable[int],
        metrics: Dict[str, Any],
    ) -> Tuple[float, int]:
        score = float(metrics["score"])
        if not np.isfinite(score):
            score = -np.inf
        return score, -int(metrics.get("n_features", len(tuple(subset))))

    def _mean_abs_correlation(self, subset: Iterable[int], X: np.ndarray) -> float:
        selected = np.asarray(sorted(set(int(i) for i in subset if 0 <= int(i) < self.n_features_in_)), dtype=int)
        if selected.size < 2:
            return 0.0
        X_subset = X[:, selected]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X_subset, rowvar=False)
        corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
        if corr.ndim != 2:
            return 0.0
        upper = corr[np.triu_indices_from(corr, k=1)]
        return float(np.mean(upper)) if upper.size else 0.0

    def _is_scalar_feature_ref(self, value) -> bool:
        return isinstance(value, (str, bytes)) or (
            isinstance(value, Integral) and not isinstance(value, bool)
        )
