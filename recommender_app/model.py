from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np

from recommender_app.storage import PurchaseRecord


@dataclass(slots=True)
class EvaluationResult:
    precision_at_k: float
    recall_at_k: float


class KNNRecommender:
    def __init__(self) -> None:
        self.user_ids: list[str] = []
        self.item_ids: list[str] = []
        self.user_index: dict[str, int] = {}
        self.item_index: dict[str, int] = {}
        self.matrix: np.ndarray | None = None
        self.popularity: dict[str, float] = {}

    def fit(self, purchases: list[PurchaseRecord]) -> None:
        users = sorted({p.user_id for p in purchases})
        items = sorted({p.item_id for p in purchases})

        self.user_ids = users
        self.item_ids = items
        self.user_index = {uid: idx for idx, uid in enumerate(users)}
        self.item_index = {iid: idx for idx, iid in enumerate(items)}

        matrix = np.zeros((len(users), len(items)), dtype=float)
        popularity = defaultdict(float)

        for row in purchases:
            u = self.user_index[row.user_id]
            i = self.item_index[row.item_id]
            matrix[u, i] += row.quantity
            popularity[row.item_id] += row.quantity

        self.matrix = matrix
        self.popularity = dict(popularity)

    def _similarity(self, user_vec: np.ndarray, all_users: np.ndarray) -> np.ndarray:
        user_norm = np.linalg.norm(user_vec)
        all_norms = np.linalg.norm(all_users, axis=1)
        dots = all_users @ user_vec
        denom = all_norms * user_norm
        denom[denom == 0] = 1e-12
        return dots / denom

    def recommend(self, user_id: str, top_n: int = 5, neighbors_k: int = 3) -> list[tuple[str, float]]:
        if self.matrix is None or len(self.item_ids) == 0:
            return []

        neighbors_k = max(1, neighbors_k)

        if user_id not in self.user_index:
            sorted_items = sorted(self.popularity.items(), key=lambda x: x[1], reverse=True)
            return sorted_items[:top_n]

        u_idx = self.user_index[user_id]
        user_vec = self.matrix[u_idx]

        sims = self._similarity(user_vec, self.matrix)
        sims[u_idx] = -1.0

        neighbor_indices = np.argsort(sims)[::-1][:neighbors_k]

        scores = defaultdict(float)
        already_bought = {self.item_ids[i] for i, val in enumerate(user_vec) if val > 0}

        for n_idx in neighbor_indices:
            sim = max(0.0, float(sims[n_idx]))
            if sim == 0.0:
                continue
            for item_i, qty in enumerate(self.matrix[n_idx]):
                if qty <= 0:
                    continue
                item_id = self.item_ids[item_i]
                if item_id in already_bought:
                    continue
                scores[item_id] += sim * float(qty)

        if not scores:
            for item_id, popularity_score in self.popularity.items():
                if item_id not in already_bought:
                    scores[item_id] = popularity_score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]


def split_train_test(
    purchases: list[PurchaseRecord],
    test_ratio: float,
    seed: int,
) -> tuple[list[PurchaseRecord], list[PurchaseRecord]]:
    by_user: dict[str, list[PurchaseRecord]] = defaultdict(list)
    for row in purchases:
        by_user[row.user_id].append(row)

    random_gen = random.Random(seed)
    train: list[PurchaseRecord] = []
    test: list[PurchaseRecord] = []

    for user_rows in by_user.values():
        random_gen.shuffle(user_rows)
        if len(user_rows) == 1:
            train.extend(user_rows)
            continue

        test_count = max(1, int(len(user_rows) * test_ratio))
        test_rows = user_rows[:test_count]
        train_rows = user_rows[test_count:]

        if not train_rows:
            train_rows, test_rows = user_rows[:-1], user_rows[-1:]

        train.extend(train_rows)
        test.extend(test_rows)

    return train, test


def evaluate_model(
    train: list[PurchaseRecord],
    test: list[PurchaseRecord],
    top_n: int,
    neighbors_k: int,
) -> EvaluationResult:
    if not train or not test:
        return EvaluationResult(precision_at_k=0.0, recall_at_k=0.0)

    model = KNNRecommender()
    model.fit(train)

    test_by_user: dict[str, set[str]] = defaultdict(set)
    for row in test:
        test_by_user[row.user_id].add(row.item_id)

    precisions: list[float] = []
    recalls: list[float] = []

    for user_id, actual_items in test_by_user.items():
        recommended = model.recommend(user_id, top_n=top_n, neighbors_k=neighbors_k)
        predicted_items = {item_id for item_id, _ in recommended}

        if not predicted_items:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        hits = len(predicted_items.intersection(actual_items))
        precisions.append(hits / max(1, len(predicted_items)))
        recalls.append(hits / max(1, len(actual_items)))

    return EvaluationResult(
        precision_at_k=float(sum(precisions) / len(precisions)),
        recall_at_k=float(sum(recalls) / len(recalls)),
    )


def build_accuracy_plot(
    purchases: list[PurchaseRecord],
    test_ratio: float,
    seed: int,
    top_n: int,
    k_values: list[int],
    output_path: str | Path,
) -> list[tuple[int, float, float]]:
    train, test = split_train_test(purchases, test_ratio=test_ratio, seed=seed)

    metrics: list[tuple[int, float, float]] = []
    for k in k_values:
        result = evaluate_model(train, test, top_n=top_n, neighbors_k=k)
        metrics.append((k, result.precision_at_k, result.recall_at_k))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    xs = [k for k, _, _ in metrics]
    precision_values = [p for _, p, _ in metrics]
    recall_values = [r for _, _, r in metrics]

    plt.figure(figsize=(8, 5))
    plt.plot(xs, precision_values, marker="o", label="Precision@K")
    plt.plot(xs, recall_values, marker="s", label="Recall@K")
    plt.ylim(0, 1)
    plt.xticks(xs)
    plt.xlabel("K (neighbors)")
    plt.ylabel("Score")
    plt.title("Model Accuracy by K")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    return metrics
