from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class SimilarityGrouping:
    sequences: tuple[str, ...]
    groups: np.ndarray
    similarity_matrix: np.ndarray
    threshold: float


def normalize_sequences(sequences: Sequence[str]) -> list[str]:
    normalized = [str(sequence).strip().upper() for sequence in sequences]
    if not normalized or any(not sequence for sequence in normalized):
        raise ValueError("sequences must be non-empty strings")
    return normalized


def levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def global_edit_similarity(left: str, right: str) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        raise ValueError("empty sequences are not allowed")
    return 1.0 - levenshtein_distance(left, right) / denominator


def build_similarity_groups(
    sequences: Sequence[str],
    threshold: float = 0.8,
) -> SimilarityGrouping:
    if not 0.0 < float(threshold) <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    normalized = normalize_sequences(sequences)
    sample_count = len(normalized)
    similarity_matrix = np.eye(sample_count, dtype=np.float32)
    parents = np.arange(sample_count, dtype=int)

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    def union(left_index: int, right_index: int) -> None:
        left_root = find(left_index)
        right_root = find(right_index)
        if left_root == right_root:
            return
        if left_root < right_root:
            parents[right_root] = left_root
        else:
            parents[left_root] = right_root

    for left_index in range(sample_count):
        for right_index in range(left_index + 1, sample_count):
            similarity = global_edit_similarity(
                normalized[left_index], normalized[right_index]
            )
            similarity_matrix[left_index, right_index] = similarity
            similarity_matrix[right_index, left_index] = similarity
            if similarity >= threshold:
                union(left_index, right_index)

    roots = np.asarray([find(index) for index in range(sample_count)], dtype=int)
    ordered_roots = sorted(set(roots.tolist()))
    group_by_root = {root: group for group, root in enumerate(ordered_roots)}
    groups = np.asarray([group_by_root[int(root)] for root in roots], dtype=int)
    return SimilarityGrouping(
        sequences=tuple(normalized),
        groups=groups,
        similarity_matrix=similarity_matrix,
        threshold=float(threshold),
    )


def build_similarity_grouped_folds(
    labels: np.ndarray,
    grouping: SimilarityGrouping,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1 or len(labels) != len(grouping.sequences):
        raise ValueError("labels must match the grouped sequences")
    if len(np.unique(grouping.groups)) < n_splits:
        raise ValueError("fewer similarity groups than requested folds")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    return [
        (train.astype(int), test.astype(int))
        for train, test in splitter.split(
            np.zeros(len(labels)), labels, grouping.groups
        )
    ]


def audit_grouped_folds(
    labels: np.ndarray,
    grouping: SimilarityGrouping,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    labels = np.asarray(labels, dtype=int)
    sample_count = len(labels)
    if labels.ndim != 1 or sample_count != len(grouping.sequences):
        raise ValueError("labels must match the grouped sequences")
    if not folds:
        raise ValueError("at least one fold is required")

    all_test_indices: list[np.ndarray] = []
    records: list[dict] = []
    for fold_number, (train_indices, test_indices) in enumerate(folds, start=1):
        train_indices = np.asarray(train_indices, dtype=int)
        test_indices = np.asarray(test_indices, dtype=int)
        if np.intersect1d(train_indices, test_indices).size:
            raise ValueError(f"fold {fold_number} has train/test sample overlap")
        if len(train_indices) + len(test_indices) != sample_count:
            raise ValueError(f"fold {fold_number} does not cover every sample")
        if set(np.unique(labels[train_indices])) != {0, 1}:
            raise ValueError(f"fold {fold_number} training split lacks a class")
        if set(np.unique(labels[test_indices])) != {0, 1}:
            raise ValueError(f"fold {fold_number} test split lacks a class")

        train_groups = np.unique(grouping.groups[train_indices])
        test_groups = np.unique(grouping.groups[test_indices])
        overlapping_groups = np.intersect1d(train_groups, test_groups)
        if overlapping_groups.size:
            raise ValueError(f"fold {fold_number} has train/test group overlap")

        cross_similarities = grouping.similarity_matrix[
            np.ix_(train_indices, test_indices)
        ]
        max_cross_similarity = float(np.max(cross_similarities))
        if max_cross_similarity >= grouping.threshold:
            raise ValueError(
                f"fold {fold_number} cross similarity "
                f"{max_cross_similarity:.6f} reaches threshold "
                f"{grouping.threshold:.6f}"
            )

        all_test_indices.append(test_indices)
        train_counts = np.bincount(labels[train_indices], minlength=2)
        test_counts = np.bincount(labels[test_indices], minlength=2)
        records.append(
            {
                "fold": fold_number,
                "train_samples": int(len(train_indices)),
                "test_samples": int(len(test_indices)),
                "train_negative": int(train_counts[0]),
                "train_positive": int(train_counts[1]),
                "test_negative": int(test_counts[0]),
                "test_positive": int(test_counts[1]),
                "train_groups": int(len(train_groups)),
                "test_groups": int(len(test_groups)),
                "overlapping_groups": int(len(overlapping_groups)),
                "max_cross_similarity": max_cross_similarity,
                "threshold": float(grouping.threshold),
                "audit_passed": True,
            }
        )

    combined_test = np.concatenate(all_test_indices)
    unique_test, test_counts = np.unique(combined_test, return_counts=True)
    if (
        len(unique_test) != sample_count
        or not np.array_equal(unique_test, np.arange(sample_count))
        or not np.all(test_counts == 1)
    ):
        raise ValueError("test folds must contain every sample exactly once")
    return records
