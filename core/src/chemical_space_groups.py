from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class ChemicalGrouping:
    groups: np.ndarray
    similarity_matrix: np.ndarray
    threshold: float
    edge_count: int


def validate_binary_fingerprints(fingerprints) -> np.ndarray:
    matrix = np.asarray(fingerprints, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("fingerprints must be a non-empty matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("fingerprints contain non-finite values")
    if not np.isin(matrix, (0.0, 1.0)).all():
        raise ValueError("fingerprints must be binary")
    if np.any(matrix.sum(axis=1) == 0):
        raise ValueError("fingerprints must not contain all-zero rows")
    return matrix


def compute_tanimoto_similarity_matrix(fingerprints) -> np.ndarray:
    matrix = validate_binary_fingerprints(fingerprints)
    intersections = matrix @ matrix.T
    bit_counts = matrix.sum(axis=1)
    unions = bit_counts[:, None] + bit_counts[None, :] - intersections
    similarities = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections, dtype=np.float32),
        where=unions > 0,
    )
    np.fill_diagonal(similarities, 1.0)
    return similarities.astype(np.float32, copy=False)


def build_chemical_groups(
    fingerprints,
    threshold: float = 0.8,
) -> ChemicalGrouping:
    if not 0.0 < float(threshold) <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    similarity_matrix = compute_tanimoto_similarity_matrix(fingerprints)
    sample_count = similarity_matrix.shape[0]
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

    edge_rows, edge_columns = np.where(
        np.triu(similarity_matrix >= float(threshold), k=1)
    )
    for left_index, right_index in zip(edge_rows, edge_columns):
        union(int(left_index), int(right_index))

    roots = np.asarray([find(index) for index in range(sample_count)], dtype=int)
    ordered_roots = sorted(set(roots.tolist()))
    group_by_root = {root: group for group, root in enumerate(ordered_roots)}
    groups = np.asarray(
        [group_by_root[int(root)] for root in roots], dtype=int
    )
    return ChemicalGrouping(
        groups=groups,
        similarity_matrix=similarity_matrix,
        threshold=float(threshold),
        edge_count=int(len(edge_rows)),
    )


def build_chemical_grouped_folds(
    labels: np.ndarray,
    grouping: ChemicalGrouping,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1 or len(labels) != len(grouping.groups):
        raise ValueError("labels must match the chemical groups")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary")
    if len(np.unique(grouping.groups)) < n_splits:
        raise ValueError("fewer chemical groups than requested folds")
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


def audit_chemical_folds(
    labels: np.ndarray,
    grouping: ChemicalGrouping,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    labels = np.asarray(labels, dtype=int)
    sample_count = len(labels)
    if labels.ndim != 1 or sample_count != len(grouping.groups):
        raise ValueError("labels must match the chemical groups")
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

        cross_tanimoto = grouping.similarity_matrix[
            np.ix_(train_indices, test_indices)
        ]
        max_cross_tanimoto = float(np.max(cross_tanimoto))
        if max_cross_tanimoto >= grouping.threshold:
            raise ValueError(
                f"fold {fold_number} cross Tanimoto {max_cross_tanimoto:.6f} "
                f"reaches threshold {grouping.threshold:.6f}"
            )

        train_counts = np.bincount(labels[train_indices], minlength=2)
        test_counts = np.bincount(labels[test_indices], minlength=2)
        all_test_indices.append(test_indices)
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
                "max_cross_tanimoto": max_cross_tanimoto,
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
