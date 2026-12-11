from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np


AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")


def iter_kmers(sequence: str, k_values: Iterable[int]):
    for k in k_values:
        if k <= 0:
            raise ValueError("k-mer sizes must be positive")
        for start in range(max(0, len(sequence) - k + 1)):
            yield sequence[start : start + k]


def expand_one_mismatch(kmer: str, alphabet: Sequence[str] = AMINO_ACIDS) -> set[str]:
    return {
        kmer[:pos] + residue + kmer[pos + 1 :]
        for pos, original in enumerate(kmer)
        for residue in alphabet
        if residue != original
    }


def build_kmer_vocabulary(
    sequences, k_values: tuple[int, ...] = (1, 2, 3), include_mismatch: bool = False,
    alphabet: Sequence[str] = AMINO_ACIDS,
) -> list[str]:
    tokens: set[str] = set()
    for sequence in sequences:
        for token in iter_kmers(str(sequence), k_values):
            tokens.add(token)
            if include_mismatch:
                tokens.update(expand_one_mismatch(token, alphabet))
    return sorted(tokens)


def compute_kmer_count_matrix(
    sequences, vocabulary=None, k_values: tuple[int, ...] = (1, 2, 3),
    include_mismatch: bool = False, alphabet: Sequence[str] = AMINO_ACIDS,
) -> np.ndarray:
    if vocabulary is None:
        vocabulary = build_kmer_vocabulary(sequences, k_values, include_mismatch, alphabet)
    column = {token: index for index, token in enumerate(vocabulary)}
    matrix = np.zeros((len(sequences), len(vocabulary)), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        counts: Counter[str] = Counter()
        for token in iter_kmers(str(sequence), k_values):
            counts[token] += 1
            if include_mismatch:
                for neighbor in expand_one_mismatch(token, alphabet):
                    counts[neighbor] += 1
        for token, count in counts.items():
            if token in column:
                matrix[row, column[token]] = float(count)
    return matrix
