from __future__ import annotations

import numpy as np

from .kmer_features import build_kmer_vocabulary, compute_kmer_count_matrix
from .morgan_features import compute_morgan_matrix
from .physchem_features import PHYSICOCHEMICAL_FEATURE_NAMES, compute_physchem_matrix
from .rdkit_descriptors import DESCRIPTOR_NAMES, compute_rdkit_descriptor_matrix


def build_no_esm_feature_groups(sequences) -> list[tuple[str, np.ndarray, dict]]:
    sequences = np.asarray(sequences, dtype=str)
    vocabulary = build_kmer_vocabulary(sequences, k_values=(1, 2, 3), include_mismatch=False)
    return [
        ("physchem", compute_physchem_matrix(sequences), {"names": PHYSICOCHEMICAL_FEATURE_NAMES}),
        ("morgan", compute_morgan_matrix(sequences, radius=2, n_bits=2048, use_chirality=True),
         {"radius": 2, "n_bits": 2048, "use_chirality": True}),
        ("rdkit_descriptors", compute_rdkit_descriptor_matrix(sequences), {"names": DESCRIPTOR_NAMES}),
        ("kmer_1_2_3", compute_kmer_count_matrix(
            sequences, vocabulary=vocabulary, k_values=(1, 2, 3), include_mismatch=False
        ), {"k_values": [1, 2, 3], "include_mismatch": False, "vocabulary": vocabulary}),
    ]


def build_no_esm_feature_matrix(sequences) -> np.ndarray:
    return np.hstack([matrix for _, matrix, _ in build_no_esm_feature_groups(sequences)]).astype(np.float32)
