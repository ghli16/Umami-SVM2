from __future__ import annotations

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
RESIDUE_MASS = {
    "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
    "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}
ACIDIC = set("DE")
BASIC = set("KRH")
POLAR = set("STNQCY")
HYDROPHOBIC = set("AVILMFWPG")
AROMATIC = set("FYW")
UMAMI_RELATED = set("DEGPST")
PHYSICOCHEMICAL_FEATURE_NAMES = (
    ["length"]
    + [f"aa_freq_{aa}" for aa in AMINO_ACIDS]
    + [
        "acidic_ratio", "basic_ratio", "polar_ratio", "hydrophobic_ratio",
        "aromatic_ratio", "umami_related_ratio", "avg_hydrophobicity",
        "avg_residue_mass", "net_charge_approx",
    ]
)


def _ratio(sequence: str, residues: set[str]) -> float:
    return sum(1 for aa in sequence if aa in residues) / len(sequence) if sequence else 0.0


def compute_physchem_features(sequence: str) -> np.ndarray:
    sequence = sequence.strip().upper()
    valid = [aa for aa in sequence if aa in AMINO_ACIDS]
    length = len(valid)
    if length == 0:
        return np.zeros(len(PHYSICOCHEMICAL_FEATURE_NAMES), dtype=np.float32)
    counts = {aa: valid.count(aa) for aa in AMINO_ACIDS}
    valid_sequence = "".join(valid)
    values = [
        float(length),
        *[counts[aa] / length for aa in AMINO_ACIDS],
        _ratio(valid_sequence, ACIDIC),
        _ratio(valid_sequence, BASIC),
        _ratio(valid_sequence, POLAR),
        _ratio(valid_sequence, HYDROPHOBIC),
        _ratio(valid_sequence, AROMATIC),
        _ratio(valid_sequence, UMAMI_RELATED),
        sum(KYTE_DOOLITTLE[aa] for aa in valid) / length,
        sum(RESIDUE_MASS[aa] for aa in valid) / length,
        _ratio(valid_sequence, BASIC) - _ratio(valid_sequence, ACIDIC),
    ]
    return np.asarray(values, dtype=np.float32)


def compute_physchem_matrix(sequences) -> np.ndarray:
    return np.vstack([compute_physchem_features(str(sequence)) for sequence in sequences]).astype(np.float32)
