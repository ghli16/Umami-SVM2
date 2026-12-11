from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def sequence_to_mol(sequence: str) -> Chem.Mol:
    sequence = sequence.strip().upper()
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if not sequence or invalid:
        raise ValueError(f"Invalid peptide sequence for RDKit FASTA conversion: {sequence!r}")
    molecule = Chem.MolFromFASTA(sequence)
    if molecule is None:
        raise ValueError(f"RDKit failed to parse peptide sequence: {sequence!r}")
    return molecule


def compute_morgan_fingerprint(
    sequence: str, radius: int = 2, n_bits: int = 2048, use_chirality: bool = True
) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality
    )
    return np.asarray(generator.GetFingerprint(sequence_to_mol(sequence)), dtype=np.int8)


def compute_morgan_matrix(
    sequences, radius: int = 2, n_bits: int = 2048, use_chirality: bool = True
) -> np.ndarray:
    return np.vstack(
        [compute_morgan_fingerprint(str(s), radius, n_bits, use_chirality) for s in sequences]
    ).astype(np.float32)
