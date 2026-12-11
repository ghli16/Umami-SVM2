from __future__ import annotations

import numpy as np
from rdkit.Chem import Descriptors

from .morgan_features import sequence_to_mol


DESCRIPTOR_NAMES = (
    "MolWt", "ExactMolWt", "MolLogP", "MolMR", "TPSA", "LabuteASA",
    "HeavyAtomMolWt", "NumValenceElectrons", "NumRadicalElectrons", "HeavyAtomCount",
    "NHOHCount", "NOCount", "NumHAcceptors", "NumHDonors", "NumHeteroatoms",
    "NumRotatableBonds", "RingCount", "NumAliphaticRings", "NumAromaticRings",
    "NumSaturatedRings", "NumAliphaticCarbocycles", "NumAliphaticHeterocycles",
    "NumAromaticCarbocycles", "NumAromaticHeterocycles", "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles", "FractionCSP3", "BalabanJ", "BertzCT",
    "HallKierAlpha", "Kappa1", "Kappa2", "Kappa3", "Chi0", "Chi1", "Chi2n",
    "Chi3n", "Chi4n",
)
_DESCRIPTOR_FUNCTIONS = tuple(getattr(Descriptors, name) for name in DESCRIPTOR_NAMES)


def compute_rdkit_descriptors(sequence: str) -> np.ndarray:
    molecule = sequence_to_mol(sequence)
    values = np.asarray([function(molecule) for function in _DESCRIPTOR_FUNCTIONS], dtype=np.float32)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def compute_rdkit_descriptor_matrix(sequences) -> np.ndarray:
    return np.vstack([compute_rdkit_descriptors(str(sequence)) for sequence in sequences]).astype(np.float32)
