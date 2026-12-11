from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


MODEL_NAME = "esm2_t33_650M_UR50D"
REPRESENTATION_LAYER = 33
HIDDEN_SIZE = 1280
REQUIRED_INDEX_COLUMNS = {"name", "sequence", "label"}


def pool_residue_representations(representations: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """Mean-pool residue tokens; token 0 is BOS and token length+1 is EOS."""
    if representations.ndim != 3 or len(lengths) != representations.shape[0]:
        raise ValueError("Representations must be [batch,tokens,features] with one length per row")
    return torch.stack(
        [representations[row, 1 : length + 1].mean(dim=0) for row, length in enumerate(lengths)]
    )


def load_precomputed_esm2_mean(
    sequences,
    feature_dir: str | Path,
    index_path: str | Path,
    hidden_size: int = HIDDEN_SIZE,
    labels=None,
) -> np.ndarray:
    """Load residue-level ESM2 tensors and mean-pool them in the requested row order."""
    feature_dir = Path(feature_dir)
    index_path = Path(index_path)
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"ESM2 feature directory does not exist: {feature_dir}")
    if not index_path.is_file():
        raise FileNotFoundError(f"ESM2 feature index does not exist: {index_path}")

    index = pd.read_csv(index_path)
    missing_columns = REQUIRED_INDEX_COLUMNS.difference(index.columns)
    if missing_columns:
        raise ValueError(f"ESM2 feature index is missing columns: {sorted(missing_columns)}")
    index = index.copy()
    index["name"] = index["name"].astype(str)
    index["sequence"] = index["sequence"].astype(str).str.strip().str.upper()
    invalid_names = index.loc[
        index["name"].map(
            lambda name: not name or name in (".", "..") or Path(name).name != name
        ),
        "name",
    ].unique()
    if len(invalid_names):
        raise ValueError(f"ESM2 feature index contains invalid tensor names: {invalid_names[:5].tolist()}")
    normalized_names = index["name"].str.casefold()
    duplicate_names = index.loc[normalized_names.duplicated(keep=False), "name"].unique()
    if len(duplicate_names):
        raise ValueError(
            f"ESM2 feature index contains duplicate tensor names: {duplicate_names[:5].tolist()}"
        )
    duplicates = index.loc[index["sequence"].duplicated(keep=False), "sequence"].unique()
    if len(duplicates):
        raise ValueError(
            f"ESM2 feature index contains duplicate sequences: {duplicates[:5].tolist()}"
        )

    requested = [str(sequence).strip().upper() for sequence in sequences]
    if len(set(requested)) != len(requested):
        raise ValueError("Requested ESM2 sequences must be unique")
    by_sequence = index.set_index("sequence", drop=False)
    missing_sequences = [sequence for sequence in requested if sequence not in by_sequence.index]
    if missing_sequences:
        raise ValueError(f"ESM2 feature index is missing sequences: {missing_sequences[:5]}")
    extra_sequences = sorted(set(by_sequence.index).difference(requested))
    if extra_sequences:
        raise ValueError(f"ESM2 feature index contains extra sequences: {extra_sequences[:5]}")
    if labels is not None:
        requested_label_values = pd.to_numeric(pd.Series(list(labels)), errors="raise")
        if len(requested_label_values) != len(requested):
            raise ValueError("ESM2 labels must contain one value per requested sequence")
        indexed_label_values = pd.to_numeric(index["label"], errors="raise")
        if (
            not requested_label_values.isin((0, 1)).all()
            or not indexed_label_values.isin((0, 1)).all()
        ):
            raise ValueError("ESM2 feature index labels must be binary")
        requested_labels = requested_label_values.astype(int).tolist()
        indexed_labels = indexed_label_values.astype(int)
        by_sequence = index.assign(label=indexed_labels).set_index("sequence", drop=False)
        mismatches = [
            sequence
            for sequence, label in zip(requested, requested_labels)
            if int(by_sequence.at[sequence, "label"]) != label
        ]
        if mismatches:
            raise ValueError(f"ESM2 feature index label mismatch: {mismatches[:5]}")

    pooled_rows: list[np.ndarray] = []
    for sequence in requested:
        name = str(by_sequence.at[sequence, "name"])
        tensor_path = feature_dir / f"{name}.tensor"
        if not tensor_path.is_file():
            raise FileNotFoundError(f"ESM2 tensor does not exist: {tensor_path}")
        tensor = torch.load(tensor_path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"ESM2 feature is not a tensor: {tensor_path}")
        expected_shape = (len(sequence), int(hidden_size))
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Unexpected ESM2 tensor shape for {sequence!r}: "
                f"got {tuple(tensor.shape)}, expected {expected_shape} ({tensor_path})"
            )
        tensor = tensor.float()
        if not torch.isfinite(tensor).all():
            raise ValueError(f"ESM2 tensor contains non-finite values: {tensor_path}")
        pooled_rows.append(tensor.mean(dim=0).numpy())

    matrix = np.vstack(pooled_rows).astype(np.float32)
    expected_matrix_shape = (len(requested), int(hidden_size))
    if matrix.shape != expected_matrix_shape:
        raise RuntimeError(
            f"Unexpected ESM2 matrix shape: got {matrix.shape}, expected {expected_matrix_shape}"
        )
    return matrix


def compare_esm_features(generated: np.ndarray, reference: np.ndarray) -> dict:
    if generated.shape != reference.shape:
        raise ValueError(f"ESM shape mismatch: generated={generated.shape}, reference={reference.shape}")
    if not np.isfinite(generated).all() or not np.isfinite(reference).all():
        raise ValueError("ESM features contain non-finite values")
    max_abs = float(np.max(np.abs(generated - reference)))
    numerator = np.sum(generated * reference, axis=1)
    denominator = np.linalg.norm(generated, axis=1) * np.linalg.norm(reference, axis=1)
    cosine = numerator / np.maximum(denominator, 1e-12)
    result = {"max_abs_error": max_abs, "min_row_cosine": float(cosine.min())}
    if max_abs > 1e-5 or result["min_row_cosine"] < 0.999999:
        raise ValueError(f"Regenerated ESM2 features are not numerically equivalent: {result}")
    return result
