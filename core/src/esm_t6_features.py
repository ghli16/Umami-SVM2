from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


MODEL_NAME = "esm2_t6_8M_UR50D"
REPRESENTATION_LAYER = 6
FEATURE_DIMENSION = 320
POOLING_NAME = "residue_mean_excluding_special_tokens"


def pool_token_representations(
    representations: torch.Tensor,
    token_lengths: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool real residues while excluding BOS, EOS, and padding."""
    if representations.ndim != 3:
        raise ValueError("representations must have shape [batch, tokens, width]")
    if token_lengths.ndim != 1 or len(token_lengths) != representations.shape[0]:
        raise ValueError("representations and token_lengths do not describe one batch")

    pooled = []
    for row, token_length in enumerate(token_lengths.detach().cpu().tolist()):
        token_length = int(token_length)
        if token_length < 3:
            raise ValueError("each tokenized sequence must contain at least one residue")
        if token_length > representations.shape[1]:
            raise ValueError("token length exceeds the representation width")
        pooled.append(representations[row, 1 : token_length - 1].mean(dim=0))
    return torch.stack(pooled)


def sequence_sha256(sequences: Sequence[str]) -> str:
    payload = "\n".join(
        str(sequence).strip().upper()
        for sequence in sequences
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_feature_matrix(
    matrix: np.ndarray,
    expected_rows: int,
    expected_columns: int,
) -> np.ndarray:
    matrix = np.asarray(matrix)
    expected_shape = (int(expected_rows), int(expected_columns))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"expected shape {expected_shape}, got {matrix.shape}"
        )
    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError("feature matrix must use a numeric dtype")
    if not np.isfinite(matrix).all():
        raise ValueError("feature matrix must contain only finite values")
    return np.ascontiguousarray(matrix, dtype=np.float32)


def build_metadata(
    sequences: Sequence[str],
    feature_path: Path,
    extractor_library: str,
    extractor_version: str,
) -> dict:
    return {
        "model_name": MODEL_NAME,
        "representation_layer": REPRESENTATION_LAYER,
        "pooling": POOLING_NAME,
        "sample_count": len(sequences),
        "feature_dimension": FEATURE_DIMENSION,
        "sequence_sha256": sequence_sha256(sequences),
        "feature_sha256": file_sha256(feature_path),
        "dtype": "float32",
        "extractor_library": str(extractor_library),
        "extractor_version": str(extractor_version),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def validate_t6_feature_directory(
    feature_dir: Path,
    sequences: Sequence[str],
) -> tuple[np.ndarray, dict]:
    feature_dir = Path(feature_dir)
    feature_path = feature_dir / "esm2_mean.npy"
    metadata_path = feature_dir / "metadata.json"
    if not feature_path.is_file():
        raise FileNotFoundError(f"missing t6 feature file: {feature_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing t6 metadata file: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    expected_metadata = {
        "model_name": MODEL_NAME,
        "representation_layer": REPRESENTATION_LAYER,
        "pooling": POOLING_NAME,
        "sample_count": len(sequences),
        "feature_dimension": FEATURE_DIMENSION,
        "sequence_sha256": sequence_sha256(sequences),
        "dtype": "float32",
        "extractor_library": "transformers",
    }
    for key, expected_value in expected_metadata.items():
        if metadata.get(key) != expected_value:
            raise ValueError(
                f"metadata {key} mismatch: expected "
                f"{expected_value!r}, got {metadata.get(key)!r}"
            )

    actual_feature_sha = file_sha256(feature_path)
    if metadata.get("feature_sha256") != actual_feature_sha:
        raise ValueError("feature_sha256 mismatch")
    matrix = validate_feature_matrix(
        np.load(feature_path, allow_pickle=False),
        len(sequences),
        FEATURE_DIMENSION,
    )
    return matrix, metadata
