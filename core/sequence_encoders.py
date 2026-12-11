from __future__ import annotations

import argparse
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import weighted_review as weighted_review


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = (
    ROOT / "candidate_weighted_veto_four_encoders_raw_results"
)
SOURCE_DATASET_PATH = Path(r"C:\111\proEsmUmami\code\dataset.py")
EXPECTED_BASE_FEATURES = 5335
PHYSICOCHEMICAL_SLICE = slice(0, 30)
MORGAN_SLICE = slice(30, 2078)
RDKIT_SLICE = slice(2078, 2116)
KMER_SLICE = slice(2116, 5335)
DDE_DIM = 400
CKSAAP_DIM = 2400
PP16_DIM = 28
ACH_DIM = 5
FOUR_ENCODER_DIM = 2833
REPLACEMENT_BASE_DIM = 6120
STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
FOUR_ENCODER_DIAGNOSTICS: dict = {}


@lru_cache(maxsize=1)
def load_four_encoder_source():
    if not SOURCE_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"encoder source not found: {SOURCE_DATASET_PATH}"
        )
    spec = importlib.util.spec_from_file_location(
        "proesm_umami_four_encoder_source",
        SOURCE_DATASET_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"cannot load encoder source: {SOURCE_DATASET_PATH}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "calculate_dde",
        "calculate_cksapp_features",
        "calculate_pp16_features",
        "calculate_ach_features",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            "encoder source is missing: " + ", ".join(missing)
        )
    return module


def encode_sequence_blocks(sequence: str, source=None):
    source = source or load_four_encoder_source()
    sequence = str(sequence).strip().upper()
    if not sequence:
        raise ValueError("peptide sequence must not be empty")
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if invalid:
        raise ValueError(
            "peptide sequence contains non-standard residue(s): "
            + ", ".join(invalid)
        )
    blocks = (
        np.asarray(source.calculate_dde(sequence), dtype=np.float64),
        np.asarray(
            source.calculate_cksapp_features(sequence),
            dtype=np.float64,
        ),
        np.asarray(
            source.calculate_pp16_features(sequence),
            dtype=np.float64,
        ),
        np.asarray(
            source.calculate_ach_features(sequence),
            dtype=np.float64,
        ),
    )
    expected = (DDE_DIM, CKSAAP_DIM, PP16_DIM, ACH_DIM)
    for name, block, width in zip(
        ("DDE", "CKSAAP", "PP16", "ACH"),
        blocks,
        expected,
    ):
        if block.shape != (width,):
            raise ValueError(
                f"{name} width must be {width}, got {block.shape}"
            )
        if not np.isfinite(block).all():
            raise ValueError(f"{name} contains non-finite values")
    return blocks


def encode_sequence(sequence: str, source=None) -> np.ndarray:
    encoded = np.concatenate(
        encode_sequence_blocks(sequence, source)
    )
    if encoded.shape != (FOUR_ENCODER_DIM,):
        raise RuntimeError("combined four-encoder width must equal 2833")
    return encoded


def build_four_encoder_matrix(sequences, source=None) -> np.ndarray:
    source = source or load_four_encoder_source()
    matrix = np.vstack(
        [encode_sequence(sequence, source) for sequence in sequences]
    )
    if matrix.shape != (len(sequences), FOUR_ENCODER_DIM):
        raise RuntimeError("four-encoder matrix has invalid shape")
    return matrix


def replace_morgan_block(
    base_features,
    four_encoder_features,
) -> np.ndarray:
    base_features = np.asarray(base_features)
    four_encoder_features = np.asarray(
        four_encoder_features,
        dtype=np.float64,
    )
    if (
        base_features.ndim != 2
        or base_features.shape[1] != EXPECTED_BASE_FEATURES
    ):
        raise ValueError("original Base matrix must have 5335 columns")
    if four_encoder_features.shape != (
        len(base_features),
        FOUR_ENCODER_DIM,
    ):
        raise ValueError("four-encoder rows or width do not match Base")
    replaced = np.column_stack(
        [
            base_features[:, PHYSICOCHEMICAL_SLICE],
            four_encoder_features,
            base_features[:, RDKIT_SLICE],
            base_features[:, KMER_SLICE],
        ]
    )
    if replaced.shape != (len(base_features), REPLACEMENT_BASE_DIM):
        raise RuntimeError("replacement Base width must equal 6120")
    if not np.isfinite(replaced).all():
        raise ValueError("replacement Base contains non-finite values")
    return replaced


def make_replacement_loader(original_loader, source):
    def load_inputs(feature_dir):
        sequences, labels, base_features, esm_features = (
            original_loader(feature_dir)
        )
        print(
            "computing raw DDE+CKSAAP+PP16+ACH features "
            f"for {len(sequences)} sequences"
        )
        encodings = build_four_encoder_matrix(sequences, source)
        replaced = replace_morgan_block(base_features, encodings)
        FOUR_ENCODER_DIAGNOSTICS.clear()
        FOUR_ENCODER_DIAGNOSTICS.update(
            {
                "source_dataset_path": str(SOURCE_DATASET_PATH),
                "sample_count": int(len(sequences)),
                "dde_dimensions": DDE_DIM,
                "cksaap_dimensions": CKSAAP_DIM,
                "pp16_dimensions": PP16_DIM,
                "ach_dimensions": ACH_DIM,
                "four_encoder_dimensions": FOUR_ENCODER_DIM,
                "original_base_dimensions": EXPECTED_BASE_FEATURES,
                "replacement_base_dimensions": REPLACEMENT_BASE_DIM,
                "morgan_removed": True,
                "kmer_dimensions": 3219,
                "kmer_preserved": bool(
                    np.array_equal(
                        replaced[:, 2901:6120],
                        base_features[:, KMER_SLICE],
                    )
                ),
                "finite": bool(np.isfinite(replaced).all()),
            }
        )
        return sequences, labels, replaced, esm_features

    return load_inputs


def annotate_outputs(output_dir: Path, summary):
    with open(
        output_dir / "four_encoder_raw_diagnostics.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(FOUR_ENCODER_DIAGNOSTICS, handle, indent=2)
    summary["config"].update(
        {
            "variant": (
                "candidate_weighted_veto_raw_four_encoder_"
                "morgan_replacement"
            ),
            "morgan_replacement": [
                "DDE",
                "CKSAAP",
                "PP16",
                "ACH",
            ],
            "four_encoder_dimensions": FOUR_ENCODER_DIM,
            "four_encoder_pca": None,
            "base_final_feature_count": REPLACEMENT_BASE_DIM,
        }
    )
    summary["four_encoder_raw_diagnostics_file"] = (
        "four_encoder_raw_diagnostics.json"
    )
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
            default=weighted_review.baseline.json_default,
        )
    print(
        "Raw four-encoder diagnostics written to "
        f"{output_dir / 'four_encoder_raw_diagnostics.json'}"
    )
    return summary


def run(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_name="auto",
    feature_dir: Path | None = None,
):
    output_dir = Path(output_dir)
    FOUR_ENCODER_DIAGNOSTICS.clear()
    source = load_four_encoder_source()
    original_loader = weighted_review.baseline.load_inputs
    original_formatter = (
        weighted_review.baseline.original.format_average_metrics
    )

    def format_title(title, *args, **kwargs):
        if title == "Base Branch (Without ESM2)":
            title = (
                "Base Branch "
                "(Raw Four-Encoder Morgan Replacement, Without ESM2)"
            )
        elif title == "Candidate-Weighted Negative-Veto Fusion":
            title = (
                "Candidate-Weighted Negative-Veto Fusion "
                "(Raw Four-Encoder Base)"
            )
        return original_formatter(title, *args, **kwargs)

    try:
        weighted_review.baseline.load_inputs = make_replacement_loader(
            original_loader,
            source,
        )
        weighted_review.baseline.original.format_average_metrics = format_title
        summary = weighted_review.run(output_dir, device_name, feature_dir)
    finally:
        weighted_review.baseline.load_inputs = original_loader
        weighted_review.baseline.original.format_average_metrics = (
            original_formatter
        )
    return annotate_outputs(output_dir, summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Replace Morgan with raw DDE+CKSAAP+PP16+ACH in weighted_review"
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.output_dir, args.device, args.feature_dir)
