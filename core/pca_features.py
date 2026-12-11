from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import weighted_review as weighted_review
import sequence_encoders as raw_variant


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = (
    ROOT / "candidate_weighted_veto_four_encoders_pca512_results"
)
MODULE_NAME = "pca_features"
sys.modules.setdefault(MODULE_NAME, sys.modules[__name__])

PCA_COMPONENTS = 512
RAW_BASE_DIM = raw_variant.REPLACEMENT_BASE_DIM
FINAL_BASE_DIM = 30 + PCA_COMPONENTS + 38 + 3219
PHYSICOCHEMICAL_SLICE = slice(0, 30)
FOUR_ENCODER_SLICE = slice(30, 30 + raw_variant.FOUR_ENCODER_DIM)
RDKIT_SLICE = slice(30 + raw_variant.FOUR_ENCODER_DIM, 2901)
KMER_SLICE = slice(2901, RAW_BASE_DIM)
PCA_DIAGNOSTICS: dict[str, list[dict]] = {
    "base_svm": [],
    "veto_context": [],
}


@dataclass(frozen=True)
class FourEncoderPcaVetoContext:
    four_encoder_pca: PCA
    base_scaler: StandardScaler
    base_pca: PCA
    esm_scaler: StandardScaler
    esm_pca: PCA


FourEncoderPcaVetoContext.__module__ = MODULE_NAME


def validate_raw_base(base_features) -> np.ndarray:
    matrix = np.asarray(base_features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != RAW_BASE_DIM:
        raise ValueError(
            f"raw four-encoder Base must have {RAW_BASE_DIM} columns"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("raw four-encoder Base contains non-finite values")
    return matrix


def fit_four_encoder_pca(
    base_features,
    fit_indices,
    seed,
    n_components=PCA_COMPONENTS,
) -> PCA:
    matrix = validate_raw_base(base_features)
    fit_indices = np.asarray(fit_indices, dtype=int)
    if fit_indices.ndim != 1 or len(fit_indices) == 0:
        raise ValueError("PCA fit indices must be a non-empty vector")
    maximum = min(len(fit_indices), raw_variant.FOUR_ENCODER_DIM)
    if not 1 <= int(n_components) <= maximum:
        raise ValueError(
            f"PCA components must be between 1 and {maximum}, "
            f"got {n_components}"
        )
    pca = PCA(
        n_components=int(n_components),
        svd_solver="randomized",
        random_state=int(seed),
    )
    pca.fit(matrix[fit_indices, FOUR_ENCODER_SLICE])
    return pca


def transform_base(
    base_features,
    indices,
    pca,
) -> np.ndarray:
    matrix = validate_raw_base(base_features)
    indices = np.asarray(indices, dtype=int)
    coordinates = pca.transform(
        matrix[indices, FOUR_ENCODER_SLICE]
    )
    transformed = np.column_stack(
        [
            matrix[indices, PHYSICOCHEMICAL_SLICE],
            coordinates,
            matrix[indices, RDKIT_SLICE],
            matrix[indices, KMER_SLICE],
        ]
    )
    expected_width = 30 + int(pca.n_components_) + 38 + 3219
    if transformed.shape != (len(indices), expected_width):
        raise RuntimeError(
            "fold-local Base transformation has an invalid shape"
        )
    if not np.isfinite(transformed).all():
        raise ValueError(
            "fold-local Base transformation contains non-finite values"
        )
    return transformed


def fit_transform_base(
    base_features,
    fit_indices,
    target_indices,
    seed,
    n_components=PCA_COMPONENTS,
):
    pca = fit_four_encoder_pca(
        base_features,
        fit_indices,
        seed,
        n_components,
    )
    return transform_base(base_features, target_indices, pca), pca


def score_no_esm_pca512(
    features,
    labels,
    train_indices,
    test_indices,
    seed,
):
    matrix = validate_raw_base(features)
    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    pca = fit_four_encoder_pca(
        matrix,
        train_indices,
        seed,
        PCA_COMPONENTS,
    )
    x_train = transform_base(matrix, train_indices, pca)
    x_test = transform_base(matrix, test_indices, pca)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    model = SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        random_state=int(seed),
    )
    model.fit(x_train_scaled, np.asarray(labels)[train_indices])
    PCA_DIAGNOSTICS["base_svm"].append(
        {
            "seed": int(seed),
            "fit_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "raw_encoder_dimensions": raw_variant.FOUR_ENCODER_DIM,
            "pca_dimensions": PCA_COMPONENTS,
            "base_dimensions_after_pca": FINAL_BASE_DIM,
            "explained_variance_ratio": float(
                pca.explained_variance_ratio_.sum()
            ),
        }
    )
    return model.decision_function(x_test_scaled).astype(np.float32)


def fit_veto_context_pca512(
    base_features,
    esm_features,
    reference_global,
    seed,
):
    base_features = validate_raw_base(base_features)
    esm_features = np.asarray(esm_features)
    reference_global = np.asarray(reference_global, dtype=int)
    four_encoder_pca = fit_four_encoder_pca(
        base_features,
        reference_global,
        seed,
        PCA_COMPONENTS,
    )
    transformed_base = transform_base(
        base_features,
        reference_global,
        four_encoder_pca,
    )
    base_scaler = StandardScaler()
    base_scaled = base_scaler.fit_transform(transformed_base)
    base_pca = PCA(
        n_components=weighted_review.baseline.BASE_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=int(seed),
    ).fit(base_scaled)

    esm_scaler = StandardScaler()
    esm_scaled = esm_scaler.fit_transform(esm_features[reference_global])
    esm_pca = PCA(
        n_components=weighted_review.baseline.ESM_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=int(seed) + 1,
    ).fit(esm_scaled)
    PCA_DIAGNOSTICS["veto_context"].append(
        {
            "seed": int(seed),
            "fit_rows": int(len(reference_global)),
            "raw_encoder_dimensions": raw_variant.FOUR_ENCODER_DIM,
            "pca_dimensions": PCA_COMPONENTS,
            "base_dimensions_after_pca": FINAL_BASE_DIM,
            "explained_variance_ratio": float(
                four_encoder_pca.explained_variance_ratio_.sum()
            ),
        }
    )
    return FourEncoderPcaVetoContext(
        four_encoder_pca,
        base_scaler,
        base_pca,
        esm_scaler,
        esm_pca,
    )


def assemble_veto_features_pca512(
    global_indices,
    base_logits,
    esm_logits,
    fusion_probability,
    base_features,
    esm_features,
    context,
):
    indices = np.asarray(global_indices, dtype=int)
    base_logits = np.asarray(base_logits, dtype=np.float64)
    esm_logits = np.asarray(esm_logits, dtype=np.float64)
    fusion_probability = np.asarray(
        fusion_probability,
        dtype=np.float64,
    )
    base_probability = weighted_review.baseline.sigmoid(base_logits)
    esm_probability = weighted_review.baseline.sigmoid(esm_logits)
    fusion_logits = weighted_review.baseline.probability_logit(
        fusion_probability
    )
    esm_gap = esm_logits - base_logits
    fusion_gap = fusion_logits - base_logits
    evidence = np.column_stack(
        [
            base_logits,
            esm_logits,
            fusion_logits,
            base_probability,
            esm_probability,
            fusion_probability,
            esm_gap,
            np.abs(esm_gap),
            fusion_gap,
            np.abs(fusion_gap),
            (
                (base_logits >= 0.0)
                != (esm_logits >= 0.0)
            ).astype(float),
        ]
    )
    transformed_base = transform_base(
        base_features,
        indices,
        context.four_encoder_pca,
    )
    base_coordinates = context.base_pca.transform(
        context.base_scaler.transform(transformed_base)
    )
    esm_coordinates = context.esm_pca.transform(
        context.esm_scaler.transform(
            np.asarray(esm_features)[indices]
        )
    )
    matrix = np.column_stack(
        [
            evidence,
            validate_raw_base(base_features)[
                indices,
                PHYSICOCHEMICAL_SLICE,
            ],
            base_coordinates,
            esm_coordinates,
        ]
    ).astype(np.float64)
    expected_width = len(weighted_review.baseline.VETO_FEATURE_NAMES)
    if matrix.shape != (len(indices), expected_width):
        raise ValueError(
            f"veto feature width {matrix.shape[1]} != {expected_width}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("veto feature matrix contains non-finite values")
    return matrix


def annotate_outputs(output_dir: Path, summary):
    diagnostics = {
        "source_main_path": str(raw_variant.SOURCE_MAIN_PATH),
        "source_dataset_path": str(raw_variant.SOURCE_DATASET_PATH),
        "sample_count": raw_variant.FOUR_ENCODER_DIAGNOSTICS.get(
            "sample_count"
        ),
        "morgan_removed": True,
        "four_encoder_blocks": {
            "DDE": raw_variant.DDE_DIM,
            "CKSAAP": raw_variant.CKSAAP_DIM,
            "PP16": raw_variant.PP16_DIM,
            "ACH": raw_variant.ACH_DIM,
        },
        "raw_four_encoder_dimensions": raw_variant.FOUR_ENCODER_DIM,
        "four_encoder_pca_dimensions": PCA_COMPONENTS,
        "pca_input_standardized": False,
        "pca_fit_scope": "current training indices only",
        "kmer_dimensions": 3219,
        "kmer_preserved": raw_variant.FOUR_ENCODER_DIAGNOSTICS.get(
            "kmer_preserved"
        ),
        "base_dimensions_after_pca": FINAL_BASE_DIM,
        "base_svm_pca_calls": PCA_DIAGNOSTICS["base_svm"],
        "veto_context_pca_calls": PCA_DIAGNOSTICS["veto_context"],
    }
    diagnostics_path = (
        output_dir / "four_encoder_pca512_diagnostics.json"
    )
    with open(diagnostics_path, "w", encoding="utf-8") as handle:
        json.dump(
            diagnostics,
            handle,
            indent=2,
            default=weighted_review.baseline.json_default,
        )
    summary["config"].update(
        {
            "variant": (
                "candidate_weighted_veto_four_encoder_"
                "pca512_morgan_replacement"
            ),
            "morgan_replacement": [
                "DDE",
                "CKSAAP",
                "PP16",
                "ACH",
            ],
            "four_encoder_raw_dimensions": (
                raw_variant.FOUR_ENCODER_DIM
            ),
            "four_encoder_pca_components": PCA_COMPONENTS,
            "four_encoder_pca_fit_scope": (
                "each current training split"
            ),
            "four_encoder_pca_input_standardized": False,
            "kmer_dimensions": 3219,
            "base_final_feature_count": FINAL_BASE_DIM,
        }
    )
    summary["four_encoder_pca512_diagnostics_file"] = (
        diagnostics_path.name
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
        "Four-encoder PCA-512 diagnostics written to "
        f"{diagnostics_path}"
    )
    return summary


def run(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_name="auto",
    feature_dir: Path | None = None,
):
    output_dir = Path(output_dir)
    PCA_DIAGNOSTICS["base_svm"].clear()
    PCA_DIAGNOSTICS["veto_context"].clear()
    raw_variant.FOUR_ENCODER_DIAGNOSTICS.clear()

    source = raw_variant.load_four_encoder_source()
    baseline = weighted_review.baseline
    original_loader = baseline.load_inputs
    original_base_scorer = baseline.original.score_no_esm_view
    original_fit_context = baseline.fit_veto_context
    original_assemble = baseline.assemble_veto_features
    original_formatter = baseline.original.format_average_metrics

    def format_title(title, *args, **kwargs):
        if title == "Base Branch (Without ESM2)":
            title = (
                "Base Branch "
                "(Four-Encoder PCA-512 Morgan Replacement, "
                "Without ESM2)"
            )
        elif title == "Candidate-Weighted Negative-Veto Fusion":
            title = (
                "Candidate-Weighted Negative-Veto Fusion "
                "(Four-Encoder PCA-512 Base)"
            )
        return original_formatter(title, *args, **kwargs)

    try:
        baseline.load_inputs = raw_variant.make_replacement_loader(
            original_loader,
            source,
        )
        baseline.original.score_no_esm_view = score_no_esm_pca512
        baseline.fit_veto_context = fit_veto_context_pca512
        baseline.assemble_veto_features = (
            assemble_veto_features_pca512
        )
        baseline.original.format_average_metrics = format_title
        summary = weighted_review.run(
            output_dir,
            device_name,
            feature_dir,
        )
    finally:
        baseline.load_inputs = original_loader
        baseline.original.score_no_esm_view = original_base_scorer
        baseline.fit_veto_context = original_fit_context
        baseline.assemble_veto_features = original_assemble
        baseline.original.format_average_metrics = original_formatter
    return annotate_outputs(output_dir, summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Replace Morgan with strictly training-fold-fitted "
            "PCA-512 coordinates of DDE+CKSAAP+PP16+ACH in weighted_review"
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
