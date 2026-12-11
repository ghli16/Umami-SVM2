from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import pca_features as pca_features


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "pca_features_base_feature_ablation_results"
MODULE_NAME = "base_feature_variants"
sys.modules.setdefault(MODULE_NAME, sys.modules[__name__])

RAW_BASE_DIM = pca_features.RAW_BASE_DIM
PCA_COMPONENTS = pca_features.PCA_COMPONENTS
PHYSICOCHEMICAL_SLICE = pca_features.PHYSICOCHEMICAL_SLICE
FOUR_ENCODER_SLICE = pca_features.FOUR_ENCODER_SLICE
RDKIT_SLICE = pca_features.RDKIT_SLICE
KMER_SLICE = pca_features.KMER_SLICE

FEATURE_VARIANTS = {
    "drop_physicochemical": {
        "physicochemical": False,
        "four_encoders": True,
        "rdkit": True,
        "kmer": True,
        "retained_width": 3769,
    },
    "drop_four_encoders": {
        "physicochemical": True,
        "four_encoders": False,
        "rdkit": True,
        "kmer": True,
        "retained_width": 3287,
    },
    "drop_rdkit": {
        "physicochemical": True,
        "four_encoders": True,
        "rdkit": False,
        "kmer": True,
        "retained_width": 3761,
    },
    "drop_kmer": {
        "physicochemical": True,
        "four_encoders": True,
        "rdkit": True,
        "kmer": False,
        "retained_width": 580,
    },
    "drop_physicochemical_and_rdkit": {
        "physicochemical": False,
        "four_encoders": True,
        "rdkit": False,
        "kmer": True,
        "retained_width": 3731,
    },
}
FEATURE_DISPLAY_NAMES = {
    "drop_physicochemical": "Physicochemical",
    "drop_four_encoders": "DDE+CKSAAP+PP16+ACH PCA-512",
    "drop_rdkit": "RDKit",
    "drop_kmer": "1/2/3-mer",
    "drop_physicochemical_and_rdkit": (
        "Physicochemical + RDKit"
    ),
}
BASE_VETO_FEATURE_NAMES = tuple(
    pca_features.weighted_review.baseline.VETO_FEATURE_NAMES
)
EXPECTED_LAYERS = {
    "Base Branch",
    "ESM2 Branch",
    "Original Fusion",
    "Candidate-Weighted Negative-Veto Fusion",
}
POOLED_METRIC_KEYS = {
    "Base Branch": "base_pooled_metrics",
    "ESM2 Branch": "esm_pooled_metrics",
    "Original Fusion": "original_fusion_pooled_metrics",
    "Candidate-Weighted Negative-Veto Fusion": "pooled_metrics",
}


@dataclass(frozen=True)
class VariantVetoContext:
    four_encoder_pca: PCA | None
    base_scaler: StandardScaler
    base_pca: PCA
    esm_scaler: StandardScaler
    esm_pca: PCA


VariantVetoContext.__module__ = MODULE_NAME


def validate_variant(variant):
    if variant not in FEATURE_VARIANTS:
        raise ValueError(f"Unknown Base feature ablation: {variant}")
    return FEATURE_VARIANTS[variant]


def expected_variant_width(variant, pca_components=PCA_COMPONENTS):
    config = validate_variant(variant)
    width = 0
    if config["physicochemical"]:
        width += 30
    if config["four_encoders"]:
        width += int(pca_components)
    if config["rdkit"]:
        width += 38
    if config["kmer"]:
        width += 3219
    return width


def fit_variant_pca(
    base_features,
    fit_indices,
    variant,
    seed,
    n_components=PCA_COMPONENTS,
):
    config = validate_variant(variant)
    if not config["four_encoders"]:
        return None
    return pca_features.fit_four_encoder_pca(
        base_features,
        fit_indices,
        seed,
        n_components,
    )


def transform_variant_base(
    base_features,
    indices,
    variant,
    pca,
):
    matrix = pca_features.validate_raw_base(base_features)
    indices = np.asarray(indices, dtype=int)
    config = validate_variant(variant)
    blocks = []
    if config["physicochemical"]:
        blocks.append(matrix[indices, PHYSICOCHEMICAL_SLICE])
    if config["four_encoders"]:
        if pca is None:
            raise ValueError(
                "retained four-encoder block requires fold-local PCA"
            )
        blocks.append(
            pca.transform(matrix[indices, FOUR_ENCODER_SLICE])
        )
    elif pca is not None:
        raise ValueError(
            "drop_four_encoders must not receive a PCA model"
        )
    if config["rdkit"]:
        blocks.append(matrix[indices, RDKIT_SLICE])
    if config["kmer"]:
        blocks.append(matrix[indices, KMER_SLICE])
    transformed = np.column_stack(blocks).astype(np.float64)
    pca_width = 0 if pca is None else int(pca.n_components_)
    expected = expected_variant_width(variant, pca_width)
    if transformed.shape != (len(indices), expected):
        raise RuntimeError(
            f"{variant} Base width must equal {expected}, "
            f"got {transformed.shape}"
        )
    if not np.isfinite(transformed).all():
        raise ValueError(
            f"{variant} Base contains non-finite values"
        )
    return transformed


def veto_feature_names(variant):
    config = validate_variant(variant)
    if not config["physicochemical"]:
        return tuple(
            name
            for name in BASE_VETO_FEATURE_NAMES
            if not name.startswith("physchem_")
        )
    return BASE_VETO_FEATURE_NAMES


def make_base_scorer(variant):
    validate_variant(variant)

    def score_no_esm(
        features,
        labels,
        train_indices,
        test_indices,
        seed,
    ):
        matrix = pca_features.validate_raw_base(features)
        train_indices_array = np.asarray(train_indices, dtype=int)
        test_indices_array = np.asarray(test_indices, dtype=int)
        pca = fit_variant_pca(
            matrix,
            train_indices_array,
            variant,
            seed,
            PCA_COMPONENTS,
        )
        x_train = transform_variant_base(
            matrix,
            train_indices_array,
            variant,
            pca,
        )
        x_test = transform_variant_base(
            matrix,
            test_indices_array,
            variant,
            pca,
        )
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        model = SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            random_state=int(seed),
        )
        model.fit(
            x_train_scaled,
            np.asarray(labels)[train_indices_array],
        )
        pca_features.PCA_DIAGNOSTICS["base_svm"].append(
            {
                "ablation_variant": variant,
                "seed": int(seed),
                "fit_rows": int(len(train_indices_array)),
                "test_rows": int(len(test_indices_array)),
                "pca_active": pca is not None,
                "pca_dimensions": (
                    None if pca is None else PCA_COMPONENTS
                ),
                "base_dimensions": int(x_train.shape[1]),
                "explained_variance_ratio": (
                    None
                    if pca is None
                    else float(
                        pca.explained_variance_ratio_.sum()
                    )
                ),
            }
        )
        return model.decision_function(
            scaler.transform(x_test)
        ).astype(np.float32)

    return score_no_esm


def make_fit_veto_context(variant):
    validate_variant(variant)

    def fit_veto_context(
        base_features,
        esm_features,
        reference_global,
        seed,
    ):
        base_matrix = pca_features.validate_raw_base(base_features)
        esm_matrix = np.asarray(esm_features)
        reference = np.asarray(reference_global, dtype=int)
        four_encoder_pca = fit_variant_pca(
            base_matrix,
            reference,
            variant,
            seed,
            PCA_COMPONENTS,
        )
        transformed_base = transform_variant_base(
            base_matrix,
            reference,
            variant,
            four_encoder_pca,
        )
        base_scaler = StandardScaler()
        base_scaled = base_scaler.fit_transform(transformed_base)
        base_pca = PCA(
            n_components=(
                pca_features.weighted_review.baseline.BASE_PCA_COMPONENTS
            ),
            svd_solver="randomized",
            random_state=int(seed),
        ).fit(base_scaled)

        esm_scaler = StandardScaler()
        esm_scaled = esm_scaler.fit_transform(
            esm_matrix[reference]
        )
        esm_pca = PCA(
            n_components=(
                pca_features.weighted_review.baseline.ESM_PCA_COMPONENTS
            ),
            svd_solver="randomized",
            random_state=int(seed) + 1,
        ).fit(esm_scaled)
        pca_features.PCA_DIAGNOSTICS["veto_context"].append(
            {
                "ablation_variant": variant,
                "seed": int(seed),
                "fit_rows": int(len(reference)),
                "pca_active": four_encoder_pca is not None,
                "pca_dimensions": (
                    None
                    if four_encoder_pca is None
                    else PCA_COMPONENTS
                ),
                "base_dimensions": int(
                    transformed_base.shape[1]
                ),
                "explained_variance_ratio": (
                    None
                    if four_encoder_pca is None
                    else float(
                        four_encoder_pca
                        .explained_variance_ratio_
                        .sum()
                    )
                ),
            }
        )
        return VariantVetoContext(
            four_encoder_pca,
            base_scaler,
            base_pca,
            esm_scaler,
            esm_pca,
        )

    return fit_veto_context


def make_assemble_veto_features(variant):
    config = validate_variant(variant)
    expected_names = veto_feature_names(variant)

    def assemble_veto_features(
        global_indices,
        base_logits,
        esm_logits,
        fusion_probability,
        base_features,
        esm_features,
        context,
    ):
        indices = np.asarray(global_indices, dtype=int)
        base_logits_array = np.asarray(
            base_logits,
            dtype=np.float64,
        )
        esm_logits_array = np.asarray(
            esm_logits,
            dtype=np.float64,
        )
        fusion_probability_array = np.asarray(
            fusion_probability,
            dtype=np.float64,
        )
        baseline = pca_features.weighted_review.baseline
        base_probability = baseline.sigmoid(
            base_logits_array
        )
        esm_probability = baseline.sigmoid(esm_logits_array)
        fusion_logits = baseline.probability_logit(
            fusion_probability_array
        )
        esm_gap = esm_logits_array - base_logits_array
        fusion_gap = fusion_logits - base_logits_array
        evidence = np.column_stack(
            [
                base_logits_array,
                esm_logits_array,
                fusion_logits,
                base_probability,
                esm_probability,
                fusion_probability_array,
                esm_gap,
                np.abs(esm_gap),
                fusion_gap,
                np.abs(fusion_gap),
                (
                    (base_logits_array >= 0.0)
                    != (esm_logits_array >= 0.0)
                ).astype(float),
            ]
        )
        transformed_base = transform_variant_base(
            base_features,
            indices,
            variant,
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
        blocks = [evidence]
        if config["physicochemical"]:
            raw_base = pca_features.validate_raw_base(
                base_features
            )
            blocks.append(
                raw_base[
                    indices,
                    PHYSICOCHEMICAL_SLICE,
                ]
            )
        blocks.extend([base_coordinates, esm_coordinates])
        matrix = np.column_stack(blocks).astype(np.float64)
        if matrix.shape != (
            len(indices),
            len(expected_names),
        ):
            raise ValueError(
                f"{variant} veto feature width "
                f"{matrix.shape[1]} != {len(expected_names)}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{variant} veto features contain non-finite values"
            )
        return matrix

    return assemble_veto_features


def canonical_layer(title):
    if title.startswith("Base Branch"):
        return "Base Branch"
    if title.startswith(
        "Candidate-Weighted Negative-Veto Fusion"
    ):
        return "Candidate-Weighted Negative-Veto Fusion"
    if title in {"ESM2 Branch", "Original Fusion"}:
        return title
    raise ValueError(f"Unexpected metric layer: {title}")


def make_capture_formatter(
    original_formatter,
    variant,
    captured_rows,
):
    def capture_formatter(title, fold_metrics, *args, **kwargs):
        layer = canonical_layer(title)
        if not fold_metrics:
            raise ValueError(f"{layer} has no fold metrics")
        for display_label, metric_key in (
            pca_features.weighted_review.baseline.original
            .AVERAGE_METRIC_FIELDS
        ):
            values = np.asarray(
                [row[metric_key] for row in fold_metrics],
                dtype=np.float64,
            )
            captured_rows.append(
                {
                    "variant": variant,
                    "dropped_block": (
                        FEATURE_DISPLAY_NAMES[variant]
                    ),
                    "retained_base_feature_count": (
                        FEATURE_VARIANTS[variant][
                            "retained_width"
                        ]
                    ),
                    "layer": layer,
                    "metric": display_label,
                    "metric_key": metric_key,
                    "mean": float(np.mean(values)),
                    "standard_deviation": float(
                        np.std(values, ddof=1)
                    ),
                    "fold_count": int(len(values)),
                }
            )
        display_title = f"{layer} ({variant})"
        return original_formatter(
            display_title,
            fold_metrics,
            *args,
            **kwargs,
        )

    return capture_formatter


def make_variant_annotator(variant):
    config = validate_variant(variant)

    def annotate_outputs(output_dir, summary):
        output_dir = Path(output_dir)
        diagnostics_path = (
            output_dir / "base_feature_ablation_diagnostics.json"
        )
        diagnostics = {
            "ablation_variant": variant,
            "dropped_feature_block": (
                FEATURE_DISPLAY_NAMES[variant]
            ),
            "retained_base_feature_count": (
                config["retained_width"]
            ),
            "four_encoder_pca_active": bool(
                config["four_encoders"]
            ),
            "four_encoder_pca_components": (
                PCA_COMPONENTS
                if config["four_encoders"]
                else None
            ),
            "veto_feature_names": veto_feature_names(variant),
            "base_svm_calls": (
                pca_features.PCA_DIAGNOSTICS["base_svm"]
            ),
            "veto_context_calls": (
                pca_features.PCA_DIAGNOSTICS["veto_context"]
            ),
        }
        with open(
            diagnostics_path,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                diagnostics,
                handle,
                indent=2,
                default=pca_features.weighted_review.baseline.json_default,
            )
        summary["config"].update(
            {
                "variant": (
                    "pca_features_base_leave_one_block_out"
                ),
                "base_feature_ablation": (
                    "leave_one_block_out"
                ),
                "base_feature_ablation_variant": variant,
                "dropped_feature_block": (
                    FEATURE_DISPLAY_NAMES[variant]
                ),
                "retained_base_feature_count": (
                    config["retained_width"]
                ),
                "four_encoder_pca_components": (
                    PCA_COMPONENTS
                    if config["four_encoders"]
                    else None
                ),
                "strict_removal_scope": (
                    "base_svm",
                    "negative_veto_base_pca8",
                    (
                        "negative_veto_explicit_physchem"
                        if not config["physicochemical"]
                        else "no_additional_explicit_block"
                    ),
                ),
                "veto_feature_count": len(
                    veto_feature_names(variant)
                ),
            }
        )
        summary["base_feature_ablation_diagnostics_file"] = (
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
                default=pca_features.weighted_review.baseline.json_default,
            )
        print(
            "Base feature-ablation diagnostics written to "
            f"{diagnostics_path}"
        )
        return summary

    return annotate_outputs


def _empty_change_fields():
    return {
        "corrected": None,
        "harmed": None,
        "net_improvement": None,
        "positive_corrected": None,
        "positive_harmed": None,
        "negative_corrected": None,
        "negative_harmed": None,
        "negative_restored_by_veto": None,
        "positive_recovery_revoked": None,
        "negative_harmed_target": None,
        "negative_harmed_target_met": None,
    }


def build_comparison_rows(summary, captured_rows):
    rows = []
    for captured in captured_rows:
        layer = captured["layer"]
        pooled = summary[POOLED_METRIC_KEYS[layer]]
        row = {
            **captured,
            "pooled_TP": pooled.get("TP"),
            "pooled_TN": pooled.get("TN"),
            "pooled_FP": pooled.get("FP"),
            "pooled_FN": pooled.get("FN"),
            **_empty_change_fields(),
        }
        if layer == "Original Fusion":
            row.update(summary["original_fusion_changes"])
        elif (
            layer
            == "Candidate-Weighted Negative-Veto Fusion"
        ):
            row.update(summary["negative_veto_changes"])
            row.update(
                {
                    "negative_restored_by_veto": summary[
                        "negative_restored_by_veto"
                    ],
                    "positive_recovery_revoked": summary[
                        "positive_recovery_revoked"
                    ],
                    "negative_harmed_target": summary[
                        "negative_harmed_target"
                    ],
                    "negative_harmed_target_met": summary[
                        "negative_harmed_target_met"
                    ],
                }
            )
        rows.append(row)
    return rows


def run_variant(
    variant,
    output_root,
    device_name="auto",
    feature_dir=None,
):
    validate_variant(variant)
    output_dir = Path(output_root) / variant
    captured_rows = []
    baseline = pca_features.weighted_review.baseline

    original_score = pca_features.score_no_esm_pca512
    original_fit_context = pca_features.fit_veto_context_pca512
    original_assemble = (
        pca_features.assemble_veto_features_pca512
    )
    original_annotator = pca_features.annotate_outputs
    original_names = baseline.VETO_FEATURE_NAMES
    original_formatter = (
        baseline.original.format_average_metrics
    )

    pca_features.score_no_esm_pca512 = make_base_scorer(
        variant
    )
    pca_features.fit_veto_context_pca512 = (
        make_fit_veto_context(variant)
    )
    pca_features.assemble_veto_features_pca512 = (
        make_assemble_veto_features(variant)
    )
    pca_features.annotate_outputs = make_variant_annotator(
        variant
    )
    baseline.VETO_FEATURE_NAMES = veto_feature_names(variant)
    baseline.original.format_average_metrics = (
        make_capture_formatter(
            original_formatter,
            variant,
            captured_rows,
        )
    )
    print()
    print(
        "==================== pca_features Base Feature "
        f"Ablation: {variant} ===================="
    )
    try:
        summary = pca_features.run(
            output_dir,
            device_name,
            feature_dir,
        )
    finally:
        pca_features.score_no_esm_pca512 = original_score
        pca_features.fit_veto_context_pca512 = (
            original_fit_context
        )
        pca_features.assemble_veto_features_pca512 = (
            original_assemble
        )
        pca_features.annotate_outputs = original_annotator
        baseline.VETO_FEATURE_NAMES = original_names
        baseline.original.format_average_metrics = (
            original_formatter
        )

    captured_layers = {
        row["layer"] for row in captured_rows
    }
    if captured_layers != EXPECTED_LAYERS:
        raise RuntimeError(
            f"Incomplete metrics for {variant}: "
            f"{sorted(captured_layers)}"
        )
    metrics_path = (
        output_dir / "ablation_fold_average_metrics.csv"
    )
    pd.DataFrame(captured_rows).to_csv(
        metrics_path,
        index=False,
    )
    summary["ablation_fold_average_metrics_file"] = (
        metrics_path.name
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
            default=baseline.json_default,
        )
    return summary, captured_rows


def write_combined_outputs(
    output_root,
    variants,
    comparison_rows,
):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "ablation_comparison.csv"
    json_path = output_root / "ablation_comparison.json"
    pd.DataFrame(comparison_rows).to_csv(
        csv_path,
        index=False,
    )
    payload = {
        "ablation": (
            "pca_features_leave_one_base_feature_block_out"
        ),
        "full_pca_features_reference_rerun": False,
        "completed_variants": list(variants),
        "rows": comparison_rows,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            default=pca_features.weighted_review.baseline.json_default,
        )
    print(f"Ablation comparison written to {csv_path}")
    return csv_path, json_path


def run(
    output_root=DEFAULT_OUTPUT_DIR,
    variant="all",
    device_name="auto",
    feature_dir=None,
):
    variants = (
        list(FEATURE_VARIANTS)
        if variant == "all"
        else [variant]
    )
    for current in variants:
        validate_variant(current)
    comparison_rows = []
    for current in variants:
        summary, captured_rows = run_variant(
            current,
            output_root,
            device_name,
            feature_dir,
        )
        comparison_rows.extend(
            build_comparison_rows(
                summary,
                captured_rows,
            )
        )
    write_combined_outputs(
        output_root,
        variants,
        comparison_rows,
    )
    return comparison_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run strict leave-one-block-out ablations for "
            "the four pca_features Base feature groups"
        )
    )
    parser.add_argument(
        "--variant",
        choices=("all", *FEATURE_VARIANTS.keys()),
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=None,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.output_dir,
        args.variant,
        args.device,
        args.feature_dir,
    )
