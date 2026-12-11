from __future__ import annotations

import argparse
import json
from pathlib import Path

import base_feature_variants as strict_ablation
import review_selection as review_selection


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "candidate_label_weighted_veto_pca512_no_physicochemical_results"
)
VARIANT = "drop_physicochemical"
DROPPED_FEATURE_BLOCK = "Physicochemical"
RETAINED_BASE_WIDTH = 3769

pca_features = review_selection.pca_features
baseline = pca_features.weighted_review.baseline


def annotate_final_summary(output_dir: Path, summary):
    summary["config"].update(
        {
            "variant": (
                "candidate_label_weighted_veto_"
                "four_encoder_pca512_no_physicochemical"
            ),
            "dropped_feature_block": (
                DROPPED_FEATURE_BLOCK
            ),
            "retained_base_feature_count": (
                RETAINED_BASE_WIDTH
            ),
            "physicochemical_features_removed_from": [
                "base_rbf_svm",
                "negative_veto_base_pca8",
                "negative_veto_explicit_physicochemical",
            ],
            "four_encoder_pca_components": (
                pca_features.PCA_COMPONENTS
            ),
            "four_encoder_pca_fit_scope": (
                "each current training split"
            ),
            "kmer_dimensions": 3219,
            "threshold": 0.5,
        }
    )
    summary["final_model_name"] = (
        "cross_validation Candidate-Label-Weighted Negative-Veto "
        "Fusion Without Physicochemical Features"
    )
    with open(
        Path(output_dir) / "summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
            default=baseline.json_default,
        )
    return summary


def run(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_name="auto",
    feature_dir: Path | None = None,
):
    output_dir = Path(output_dir)

    original_score = pca_features.score_no_esm_pca512
    original_fit_context = (
        pca_features.fit_veto_context_pca512
    )
    original_assemble = (
        pca_features.assemble_veto_features_pca512
    )
    original_annotator = pca_features.annotate_outputs
    original_names = baseline.VETO_FEATURE_NAMES
    original_formatter = (
        baseline.original.format_average_metrics
    )

    def format_title(title, *args, **kwargs):
        if title.startswith("Base Branch"):
            title = (
                "Base Branch "
                "(Without Physicochemical Features)"
            )
        elif title.startswith(
            "Candidate-Label-Weighted "
            "Negative-Veto Fusion"
        ):
            title = (
                "Candidate-Label-Weighted Negative-Veto "
                "Fusion (Without Physicochemical Features)"
            )
        return original_formatter(
            title,
            *args,
            **kwargs,
        )

    try:
        pca_features.score_no_esm_pca512 = (
            strict_ablation.make_base_scorer(VARIANT)
        )
        pca_features.fit_veto_context_pca512 = (
            strict_ablation.make_fit_veto_context(VARIANT)
        )
        pca_features.assemble_veto_features_pca512 = (
            strict_ablation.make_assemble_veto_features(
                VARIANT
            )
        )
        pca_features.annotate_outputs = (
            strict_ablation.make_variant_annotator(VARIANT)
        )
        baseline.VETO_FEATURE_NAMES = (
            strict_ablation.veto_feature_names(VARIANT)
        )
        baseline.original.format_average_metrics = (
            format_title
        )
        summary = review_selection.run(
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

    return annotate_final_summary(
        output_dir,
        summary,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train the candidate-label-weighted review_selection "
            "model without physicochemical Base features"
        )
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
        args.device,
        args.feature_dir,
    )
