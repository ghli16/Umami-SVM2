from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import pca_features as pca_features


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "candidate_label_weighted_veto_four_encoders_pca512_results"
)
weighted_review = pca_features.weighted_review
baseline = weighted_review.baseline

NEGATIVE_CANDIDATE_WEIGHT_GRID = (5.0, 10.0, 15.0, 20.0)
POSITIVE_CANDIDATE_WEIGHT_GRID = (1.0, 2.0, 3.0)
SELECTED_NEGATIVE_CANDIDATE_WEIGHTS: dict[int, float] = {}
SELECTED_POSITIVE_CANDIDATE_WEIGHTS: dict[int, float] = {}


def build_candidate_sample_weights(
    labels,
    candidates,
    negative_candidate_weight,
    positive_candidate_weight,
):
    labels = np.asarray(labels, dtype=int)
    candidates = np.asarray(candidates, dtype=bool)
    if labels.ndim != 1 or candidates.ndim != 1:
        raise ValueError("labels and candidates must be vectors")
    if labels.shape != candidates.shape:
        raise ValueError("labels and candidates must have equal length")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("candidate labels must be binary")
    if (
        negative_candidate_weight <= 0
        or positive_candidate_weight <= 0
    ):
        raise ValueError("candidate weights must be positive")
    weights = np.ones(len(labels), dtype=np.float64)
    weights[candidates & (labels == 0)] = (
        float(negative_candidate_weight)
    )
    weights[candidates & (labels == 1)] = (
        float(positive_candidate_weight)
    )
    return weights


def selection_key(row):
    if row["feasible"]:
        return (
            2,
            row["MCC"],
            -row["negative_harmed"],
            row["positive_corrected"],
            -row["c_value"],
            -row["positive_protection_weight"],
            -row["negative_candidate_weight"],
            -row["positive_candidate_weight"],
        )
    return (
        1 if row["positive_retention_ok"] else 0,
        -row["remaining_negative_harm_rate"],
        row["MCC"],
        row["positive_corrected"],
        -row["c_value"],
        -row["positive_protection_weight"],
        -row["negative_candidate_weight"],
        -row["positive_candidate_weight"],
    )


def select_veto_configuration(
    fold,
    outer_train,
    local_labels,
    base_oof,
    esm_oof,
    fusion_oof_result,
    base_features,
    esm_features,
    seed,
):
    local_labels = np.asarray(local_labels, dtype=int)
    veto_target = 1 - local_labels
    target_counts = np.bincount(veto_target, minlength=2)
    if target_counts.min() < 2:
        return None, [], "veto_target_class_count_below_2"

    prepared = baseline.prepare_veto_feature_splits(
        outer_train,
        fusion_oof_result.splits,
        base_oof,
        esm_oof,
        fusion_oof_result.probabilities,
        base_features,
        esm_features,
        seed,
    )
    fit_candidate_masks = []
    for split in prepared:
        fit_local = split["fit_local"]
        fit_candidate_masks.append(
            baseline.original_override_candidates(
                base_oof[fit_local],
                fusion_oof_result.probabilities[fit_local],
            )
        )
    inner_fit_candidate_count = int(
        sum(int(mask.sum()) for mask in fit_candidate_masks)
    )
    original_breakdown = baseline.change_breakdown(
        local_labels,
        base_oof,
        fusion_oof_result.probabilities,
    )

    rows = []
    for c_value in baseline.C_GRID:
        for positive_weight in baseline.POSITIVE_PROTECTION_GRID:
            for negative_candidate_weight in (
                NEGATIVE_CANDIDATE_WEIGHT_GRID
            ):
                for positive_candidate_weight in (
                    POSITIVE_CANDIDATE_WEIGHT_GRID
                ):
                    veto_oof = np.empty(
                        len(local_labels),
                        dtype=np.float64,
                    )
                    for inner_fold, (
                        split,
                        fit_candidates,
                    ) in enumerate(
                        zip(prepared, fit_candidate_masks),
                        start=1,
                    ):
                        feature_scaler = StandardScaler()
                        x_fit = feature_scaler.fit_transform(
                            split["x_fit"]
                        )
                        x_val = feature_scaler.transform(
                            split["x_val"]
                        )
                        model = LogisticRegression(
                            C=c_value,
                            solver="liblinear",
                            class_weight={
                                0: positive_weight,
                                1: 1.0,
                            },
                            random_state=seed + inner_fold,
                            max_iter=2000,
                        )
                        fit_local = split["fit_local"]
                        sample_weight = (
                            build_candidate_sample_weights(
                                local_labels[fit_local],
                                fit_candidates,
                                negative_candidate_weight,
                                positive_candidate_weight,
                            )
                        )
                        model.fit(
                            x_fit,
                            veto_target[fit_local],
                            sample_weight=sample_weight,
                        )
                        veto_oof[split["val_local"]] = (
                            model.predict_proba(x_val)[:, 1]
                        )

                    final_probability, _, _ = baseline.apply_veto(
                        base_oof,
                        fusion_oof_result.probabilities,
                        veto_oof,
                    )
                    final_breakdown = baseline.change_breakdown(
                        local_labels,
                        base_oof,
                        final_probability,
                    )
                    original_negative_harmed = original_breakdown[
                        "negative_harmed"
                    ]
                    original_positive_corrected = original_breakdown[
                        "positive_corrected"
                    ]
                    remaining_harm_rate = (
                        final_breakdown["negative_harmed"]
                        / original_negative_harmed
                        if original_negative_harmed
                        else 0.0
                    )
                    positive_retention = (
                        final_breakdown["positive_corrected"]
                        / original_positive_corrected
                        if original_positive_corrected
                        else 1.0
                    )
                    metrics = baseline.original.compute_binary_metrics(
                        local_labels,
                        final_probability,
                    )
                    positive_retention_ok = (
                        positive_retention
                        >= baseline.POSITIVE_RETENTION_MINIMUM
                    )
                    feasible = (
                        remaining_harm_rate
                        <= baseline.NEGATIVE_HARM_RATE_LIMIT
                        and positive_retention_ok
                    )
                    rows.append(
                        {
                            "fold": fold,
                            "c_value": float(c_value),
                            "positive_protection_weight": float(
                                positive_weight
                            ),
                            "negative_candidate_weight": float(
                                negative_candidate_weight
                            ),
                            "positive_candidate_weight": float(
                                positive_candidate_weight
                            ),
                            "inner_fit_candidate_count": (
                                inner_fit_candidate_count
                            ),
                            "MCC": float(metrics["MCC"]),
                            "positive_corrected": final_breakdown[
                                "positive_corrected"
                            ],
                            "negative_harmed": final_breakdown[
                                "negative_harmed"
                            ],
                            "remaining_negative_harm_rate": float(
                                remaining_harm_rate
                            ),
                            "positive_recovery_retention": float(
                                positive_retention
                            ),
                            "positive_retention_ok": bool(
                                positive_retention_ok
                            ),
                            "feasible": bool(feasible),
                        }
                    )

    selected = max(rows, key=selection_key)
    SELECTED_NEGATIVE_CANDIDATE_WEIGHTS[int(fold)] = float(
        selected["negative_candidate_weight"]
    )
    SELECTED_POSITIVE_CANDIDATE_WEIGHTS[int(fold)] = float(
        selected["positive_candidate_weight"]
    )
    return selected, rows, None


def fit_final_veto(
    selected,
    outer_train,
    outer_test,
    local_labels,
    base_oof,
    esm_oof,
    fusion_oof,
    base_test,
    esm_test,
    fusion_test,
    base_features,
    esm_features,
    seed,
):
    local_labels = np.asarray(local_labels, dtype=int)
    context = baseline.fit_veto_context(
        base_features,
        esm_features,
        outer_train,
        seed,
    )
    x_train = baseline.assemble_veto_features(
        outer_train,
        base_oof,
        esm_oof,
        fusion_oof,
        base_features,
        esm_features,
        context,
    )
    x_test = baseline.assemble_veto_features(
        outer_test,
        base_test,
        esm_test,
        fusion_test,
        base_features,
        esm_features,
        context,
    )
    feature_scaler = StandardScaler()
    x_train_scaled = feature_scaler.fit_transform(x_train)
    model = LogisticRegression(
        C=selected["c_value"],
        solver="liblinear",
        class_weight={
            0: selected["positive_protection_weight"],
            1: 1.0,
        },
        random_state=seed,
        max_iter=2000,
    )
    train_candidates = baseline.original_override_candidates(
        base_oof,
        fusion_oof,
    )
    sample_weight = build_candidate_sample_weights(
        local_labels,
        train_candidates,
        selected["negative_candidate_weight"],
        selected["positive_candidate_weight"],
    )
    model.fit(
        x_train_scaled,
        1 - local_labels,
        sample_weight=sample_weight,
    )
    veto_probability = model.predict_proba(
        feature_scaler.transform(x_test)
    )[:, 1]
    return veto_probability, context, feature_scaler, model


def annotate_weighted_review_outputs(output_dir: Path, summary):
    output_dir = Path(output_dir)
    selected_negative = dict(
        SELECTED_NEGATIVE_CANDIDATE_WEIGHTS
    )
    selected_positive = dict(
        SELECTED_POSITIVE_CANDIDATE_WEIGHTS
    )

    fold_metrics_path = output_dir / "fold_metrics.csv"
    fold_metrics = pd.read_csv(fold_metrics_path)
    fold_metrics["selected_negative_candidate_weight"] = (
        fold_metrics["fold"].map(selected_negative)
    )
    fold_metrics["selected_positive_candidate_weight"] = (
        fold_metrics["fold"].map(selected_positive)
    )
    fold_metrics.to_csv(fold_metrics_path, index=False)

    selection_path = output_dir / "veto_selection.csv"
    selection = pd.read_csv(selection_path)
    required = {
        "negative_candidate_weight",
        "positive_candidate_weight",
    }
    missing = required - set(selection.columns)
    if missing:
        raise RuntimeError(
            "veto_selection.csv is missing: "
            + ", ".join(sorted(missing))
        )

    models_dir = output_dir / "models"
    for fold in fold_metrics["fold"].astype(int):
        model_path = (
            models_dir / f"fold{fold}_negative_veto.joblib"
        )
        bundle = joblib.load(model_path)
        bundle["selected_negative_candidate_weight"] = (
            selected_negative.get(int(fold))
        )
        bundle["selected_positive_candidate_weight"] = (
            selected_positive.get(int(fold))
        )
        joblib.dump(bundle, model_path)

    summary["config"].update(
        {
            "variant": "candidate_label_weighted_negative_veto",
            "negative_candidate_weight_grid": (
                NEGATIVE_CANDIDATE_WEIGHT_GRID
            ),
            "positive_candidate_weight_grid": (
                POSITIVE_CANDIDATE_WEIGHT_GRID
            ),
        }
    )
    for row in summary["fold_selection"]:
        fold = int(row["fold"])
        row["selected_negative_candidate_weight"] = (
            selected_negative.get(fold)
        )
        row["selected_positive_candidate_weight"] = (
            selected_positive.get(fold)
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
    print(
        "selected negative candidate weights:",
        selected_negative,
    )
    print(
        "selected positive candidate weights:",
        selected_positive,
    )
    return summary


def annotate_final_summary(output_dir: Path, summary):
    summary["config"].update(
        {
            "variant": (
                "candidate_label_weighted_veto_"
                "four_encoder_pca512"
            ),
            "negative_candidate_weight_grid": (
                NEGATIVE_CANDIDATE_WEIGHT_GRID
            ),
            "positive_candidate_weight_grid": (
                POSITIVE_CANDIDATE_WEIGHT_GRID
            ),
            "candidate_weight_change": (
                "split_by_true_class_on_fit_partitions_only"
            ),
        }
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
    SELECTED_NEGATIVE_CANDIDATE_WEIGHTS.clear()
    SELECTED_POSITIVE_CANDIDATE_WEIGHTS.clear()

    original_select = weighted_review.select_veto_configuration
    original_fit = weighted_review.fit_final_veto
    original_annotator = weighted_review.annotate_outputs
    original_formatter = (
        baseline.original.format_average_metrics
    )

    def format_title(title, *args, **kwargs):
        prefix = "Candidate-Weighted Negative-Veto Fusion"
        if title.startswith(prefix):
            title = (
                "Candidate-Label-Weighted Negative-Veto Fusion"
                + title[len(prefix) :]
            )
        return original_formatter(title, *args, **kwargs)

    try:
        weighted_review.select_veto_configuration = (
            select_veto_configuration
        )
        weighted_review.fit_final_veto = fit_final_veto
        weighted_review.annotate_outputs = annotate_weighted_review_outputs
        baseline.original.format_average_metrics = format_title
        summary = pca_features.run(
            output_dir,
            device_name,
            feature_dir,
        )
    finally:
        weighted_review.select_veto_configuration = original_select
        weighted_review.fit_final_veto = original_fit
        weighted_review.annotate_outputs = original_annotator
        baseline.original.format_average_metrics = (
            original_formatter
        )
    return annotate_final_summary(output_dir, summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train pca_features with separate negative-candidate "
            "and positive-candidate veto sample weights"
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
    run(args.output_dir, args.device, args.feature_dir)
