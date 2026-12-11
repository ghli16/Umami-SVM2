from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import review_pipeline as baseline


ROOT = Path(__file__).resolve().parent
CANDIDATE_WEIGHT_GRID = (1.0, 2.0, 5.0, 10.0)
SELECTED_CANDIDATE_WEIGHTS: dict[int, float] = {}


def selection_key(row):
    if row["feasible"]:
        return (
            2,
            row["MCC"],
            -row["negative_harmed"],
            row["positive_corrected"],
            -row["c_value"],
            -row["positive_protection_weight"],
            -row["candidate_weight"],
        )
    return (
        1 if row["positive_retention_ok"] else 0,
        -row["remaining_negative_harm_rate"],
        row["MCC"],
        row["positive_corrected"],
        -row["c_value"],
        -row["positive_protection_weight"],
        -row["candidate_weight"],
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
    veto_target = 1 - np.asarray(local_labels, dtype=int)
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
            for candidate_weight in CANDIDATE_WEIGHT_GRID:
                veto_oof = np.empty(len(local_labels), dtype=np.float64)
                for inner_fold, (split, fit_candidates) in enumerate(
                    zip(prepared, fit_candidate_masks), start=1
                ):
                    feature_scaler = StandardScaler()
                    x_fit = feature_scaler.fit_transform(split["x_fit"])
                    x_val = feature_scaler.transform(split["x_val"])
                    model = LogisticRegression(
                        C=c_value,
                        solver="liblinear",
                        class_weight={0: positive_weight, 1: 1.0},
                        random_state=seed + inner_fold,
                        max_iter=2000,
                    )
                    sample_weight = np.ones(
                        len(split["fit_local"]), dtype=np.float64
                    )
                    sample_weight[fit_candidates] = candidate_weight
                    model.fit(
                        x_fit,
                        veto_target[split["fit_local"]],
                        sample_weight=sample_weight,
                    )
                    veto_oof[split["val_local"]] = model.predict_proba(x_val)[:, 1]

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
                original_negative_harmed = original_breakdown["negative_harmed"]
                original_positive_corrected = original_breakdown["positive_corrected"]
                remaining_harm_rate = (
                    final_breakdown["negative_harmed"] / original_negative_harmed
                    if original_negative_harmed
                    else 0.0
                )
                positive_retention = (
                    final_breakdown["positive_corrected"] / original_positive_corrected
                    if original_positive_corrected
                    else 1.0
                )
                metrics = baseline.original.compute_binary_metrics(
                    local_labels, final_probability
                )
                positive_retention_ok = (
                    positive_retention >= baseline.POSITIVE_RETENTION_MINIMUM
                )
                feasible = (
                    remaining_harm_rate <= baseline.NEGATIVE_HARM_RATE_LIMIT
                    and positive_retention_ok
                )
                rows.append(
                    {
                        "fold": fold,
                        "c_value": float(c_value),
                        "positive_protection_weight": float(positive_weight),
                        "candidate_weight": float(candidate_weight),
                        "inner_fit_candidate_count": inner_fit_candidate_count,
                        "MCC": float(metrics["MCC"]),
                        "positive_corrected": final_breakdown["positive_corrected"],
                        "negative_harmed": final_breakdown["negative_harmed"],
                        "remaining_negative_harm_rate": float(remaining_harm_rate),
                        "positive_recovery_retention": float(positive_retention),
                        "positive_retention_ok": bool(positive_retention_ok),
                        "feasible": bool(feasible),
                    }
                )

    selected = max(rows, key=selection_key)
    SELECTED_CANDIDATE_WEIGHTS[int(fold)] = float(selected["candidate_weight"])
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
        class_weight={0: selected["positive_protection_weight"], 1: 1.0},
        random_state=seed,
        max_iter=2000,
    )
    train_candidates = baseline.original_override_candidates(base_oof, fusion_oof)
    sample_weight = np.ones(len(local_labels), dtype=np.float64)
    sample_weight[train_candidates] = selected["candidate_weight"]
    model.fit(
        x_train_scaled,
        1 - np.asarray(local_labels, dtype=int),
        sample_weight=sample_weight,
    )
    veto_probability = model.predict_proba(feature_scaler.transform(x_test))[:, 1]
    return veto_probability, context, feature_scaler, model


def annotate_outputs(output_dir: Path, summary):
    selected_weights = dict(SELECTED_CANDIDATE_WEIGHTS)

    fold_metrics_path = output_dir / "fold_metrics.csv"
    fold_metrics = pd.read_csv(fold_metrics_path)
    fold_metrics["selected_candidate_weight"] = fold_metrics["fold"].map(
        selected_weights
    )
    fold_metrics.to_csv(fold_metrics_path, index=False)

    selection_path = output_dir / "veto_selection.csv"
    selection = pd.read_csv(selection_path)
    if "candidate_weight" not in selection.columns:
        raise RuntimeError("veto_selection.csv is missing candidate_weight")

    models_dir = output_dir / "models"
    for fold in fold_metrics["fold"].astype(int):
        model_path = models_dir / f"fold{fold}_negative_veto.joblib"
        bundle = joblib.load(model_path)
        bundle["selected_candidate_weight"] = selected_weights.get(int(fold))
        joblib.dump(bundle, model_path)

    summary["config"].update(
        {
            "variant": "candidate_weighted_all_sample_negative_veto",
            "candidate_weight_grid": CANDIDATE_WEIGHT_GRID,
        }
    )
    for row in summary["fold_selection"]:
        row["selected_candidate_weight"] = selected_weights.get(int(row["fold"]))
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=baseline.json_default)

    print("selected candidate weights:", selected_weights)
    return summary


def run(output_dir: Path, device_name="auto", feature_dir: Path | None = None):
    if baseline.THRESHOLD != 0.5:
        raise RuntimeError(
            f"Candidate-weighted veto requires threshold 0.5, got {baseline.THRESHOLD}"
        )

    SELECTED_CANDIDATE_WEIGHTS.clear()
    original_select = baseline.select_veto_configuration
    original_fit = baseline.fit_final_veto
    original_formatter = baseline.original.format_average_metrics

    def format_candidate_title(title, *args, **kwargs):
        if title == "Negative-Veto Fusion":
            title = "Candidate-Weighted Negative-Veto Fusion"
        return original_formatter(title, *args, **kwargs)

    baseline.select_veto_configuration = select_veto_configuration
    baseline.fit_final_veto = fit_final_veto
    baseline.original.format_average_metrics = format_candidate_title
    try:
        summary = baseline.run(output_dir, device_name, feature_dir)
    finally:
        baseline.select_veto_configuration = original_select
        baseline.fit_final_veto = original_fit
        baseline.original.format_average_metrics = original_formatter

    return annotate_outputs(output_dir, summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the candidate-weighted all-sample negative veto"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "candidate_weighted_veto_results",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.output_dir, args.device, args.feature_dir)
