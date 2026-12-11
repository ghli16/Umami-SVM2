from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import fusion_training as original


ROOT = Path(__file__).resolve().parent
SEED = 42
INNER_FOLDS = 4
THRESHOLD = 0.5
BASE_PCA_COMPONENTS = 8
ESM_PCA_COMPONENTS = 16
C_GRID = (0.01, 0.1, 1.0, 10.0)
POSITIVE_PROTECTION_GRID = (1.0, 1.5, 2.0, 3.0, 4.0)
NEGATIVE_HARM_RATE_LIMIT = 0.30
POSITIVE_RETENTION_MINIMUM = 0.70

VETO_FEATURE_NAMES = (
    "base_logit",
    "esm_logit",
    "fusion_logit",
    "base_probability",
    "esm_probability",
    "fusion_probability",
    "esm_minus_base",
    "absolute_esm_minus_base",
    "fusion_minus_base",
    "absolute_fusion_minus_base",
    "view_disagreement",
    *tuple(f"physchem_{index}" for index in range(30)),
    *tuple(f"base_pca_{index}" for index in range(BASE_PCA_COMPONENTS)),
    *tuple(f"esm_pca_{index}" for index in range(ESM_PCA_COMPONENTS)),
)

sys.modules.setdefault("train_negative_veto", sys.modules[__name__])


@dataclass(frozen=True)
class VetoContext:
    base_scaler: StandardScaler
    base_pca: PCA
    esm_scaler: StandardScaler
    esm_pca: PCA


VetoContext.__module__ = "train_negative_veto"


@dataclass(frozen=True)
class FusionOofResult:
    probabilities: np.ndarray
    splits: tuple


def sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))


def probability_logit(probability):
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(probability / (1.0 - probability))


def original_config():
    return {
        "seed": SEED,
        "inner_folds": INNER_FOLDS,
        "epochs": 100,
        "patience": 10,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "weight_decay": 1e-3,
        "threshold": THRESHOLD,
    }


def load_inputs(feature_dir: Path | None):
    processed_path, base_path, esm_path = original.resolve_input_paths(feature_dir)
    for path in (processed_path, base_path, esm_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required offline input is missing: {path}")
    processed = pd.read_csv(processed_path, sep="\t")
    sequences = processed["Sequence"].astype(str).to_numpy()
    labels = processed["Label"].to_numpy(dtype=np.int64)
    base_features = np.load(base_path)
    esm_features = np.load(esm_path)
    if len(labels) != len(base_features) or len(labels) != len(esm_features):
        raise ValueError("feature rows do not match dataset rows")
    if base_features.shape[1] < 30:
        raise ValueError("no-ESM feature matrix must contain 30 physicochemical columns")
    if not np.isfinite(base_features).all() or not np.isfinite(esm_features).all():
        raise ValueError("offline feature arrays contain non-finite values")
    return sequences, labels, base_features, esm_features


def resolve_device(device_name: str):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def build_veto_splits(labels, outer_fold):
    splitter = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + outer_fold * 100,
    )
    return tuple(splitter.split(np.zeros(len(labels)), labels))


def crossfit_original_fusion(base_oof, esm_oof, labels, outer_fold, device):
    config = original_config()
    probabilities = np.empty(len(labels), dtype=np.float64)
    splits = build_veto_splits(labels, outer_fold)
    for inner_fold, (fit_local, val_local) in enumerate(splits, start=1):
        heldout, _, _, _, _, _ = original.train_conflict_fold(
            base_oof[fit_local],
            esm_oof[fit_local],
            labels[fit_local].astype(np.float32),
            base_oof[val_local],
            esm_oof[val_local],
            100 + outer_fold * 10 + inner_fold,
            SEED,
            config["epochs"],
            config["patience"],
            config["batch_size"],
            config["learning_rate"],
            config["weight_decay"],
            device,
        )
        probabilities[val_local] = heldout
    return FusionOofResult(probabilities=probabilities, splits=splits)


def fit_veto_context(base_features, esm_features, reference_global, seed):
    reference_global = np.asarray(reference_global, dtype=int)
    base_scaler = StandardScaler()
    base_scaled = base_scaler.fit_transform(base_features[reference_global])
    base_pca = PCA(
        n_components=BASE_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=seed,
    ).fit(base_scaled)
    esm_scaler = StandardScaler()
    esm_scaled = esm_scaler.fit_transform(esm_features[reference_global])
    esm_pca = PCA(
        n_components=ESM_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=seed + 1,
    ).fit(esm_scaled)
    return VetoContext(base_scaler, base_pca, esm_scaler, esm_pca)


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
    base_logits = np.asarray(base_logits, dtype=np.float64)
    esm_logits = np.asarray(esm_logits, dtype=np.float64)
    fusion_probability = np.asarray(fusion_probability, dtype=np.float64)
    base_probability = sigmoid(base_logits)
    esm_probability = sigmoid(esm_logits)
    fusion_logits = probability_logit(fusion_probability)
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
            ((base_logits >= 0.0) != (esm_logits >= 0.0)).astype(float),
        ]
    )
    base_coordinates = context.base_pca.transform(
        context.base_scaler.transform(base_features[indices])
    )
    esm_coordinates = context.esm_pca.transform(
        context.esm_scaler.transform(esm_features[indices])
    )
    matrix = np.column_stack(
        [
            evidence,
            base_features[indices, :30],
            base_coordinates,
            esm_coordinates,
        ]
    ).astype(np.float64)
    if matrix.shape[1] != len(VETO_FEATURE_NAMES):
        raise ValueError(
            f"veto feature width {matrix.shape[1]} != {len(VETO_FEATURE_NAMES)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("veto feature matrix contains non-finite values")
    return matrix


def prepare_veto_feature_splits(
    outer_train,
    splits,
    base_oof,
    esm_oof,
    fusion_oof,
    base_features,
    esm_features,
    seed,
):
    prepared = []
    outer_train = np.asarray(outer_train, dtype=int)
    for inner_fold, (fit_local, val_local) in enumerate(splits, start=1):
        context = fit_veto_context(
            base_features,
            esm_features,
            outer_train[fit_local],
            seed + inner_fold * 10,
        )
        x_fit = assemble_veto_features(
            outer_train[fit_local],
            base_oof[fit_local],
            esm_oof[fit_local],
            fusion_oof[fit_local],
            base_features,
            esm_features,
            context,
        )
        x_val = assemble_veto_features(
            outer_train[val_local],
            base_oof[val_local],
            esm_oof[val_local],
            fusion_oof[val_local],
            base_features,
            esm_features,
            context,
        )
        prepared.append(
            {
                "fit_local": np.asarray(fit_local, dtype=int),
                "val_local": np.asarray(val_local, dtype=int),
                "x_fit": x_fit,
                "x_val": x_val,
            }
        )
    return prepared


def original_override_candidates(base_logits, fusion_probability):
    return (np.asarray(base_logits) < 0.0) & (
        np.asarray(fusion_probability) >= THRESHOLD
    )


def apply_veto(base_logits, fusion_probability, veto_probability):
    base_logits = np.asarray(base_logits, dtype=np.float64)
    final = np.asarray(fusion_probability, dtype=np.float64).copy()
    candidates = original_override_candidates(base_logits, fusion_probability)
    blocked = candidates & (np.asarray(veto_probability) >= THRESHOLD)
    final[blocked] = sigmoid(base_logits[blocked])
    return final, candidates, blocked


def change_breakdown(labels, base_logits, probabilities):
    labels = np.asarray(labels, dtype=int)
    base_prediction = (np.asarray(base_logits) >= 0.0).astype(int)
    prediction = (np.asarray(probabilities) >= THRESHOLD).astype(int)
    return {
        "positive_corrected": int(
            np.sum((labels == 1) & (base_prediction == 0) & (prediction == 1))
        ),
        "positive_harmed": int(
            np.sum((labels == 1) & (base_prediction == 1) & (prediction == 0))
        ),
        "negative_corrected": int(
            np.sum((labels == 0) & (base_prediction == 1) & (prediction == 0))
        ),
        "negative_harmed": int(
            np.sum((labels == 0) & (base_prediction == 0) & (prediction == 1))
        ),
    }


def selection_key(row):
    if row["feasible"]:
        return (
            2,
            row["MCC"],
            -row["negative_harmed"],
            row["positive_corrected"],
            -row["c_value"],
            -row["positive_protection_weight"],
        )
    return (
        1 if row["positive_retention_ok"] else 0,
        -row["remaining_negative_harm_rate"],
        row["MCC"],
        row["positive_corrected"],
        -row["c_value"],
        -row["positive_protection_weight"],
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
    prepared = prepare_veto_feature_splits(
        outer_train,
        fusion_oof_result.splits,
        base_oof,
        esm_oof,
        fusion_oof_result.probabilities,
        base_features,
        esm_features,
        seed,
    )
    original_breakdown = change_breakdown(
        local_labels, base_oof, fusion_oof_result.probabilities
    )
    rows = []
    for c_value in C_GRID:
        for positive_weight in POSITIVE_PROTECTION_GRID:
            veto_oof = np.empty(len(local_labels), dtype=np.float64)
            for inner_fold, split in enumerate(prepared, start=1):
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
                model.fit(x_fit, veto_target[split["fit_local"]])
                veto_oof[split["val_local"]] = model.predict_proba(x_val)[:, 1]
            final_probability, _, _ = apply_veto(
                base_oof, fusion_oof_result.probabilities, veto_oof
            )
            final_breakdown = change_breakdown(
                local_labels, base_oof, final_probability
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
            metrics = original.compute_binary_metrics(local_labels, final_probability)
            positive_retention_ok = positive_retention >= POSITIVE_RETENTION_MINIMUM
            feasible = (
                remaining_harm_rate <= NEGATIVE_HARM_RATE_LIMIT
                and positive_retention_ok
            )
            rows.append(
                {
                    "fold": fold,
                    "c_value": float(c_value),
                    "positive_protection_weight": float(positive_weight),
                    "MCC": float(metrics["MCC"]),
                    "positive_corrected": final_breakdown["positive_corrected"],
                    "negative_harmed": final_breakdown["negative_harmed"],
                    "remaining_negative_harm_rate": float(remaining_harm_rate),
                    "positive_recovery_retention": float(positive_retention),
                    "positive_retention_ok": bool(positive_retention_ok),
                    "feasible": bool(feasible),
                }
            )
    return max(rows, key=selection_key), rows, None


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
    context = fit_veto_context(
        base_features, esm_features, outer_train, seed
    )
    x_train = assemble_veto_features(
        outer_train,
        base_oof,
        esm_oof,
        fusion_oof,
        base_features,
        esm_features,
        context,
    )
    x_test = assemble_veto_features(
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
    model.fit(x_train_scaled, 1 - np.asarray(local_labels, dtype=int))
    veto_probability = model.predict_proba(feature_scaler.transform(x_test))[:, 1]
    return veto_probability, context, feature_scaler, model


def build_diagnostics(
    sample_indices,
    sequences,
    labels,
    folds,
    base_logits,
    esm_logits,
    original_probability,
    veto_probability,
    final_probability,
):
    base_probability = sigmoid(base_logits)
    esm_probability = sigmoid(esm_logits)
    base_prediction = (base_probability >= THRESHOLD).astype(int)
    esm_prediction = (esm_probability >= THRESHOLD).astype(int)
    original_prediction = (original_probability >= THRESHOLD).astype(int)
    final_prediction = (final_probability >= THRESHOLD).astype(int)
    candidates = original_override_candidates(base_logits, original_probability)
    blocked = candidates & (veto_probability >= THRESHOLD)
    labels = np.asarray(labels, dtype=int)
    original_wrong = original_prediction != labels
    final_wrong = final_prediction != labels
    base_wrong = base_prediction != labels
    return pd.DataFrame(
        {
            "sample_index": sample_indices,
            "sequence": sequences,
            "label": labels,
            "fold": folds,
            "base_logit": base_logits,
            "base_probability": base_probability,
            "esm_logit": esm_logits,
            "esm_probability": esm_probability,
            "original_fusion_probability": original_probability,
            "original_fusion_prediction": original_prediction,
            "override_candidate": candidates.astype(int),
            "veto_probability": veto_probability,
            "veto_blocked": blocked.astype(int),
            "final_probability": final_probability,
            "base_prediction": base_prediction,
            "esm_prediction": esm_prediction,
            "prediction": final_prediction,
            "original_was_corrected": (base_wrong & ~original_wrong).astype(int),
            "original_was_harmed": (~base_wrong & original_wrong).astype(int),
            "final_was_corrected": (base_wrong & ~final_wrong).astype(int),
            "final_was_harmed": (~base_wrong & final_wrong).astype(int),
            "negative_restored_by_veto": (
                (labels == 0) & original_wrong & ~final_wrong & blocked
            ).astype(int),
            "positive_recovery_revoked": (
                (labels == 1)
                & (base_prediction == 0)
                & (original_prediction == 1)
                & (final_prediction == 0)
            ).astype(int),
        }
    )


def pooled_breakdown(diagnostics, prefix):
    corrected = diagnostics[f"{prefix}_was_corrected"].astype(bool)
    harmed = diagnostics[f"{prefix}_was_harmed"].astype(bool)
    positive = diagnostics["label"] == 1
    negative = diagnostics["label"] == 0
    return {
        "corrected": int(corrected.sum()),
        "harmed": int(harmed.sum()),
        "net_improvement": int(corrected.sum() - harmed.sum()),
        "positive_corrected": int((corrected & positive).sum()),
        "positive_harmed": int((harmed & positive).sum()),
        "negative_corrected": int((corrected & negative).sum()),
        "negative_harmed": int((harmed & negative).sum()),
    }


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run(output_dir: Path, device_name="auto", feature_dir: Path | None = None):
    config = original_config()
    device = resolve_device(device_name)
    config["device"] = str(device)
    config.update(
        {
            "base_pca_components": BASE_PCA_COMPONENTS,
            "esm_pca_components": ESM_PCA_COMPONENTS,
            "negative_harm_rate_limit": NEGATIVE_HARM_RATE_LIMIT,
            "positive_retention_minimum": POSITIVE_RETENTION_MINIMUM,
            "c_grid": C_GRID,
            "positive_protection_grid": POSITIVE_PROTECTION_GRID,
            "veto_feature_count": len(VETO_FEATURE_NAMES),
        }
    )
    sequences, labels, base_features, esm_features = load_inputs(feature_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)

    fold_metrics = []
    base_fold_metrics = []
    esm_fold_metrics = []
    original_fold_metrics = []
    selection_rows = []
    diagnostics_parts = []
    original_histories = []

    for fold, (outer_train, outer_test) in enumerate(
        original.build_outer_folds(labels), start=1
    ):
        print(f"fold={fold} preparing branch OOF and nested original fusion")
        base_oof, esm_oof = original.compute_paired_inner_oof_logits(
            base_features,
            esm_features,
            labels,
            outer_train,
            config["inner_folds"],
            config["seed"] + fold * 100,
        )
        base_test = original.score_no_esm_view(
            base_features, labels, outer_train, outer_test, config["seed"] + fold
        )
        esm_test = original.score_esm_view(
            esm_features, labels, outer_train, outer_test, config["seed"] + fold
        )
        local_labels = labels[outer_train]
        fusion_oof_result = crossfit_original_fusion(
            base_oof, esm_oof, local_labels, fold, device
        )
        (
            original_test_probability,
            _,
            _,
            history,
            original_info,
            original_state,
        ) = original.train_conflict_fold(
            base_oof,
            esm_oof,
            local_labels.astype(np.float32),
            base_test,
            esm_test,
            fold,
            config["seed"],
            config["epochs"],
            config["patience"],
            config["batch_size"],
            config["learning_rate"],
            config["weight_decay"],
            device,
        )
        torch.save(original_state, models_dir / f"fold{fold}_original_conflict_net.pt")
        original_histories.extend(history)

        selected, rows, fallback_reason = select_veto_configuration(
            fold,
            outer_train,
            local_labels,
            base_oof,
            esm_oof,
            fusion_oof_result,
            base_features,
            esm_features,
            config["seed"] + fold * 100,
        )
        selection_rows.extend(rows)
        if selected is None:
            veto_test_probability = np.zeros(len(outer_test), dtype=np.float64)
            final_probability = np.asarray(original_test_probability, dtype=np.float64).copy()
            candidates = original_override_candidates(base_test, original_test_probability)
            blocked = np.zeros(len(outer_test), dtype=bool)
            veto_bundle = {
                "fold": fold,
                "fallback": True,
                "fallback_reason": fallback_reason,
                "threshold": THRESHOLD,
            }
        else:
            (
                veto_test_probability,
                veto_context,
                veto_scaler,
                veto_model,
            ) = fit_final_veto(
                selected,
                outer_train,
                outer_test,
                local_labels,
                base_oof,
                esm_oof,
                fusion_oof_result.probabilities,
                base_test,
                esm_test,
                original_test_probability,
                base_features,
                esm_features,
                config["seed"] + fold * 100,
            )
            final_probability, candidates, blocked = apply_veto(
                base_test, original_test_probability, veto_test_probability
            )
            veto_bundle = {
                "fold": fold,
                "fallback": False,
                "threshold": THRESHOLD,
                "candidate_rule": "base_logit < 0 and original_fusion_probability >= 0.5",
                "feature_names": VETO_FEATURE_NAMES,
                "selected_c": selected["c_value"],
                "selected_positive_protection_weight": selected[
                    "positive_protection_weight"
                ],
                "selection_feasible": selected["feasible"],
                "context": veto_context,
                "feature_scaler": veto_scaler,
                "model": veto_model,
            }
        joblib.dump(veto_bundle, models_dir / f"fold{fold}_negative_veto.joblib")

        fold_labels = labels[outer_test]
        base_probability = sigmoid(base_test)
        esm_probability = sigmoid(esm_test)
        base_metrics = original.compute_binary_metrics(fold_labels, base_probability)
        esm_metrics = original.compute_binary_metrics(fold_labels, esm_probability)
        original_metrics = original.compute_binary_metrics(
            fold_labels, original_test_probability
        )
        final_metrics = original.compute_binary_metrics(fold_labels, final_probability)
        original_changes = change_breakdown(
            fold_labels, base_test, original_test_probability
        )
        final_changes = change_breakdown(fold_labels, base_test, final_probability)
        restored = int(
            np.sum(
                (fold_labels == 0)
                & ((np.asarray(original_test_probability) >= THRESHOLD))
                & (np.asarray(final_probability) < THRESHOLD)
                & candidates
            )
        )
        revoked = int(
            np.sum(
                (fold_labels == 1)
                & (np.asarray(base_test) < 0.0)
                & (np.asarray(original_test_probability) >= THRESHOLD)
                & (np.asarray(final_probability) < THRESHOLD)
            )
        )
        fold_record = {
            **final_metrics,
            "fold": fold,
            "base_ACC": base_metrics["ACC"],
            "base_AUC": base_metrics["AUC"],
            "esm_ACC": esm_metrics["ACC"],
            "esm_AUC": esm_metrics["AUC"],
            "original_ACC": original_metrics["ACC"],
            "original_AUC": original_metrics["AUC"],
            "original_positive_corrected": original_changes["positive_corrected"],
            "original_negative_harmed": original_changes["negative_harmed"],
            "final_positive_corrected": final_changes["positive_corrected"],
            "final_negative_harmed": final_changes["negative_harmed"],
            "negative_restored_by_veto": restored,
            "positive_recovery_revoked": revoked,
            "candidate_count": int(candidates.sum()),
            "blocked_count": int(blocked.sum()),
            "selected_c": None if selected is None else selected["c_value"],
            "selected_positive_protection_weight": None
            if selected is None
            else selected["positive_protection_weight"],
            "selection_feasible": False if selected is None else selected["feasible"],
            "fallback_reason": fallback_reason,
            "original_best_epoch": original_info["best_epoch"],
        }
        fold_metrics.append(fold_record)
        base_fold_metrics.append(base_metrics)
        esm_fold_metrics.append(esm_metrics)
        original_fold_metrics.append(original_metrics)
        diagnostics_parts.append(
            build_diagnostics(
                outer_test,
                sequences[outer_test],
                fold_labels,
                np.full(len(outer_test), fold, dtype=int),
                base_test,
                esm_test,
                np.asarray(original_test_probability),
                veto_test_probability,
                np.asarray(final_probability),
            )
        )
        selected_text = (
            "fallback"
            if selected is None
            else f"C={selected['c_value']:.2g} "
            f"wpos={selected['positive_protection_weight']:.2g} "
            f"feasible={selected['feasible']}"
        )
        print(
            f"fold={fold} ACC={final_metrics['ACC']:.4f} "
            f"AUC={final_metrics['AUC']:.4f} "
            f"originalACC={original_metrics['ACC']:.4f} "
            f"originalAUC={original_metrics['AUC']:.4f} "
            f"restored={restored} revoked={revoked} {selected_text}"
        )

    diagnostics = (
        pd.concat(diagnostics_parts, ignore_index=True)
        .sort_values("sample_index")
        .reset_index(drop=True)
    )
    pooled_labels = diagnostics["label"].to_numpy(dtype=int)
    base_pooled = original.compute_binary_metrics(
        pooled_labels, diagnostics["base_probability"].to_numpy(dtype=float)
    )
    esm_pooled = original.compute_binary_metrics(
        pooled_labels, diagnostics["esm_probability"].to_numpy(dtype=float)
    )
    original_pooled = original.compute_binary_metrics(
        pooled_labels,
        diagnostics["original_fusion_probability"].to_numpy(dtype=float),
    )
    final_pooled = original.compute_binary_metrics(
        pooled_labels, diagnostics["final_probability"].to_numpy(dtype=float)
    )
    original_breakdown = pooled_breakdown(diagnostics, "original")
    final_breakdown = pooled_breakdown(diagnostics, "final")
    restored_total = int(diagnostics["negative_restored_by_veto"].sum())
    revoked_total = int(diagnostics["positive_recovery_revoked"].sum())
    veto_auc = float(
        roc_auc_score(1 - pooled_labels, diagnostics["veto_probability"].to_numpy())
    )

    diagnostics.to_csv(output_dir / "oof_diagnostics.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(
        output_dir / "veto_selection.csv", index=False
    )
    pd.DataFrame([base_pooled]).to_csv(
        output_dir / "base_pooled_metrics.csv", index=False
    )
    pd.DataFrame([esm_pooled]).to_csv(
        output_dir / "esm_pooled_metrics.csv", index=False
    )
    pd.DataFrame([original_pooled]).to_csv(
        output_dir / "original_fusion_pooled_metrics.csv", index=False
    )
    pd.DataFrame([final_pooled]).to_csv(
        output_dir / "pooled_metrics.csv", index=False
    )
    pd.DataFrame(original_histories).to_csv(
        output_dir / "original_fusion_history.csv", index=False
    )

    summary = {
        "config": config,
        "base_pooled_metrics": base_pooled,
        "esm_pooled_metrics": esm_pooled,
        "original_fusion_pooled_metrics": original_pooled,
        "pooled_metrics": final_pooled,
        "original_fusion_changes": original_breakdown,
        "negative_veto_changes": final_breakdown,
        "negative_restored_by_veto": restored_total,
        "positive_recovery_revoked": revoked_total,
        "veto_negative_class_auc": veto_auc,
        "negative_harmed_target": 15,
        "negative_harmed_target_met": final_breakdown["negative_harmed"] <= 15,
        "fold_selection": [
            {
                "fold": row["fold"],
                "selected_c": row["selected_c"],
                "selected_positive_protection_weight": row[
                    "selected_positive_protection_weight"
                ],
                "selection_feasible": row["selection_feasible"],
                "fallback_reason": row["fallback_reason"],
            }
            for row in fold_metrics
        ],
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=json_default)

    print()
    print(original.format_average_metrics("Base Branch (Without ESM2)", base_fold_metrics))
    print()
    print(original.format_average_metrics("ESM2 Branch", esm_fold_metrics))
    print()
    print(original.format_average_metrics("Original Fusion", original_fold_metrics))
    print()
    print(original.format_average_metrics("Negative-Veto Fusion", fold_metrics))
    print()
    print("Original Fusion changes relative to Base:", original_breakdown)
    print("Negative-Veto changes relative to Base:", final_breakdown)
    print(
        f"veto restored negatives={restored_total} "
        f"revoked positive recoveries={revoked_total}"
    )
    print(f"veto negative-class AUC={veto_auc:.4f}")
    print(
        f"negative_harmed <= 15: "
        f"{'PASS' if final_breakdown['negative_harmed'] <= 15 else 'FAIL'}"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the strictly nested all-sample negative veto"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "negative_veto_results"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.output_dir, args.device, args.feature_dir)
