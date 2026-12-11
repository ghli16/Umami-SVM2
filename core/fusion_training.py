from __future__ import annotations

import argparse
import copy
import json
import random
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_selection import f_classif
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TPR": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "TNR": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "PRE": float(precision_score(labels, predictions, zero_division=0)),
        "ACC": float(accuracy_score(labels, predictions)),
        "AP": float(average_precision_score(labels, probabilities)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, predictions)),
        "AUC": float(roc_auc_score(labels, probabilities)),
    }


AVERAGE_METRIC_FIELDS = (
    ("ACCURACY", "ACC"),
    ("AUC", "AUC"),
    ("F1", "F1"),
    ("RECALL", "TPR"),
    ("PRECISION", "PRE"),
    ("MCC", "MCC"),
    ("SN", "TPR"),
    ("SP", "TNR"),
)


def format_average_metrics(title: str, fold_metrics: list[dict]) -> str:
    lines = [
        f"==================== Average Metrics Across {len(fold_metrics)} Folds: "
        f"{title} ===================="
    ]
    for label, key in AVERAGE_METRIC_FIELDS:
        values = np.asarray([metrics[key] for metrics in fold_metrics], dtype=np.float64)
        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=1))
        lines.append(f"{label:>14}: {mean:.4f} +/- {standard_deviation:.4f}")
    return "\n".join(lines)


def select_feature_columns(features: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or k >= features.shape[1]:
        return np.arange(features.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        scores, _ = f_classif(features, labels)
    scores = np.nan_to_num(
        np.asarray(scores, dtype=np.float64),
        nan=-np.inf,
        posinf=np.finfo(np.float64).max,
        neginf=-np.inf,
    )
    return np.lexsort((np.arange(features.shape[1]), -scores))[:k]


def build_outer_folds(labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    all_test = []
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros(len(labels)), labels),
        start=1,
    ):
        if np.intersect1d(train_indices, test_indices).size:
            raise ValueError(f"fold {fold} train/test overlap")
        if len(train_indices) + len(test_indices) != len(labels):
            raise ValueError(f"fold {fold} does not cover all samples")
        folds.append((train_indices, test_indices))
        all_test.append(test_indices)
    combined = np.concatenate(all_test)
    unique, counts = np.unique(combined, return_counts=True)
    if len(unique) != len(labels) or not np.all(counts == 1):
        raise ValueError("test folds must contain every sample exactly once")
    return folds


def build_conflict_features(base_logits: torch.Tensor, esm_logits: torch.Tensor) -> torch.Tensor:
    base_probabilities = torch.sigmoid(base_logits)
    uncertainty = 4.0 * base_probabilities * (1.0 - base_probabilities)
    difference = esm_logits - base_logits
    return torch.stack(
        [
            base_logits,
            esm_logits,
            difference,
            torch.abs(difference),
            uncertainty,
            base_logits * esm_logits,
        ],
        dim=-1,
    )


def negative_uncertainty_gate(base_logits: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    probabilities = torch.sigmoid(base_logits)
    uncertainty = 4.0 * probabilities * (1.0 - probabilities)
    negative_side = torch.sigmoid(-base_logits / max(float(temperature), 1e-6))
    return (2.0 * uncertainty * negative_side).clamp(min=0.0, max=1.0)


class CrossViewConflictNet(nn.Module):
    def __init__(
        self,
        hidden_size: int = 8,
        dropout: float = 0.2,
        correction_scale: float = 1.0,
        gate_temperature: float = 0.5,
    ):
        super().__init__()
        self.correction_scale = float(correction_scale)
        self.gate_temperature = float(gate_temperature)
        self.correction_head = nn.Sequential(
            nn.Linear(6, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )
        nn.init.zeros_(self.correction_head[-1].weight)
        nn.init.zeros_(self.correction_head[-1].bias)

    def forward(
        self,
        base_logits: torch.Tensor,
        esm_logits: torch.Tensor,
        return_aux: bool = False,
    ):
        conflict_features = build_conflict_features(base_logits, esm_logits)
        correction = torch.tanh(self.correction_head(conflict_features).squeeze(-1))
        gate = negative_uncertainty_gate(base_logits, self.gate_temperature)
        final_logit = base_logits + self.correction_scale * gate * correction
        probability = torch.sigmoid(final_logit)
        if return_aux:
            return probability, {
                "final_logit": final_logit,
                "correction": correction,
                "gate": gate,
                "conflict_features": conflict_features,
            }
        return probability


def fit_view_svm_scores(
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    seed: int,
    c_value: float,
    select_k: int = 0,
) -> np.ndarray:
    columns = select_feature_columns(features[train_indices], labels[train_indices], select_k)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_indices][:, columns])
    x_test = scaler.transform(features[test_indices][:, columns])
    model = SVC(kernel="rbf", C=c_value, gamma="scale", random_state=seed)
    model.fit(x_train, labels[train_indices])
    return model.decision_function(x_test).astype(np.float32)


def score_no_esm_view(features, labels, train_indices, test_indices, seed):
    return fit_view_svm_scores(features, labels, train_indices, test_indices, seed, c_value=2.0)


def score_esm_view(features, labels, train_indices, test_indices, seed):
    return fit_view_svm_scores(
        features,
        labels,
        train_indices,
        test_indices,
        seed,
        c_value=5.0,
        select_k=1024,
    )


def compute_paired_inner_oof_logits(
    base_features: np.ndarray,
    esm_features: np.ndarray,
    labels: np.ndarray,
    outer_train_indices: np.ndarray,
    inner_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    outer_train_indices = np.asarray(outer_train_indices, dtype=int)
    local_labels = labels[outer_train_indices]
    base_oof = np.empty(len(outer_train_indices), dtype=np.float32)
    esm_oof = np.empty(len(outer_train_indices), dtype=np.float32)
    splitter = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    for inner_fold, (fit_local, val_local) in enumerate(
        splitter.split(np.zeros(len(local_labels)), local_labels), start=1
    ):
        fit_global = outer_train_indices[fit_local]
        val_global = outer_train_indices[val_local]
        fold_seed = seed + inner_fold
        base_oof[val_local] = score_no_esm_view(
            base_features, labels, fit_global, val_global, fold_seed
        )
        esm_oof[val_local] = score_esm_view(
            esm_features, labels, fit_global, val_global, fold_seed
        )
    return base_oof, esm_oof


def make_loader(base_logits, esm_logits, labels, indices, batch_size, shuffle):
    dataset = TensorDataset(
        torch.tensor(base_logits[indices], dtype=torch.float32),
        torch.tensor(esm_logits[indices], dtype=torch.float32),
        torch.tensor(labels[indices], dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_model(model, loader, device):
    model.eval()
    losses, probabilities, corrections, gates = [], [], [], []
    with torch.no_grad():
        for base, esm, labels in loader:
            base, esm, labels = base.to(device), esm.to(device), labels.to(device)
            probability, aux = model(base, esm, return_aux=True)
            losses.append(float(F.binary_cross_entropy(probability, labels).item()))
            probabilities.append(probability.cpu().numpy())
            corrections.append(aux["correction"].cpu().numpy())
            gates.append(aux["gate"].cpu().numpy())
    return (
        float(np.mean(losses)),
        np.concatenate(probabilities),
        np.concatenate(corrections),
        np.concatenate(gates),
    )


def train_conflict_fold(
    base_train_logits,
    esm_train_logits,
    labels_train,
    base_test_logits,
    esm_test_logits,
    fold,
    seed,
    epochs,
    patience,
    batch_size,
    learning_rate,
    weight_decay,
    device,
):
    set_seed(seed + fold)
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
    fit_indices, val_indices = next(
        split.split(np.zeros(len(labels_train)), labels_train.astype(int))
    )
    fit_loader = make_loader(
        base_train_logits, esm_train_logits, labels_train, fit_indices, batch_size, True
    )
    fit_eval_loader = make_loader(
        base_train_logits, esm_train_logits, labels_train, fit_indices, batch_size, False
    )
    val_loader = make_loader(
        base_train_logits, esm_train_logits, labels_train, val_indices, batch_size, False
    )
    test_loader = make_loader(
        base_test_logits,
        esm_test_logits,
        np.zeros(len(base_test_logits), dtype=np.float32),
        np.arange(len(base_test_logits)),
        batch_size,
        False,
    )
    model = CrossViewConflictNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    baseline_train_loss, _, _, _ = evaluate_model(model, fit_eval_loader, device)
    baseline_val_loss, _, baseline_val_corrections, _ = evaluate_model(model, val_loader, device)
    history = [
        {
            "fold": fold,
            "epoch": 0,
            "train_loss": baseline_train_loss,
            "val_loss": baseline_val_loss,
            "mean_abs_val_correction": float(np.mean(np.abs(baseline_val_corrections))),
        }
    ]
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = baseline_val_loss
    best_epoch = 0
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for base, esm, labels in fit_loader:
            base, esm, labels = base.to(device), esm.to(device), labels.to(device)
            optimizer.zero_grad()
            probability = model(base, esm)
            loss = F.binary_cross_entropy(probability, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        val_loss, _, val_corrections, _ = evaluate_model(model, val_loader, device)
        history.append(
            {
                "fold": fold,
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_loss,
                "mean_abs_val_correction": float(np.mean(np.abs(val_corrections))),
            }
        )
        if val_loss < best_val_loss - 1e-7:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = val_loss
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    _, probabilities, corrections, gates = evaluate_model(model, test_loader, device)
    info = {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "baseline_val_loss": float(baseline_val_loss),
        "mean_abs_test_correction": float(np.mean(np.abs(corrections))),
        "mean_test_gate": float(np.mean(gates)),
    }
    return probabilities, corrections, gates, history, info, best_state


def build_diagnostics(labels, folds, base_logits, esm_logits, probabilities, gates, corrections):
    base_probabilities = 1.0 / (1.0 + np.exp(-np.clip(base_logits, -500.0, 500.0)))
    esm_probabilities = 1.0 / (1.0 + np.exp(-np.clip(esm_logits, -500.0, 500.0)))
    base_prediction = (base_probabilities >= 0.5).astype(int)
    esm_prediction = (esm_probabilities >= 0.5).astype(int)
    prediction = (probabilities >= 0.5).astype(int)
    base_wrong = base_prediction != labels
    wrong = prediction != labels
    return pd.DataFrame(
        {
            "label": labels,
            "fold": folds,
            "base_logit": base_logits,
            "base_probability": base_probabilities,
            "esm_logit": esm_logits,
            "esm_probability": esm_probabilities,
            "view_disagreement": (base_prediction != esm_prediction).astype(int),
            "gate": gates,
            "correction": corrections,
            "final_probability": probabilities,
            "base_prediction": base_prediction,
            "esm_prediction": esm_prediction,
            "prediction": prediction,
            "base_is_wrong": base_wrong.astype(int),
            "is_wrong": wrong.astype(int),
            "was_corrected": (base_wrong & ~wrong).astype(int),
            "was_harmed": (~base_wrong & wrong).astype(int),
            "uncertain_negative": (
                (base_probabilities >= 0.4) & (base_probabilities < 0.5)
            ).astype(int),
        }
    )


def plot_loss_curves(history: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.5), sharey=True)
    for fold, ax in enumerate(axes, start=1):
        part = history[history["fold"] == fold]
        ax.plot(part["epoch"], part["train_loss"], label="train")
        ax.plot(part["epoch"], part["val_loss"], label="val")
        ax.set_title(f"Fold {fold}")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("BCE loss")
    axes[-1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def resolve_input_paths(feature_dir: Path | None = None) -> tuple[Path, Path, Path]:
    feature_dir = feature_dir or ROOT / "data" / "prepared_features"
    return (
        ROOT / "data" / "processed.tsv",
        feature_dir / "no_esm_features.npy",
        feature_dir / "esm2_mean.npy",
    )


def run(output_dir: Path, device_name: str = "auto", feature_dir: Path | None = None) -> dict:
    config = {
        "seed": 42,
        "inner_folds": 4,
        "hidden_size": 8,
        "dropout": 0.2,
        "correction_scale": 1.0,
        "gate_temperature": 0.5,
        "epochs": 100,
        "patience": 10,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "weight_decay": 1e-3,
        "threshold": 0.5,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)
    processed_path, no_esm_path, esm2_path = resolve_input_paths(feature_dir)
    processed = pd.read_csv(processed_path, sep="\t")
    sequences = processed["Sequence"].astype(str).to_numpy()
    labels = processed["Label"].astype(int).to_numpy()
    base_features = np.load(no_esm_path)
    esm_features = np.load(esm2_path)
    if len(base_features) != len(labels) or len(esm_features) != len(labels):
        raise ValueError("feature rows do not match dataset rows")
    folds = build_outer_folds(labels)
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu")
    if device_name != "auto":
        device = torch.device(device_name)
    config["device"] = str(device)

    pooled = {key: [] for key in ("labels", "sequences", "folds", "base", "esm", "prob", "corr", "gate")}
    fold_metrics, base_fold_metrics, esm_fold_metrics, histories = [], [], [], []
    for fold, (train_indices, test_indices) in enumerate(folds, start=1):
        base_train, esm_train = compute_paired_inner_oof_logits(
            base_features,
            esm_features,
            labels,
            train_indices,
            config["inner_folds"],
            config["seed"] + fold * 100,
        )
        base_test = score_no_esm_view(
            base_features, labels, train_indices, test_indices, config["seed"] + fold
        )
        esm_test = score_esm_view(
            esm_features, labels, train_indices, test_indices, config["seed"] + fold
        )
        probability, correction, gate, history, info, state = train_conflict_fold(
            base_train,
            esm_train,
            labels[train_indices].astype(np.float32),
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
        torch.save(state, models_dir / f"fold{fold}_conflict_net.pt")
        fold_labels = labels[test_indices]
        base_probability = 1.0 / (1.0 + np.exp(-np.clip(base_test, -500.0, 500.0)))
        esm_probability = 1.0 / (1.0 + np.exp(-np.clip(esm_test, -500.0, 500.0)))
        metrics = compute_binary_metrics(fold_labels, probability)
        base_metrics = compute_binary_metrics(fold_labels, base_probability)
        esm_metrics = compute_binary_metrics(fold_labels, esm_probability)
        metrics.update(
            {
                "fold": fold,
                "base_ACC": base_metrics["ACC"],
                "base_AUC": base_metrics["AUC"],
                "esm_ACC": esm_metrics["ACC"],
                "esm_AUC": esm_metrics["AUC"],
                **info,
            }
        )
        fold_metrics.append(metrics)
        base_fold_metrics.append(base_metrics)
        esm_fold_metrics.append(esm_metrics)
        histories.extend(history)
        pooled["labels"].append(fold_labels)
        pooled["sequences"].append(sequences[test_indices])
        pooled["folds"].append(np.full(len(test_indices), fold, dtype=int))
        pooled["base"].append(base_test)
        pooled["esm"].append(esm_test)
        pooled["prob"].append(probability)
        pooled["corr"].append(correction)
        pooled["gate"].append(gate)
        print(
            f"fold={fold} ACC={metrics['ACC']:.4f} AUC={metrics['AUC']:.4f} "
            f"baseACC={base_metrics['ACC']:.4f} baseAUC={base_metrics['AUC']:.4f} "
            f"epoch={info['best_epoch']}"
        )

    print()
    print(format_average_metrics("Base Branch (Without ESM2)", base_fold_metrics))
    print()
    print(format_average_metrics("ESM2 Branch", esm_fold_metrics))
    print()
    print(format_average_metrics("Final Fusion", fold_metrics))

    arrays = {key: np.concatenate(parts) for key, parts in pooled.items()}
    base_probability = 1.0 / (1.0 + np.exp(-np.clip(arrays["base"], -500.0, 500.0)))
    esm_probability = 1.0 / (1.0 + np.exp(-np.clip(arrays["esm"], -500.0, 500.0)))
    final_metrics = compute_binary_metrics(arrays["labels"], arrays["prob"])
    base_metrics = compute_binary_metrics(arrays["labels"], base_probability)
    esm_metrics = compute_binary_metrics(arrays["labels"], esm_probability)
    diagnostics = build_diagnostics(
        arrays["labels"],
        arrays["folds"],
        arrays["base"],
        arrays["esm"],
        arrays["prob"],
        arrays["gate"],
        arrays["corr"],
    )
    diagnostics.insert(0, "sequence", arrays["sequences"])
    diagnostics.to_csv(output_dir / "oof_diagnostics.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame([final_metrics]).to_csv(output_dir / "pooled_metrics.csv", index=False)
    pd.DataFrame([base_metrics]).to_csv(output_dir / "base_pooled_metrics.csv", index=False)
    pd.DataFrame([esm_metrics]).to_csv(output_dir / "esm_pooled_metrics.csv", index=False)
    history = pd.DataFrame(histories)
    history.to_csv(output_dir / "loss_curves.csv", index=False)
    plot_loss_curves(history, output_dir / "loss_curves.png")
    summary = {
        "config": config,
        "pooled_metrics": final_metrics,
        "base_pooled_metrics": base_metrics,
        "esm_pooled_metrics": esm_metrics,
        "corrected": int(diagnostics["was_corrected"].sum()),
        "harmed": int(diagnostics["was_harmed"].sum()),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("final pooled", {key: round(value, 4) for key, value in final_metrics.items()})
    print("corrected/harmed", summary["corrected"], summary["harmed"])
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auditable Cross-View Conflict five-fold training")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "verified_results")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.output_dir, args.device, args.feature_dir)
