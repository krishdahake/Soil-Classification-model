"""Train, evaluate (leak-free StratifiedGroupKFold), and save the soil classifier."""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from soil_features import (
    DeepEmbeddingExtractor,
    extract_handcrafted_batch,
    load_and_deduplicate_dataset,
    load_rgb_image,
)

warnings.filterwarnings("ignore", category=UserWarning)

BACKBONES = ("convnext_tiny", "resnet50", "efficientnet_b0")


def _make_fusion_preprocessor(deep_dim: int, hc_dim: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("deep", "passthrough", list(range(deep_dim))),
            (
                "hc",
                Pipeline([("scaler", StandardScaler()), ("l2", Normalizer(norm="l2"))]),
                list(range(deep_dim, deep_dim + hc_dim)),
            ),
        ],
        remainder="drop",
    )


def _build_candidates(dims: dict[str, int]) -> list[dict]:
    """Define candidate pipelines comparing handcrafted, single-backbone, and fusion models."""
    d_conv = dims["convnext_tiny"]
    d_res = dims["resnet50"]
    d_eff = dims["efficientnet_b0"]
    d_hc = dims["handcrafted"]
    d_all_deep = d_conv + d_res + d_eff

    return [
        {
            "name": "Handcrafted (RBF SVM)",
            "key": "hc_svm",
            "features": ["handcrafted"],
            "backbones": [],
            "include_handcrafted": True,
            "builder": lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
            ]),
        },
        {
            "name": "Handcrafted (LogReg)",
            "key": "hc_lr",
            "features": ["handcrafted"],
            "backbones": [],
            "include_handcrafted": True,
            "builder": lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=42)),
            ]),
        },
        {
            "name": "Handcrafted (ExtraTrees)",
            "key": "hc_et",
            "features": ["handcrafted"],
            "backbones": [],
            "include_handcrafted": True,
            "builder": lambda: ExtraTreesClassifier(
                n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
            ),
        },
        {
            "name": "ConvNeXt-Tiny (LogReg)",
            "key": "convnext_lr",
            "features": ["convnext_tiny"],
            "backbones": ["convnext_tiny"],
            "include_handcrafted": False,
            "builder": lambda: LogisticRegression(
                C=5.0, class_weight="balanced", max_iter=2000, random_state=42
            ),
        },
        {
            "name": "ConvNeXt-Tiny (RBF SVM)",
            "key": "convnext_svm",
            "features": ["convnext_tiny"],
            "backbones": ["convnext_tiny"],
            "include_handcrafted": False,
            "builder": lambda: SVC(
                kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42
            ),
        },
        {
            "name": "ResNet50-V2 (LogReg)",
            "key": "resnet50_lr",
            "features": ["resnet50"],
            "backbones": ["resnet50"],
            "include_handcrafted": False,
            "builder": lambda: LogisticRegression(
                C=5.0, class_weight="balanced", max_iter=2000, random_state=42
            ),
        },
        {
            "name": "ResNet50-V2 (RBF SVM)",
            "key": "resnet50_svm",
            "features": ["resnet50"],
            "backbones": ["resnet50"],
            "include_handcrafted": False,
            "builder": lambda: SVC(
                kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42
            ),
        },
        {
            "name": "EfficientNet-B0 (LogReg)",
            "key": "effnet_lr",
            "features": ["efficientnet_b0"],
            "backbones": ["efficientnet_b0"],
            "include_handcrafted": False,
            "builder": lambda: LogisticRegression(
                C=5.0, class_weight="balanced", max_iter=2000, random_state=42
            ),
        },
        {
            "name": "EfficientNet-B0 (RBF SVM)",
            "key": "effnet_svm",
            "features": ["efficientnet_b0"],
            "backbones": ["efficientnet_b0"],
            "include_handcrafted": False,
            "builder": lambda: SVC(
                kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42
            ),
        },
        {
            "name": "3-Backbone Fusion (LogReg)",
            "key": "fusion_deep_lr",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": False,
            "builder": lambda: LogisticRegression(
                C=3.0, class_weight="balanced", max_iter=2000, random_state=42
            ),
        },
        {
            "name": "3-Backbone Fusion (RBF SVM)",
            "key": "fusion_deep_svm",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": False,
            "builder": lambda: SVC(
                kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42
            ),
        },
        {
            "name": "Deep+Soil Fusion (LogReg)",
            "key": "fusion_hc_lr",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0", "handcrafted"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": True,
            "builder": lambda: Pipeline([
                ("prep", _make_fusion_preprocessor(d_all_deep, d_hc)),
                ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=2000, random_state=42)),
            ]),
        },
        {
            "name": "Deep+Soil Fusion (RBF SVM)",
            "key": "fusion_hc_svm",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0", "handcrafted"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": True,
            "builder": lambda: Pipeline([
                ("prep", _make_fusion_preprocessor(d_all_deep, d_hc)),
                ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
            ]),
        },
        {
            "name": "Deep+Soil Fusion (Soft Ensemble)",
            "key": "fusion_hc_ensemble",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0", "handcrafted"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": True,
            "builder": lambda: Pipeline([
                ("prep", _make_fusion_preprocessor(d_all_deep, d_hc)),
                (
                    "clf",
                    VotingClassifier(
                        estimators=[
                            ("lr", LogisticRegression(C=3.0, class_weight="balanced", max_iter=2000, random_state=42)),
                            ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                            ("lr_smooth", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)),
                        ],
                        voting="soft",
                        weights=[2, 2, 1],
                    ),
                ),
            ]),
        },
        {
            "name": "3-Backbone Fusion (Soft Ensemble)",
            "key": "fusion_deep_ensemble",
            "features": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "backbones": ["convnext_tiny", "resnet50", "efficientnet_b0"],
            "include_handcrafted": False,
            "builder": lambda: VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=3.0, class_weight="balanced", max_iter=2000, random_state=42)),
                    ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                    ("lr_smooth", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)),
                ],
                voting="soft",
                weights=[2, 2, 1],
            ),
        },
    ]


def plot_class_distribution(counts: dict[str, int], out_path: str) -> None:
    classes = list(counts.keys())
    values = [counts[c] for c in classes]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = ["#b89566", "#7e6e5d", "#a54a32", "#664331", "#a87846", "#bfa06b"][: len(classes)]
    bars = ax.bar(classes, values, color=colors, edgecolor="#333333", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Unique Images")
    ax.set_title("Deduplicated Soil Dataset Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: list[dict], best_key: str, out_path: str) -> None:
    ordered = sorted(results, key=lambda r: r["macro_f1_mean"])
    names = [r["name"] for r in ordered]
    f1s = [r["macro_f1_mean"] * 100 for r in ordered]
    accs = [r["accuracy_mean"] * 100 for r in ordered]
    bar_colors = ["#2b7a4b" if r["key"] == best_key else "#6b8ba4" for r in ordered]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(len(names))
    ax.barh(y, f1s, color=bar_colors, height=0.65, label="Macro-F1 (%)")
    ax.scatter(accs, y, color="#d97706", zorder=5, s=42, label="Accuracy (%)")
    for idx, (f1v, accv) in enumerate(zip(f1s, accs)):
        ax.text(max(f1v, accv) + 1.2, idx, f"F1 {f1v:.1f}% | Acc {accv:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Score (%) — Repeated StratifiedGroupKFold (5x5)")
    ax.set_title("Soil Classifier Model Comparison (Leak-Free CV)", fontsize=13, fontweight="bold", pad=26)
    ax.set_xlim(0, 122)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: str) -> None:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    im = ax.imshow(cm_norm, cmap="YlGn", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (row-normalized)")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=28, ha="right", fontsize=9.5)
    ax.set_yticklabels(class_names, fontsize=9.5)
    ax.set_xlabel("Predicted Soil Type", fontsize=10.5)
    ax.set_ylabel("True Soil Type", fontsize=10.5)
    ax.set_title(title, fontsize=12.5, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold" if i == j else "normal")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train soil type image classifier.")
    parser.add_argument("--data-dir", default="Soil Types", help="Directory containing class subfolders.")
    parser.add_argument("--model-dir", default="models", help="Directory to save trained model and metadata.")
    parser.add_argument("--report-dir", default="reports", help="Directory to save evaluation charts.")
    parser.add_argument("--tta", default="tta4", choices=["none", "tta4", "tta8"], help="Deterministic TTA views.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of StratifiedGroupKFold splits.")
    parser.add_argument("--n-repeats", type=int, default=5, help="Number of shuffled CV repeats.")
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    print(f"[1/5] Loading and auditing dataset from '{args.data_dir}'...")
    records, audit_log = load_and_deduplicate_dataset(args.data_dir, near_dup_threshold=6)
    class_names = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    y = np.array([label_to_idx[r.label] for r in records], dtype=np.int64)
    groups = np.array([r.group_id for r in records], dtype=np.int64)

    counts = dict(sorted(collections.Counter(r.label for r in records).items()))
    print(f"      Unique images: {len(records)} | Unique duplicate-groups: {len(set(groups))} | Classes: {len(class_names)}")
    for cls, cnt in counts.items():
        n_grp = len({r.group_id for r in records if r.label == cls})
        print(f"        - {cls:15s}: {cnt:2d} images ({n_grp:2d} independent groups)")

    if audit_log:
        print("      Deduplication / grouping actions:")
        for entry in audit_log:
            if entry["type"].startswith("exact_duplicate"):
                print(f"        * [{entry['type']}] kept {entry['kept']}, dropped {entry['dropped']}")
            else:
                print(f"        * [{entry['type']}] dHash={entry['dhash_distance']} {entry['pair']}")

    plot_class_distribution(counts, os.path.join(args.report_dir, "class_distribution.png"))

    print("[2/5] Loading images and extracting handcrafted color/texture features...")
    t0 = time.time()
    images = [load_rgb_image(r.path) for r in records]
    feature_bank: dict[str, np.ndarray] = {
        "handcrafted": extract_handcrafted_batch(images),
    }
    print(f"      Handcrafted shape: {feature_bank['handcrafted'].shape} ({time.time() - t0:.1f}s)")

    print(f"[3/5] Extracting pretrained deep embeddings (TTA={args.tta})...")
    extractor = DeepEmbeddingExtractor(BACKBONES)
    print(f"      Using device: {extractor.device}")
    for bb in BACKBONES:
        tb = time.time()
        feature_bank[bb] = extractor.extract_single_backbone(images, bb, tta=args.tta, batch_size=32)
        print(f"      {bb:16s} shape: {feature_bank[bb].shape} ({time.time() - tb:.1f}s)")

    dims = {k: v.shape[1] for k, v in feature_bank.items()}
    candidates = _build_candidates(dims)

    # Precompute repeated leak-free StratifiedGroupKFold splits so every model sees identical folds.
    all_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for rep in range(args.n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=42 + rep * 101)
        for train_idx, val_idx in sgkf.split(np.zeros(len(y)), y, groups):
            all_splits.append((train_idx, val_idx))

    print(f"[4/5] Evaluating {len(candidates)} candidate models across {args.n_repeats}x{args.n_splits}={len(all_splits)} leak-free CV folds...")
    results: list[dict] = []
    oof_probs_by_key: dict[str, np.ndarray] = {}
    label_indices = list(range(len(class_names)))

    for cand in candidates:
        X = np.hstack([feature_bank[f] for f in cand["features"]]).astype(np.float32)
        fold_acc, fold_f1, fold_ll = [], [], []
        prob_sum = np.zeros((len(y), len(class_names)), dtype=np.float64)
        prob_cnt = np.zeros((len(y), 1), dtype=np.float64)

        for train_idx, val_idx in all_splits:
            model = cand["builder"]()
            model.fit(X[train_idx], y[train_idx])
            probs = model.predict_proba(X[val_idx])
            preds = np.argmax(probs, axis=1)

            fold_acc.append(accuracy_score(y[val_idx], preds))
            fold_f1.append(f1_score(y[val_idx], preds, average="macro", zero_division=0))
            fold_ll.append(log_loss(y[val_idx], probs, labels=label_indices))
            prob_sum[val_idx] += probs
            prob_cnt[val_idx] += 1.0

        oof_probs = prob_sum / np.maximum(prob_cnt, 1.0)
        oof_preds = np.argmax(oof_probs, axis=1)
        oof_acc = float(accuracy_score(y, oof_preds))
        oof_f1 = float(f1_score(y, oof_preds, average="macro", zero_division=0))

        row = {
            "key": cand["key"],
            "name": cand["name"],
            "backbones": cand["backbones"],
            "include_handcrafted": cand["include_handcrafted"],
            "accuracy_mean": float(np.mean(fold_acc)),
            "accuracy_std": float(np.std(fold_acc)),
            "macro_f1_mean": float(np.mean(fold_f1)),
            "macro_f1_std": float(np.std(fold_f1)),
            "log_loss_mean": float(np.mean(fold_ll)),
            "oof_accuracy": oof_acc,
            "oof_macro_f1": oof_f1,
        }
        results.append(row)
        oof_probs_by_key[cand["key"]] = oof_probs
        print(
            f"      {cand['name']:34s} | Acc: {row['accuracy_mean']*100:5.1f}% ±{row['accuracy_std']*100:4.1f} "
            f"| Macro-F1: {row['macro_f1_mean']*100:5.1f}% ±{row['macro_f1_std']*100:4.1f} "
            f"| LogLoss: {row['log_loss_mean']:.3f}"
        )

    # Select winner by highest mean Macro-F1, then mean Accuracy, then lowest Log-Loss.
    best_row = max(
        results,
        key=lambda r: (r["macro_f1_mean"], r["accuracy_mean"], -r["log_loss_mean"]),
    )
    best_cand = next(c for c in candidates if c["key"] == best_row["key"])
    best_oof_probs = oof_probs_by_key[best_row["key"]]
    best_oof_preds = np.argmax(best_oof_probs, axis=1)

    print(f"\n[5/5] Best model: {best_row['name']}")
    print(
        f"      CV Accuracy: {best_row['accuracy_mean']*100:.2f}% ± {best_row['accuracy_std']*100:.2f}% | "
        f"CV Macro-F1: {best_row['macro_f1_mean']*100:.2f}% ± {best_row['macro_f1_std']*100:.2f}%"
    )
    print(f"      Aggregated OOF Accuracy: {best_row['oof_accuracy']*100:.2f}% | OOF Macro-F1: {best_row['oof_macro_f1']*100:.2f}%")

    report_text = classification_report(y, best_oof_preds, target_names=class_names, digits=3)
    report_dict = classification_report(y, best_oof_preds, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y, best_oof_preds, labels=label_indices)
    print("\nOut-of-fold Classification Report (averaged across repeats):")
    print(report_text)

    # Track misclassified samples to give honest diagnostic insight.
    misclassified = []
    for i, rec in enumerate(records):
        if best_oof_preds[i] != y[i]:
            misclassified.append({
                "file": rec.rel_path,
                "true_label": rec.label,
                "predicted_label": class_names[best_oof_preds[i]],
                "pred_confidence": round(float(best_oof_probs[i, best_oof_preds[i]]), 4),
                "true_prob": round(float(best_oof_probs[i, y[i]]), 4),
            })
    print(f"Total misclassified OOF images: {len(misclassified)} / {len(records)}")
    for m in sorted(misclassified, key=lambda x: -x["pred_confidence"])[:10]:
        print(f"  - {m['file']}: true={m['true_label']} -> pred={m['predicted_label']} ({m['pred_confidence']*100:.1f}%, true_p={m['true_prob']*100:.1f}%)")

    # Generate evaluation charts.
    plot_model_comparison(results, best_row["key"], os.path.join(args.report_dir, "model_comparison.png"))
    plot_confusion_matrix(
        cm,
        class_names,
        f"Confusion Matrix — {best_row['name']}\n(OOF across {args.n_repeats}x{args.n_splits} StratifiedGroupKFold)",
        os.path.join(args.report_dir, "confusion_matrix.png"),
    )

    # Refit winning pipeline on all unique images.
    X_best = np.hstack([feature_bank[f] for f in best_cand["features"]]).astype(np.float32)
    final_model = best_cand["builder"]()
    final_model.fit(X_best, y)

    artifact = {
        "pipeline": final_model,
        "class_names": class_names,
        "model_key": best_row["key"],
        "model_name": best_row["name"],
        "backbones": best_cand["backbones"],
        "include_handcrafted": best_cand["include_handcrafted"],
        "tta": args.tta,
        "feature_dims": {f: int(dims[f]) for f in best_cand["features"]},
        "total_unique_images": len(records),
        "cv_metrics": best_row,
    }
    model_path = os.path.join(args.model_dir, "soil_classifier.joblib")
    joblib.dump(artifact, model_path)

    full_report = {
        "dataset": {
            "data_dir": args.data_dir,
            "unique_images": len(records),
            "unique_groups": int(len(set(groups))),
            "class_counts": counts,
            "audit_log": audit_log,
        },
        "cv_config": {
            "strategy": "StratifiedGroupKFold",
            "n_splits": args.n_splits,
            "n_repeats": args.n_repeats,
            "tta": args.tta,
        },
        "best_model": best_row,
        "all_models": sorted(results, key=lambda r: (-r["macro_f1_mean"], -r["accuracy_mean"])),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "misclassified_samples": misclassified,
    }
    report_json_path = os.path.join(args.model_dir, "training_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\nSaved model artifact : {model_path}")
    print(f"Saved training report: {report_json_path}")
    print(f"Saved charts         : {args.report_dir}")


if __name__ == "__main__":
    main()
