from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)
import argparse

ELA_DIR = Path("../../data/casia_ela")
SPLITS_CSV = Path("../../data/casia/dataset_splits.csv")
RESULTS = Path("../../results/original_ela")
TRAIN_SCORES = Path("../../results/original_ela/scores")
SCORE_COLS = ("s_mean", "s_med", "s_std")
SCORE_NAMES = {
    "s_mean": "Média Global",
    "s_med": "Mediana Global",
    "s_std": "Desvio Padrão Global"
}

def ela_score(path: Path, label):
    img = Image.open(path).convert("RGB")
    mean_pixels = np.asarray(img, dtype=np.float32).mean(axis=2)

    # critério 1: média global
    mean_global = float(mean_pixels.mean())

    # critério 2: mediana global
    med_global = float(np.median(mean_pixels))

    # critério 3: desvio padrão global
    std_global = float(mean_pixels.std())

    return { "label": label, "s_mean": mean_global, "s_med": med_global, "s_std": std_global }


def extract_scores(df: pd.DataFrame, desc: str = "[data]") -> pd.DataFrame:
    rows = []
    for r in tqdm(df.itertuples(index=False), total=len(df), desc=f"extracting scores {desc}"):
        row = ela_score(ELA_DIR / r.ela_path, r.label)
        row.update({"filename": r.filename, "manip_type": r.manip_type, "host_id": r.host_id})
        rows.append(row)

    return pd.DataFrame(rows)


def find_thresholds(df: pd.DataFrame, score_cols=SCORE_COLS):
    y_true = df["label"].values
    results = {}

    for col in score_cols:
        y_score = df[col].values

        auc = roc_auc_score(y_true, y_score)
        direction = -1 if auc < 0.5 else 1
        adj_score = y_score * direction

        precisions, recalls, thresholds = precision_recall_curve(y_true, adj_score)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)

        best_idx = np.argmax(f1_scores[:-1])
        best_thr = float(thresholds[best_idx]) * direction

        results[col] = {"threshold": best_thr, "direction": direction}

    return results


def predict(scores, info) -> np.ndarray:
    thr, direction = info["threshold"], info["direction"]
    return (scores >= thr).astype(int) if direction == 1 else (scores <= thr).astype(int)


def evaluate(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    y_true = df["label"].values
    eval_rows = []

    for col, info in thresholds.items():
        y_score = df[col].values
        y_pred = predict(y_score, info)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        eval_rows.append({
            "metric": col,
            "dir": "<=" if info["direction"] == -1 else ">=",
            "threshold": info["threshold"],
            "auc": roc_auc_score(y_true, y_score * info["direction"]),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })

    return pd.DataFrame(eval_rows)


def plot_confusion_matrices(df: pd.DataFrame, thresholds: dict, out_path, title: str):
    y_true = df["label"].values
    n = len(thresholds)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6), squeeze=False)
    nomes = ["Autêntica", "Adulterada"]

    for ax, (col, info) in zip(axes[0], thresholds.items()):
        y_pred = predict(df[col].values, info)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_row = cm / cm.sum(axis=1, keepdims=True)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, df[col].values * info["direction"])
        sinal = "<=" if info["direction"] == -1 else ">="
        score_name = SCORE_NAMES.get(col)

        ax.imshow(cm_row, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm_row[i, j] * 100:.1f}%)", ha="center", va="center", fontsize=11, color="white" if cm_row[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], nomes)
        ax.set_yticks([0, 1], nomes)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title(f"{score_name}  ({sinal} {info['threshold']:.3f})\nF1 = {f1:.3f} | AUC = {auc:.3f}", fontsize=10)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(final: bool = False, recompute: bool = False):
    splits_df = pd.read_csv(SPLITS_CSV)
    
    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]

    TRAIN_SCORES_CSV = TRAIN_SCORES / "train_scores.csv"
    if TRAIN_SCORES_CSV.exists() and not recompute:
        print(f"train scores loaded from {TRAIN_SCORES}")
        train_scores_df = pd.read_csv(TRAIN_SCORES_CSV)
    else:
        train_scores_df = extract_scores(train_df, desc="[train]")
        TRAIN_SCORES.mkdir(parents=True, exist_ok=True)
        train_scores_df.to_csv(TRAIN_SCORES_CSV, index=False)

    thr = find_thresholds(train_scores_df)

    val_scores_df = extract_scores(val_df, desc="[val]")
    VAL_DIR = RESULTS / "val"
    if not VAL_DIR.exists():
        VAL_DIR.mkdir(parents=True, exist_ok=True)
    val_scores_df.to_csv(VAL_DIR / "val_scores.csv", index=False)

    val_results_df = evaluate(val_scores_df, thr)
    val_results_df.to_csv(VAL_DIR / "val_results.csv", index=False)

    plot_confusion_matrices(val_scores_df, thr, VAL_DIR / "val_confusion_matrix.png", "Matrizes de Confusão - ELA Original")

    if final:
        test_scores_df = extract_scores(test_df, desc="[test]")
        TEST_DIR = RESULTS / "test"
        if not TEST_DIR.exists():
            TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_scores_df.to_csv(TEST_DIR / "test_scores.csv", index=False)

        test_results_df = evaluate(test_scores_df, thr)
        test_results_df.to_csv(TEST_DIR / "test_results.csv", index=False)

        plot_confusion_matrices(test_scores_df, thr, TEST_DIR / "test_confusion_matrix.png", "Matrizes de Confusão - ELA Original")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="runs test dataset")
    ap.add_argument("--recompute", action="store_true", help="recomputes train scores")
    args = ap.parse_args()
    run(final=args.final, recompute=args.recompute)