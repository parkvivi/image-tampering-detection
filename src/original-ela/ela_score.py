from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

ELA_DIR = Path("../../data/casia_ela")
SPLITS_CSV = Path("../../data/casia/dataset_splits.csv")
MAD_FLOOR = 1.0
BLOCK = 16

def ela_score(path: Path, label):
    img = Image.open(path).convert("RGB")
    mean_pixels = np.asarray(img, dtype=np.float32).mean(axis=2)

    # critério 1: média global dos píxeis
    mean_global = float(mean_pixels.mean())

    # critério 2: percentil 99
    p99 = float(np.percentile(mean_pixels, 99))

    # critério 3: heterogeneidade por blocos
    h, w = (mean_pixels.shape[0] // BLOCK) * BLOCK, (mean_pixels.shape[1] // BLOCK) * BLOCK
    blocks = mean_pixels[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))
    med = np.median(blocks)
    mad = max(1.4826 * np.median(np.abs(blocks - med)), MAD_FLOOR)
    hetero = float(np.percentile((blocks - med) / mad, 95))

    return {"label": label, "s_mean": mean_global, "s_p99": p99, "s_hetero": hetero}


def extract_scores(df: pd.DataFrame, desc: str = "Extraindo Scores") -> pd.DataFrame:
    rows = []
    for ela_path, label in tqdm(zip(df["ela_path"], df["label"]), total=len(df), desc=desc):
        rows.append(ela_score(ELA_DIR / ela_path, label))

    return pd.DataFrame(rows)


def find_thresholds(df: pd.DataFrame, score_cols=("s_mean", "s_p99", "s_hetero")):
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

        results[col] = {
            "threshold": best_thr,
            "direction": direction
        }

    return results


def evaluate(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    y_true = df["label"].values
    eval_rows = []

    for col, info in thresholds.items():
        thr = info["threshold"]
        direction = info["direction"]
        y_score = df[col].values

        if direction == 1:
            y_pred = (y_score >= thr).astype(int)
        else:
            y_pred = (y_score <= thr).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        eval_rows.append({
            "metric": col,
            "dir": "<=" if direction == -1 else ">=",
            "threshold": thr,
            "auc": roc_auc_score(y_true, y_score * direction),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        })

    return pd.DataFrame(eval_rows)

if __name__ == "__main__":
    splits_df = pd.read_csv(SPLITS_CSV)

    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]

    train_scores_df = extract_scores(train_df, desc="Extraindo Scores [TREINAMENTO]")
    train_scores_df.to_csv("train_scores.csv", index=False)
    thr = find_thresholds(train_scores_df)

    val_scores_df = extract_scores(val_df, desc="Extraindo Scores [VALIDAÇÃO]")
    val_results_df = evaluate(val_scores_df, thr)
    val_results_df.to_csv("val_results.csv", index=False)