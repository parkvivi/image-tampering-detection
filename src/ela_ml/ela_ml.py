"""ELA + Random Forest / SVM.

Fluxo:
  1. Lê dataset_splits.csv e extrai um vetor de atributos de cada mapa ELA (cache em CSV).
  2. Ajusta hiperparâmetros SÓ no treino (StratifiedGroupKFold por host_id).
  3. Avalia na validação. O teste só é tocado com a flag --final.

Uso:
    python ela_ml.py              # treino + validação
    python ela_ml.py --final      # ... e, uma única vez, o teste
    python ela_ml.py --recompute  # refaz a extração de atributos
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm


ELA_DIR = Path("../../data/casia_ela")
SPLITS_CSV = Path("../../data/casia/dataset_splits.csv")
RESULTS = Path("../../results/ml")
FEATURES = Path("../../results/ml/features")
BASELINE_SCORES = {
    "val": Path("../../results/original_ela/val_scores.csv"),
    "test": Path("../../results/original_ela/test_scores.csv"),
}
BASELINE_COLS = ("s_mean", "s_med", "s_std")

SEED = 42
N_SPLITS_CV = 5
BLOCK = 16
BIN_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 256])
FRAC_THRESHOLDS = (1, 3, 6, 12)
META_COLS = ["filename", "manip_type", "host_id", "label"]

RF_GRID = {
    "n_estimators": [200, 500],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 3],
}
SVM_GRID = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": [0.003, 0.01, 0.03, 0.1],
}


def extract_features(path: Path) -> dict:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    g = arr.mean(axis=2)
    f = {}

    f["mean"] = g.mean()
    f["median"] = np.median(g)
    f["std"] = g.std()
    for p in (90, 95, 99):
        f[f"p{p}"] = np.percentile(g, p)
    f["max"] = g.max()

    for t in FRAC_THRESHOLDS:
        f[f"frac_gt{t}"] = (g > t).mean()

    for i, c in enumerate("rgb"):
        f[f"{c}_mean"] = arr[:, :, i].mean()
        f[f"{c}_std"] = arr[:, :, i].std()

    h, w = (g.shape[0] // BLOCK) * BLOCK, (g.shape[1] // BLOCK) * BLOCK
    blocks = g[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))
    bmed = np.median(blocks)
    f["blk_std"] = blocks.std()
    f["blk_p95_minus_med"] = np.percentile(blocks, 95) - bmed
    f["blk_max_minus_med"] = blocks.max() - bmed

    hist, _ = np.histogram(g, bins=BIN_EDGES)
    for i, v in enumerate(hist / g.size):
        f[f"hist_{i}"] = v

    return {k: float(v) for k, v in f.items()}


def _worker(path):
    return extract_features(path)


def load_features(split_df: pd.DataFrame, split_name: str, recompute: bool) -> pd.DataFrame:
    cache = FEATURES / f"{split_name}_features.csv"
    if cache.exists() and not recompute:
        print(f"[{split_name}] atributos carregados de {cache}")
        return pd.read_csv(cache)

    paths = [ELA_DIR / p for p in split_df["ela_path"]]
    with ProcessPoolExecutor() as ex:
        rows = list(tqdm(ex.map(_worker, paths, chunksize=32), total=len(paths), desc=f"Extraindo atributos [{split_name}]"))

    out = pd.concat([split_df[META_COLS].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    FEATURES.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def build_models() -> dict:
    rf = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return {"RF": (rf, RF_GRID), "SVM": (svm, SVM_GRID)}


def get_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, y_score),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def evaluate_split(name, info, df, feature_cols):
    X, y = df[feature_cols].values, df["label"].values
    t0 = time.time()
    y_pred = info["model"].predict(X)
    ms_per_img = (time.time() - t0) / len(y) * 1000
    y_score = get_scores(info["model"], X)
    row = {
        "model": name,
        **compute_metrics(y, y_pred, y_score),
        "cv_auc_train": info["cv_auc"],
        "best_params": str(info["params"]),
        "tune_s": info["tune_s"],
        "fit_s": info["fit_s"],
        "infer_ms_per_img": ms_per_img,
    }
    return row, y_pred, y_score


def auc_by_type(df, y_score) -> pd.DataFrame:
    rows = []
    for tipo in sorted(df.loc[df["label"] == 1, "manip_type"].unique()):
        mask = df["manip_type"].isin(["Au", tipo]).values
        rows.append({"manip_type": tipo, "n_pos": int((df["manip_type"] == tipo).sum()), "auc": roc_auc_score(df["label"].values[mask], y_score[mask])})
    return pd.DataFrame(rows)


def plot_confusion_matrices(preds: dict, y_true, out_path, title):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6), squeeze=False)
    nomes = ["Autêntica", "Adulterada"]
    for ax, (name, y_pred) in zip(axes[0], preds.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_row = cm / cm.sum(axis=1, keepdims=True)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        ax.imshow(cm_row, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm_row[i, j] * 100:.1f}%)", ha="center", va="center", fontsize=11, color="white" if cm_row[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], nomes)
        ax.set_yticks([0, 1], nomes)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title(f"{name}\nF1 = {f1:.3f}", fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc(scores: dict, y_true, out_path, title, baseline_csv=None):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_true, s):.3f})")
    if baseline_csv is not None and Path(baseline_csv).exists():
        base = pd.read_csv(baseline_csv)
        for col in BASELINE_COLS:
            if col in base:
                fpr, tpr, _ = roc_curve(base["label"], base[col])
                ax.plot(fpr, tpr, "--", alpha=0.7, label=f"ELA {col} (AUC = {roc_auc_score(base['label'], base[col]):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(split, df, fitted, feature_cols):
    rows, preds, scores = [], {}, {}
    for name, info in fitted.items():
        row, y_pred, y_score = evaluate_split(name, info, df, feature_cols)
        rows.append(row)
        preds[name], scores[name] = y_pred, y_score
        auc_by_type(df, y_score).assign(model=name).to_csv(RESULTS / f"{name.lower()}_{split}_auc_by_type.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / f"{split}_results.csv", index=False)
    show = ["model", "auc", "accuracy", "precision", "recall", "f1", "tp", "fp", "tn", "fn"]
    print(f"\n===== {split.upper()} =====")
    print(results[show].round(3).to_string(index=False))

    y = df["label"].values
    plot_confusion_matrices(preds, y, RESULTS / f"{split}_confusion_matrices.png", f"Matrizes de Confusão - ELA + ML - {split}")
    plot_roc(scores, y, RESULTS / f"{split}_roc.png", f"Curvas ROC - {split}",
             baseline_csv=BASELINE_SCORES.get(split))


def run(final: bool = False, recompute: bool = False):
    RESULTS.mkdir(parents=True, exist_ok=True)
    splits_df = pd.read_csv(SPLITS_CSV)

    train = load_features(splits_df[splits_df["split"] == "train"], "train", recompute)
    val = load_features(splits_df[splits_df["split"] == "val"], "val", recompute)
    feature_cols = [c for c in train.columns if c not in META_COLS]
    print(f"{len(feature_cols)} atributos | treino: {len(train)} | validação: {len(val)}")

    X_tr, y_tr, groups = train[feature_cols].values, train["label"].values, train["host_id"].values
    cv = StratifiedGroupKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=SEED)

    fitted = {}
    for name, (estimator, grid) in build_models().items():
        gs = GridSearchCV(estimator, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
        t0 = time.time()
        gs.fit(X_tr, y_tr, groups=groups)
        fitted[name] = {"model": gs.best_estimator_, "params": gs.best_params_, "cv_auc": gs.best_score_, "tune_s": time.time() - t0, "fit_s": gs.refit_time_}
        print(f"[{name}] melhor AUC no CV (treino): {gs.best_score_:.3f} | {gs.best_params_}")

    if "RF" in fitted:
        imp = pd.Series(fitted["RF"]["model"].feature_importances_, index=feature_cols)
        imp = imp.sort_values(ascending=False)
        imp.to_csv(RESULTS / "rf_feature_importance.csv", header=["importance"])
        print("\nTop 10 atributos (RF):")
        print(imp.head(10).round(4).to_string())

    report("val", val, fitted, feature_cols)

    if final:
        print("\n>>> AVALIAÇÃO FINAL NO TESTE: use uma única vez, sem reajustar nada depois.")
        test = load_features(splits_df[splits_df["split"] == "test"], "test", recompute)
        report("test", test, fitted, feature_cols)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="avalia também no teste")
    ap.add_argument("--recompute", action="store_true", help="refaz a extração de atributos")
    args = ap.parse_args()
    run(final=args.final, recompute=args.recompute)