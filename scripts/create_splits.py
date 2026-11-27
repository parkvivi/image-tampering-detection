import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAW_DIR = Path("../data/casia")
ELA_DIR = Path("../data/casia_ela")
OUTPUT_CSV = Path("../data/casia/dataset_splits.csv")
SEED = 42

AU_PATTERN = re.compile(r"^Au_([a-z]+)_(\d+)\.jpe?g$", re.IGNORECASE)
TP_PATTERN = re.compile(
    r"^Tp_([DS])_[^_]+_[^_]+_[^_]+_([a-z]{3}\d+)_([a-z]{3}\d+)_(\d+)\.jpe?g$",
    re.IGNORECASE,
)

records = []

for img_path in sorted((RAW_DIR / "Au").iterdir()):
    match = AU_PATTERN.match(img_path.name)
    if match:
        source_id = f"{match.group(1).lower()}{match.group(2)}"
        records.append({
            "filename": img_path.name,
            "ela_path": str(ELA_DIR / "Au" / f"{img_path.stem}.png"),
            "label": 0,  # 0 = Authentic
            "manip_type": "Au",
            "host_id": source_id,
        })

for img_path in sorted((RAW_DIR / "Tp").iterdir()):
    match = TP_PATTERN.match(img_path.name)
    if match:
        records.append({
            "filename": img_path.name,
            "ela_path": str(ELA_DIR / "Tp" / f"{img_path.stem}.png"),
            "label": 1,  # 1 = Tampered
            "manip_type": match.group(1).upper(),  # D = splicing, S = copy-move
            "host_id": match.group(2).lower(),
        })

df = pd.DataFrame(records)

# 70% train (14 folds), 15% val (3 folds), 15% test (3 folds)
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
df["split"] = "train"

for fold_idx, (_, idx) in enumerate(sgkf.split(df, df["manip_type"], df["host_id"])):
    if fold_idx in {14, 15, 16}:
        df.iloc[idx, df.columns.get_loc("split")] = "val"
    elif fold_idx in {17, 18, 19}:
        df.iloc[idx, df.columns.get_loc("split")] = "test"

df.to_csv(OUTPUT_CSV, index=False)
print(pd.crosstab(df["split"], df["manip_type"], margins=True))