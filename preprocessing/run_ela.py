from pathlib import Path
from tqdm import tqdm

from ela import image_to_ela

INPUT_DIR = Path("../data/casia")
OUTPUT_DIR = Path("../data/casia_ela")
SUBFOLDERS = ["Au", "Tp"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

QUALITY = 90

def process_directory() -> None:
    image_paths = []
    for sub in SUBFOLDERS:
        folder = INPUT_DIR / sub
        image_paths.extend(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix in VALID_EXTENSIONS
        )

    for src_path in tqdm(image_paths, desc="Generating ELA"):
        rel_path = src_path.relative_to(INPUT_DIR)
        dst_path = (OUTPUT_DIR / rel_path).with_suffix(".png")
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        ela_img = image_to_ela(str(src_path), quality=QUALITY)
        if ela_img is not None:
            ela_img.save(dst_path, "PNG")


if __name__ == "__main__":
    process_directory()