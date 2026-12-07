"""Where the images live and how they are split."""
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT / "data" / "fruits-360" / "Training"
STUDIO_TEST = ROOT / "data" / "fruits-360" / "Test"
REAL = Path(os.environ.get("REAL_DIR", ROOT / "data" / "real"))

CLASSES = ["Apple", "Banana", "Cherry", "Grape", "Kiwi",
           "Lemon", "Orange", "Pear", "Pineapple", "Strawberry"]


def fruit_type(folder_name):
    """'Apple Golden 3' -> 'Apple'. Variety names collapse to one fruit type."""
    for name in CLASSES:
        if folder_name == name or folder_name.startswith(name + " "):
            return name
    return None


def studio_images(folder, per_class=300, seed=42):
    items = []
    for variety in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        kind = fruit_type(variety.name)
        if kind:
            items += [(p, kind) for p in sorted(variety.glob("*.jpg"))]
    random.Random(seed).shuffle(items)
    counts, kept = {}, []
    for path, kind in items:
        if counts.get(kind, 0) < per_class:
            counts[kind] = counts.get(kind, 0) + 1
            kept.append((path, kind))
    return kept


def real_images():
    return [(p, p.parent.name) for p in sorted(REAL.glob("*/*.jpg")) if p.parent.name in CLASSES]


def split_real(train_share=.6, val_share=.2, seed=42):
    """Train / validation / test, split inside each class. Test photos are never trained on."""
    by_class = {}
    for path, kind in real_images():
        by_class.setdefault(kind, []).append(path)
    train, val, test = [], [], []
    rng = random.Random(seed)
    for kind, paths in sorted(by_class.items()):
        rng.shuffle(paths)
        n = len(paths)
        cut_val = max(1, int(n * train_share))
        cut_test = max(cut_val + 1, int(n * (train_share + val_share)))
        train += [(p, kind) for p in paths[:cut_val]]
        val += [(p, kind) for p in paths[cut_val:cut_test]]
        test += [(p, kind) for p in paths[cut_test:]]
    return train, val, test
