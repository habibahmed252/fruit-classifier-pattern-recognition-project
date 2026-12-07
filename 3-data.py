"""Where the photos live and how they are split."""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHOTOS = ROOT / "data" / "food_ingredients" / "Train"

CLASSES = ["Apple", "Banana", "Grapes", "Kiwi", "Lemon",
           "Mango", "Orange", "Pear", "Pineapple", "Strawberry"]


def images():
    """Every photo with its label."""
    return [(p, p.parent.name) for p in sorted(PHOTOS.glob("*/*.jpg")) if p.parent.name in CLASSES]


def split(train_share=.7, val_share=.15, seed=42):
    """Train / validation / test, split inside each class."""
    by_class = {}
    for path, kind in images():
        by_class.setdefault(kind, []).append(path)
    train, val, test = [], [], []
    rng = random.Random(seed)
    for kind, paths in sorted(by_class.items()):
        rng.shuffle(paths)
        n = len(paths)
        a, b = int(n * train_share), int(n * (train_share + val_share))
        train += [(p, kind) for p in paths[:a]]
        val += [(p, kind) for p in paths[a:b]]
        test += [(p, kind) for p in paths[b:]]
    return train, val, test
