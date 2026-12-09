"""Remove duplicate photos and normalise the class folders.

This is the step that ran on 7 December and produced the 3,024-photo set behind
metrics.json. Two hash passes, in this order:

1. md5 of the file bytes - byte-identical duplicates are dropped.
2. dhash - a 64-bit difference hash of the photo (9x8 greyscale, one bit per
   horizontal neighbour comparison). Inside each class, a photo whose hash is
   within Hamming distance 2 of a photo already kept is dropped.

Then the class folders are normalised (pinenapple -> Pineapple, stawberries and
strawberries -> Strawberry, Apple and apple -> Apple, ...) and the kept photos
are copied 70/15/15 per class.

    python clean_data.py --src data/raw/dataset-4 --out data/clean

On the Kaggle download of 8 December this printed:

    kept 3143 dropped {'corrupt': 1, 'dup': 182}

and wrote 3,024 files. The two numbers differ because two source folders can
hold the same file name for different photos (train/Apple/img_101.jpeg and
test/apple/img_101.jpeg), and shutil.copy writes both to the same destination.
The later copy wins, so 119 files are overwritten. That is what the final run
read: 3,024 photos, not 3,143.
"""
import argparse
import hashlib
import random
import shutil
from pathlib import Path

from PIL import Image

CLASS_MAP = {'apple': 'Apple', 'banana': 'Banana', 'avocado': 'Avocado', 'cherry': 'Cherry',
             'kiwi': 'Kiwi', 'mango': 'Mango', 'orange': 'Orange', 'pinenapple': 'Pineapple',
             'stawberries': 'Strawberry', 'strawberries': 'Strawberry', 'watermelon': 'Watermelon'}
SEED = 42


def dhash(path):
    """64-bit difference hash: one bit per horizontal neighbour comparison."""
    with Image.open(path) as im:
        grey = im.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
        px = list(grey.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (px[row * 9 + col] < px[row * 9 + col + 1])
    return bits


def dedupe(src):
    """Every photo of the ten classes, minus byte-identical and near duplicates."""
    items, seen_md5, dropped = [], set(), {'corrupt': 0, 'dup': 0}
    for split in ('train', 'test'):
        for folder in sorted((src / split).iterdir()):
            if not folder.is_dir():
                continue
            cls = CLASS_MAP.get(folder.name.lower())
            if not cls:
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                    continue
                try:
                    with Image.open(f) as im:
                        if min(im.size) < 16:
                            dropped['corrupt'] += 1
                            continue
                except Exception:
                    dropped['corrupt'] += 1
                    continue
                h = hashlib.md5(f.read_bytes()).hexdigest()
                if h in seen_md5:
                    dropped['dup'] += 1
                    continue
                seen_md5.add(h)
                items.append((f, cls, dhash(f)))

    hashes, kept = {}, []
    for f, cls, h in items:
        hit = None
        for prev in hashes.get(cls, []):
            if bin(prev ^ h).count('1') <= 2:
                hit = prev
                break
        if hit is not None:
            dropped['dup'] += 1
            continue
        hashes.setdefault(cls, []).append(h)
        kept.append((f, cls))
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/raw/dataset-4',
                    help='the unzipped Kaggle download, with train/ and test/ inside')
    ap.add_argument('--out', default='data/clean')
    args = ap.parse_args()

    kept, dropped = dedupe(Path(args.src))
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    by_class = {}
    for f, cls in kept:
        by_class.setdefault(cls, []).append(f)

    rng = random.Random(SEED)
    counts = {}
    for cls, files in sorted(by_class.items()):
        rng.shuffle(files)
        n = len(files)
        a, b = int(n * .7), int(n * .85)
        for part, chunk in (('train', files[:a]), ('val', files[a:b]), ('test', files[b:])):
            d = out / part / cls
            d.mkdir(parents=True, exist_ok=True)
            for f in chunk:
                shutil.copy(f, d / f.name)
        counts[cls] = n

    on_disk = sorted(p for p in out.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    print('kept', sum(counts.values()), 'dropped', dropped)
    for cls, n in sorted(counts.items()):
        print(f'  {cls:12s} kept {n:4d} on disk {sum(1 for p in on_disk if p.parent.name == cls):4d}')
    print('files written', len(on_disk))


if __name__ == '__main__':
    main()
