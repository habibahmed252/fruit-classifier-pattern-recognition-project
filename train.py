"""Train the six models and write everything the dashboard loads.

The chain that produced the numbers in metrics.json:

    clean_data.py  ->  data/clean/{train,val,test}/<Class>/*.jpeg
    train.py       ->  models.joblib, metrics.json, per_model.json, splits.json

Seeds and hyperparameters are the ones from the 8 December run, unchanged:
per-class split with random.Random(42), PCA(n_components=128, random_state=42),
SVC(C=1, gamma='scale'), RandomForestClassifier(600, max_features='sqrt'),
GaussianNB(var_smoothing=1e-9), KNeighborsClassifier(k=3, weights='distance'),
KMeans(n_clusters=10, n_init=20) for the adjusted Rand index, and a logistic
regression head on ResNet18 embeddings for the CNN row.

    python train.py --data data/clean --splits-only   # only rebuild splits.json
    python train.py --data data/clean                 # full rebuild

--splits-only stops before the models so it runs with numpy and Pillow alone.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

CLASSES = ['Apple', 'Avocado', 'Banana', 'Cherry', 'Kiwi', 'Mango',
           'Orange', 'Pineapple', 'Strawberry', 'Watermelon']
SEED = 42
TRAIN_SHARE = .7
VAL_SHARE = .15


def image_files(root):
    """Every photo under the cleaned root, in sorted path order, md5-deduplicated."""
    items, seen = [], set()
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        if p.parent.name not in CLASSES:
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        items.append((p, p.parent.name))
    return items


def split_by_class(items, seed=SEED, train_share=TRAIN_SHARE, val_share=VAL_SHARE):
    """Split inside each class with one shared generator, classes in sorted order.

    The order of the input list matters: it is shuffled in place per class, so
    the same file list and the same seed give the same split.
    """
    by_class = {}
    for path, kind in items:
        by_class.setdefault(kind, []).append(path)
    rng = random.Random(seed)
    parts = {'train': [], 'val': [], 'test': []}
    for kind in sorted(by_class):
        files = by_class[kind]
        rng.shuffle(files)
        n = len(files)
        a, b = int(n * train_share), int(n * (train_share + val_share))
        parts['train'] += [(f, kind) for f in files[:a]]
        parts['val'] += [(f, kind) for f in files[a:b]]
        parts['test'] += [(f, kind) for f in files[b:]]
    return parts


def write_splits(parts, root, out):
    """splits.json: where every photo went, so the same numbers can be rebuilt."""
    root = Path(root)
    rows = []
    for part in ('train', 'val', 'test'):
        for path, kind in parts[part]:
            rows.append({'path': path.relative_to(root).as_posix(), 'class': kind, 'split': part})
    rows.sort(key=lambda r: r['path'])

    per_class = {}
    for row in rows:
        entry = per_class.setdefault(row['class'], {'train': 0, 'val': 0, 'test': 0})
        entry[row['split']] += 1

    doc = {
        'dataset': 'Kaggle Fruit Classification (jeckyhindrawan/fruit-classification), version 7',
        'prepared_by': 'clean_data.py',
        'split_by': 'train.py: split_by_class()',
        'paths_relative_to': 'the cleaned data root passed to train.py (--data)',
        'seed': SEED,
        'rule': ('per class: shuffle with random.Random(42), one shared generator, classes in sorted '
                 'order; first 70% train, next 15% val, last 15% test. The models are fitted on '
                 'train+val and scored on test, so the fitting set is 2,566 photos and the test set '
                 'is 458.'),
        'counts': {
            'train': len(parts['train']),
            'val': len(parts['val']),
            'test': len(parts['test']),
            'train_plus_val': len(parts['train']) + len(parts['val']),
            'total': len(rows),
        },
        'per_class': {k: dict(v, total=sum(v.values())) for k, v in sorted(per_class.items())},
        'files': rows,
    }
    Path(out).write_text(json.dumps(doc, indent=1) + '\n')
    return doc


def features(paths, cache):
    """Handmade feature vectors, cached by path in an .npz next to the models."""
    from features import describe, open_image

    store = {}
    if cache.exists():
        with np.load(cache, allow_pickle=True) as z:
            store = {k: z[k] for k in z.files}
    todo = [p for p in paths if str(p) not in store]
    for i, p in enumerate(todo, 1):
        store[str(p)] = np.array([describe(open_image(p))], np.float32)
        if i % 200 == 0:
            np.savez_compressed(cache, **store)
            print(f'  features {i}/{len(todo)}', flush=True)
    np.savez_compressed(cache, **store)
    return np.stack([np.asarray(store[str(p)], np.float32).ravel() for p in paths])


def embeddings(paths, cache):
    """512-d ResNet18 embeddings, cached by path. Downloads the weights on first use."""
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18

    store = {}
    if cache.exists():
        with np.load(cache, allow_pickle=True) as z:
            store = {k: z[k] for k in z.files}
    todo = [p for p in paths if str(p) not in store]
    if todo:
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights).eval()
        model.fc = torch.nn.Identity()
        prep = weights.transforms()
        batch, names = [], []
        with torch.no_grad():
            for i, p in enumerate(todo, 1):
                with Image.open(p) as im:
                    batch.append(prep(im.convert('RGB')))
                names.append(str(p))
                if len(batch) == 32:
                    out = model(torch.stack(batch)).numpy()
                    for n, v in zip(names, out):
                        store[n] = v.astype(np.float32)
                    batch, names = [], []
                    np.savez_compressed(cache, **store)
                    print(f'  embeddings {i}/{len(todo)}', flush=True)
            if batch:
                out = model(torch.stack(batch)).numpy()
                for n, v in zip(names, out):
                    store[n] = v.astype(np.float32)
        np.savez_compressed(cache, **store)
    return np.stack([store[str(p)] for p in paths])


def train(parts, out, cache_dir):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                                 confusion_matrix)
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib

    fit = parts['train'] + parts['val']
    fit_paths = [p for p, _ in fit]
    test_paths = [p for p, _ in parts['test']]
    y_fit = np.array([c for _, c in fit])
    y_test = np.array([c for _, c in parts['test']])
    print(f'train+val {len(fit_paths)}  test {len(test_paths)}', flush=True)

    X_all = features(fit_paths + test_paths, cache_dir / 'features.npz')
    X_fit, X_test = X_all[:len(fit_paths)], X_all[len(fit_paths):]
    E_all = embeddings(fit_paths + test_paths, cache_dir / 'embeddings.npz')
    E_fit, E_test = E_all[:len(fit_paths)], E_all[len(fit_paths):]

    def pca_pipe(model):
        return Pipeline([('scale', StandardScaler()),
                         ('pca', PCA(n_components=128, random_state=SEED)),
                         ('model', model)])

    models = {
        'CNN': Pipeline([('scale', StandardScaler()),
                         ('model', LogisticRegression(C=1, max_iter=3000))]),
        'SVM': pca_pipe(SVC(C=1, gamma='scale', probability=True, random_state=SEED)),
        'Random Forest': pca_pipe(RandomForestClassifier(n_estimators=600, max_features='sqrt',
                                                         random_state=SEED, n_jobs=-1)),
        'Naive Bayes': pca_pipe(GaussianNB(var_smoothing=1e-9)),
        'KNN': pca_pipe(KNeighborsClassifier(n_neighbors=3, weights='distance')),
    }

    rows, per_model = [], {}
    for name, model in models.items():
        X, Xt = (E_fit, E_test) if name == 'CNN' else (X_fit, X_test)
        model.fit(X, y_fit)
        p = model.predict(Xt)
        r = classification_report(y_test, p, labels=CLASSES, output_dict=True, zero_division=0)['macro avg']
        rows.append({'model': name, 'accuracy': round(float(accuracy_score(y_test, p)), 3),
                     'precision': round(r['precision'], 3), 'recall': round(r['recall'], 3),
                     'f1': round(r['f1-score'], 3)})
        per_model[name] = {
            'report': classification_report(y_test, p, labels=CLASSES, output_dict=True,
                                            zero_division=0),
            'confusion': confusion_matrix(y_test, p, labels=CLASSES).tolist()}
        print(f'  {name}: {rows[-1]["accuracy"]:.3f}', flush=True)

    kmeans = pca_pipe(KMeans(n_clusters=len(CLASSES), n_init=20, random_state=SEED))
    ari = float(adjusted_rand_score(y_fit, kmeans.fit_predict(X_fit)))

    rows.sort(key=lambda r: -r['accuracy'])
    joblib.dump({'models': models, 'kmeans': kmeans, 'classes': CLASSES,
                 'kind': {'CNN': 'resnet', 'other': 'features'}},
                out / 'models.joblib', compress=3)
    per_class = {}
    for _, kind in fit + parts['test']:
        per_class[kind] = per_class.get(kind, 0) + 1
    (out / 'metrics.json').write_text(json.dumps({
        'best': rows[0]['model'], 'rows': rows, 'classes': CLASSES,
        'kmeans_ari': round(ari, 3), 'test_images': int(len(y_test)),
        'train_images': int(len(y_fit)),
        'per_class_counts': dict(sorted(per_class.items()))}, indent=2))
    (out / 'per_model.json').write_text(json.dumps(per_model, indent=2))
    print('best', rows[0]['model'], rows[0]['accuracy'], 'ARI', round(ari, 3), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/clean', help='cleaned data root from clean_data.py')
    ap.add_argument('--out', default='.', help='where models.joblib and the json files go')
    ap.add_argument('--splits-only', action='store_true', help='write splits.json and stop')
    args = ap.parse_args()

    out = Path(args.out)
    cache_dir = out / '.cache'
    items = image_files(args.data)
    parts = split_by_class(items)
    doc = write_splits(parts, args.data, out / 'splits.json')
    print('split', doc['counts'], flush=True)
    if args.splits_only:
        return
    cache_dir.mkdir(exist_ok=True)
    train(parts, out, cache_dir)


if __name__ == '__main__':
    main()
