"""Merged set: cleaned Kaggle photos + the Hugging Face photos, union of classes."""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/downloads/fruit-classifier')
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, adjusted_rand_score, classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from cnn import SmallCNN

KAGGLE = Path('/downloads/kaggle_clean')
HF = Path('/downloads/food_ingredients/Train')
store = {}
for f in ('/downloads/feat_kaggle.npz', '/downloads/feat_cache.npz'):
    with np.load(f, allow_pickle=True) as z:
        store.update({k: z[k] for k in z.files})

items, seen = [], set()
for p in sorted(KAGGLE.rglob('*')):
    if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'): continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen: continue
    seen.add(h); items.append((p, p.parent.name, str(p)))
for p in sorted(HF.glob('*/*.jpg')):
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen: continue
    seen.add(h)
    key = str(p).replace('/downloads/food_ingredients/', '/downloads/fruit-classifier/data/food_ingredients/')
    if key in store:
        items.append((p, p.parent.name, key))

by_class = {}
for p, c, key in items:
    if key in store: by_class.setdefault(c, []).append((p, key))
KEEP = ['Apple','Avocado','Banana','Cherry','Kiwi','Mango','Orange','Pineapple','Strawberry','Watermelon']
classes = sorted(c for c in by_class if c in KEEP)
rng = random.Random(42)
parts = {'train': [], 'val': [], 'test': []}
for c in classes:
    files = by_class[c]; rng.shuffle(files)
    n = len(files); a, b = int(n*.7), int(n*.85)
    parts['train'] += [(f, c, k) for f, k in files[:a]]
    parts['val'] += [(f, c, k) for f, k in files[a:b]]
    parts['test'] += [(f, c, k) for f, k in files[b:]]
print('classes', len(classes), {k: len(v) for k, v in parts.items()}, flush=True)
print('per class', {c: len(v) for c, v in sorted(by_class.items())}, flush=True)

def Xy(part):
    X = np.stack([np.asarray(store[k], np.float32).ravel() for _, _, k in parts[part]])
    return X, np.array([c for _, c, _ in parts[part]])

Xtr, ytr = Xy('train'); Xv, yv = Xy('val'); Xt, yt = Xy('test')
X_train, y_train = np.vstack([Xtr, Xv]), np.concatenate([ytr, yv])

def prep(m):
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=128, random_state=42)), ("model", m)])

models = {"SVM": prep(SVC(C=10, gamma="scale", probability=True, random_state=42)),
          "Naive Bayes": prep(GaussianNB()),
          "KNN": prep(KNeighborsClassifier(n_neighbors=7, weights="distance")),
          "Random Forest": prep(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))}
rows, preds = [], {}
for name, m in models.items():
    m.fit(X_train, y_train); p = m.predict(Xt); preds[name] = p
    r = classification_report(yt, p, labels=classes, output_dict=True, zero_division=0)['macro avg']
    rows.append({"model": name, "accuracy": round(float(accuracy_score(yt, p)), 3),
                 "precision": round(r['precision'], 3), "recall": round(r['recall'], 3), "f1": round(r['f1-score'], 3)})
    print(' ', name, rows[-1]['accuracy'], flush=True)

cnn = SmallCNN(classes, epochs=4).fit([str(f) for f, _, _ in parts['train'] + parts['val']],
                                      [c for _, c, _ in parts['train'] + parts['val']], repeat=1)
pc = np.array(cnn.predict([str(f) for f, _, _ in parts['test']])); preds['CNN'] = pc
r = classification_report(yt, pc, labels=classes, output_dict=True, zero_division=0)['macro avg']
rows.append({"model": "CNN", "accuracy": round(float(accuracy_score(yt, pc)), 3),
             "precision": round(r['precision'], 3), "recall": round(r['recall'], 3), "f1": round(r['f1-score'], 3)})
print('  CNN', rows[-1]['accuracy'], flush=True)

km = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=128, random_state=42)),
               ("kmeans", KMeans(n_clusters=len(classes), n_init=10, random_state=42))])
ari = float(adjusted_rand_score(ytr, km.fit_predict(Xtr)))
rows.sort(key=lambda x: -x['accuracy'])
out = {"classes": classes, "train_images": int(len(y_train)), "test_images": int(len(yt)),
       "rows": rows, "kmeans_ari": round(ari, 3),
       "per_class": {c: len(v) for c, v in sorted(by_class.items())},
       "per_model": {k: {"report": classification_report(yt, v, labels=classes, output_dict=True, zero_division=0),
                         "confusion": confusion_matrix(yt, v, labels=classes).tolist()} for k, v in preds.items()}}
Path('/downloads/merged10_results.json').write_text(json.dumps(out, indent=2))
for r in rows: print(f"{r['model']:14s} {r['accuracy']:.3f} {r['precision']:.3f} {r['recall']:.3f} {r['f1']:.3f}")
print('ARI', round(ari, 3))
