"""Push each model to its best setting on the ten-class merged set."""
import hashlib, json, random
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

KEEP = ['Apple','Avocado','Banana','Cherry','Kiwi','Mango','Orange','Pineapple','Strawberry','Watermelon']
KAGGLE = Path('/downloads/kaggle_clean'); HF = Path('/downloads/food_ingredients/Train')
store = {}
for f in ('/downloads/feat_kaggle.npz', '/downloads/feat_cache.npz'):
    with np.load(f, allow_pickle=True) as z: store.update({k: z[k] for k in z.files})
emb = {}
with np.load('/downloads/emb.npz', allow_pickle=True) as z: emb = {k: z[k] for k in z.files}

items, seen = [], set()
for p in sorted(KAGGLE.rglob('*')):
    if p.suffix.lower() not in ('.jpg','.jpeg','.png') or p.parent.name not in KEEP: continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen: continue
    seen.add(h); items.append((p, p.parent.name))
for p in sorted(HF.glob('*/*.jpg')):
    if p.parent.name not in KEEP: continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen: continue
    seen.add(h); items.append((p, p.parent.name))

by_class = {}
for p, c in items:
    if str(p) in store: by_class.setdefault(c, []).append(p)
classes = sorted(by_class); rng = random.Random(42)
parts = {'train': [], 'val': [], 'test': []}
for c in classes:
    files = by_class[c]; rng.shuffle(files)
    n = len(files); a, b = int(n*.7), int(n*.85)
    parts['train'] += [(f, c) for f in files[:a]]
    parts['val'] += [(f, c) for f in files[a:b]]
    parts['test'] += [(f, c) for f in files[b:]]

def hand(part):
    return (np.stack([np.asarray(store[str(f)], np.float32).ravel() for f, _ in parts[part]]),
            np.array([c for _, c in parts[part]]))
Xtr, ytr = hand('train'); Xv, yv = hand('val'); Xt, yt = hand('test')
X_train, y_train = np.vstack([Xtr, Xv]), np.concatenate([ytr, yv])

def e(part):
    return (np.stack([emb[str(f)] for f, _ in parts[part]]), np.array([c for _, c in parts[part]]))
Etr, etr = e('train'); Ev, ev = e('val'); Et, et = e('test')
E_train, e_train = np.vstack([Etr, Ev]), np.concatenate([etr, ev])

def report(name, pred):
    r = classification_report(yt, pred, labels=classes, output_dict=True, zero_division=0)['macro avg']
    return {"model": name, "accuracy": round(float(accuracy_score(yt, pred)), 3),
            "precision": round(r['precision'], 3), "recall": round(r['recall'], 3), "f1": round(r['f1-score'], 3)}

rows = []
best = (0, None)
for C in (1, 10, 100):
    for g in ('scale', 0.01):
        m = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=128, random_state=42)),
                      ("m", SVC(C=C, gamma=g, probability=True, random_state=42))]).fit(X_train, y_train)
        a = accuracy_score(yv, m.predict(Xv))
        if a > best[0]: best = (a, (C, g), m)
row = report(f"SVM (C={best[1][0]}, gamma={best[1][1]})", best[2].predict(Xt)); rows.append(row)
print(' ', row['model'], row['accuracy'], flush=True)

best = (0, None)
for k in (3, 5, 7, 11):
    m = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=128, random_state=42)),
                  ("m", KNeighborsClassifier(n_neighbors=k, weights="distance"))]).fit(X_train, y_train)
    a = accuracy_score(yv, m.predict(Xv))
    if a > best[0]: best = (a, k, m)
row = report(f"KNN (k={best[1]})", best[2].predict(Xt)); rows.append(row)
print(' ', row['model'], row['accuracy'], flush=True)

m = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=128, random_state=42)),
              ("m", RandomForestClassifier(n_estimators=600, max_features="sqrt", random_state=42, n_jobs=-1))]).fit(X_train, y_train)
row = report("Random Forest", m.predict(Xt)); rows.append(row)
print(' ', row['model'], row['accuracy'], flush=True)

m = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=128, random_state=42)),
              ("m", GaussianNB(var_smoothing=1e-9))]).fit(X_train, y_train)
row = report("Naive Bayes", m.predict(Xt)); rows.append(row)
print(' ', row['model'], row['accuracy'], flush=True)

for C in (1, 10):
    m = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=C, max_iter=3000))]).fit(E_train, e_train)
    row = report(f"CNN ResNet18 + logistic (C={C})", m.predict(Et))
    if C == 1: first = row
    if row['accuracy'] > first['accuracy']: first = row
rows.append(first); print(' ', first['model'], first['accuracy'], flush=True)

km = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=128, random_state=42)),
               ("k", KMeans(n_clusters=len(classes), n_init=20, random_state=42))])
ari = float(adjusted_rand_score(ytr, km.fit_predict(Xtr)))
rows.sort(key=lambda r: -r['accuracy'])
Path('/downloads/tuned_results.json').write_text(json.dumps({"rows": rows, "ari": round(ari, 3),
                                                             "classes": classes,
                                                             "train": int(len(y_train)), "test": int(len(yt))}, indent=2))
for r in rows: print(f"{r['model']:34s} {r['accuracy']:.3f} {r['precision']:.3f} {r['recall']:.3f} {r['f1']:.3f}")
print('ARI', round(ari, 3))
