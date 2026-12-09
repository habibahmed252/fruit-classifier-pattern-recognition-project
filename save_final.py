"""Train the six final models on the ten-class set and save what the app loads."""
import hashlib, json, random
from pathlib import Path
import joblib, numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

KEEP = ['Apple','Avocado','Banana','Cherry','Kiwi','Mango','Orange','Pineapple','Strawberry','Watermelon']
store = {}
for f in ('/downloads/feat_kaggle.npz', '/downloads/feat_cache.npz'):
    with np.load(f, allow_pickle=True) as z: store.update({k: z[k] for k in z.files})
with np.load('/downloads/emb.npz', allow_pickle=True) as z: emb = {k: z[k] for k in z.files}
items, seen = [], set()
for root in ('/downloads/kaggle_clean', '/downloads/food_ingredients/Train'):
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower() not in ('.jpg','.jpeg','.png') or p.parent.name not in KEEP: continue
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
    parts['train'] += [(f, c) for f in files[:a]]; parts['val'] += [(f, c) for f in files[a:b]]; parts['test'] += [(f, c) for f in files[b:]]
def hand(part):
    return (np.stack([np.asarray(store[str(f)], np.float32).ravel() for f, _ in parts[part]]), np.array([c for _, c in parts[part]]))
def deep(part):
    return (np.stack([emb[str(f)] for f, _ in parts[part]]), np.array([c for _, c in parts[part]]))
Xtr, ytr = hand('train'); Xv, yv = hand('val'); Xt, yt = hand('test')
X_train, y_train = np.vstack([Xtr, Xv]), np.concatenate([ytr, yv])
Etr, etr = deep('train'); Ev, ev = deep('val'); Et, et = deep('test')
E_train, e_train = np.vstack([Etr, Ev]), np.concatenate([etr, ev])

def pca_pipe(m):
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=128, random_state=42)), ("model", m)])

models = {
    "CNN": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=1, max_iter=3000))]),
    "SVM": pca_pipe(SVC(C=1, gamma="scale", probability=True, random_state=42)),
    "Random Forest": pca_pipe(RandomForestClassifier(n_estimators=600, max_features="sqrt", random_state=42, n_jobs=-1)),
    "Naive Bayes": pca_pipe(GaussianNB(var_smoothing=1e-9)),
    "KNN": pca_pipe(KNeighborsClassifier(n_neighbors=3, weights="distance")),
}
rows, per_model = [], {}
for name, m in models.items():
    X, Xt_, y = (E_train, Et, e_train) if name == "CNN" else (X_train, Xt, y_train)
    m.fit(X, y)
    p = m.predict(Xt_)
    r = classification_report(yt, p, labels=classes, output_dict=True, zero_division=0)['macro avg']
    rows.append({"model": name, "accuracy": round(float(accuracy_score(yt, p)), 3),
                 "precision": round(r['precision'], 3), "recall": round(r['recall'], 3), "f1": round(r['f1-score'], 3)})
    per_model[name] = {"report": classification_report(yt, p, labels=classes, output_dict=True, zero_division=0),
                       "confusion": confusion_matrix(yt, p, labels=classes).tolist()}
    print(' ', name, rows[-1]['accuracy'], flush=True)
km = pca_pipe(KMeans(n_clusters=len(classes), n_init=20, random_state=42))
ari = float(adjusted_rand_score(ytr, km.fit_predict(Xtr)))
rows.sort(key=lambda r: -r['accuracy'])
B = Path('/downloads/fruit-app2'); B.mkdir(exist_ok=True)
joblib.dump({"models": models, "kmeans": km, "classes": classes, "kind": {"CNN": "resnet", "other": "features"}},
            B / 'models.joblib', compress=3)
(B / 'metrics.json').write_text(json.dumps({"best": rows[0]['model'], "rows": rows, "classes": classes,
    "kmeans_ari": round(ari, 3), "test_images": int(len(yt)), "train_images": int(len(y_train)),
    "per_class_counts": {c: len(v) for c, v in sorted(by_class.items())}}, indent=2))
(B / 'per_model.json').write_text(json.dumps(per_model, indent=2))
print(rows[0]['model'], rows[0]['accuracy'], 'ARI', round(ari, 3))
