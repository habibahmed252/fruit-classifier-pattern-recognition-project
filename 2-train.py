"""Train the six models and write the files the dashboard loads.

SVM, Naive Bayes, KNN and Random Forest see the handmade feature vector.
The CNN sees the cropped 64x64 photo.
K-means is clustering, so it gets ARI instead of accuracy.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import data
from cnn import SmallCNN
from features import describe, open_image

ARTIFACTS = Path(__file__).resolve().parent
SEED = 42


CACHE = Path("/downloads/feat_cache.npz")


def features(items):
    """Feature vectors, read from the cache when the photo has been seen before."""
    store = {}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=True) as z:
            store = {k: z[k] for k in z.files}
    vectors = []
    for path, _ in items:
        hit = store.get(str(path))
        vectors.append(np.asarray(hit, np.float32).ravel() if hit is not None
                       else describe(open_image(path)))
    return np.stack(vectors), np.array([kind for _, kind in items])


def make_models():
    def prep(model):
        return Pipeline([("scale", StandardScaler()),
                         ("pca", PCA(n_components=128, random_state=SEED)), ("model", model)])
    return {
        "SVM": prep(SVC(C=10, gamma="scale", probability=True, random_state=SEED)),
        "Naive Bayes": prep(GaussianNB()),
        "KNN": prep(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "Random Forest": prep(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
    }


def main():
    train, val, test = data.split()
    classes = list(data.CLASSES)
    print(f"train {len(train)} val {len(val)} test {len(test)}", flush=True)
    Xtr, ytr = features(train)
    Xv, yv = features(val)
    Xt, yt = features(test)
    X_train, y_train = np.vstack([Xtr, Xv]), np.concatenate([ytr, yv])

    rows, models = [], {}
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        models[name] = model
        rows.append({"model": name,
                     "test_accuracy": round(float(accuracy_score(yt, model.predict(Xt))), 3)})
        print(f"  {name}: {rows[-1]['test_accuracy']:.3f}", flush=True)

    cnn = SmallCNN(classes, epochs=8).fit([p for p, _ in train + val], [k for _, k in train + val], repeat=2)
    models["CNN"] = cnn
    rows.append({"model": "CNN",
                 "test_accuracy": round(float(accuracy_score(yt, cnn.predict([p for p, _ in test]))), 3)})
    print(f"  CNN: {rows[-1]['test_accuracy']:.3f}", flush=True)

    table = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
    table.to_csv(ARTIFACTS / "model_comparison.csv", index=False)
    best = str(table.iloc[0]["model"])
    estimator = models[best]
    kind = "cnn" if best == "CNN" else "sklearn"
    predicted = np.array(cnn.predict([p for p, _ in test])) if kind == "cnn" else estimator.predict(Xt)

    clusterer = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=128, random_state=SEED)),
                          ("kmeans", KMeans(n_clusters=len(classes), n_init=10, random_state=SEED))])
    ari = float(adjusted_rand_score(ytr, clusterer.fit_predict(Xtr)))
    joblib.dump(clusterer, ARTIFACTS / "kmeans.joblib")

    report = classification_report(yt, predicted, labels=classes, output_dict=True, zero_division=0)
    per_model = {}
    for name, model in models.items():
        p = np.array(cnn.predict([x for x, _ in test])) if name == "CNN" else model.predict(Xt)
        per_model[name] = {
            "accuracy": round(float(accuracy_score(yt, p)), 3),
            "report": classification_report(yt, p, labels=classes, output_dict=True, zero_division=0),
            "confusion": confusion_matrix(yt, p, labels=classes).tolist()}
    metrics = {
        "model": best, "version": "fruit10-v4", "classes": classes,
        "test_accuracy": float(accuracy_score(yt, predicted)), "test_images": int(len(yt)),
        "train_images": int(len(train) + len(val)), "protocol": "70/15/15 split inside each class",
        "clustering": {"k": len(classes), "adjusted_rand_index": round(ari, 3)},
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                          "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                      for k, v in report.items() if isinstance(v, dict) and k in classes},
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ARTIFACTS / "per_model.json").write_text(json.dumps(per_model, indent=2))
    pd.DataFrame(report).T.to_csv(ARTIFACTS / "classification_report.csv")
    pd.DataFrame(confusion_matrix(yt, predicted, labels=classes), index=classes,
                 columns=classes).to_csv(ARTIFACTS / "confusion_matrix.csv")
    for name, model in models.items():
        joblib.dump({"name": name, "classes": classes, "kind": "cnn" if name == "CNN" else "sklearn",
                     "estimator": model}, ARTIFACTS / f"model_{name.replace(' ', '_').lower()}.joblib")
    print(table.to_string(index=False))
    print("ARI", round(ari, 3), "| best", best, flush=True)


if __name__ == "__main__":
    main()
