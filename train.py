"""Train the classifier and write the files the dashboard loads."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import data
from features import crop_fruit, describe, open_image

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT
SEED = 42
STUDIO_PER_CLASS = 150
STUDIO_TEST_PER_CLASS = 40


def features(items, workers=4):
    vectors = Parallel(n_jobs=workers)(delayed(describe)(open_image(path)) for path, _ in items)
    return np.stack(vectors), np.array([kind for _, kind in items])


def make_models():
    def prep(model):
        return Pipeline([("scale", StandardScaler()),
                         ("pca", PCA(n_components=128, random_state=SEED)),
                         ("model", model)])
    return {
        "SVM": prep(SVC(C=10, gamma="scale", probability=True, random_state=SEED)),
        "KNN": prep(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "Random Forest": prep(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        "Logistic Regression": prep(LogisticRegression(max_iter=3000)),
    }


def thumbnails(real_train):
    """One small picture per class, so the dashboard can show what it supports."""
    seen, out = {}, []
    for path, kind in real_train:
        if kind not in seen:
            seen[kind] = True
            out.append({"class": kind, "image": open_image(path).convert("RGB").resize((160, 160)).tobytes(),
                        "size": 160})
    return out


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    print("collecting images", flush=True)
    studio = data.studio_images(data.STUDIO, STUDIO_PER_CLASS)
    studio_test = data.studio_images(data.STUDIO_TEST, STUDIO_TEST_PER_CLASS, seed=7)
    real_train, real_val, real_test = data.split_real()
    print(f"studio {len(studio)} | studio test {len(studio_test)} | real "
          f"{len(real_train)}/{len(real_val)}/{len(real_test)}", flush=True)

    print("extracting features", flush=True)
    Xs, ys = features(studio)
    Xst, yst = features(studio_test)
    Xr, yr = features(real_train)
    Xv, yv = features(real_val)
    Xt, yt = features(real_test)
    classes = sorted(set(ys) | set(yr))
    repeat = 4  # real photos are rare, so they count four times each
    Xr, yr = np.vstack([Xr] * repeat), np.concatenate([yr] * repeat)

    print("comparing models", flush=True)
    rows = []
    for name, model in make_models().items():
        model.fit(np.vstack([Xs, Xr]), np.concatenate([ys, yr]))
        rows.append({"model": name,
                     "real_validation_accuracy": accuracy_score(yv, model.predict(Xv)),
                     "studio_test_accuracy": accuracy_score(yst, model.predict(Xst))})
        print(f"  {name}: {rows[-1]['real_validation_accuracy']:.3f} real / "
              f"{rows[-1]['studio_test_accuracy']:.3f} studio", flush=True)
    table = pd.DataFrame(rows).sort_values("real_validation_accuracy", ascending=False)
    table.to_csv(ARTIFACTS / "model_comparison.csv", index=False)
    best = str(table.iloc[0]["model"])

    print(f"fitting {best} on everything except the real test split", flush=True)
    model = make_models()[best]
    model.fit(np.vstack([Xs, Xr, Xv]), np.concatenate([ys, yr, yv]))

    predicted = model.predict(Xt)
    report = classification_report(yt, predicted, labels=classes, output_dict=True, zero_division=0)
    metrics = {
        "model": best,
        "classes": classes,
        "real_test_accuracy": float(accuracy_score(yt, predicted)),
        "real_test_images": int(len(yt)),
        "studio_test_accuracy": float(accuracy_score(yst, model.predict(Xst))),
        "studio_test_images": int(len(yst)),
        "real_train_images": int(len(yr)),
        "real_validation_images": int(len(yv)),
        "studio_train_images": int(len(ys)),
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                          "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                      for k, v in report.items() if isinstance(v, dict) and k in classes},
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(report).T.to_csv(ARTIFACTS / "classification_report.csv")
    pd.DataFrame(confusion_matrix(yt, predicted, labels=classes), index=classes,
                 columns=classes).to_csv(ARTIFACTS / "confusion_matrix.csv")

    print("clustering", flush=True)
    X_all = np.vstack([Xs, Xr, Xv])
    y_all = np.concatenate([ys, yr, yv])
    clusterer = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=128, random_state=SEED)),
                          ("kmeans", KMeans(n_clusters=len(classes), n_init=10, random_state=SEED))])
    labels = clusterer.fit_predict(X_all)
    embedding = clusterer[:-1].transform(X_all)
    metrics["clustering"] = {"k": len(classes), "adjusted_rand_index": float(adjusted_rand_score(y_all, labels)),
                             "silhouette": float(silhouette_score(embedding, labels, sample_size=2000,
                                                                  random_state=SEED))}
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    bundle = {"name": best, "version": "fruit10-v1", "classes": classes, "estimator": model,
              "prototypes": thumbnails(real_train), "metrics": metrics}
    joblib.dump(bundle, ARTIFACTS / "best_model.joblib")
    joblib.dump(clusterer, ARTIFACTS / "kmeans.joblib")
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    print("per class:")
    for kind, row in metrics["per_class"].items():
        print(f"  {kind:11s} precision {row['precision']:.2f} recall {row['recall']:.2f} n={row['support']}")


if __name__ == "__main__":
    main()
