"""Fruit recognition dashboard: one photo in, six models' answers side by side.

Run it with:  python app.py     then open http://localhost:5000
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from PIL import Image

from features import describe

BASE = Path(__file__).resolve().parent
CLASSES = ["Apple", "Banana", "Grapes", "Kiwi", "Lemon",
           "Mango", "Orange", "Pear", "Pineapple", "Strawberry"]
NAMES = {"svm": "SVM", "cnn": "CNN", "random_forest": "Random Forest",
         "naive_bayes": "Naive Bayes", "knn": "KNN"}
KINDS = {"svm": "Classical ML", "random_forest": "Classical ML", "naive_bayes": "Classical ML",
         "knn": "Classical ML", "cnn": "Deep Learning", "kmeans": "Unsupervised"}

app = Flask(__name__)
BUNDLE = joblib.load(BASE / "models.joblib")
models = {key: BUNDLE[key] for key in NAMES}
clusterer = BUNDLE["kmeans"]
metrics = json.loads((BASE / "metrics.json").read_text())
per_model = json.loads((BASE / "per_model.json").read_text())


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fruit Recognition</title>
<style>
 :root { --ink:#12161c; --muted:#6b7684; --line:#e3e7ee; --best:#0a7d43; --pick:#e8f2ff; --pickline:#2f6fd0; }
 * { box-sizing:border-box; }
 body { margin:0; font:15px/1.45 -apple-system,Segoe UI,Roboto,sans-serif; color:var(--ink); background:#f6f7fa; }
 header { background:#fff; border-bottom:1px solid var(--line); padding:18px 26px; }
 header h1 { margin:0; font-size:20px; }
 header p { margin:4px 0 0; color:var(--muted); font-size:13px; }
 .wrap { max-width:1180px; margin:0 auto; padding:22px 26px 60px; }
 .tabs { display:flex; gap:8px; margin-bottom:18px; }
 .tab { padding:8px 16px; border-radius:999px; border:1px solid var(--line); background:#fff; cursor:pointer; font-size:14px; }
 .tab.on { background:var(--ink); color:#fff; border-color:var(--ink); }
 .panel { display:none; } .panel.on { display:block; }
 .top { display:grid; grid-template-columns:1fr 320px; gap:18px; align-items:start; }
 .card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px; }
 .drop { border:2px dashed var(--line); border-radius:12px; padding:26px; text-align:center; color:var(--muted); }
 .drop input { margin-top:10px; }
 #preview { max-width:100%; border-radius:10px; display:none; margin-top:14px; }
 h2 { font-size:15px; margin:0 0 10px; }
 .fruitlist { display:grid; grid-template-columns:repeat(2,1fr); gap:6px; }
 .fruit { padding:7px 10px; border:1px solid var(--line); border-radius:8px; font-size:13px; background:#fbfcfe; }
 .fruit.hit { background:var(--pick); border-color:var(--pickline); font-weight:600; }
 .grid { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:18px; }
 .m { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px; }
 .m h3 { margin:0; font-size:14px; display:flex; justify-content:space-between; align-items:center; }
 .m .kind { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.04em; }
 .m .pick { margin:10px 0 8px; font-size:17px; font-weight:650; }
 .m .conf { color:var(--muted); font-size:12px; }
 .m .fruitlist { grid-template-columns:1fr 1fr; }
 table { width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line); border-radius:12px; overflow:hidden; }
 th, td { padding:9px 12px; text-align:right; border-bottom:1px solid var(--line); font-size:13px; }
 th:first-child, td:first-child { text-align:left; }
 th { background:#fafbfd; font-weight:600; color:var(--muted); }
 tr.best td { background:#f2fbf6; font-weight:600; }
 .badge { background:var(--best); color:#fff; font-size:11px; padding:2px 8px; border-radius:999px; margin-left:8px; }
 details { background:#fff; border:1px solid var(--line); border-radius:10px; padding:10px 14px; margin-top:10px; }
 summary { cursor:pointer; font-size:13px; font-weight:600; }
 .cm { border-collapse:collapse; margin-top:10px; font-size:11px; }
 .cm td, .cm th { padding:4px 6px; border:1px solid var(--line); text-align:center; }
 .note { color:var(--muted); font-size:12px; margin-top:10px; }
</style>
</head>
<body>
<header>
  <h1>Fruit Recognition</h1>
  <p>{{ classes|length }} fruit types · {{ names|length }} classifiers and 1 clustering model · test accuracy {{ "%.1f"|format(metrics.test_accuracy*100) }}% ({{ metrics.model }})</p>
</header>
<div class="wrap">
  <div class="tabs">
    <div class="tab on" data-p="predict">Predict</div>
    <div class="tab" data-p="eval">Evaluation</div>
  </div>

  <div class="panel on" id="predict">
    <div class="top">
      <div class="card">
        <h2>Upload a photo</h2>
        <div class="drop">
          Drop a fruit photo here or choose a file
          <br><input type="file" id="file" accept="image/*">
        </div>
        <img id="preview">
      </div>
      <div class="card">
        <h2>The ten fruits</h2>
        <div class="fruitlist" id="fruitlist">
          {% for c in classes %}<div class="fruit" data-f="{{ c }}">{{ c }}</div>{% endfor %}
        </div>
        <div class="note">Each model below highlights the fruit it picked from this list.</div>
      </div>
    </div>
    <div class="grid" id="cards"></div>
  </div>

  <div class="panel" id="eval">
    <h2>Every model on the held-out test split ({{ metrics.test_images }} photos)</h2>
    <table>
      <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>
      {% for row in table %}
        <tr class="{{ 'best' if row.name == metrics.model else '' }}">
          <td>{{ row.name }}{% if row.name == metrics.model %}<span class="badge">best</span>{% endif %}</td>
          {% if row.accuracy is none %}
          <td colspan="4">clustering, not a classifier: adjusted Rand index {{ "%.2f"|format(metrics.clustering.adjusted_rand_index) }}</td>
          {% else %}
          <td>{{ "%.3f"|format(row.accuracy) }}</td>
          <td>{{ "%.3f"|format(row.precision) }}</td>
          <td>{{ "%.3f"|format(row.recall) }}</td>
          <td>{{ "%.3f"|format(row.f1) }}</td>
          {% endif %}
        </tr>
      {% endfor %}
      </tbody>
    </table>
    <div class="note">K-means is clustering, not a classifier: its score is the adjusted Rand index, {{ "%.2f"|format(metrics.clustering.adjusted_rand_index) }}, not accuracy.</div>
    {% for row in table if row.confusion %}
    <details>
      <summary>{{ row.name }} · confusion matrix (rows = truth, columns = prediction)</summary>
      <table class="cm">
        <tr><th></th>{% for c in classes %}<th>{{ c[:4] }}</th>{% endfor %}</tr>
        {% for line in row.confusion %}
        <tr><th>{{ classes[loop.index0][:4] }}</th>{% for v in line %}<td>{{ v }}</td>{% endfor %}</tr>
        {% endfor %}
      </table>
    </details>
    {% endfor %}
  </div>
</div>
<script>
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.remove('on'));
  document.querySelectorAll('.panel').forEach(x => x.classList.remove('on'));
  t.classList.add('on');
  document.getElementById(t.dataset.p).classList.add('on');
});
const classes = {{ classes|tojson }};
document.getElementById('file').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  document.getElementById('preview').src = URL.createObjectURL(f);
  document.getElementById('preview').style.display = 'block';
  const fd = new FormData(); fd.append('image', f);
  const res = await fetch('/predict', { method: 'POST', body: fd });
  const data = await res.json();
  document.getElementById('cards').innerHTML = data.results.map(r => `
    <div class="m">
      <h3>${r.model}<span class="kind">${r.type}</span></h3>
      <div class="pick">${r.prediction}</div>
      <div class="conf">${r.confidence != null ? (r.confidence*100).toFixed(1) + '% confident' : 'cluster label'}</div>
      <div class="fruitlist">${classes.map(c => `<div class="fruit ${c === r.prediction ? 'hit' : ''}">${c}</div>`).join('')}</div>
    </div>`).join('');
};
</script>
</body>
</html>
"""


def table_rows():
    rows = []
    for key, name in NAMES.items():
        report = per_model[name]["report"]
        macro = report["macro avg"]
        rows.append({"name": name, "accuracy": per_model[name]["accuracy"],
                     "precision": macro["precision"], "recall": macro["recall"],
                     "f1": macro["f1-score"],
                     "confusion": per_model[name]["confusion"]})
    rows = sorted(rows, key=lambda r: -r["accuracy"])
    rows.append({"name": "K-Means", "accuracy": None, "precision": None, "recall": None, "f1": None,
                 "confusion": None})
    return rows


@app.route("/")
def home():
    return render_template_string(PAGE, classes=CLASSES, names=NAMES, metrics=metrics, table=table_rows())


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    image = Image.open(request.files["image"]).convert("RGB")
    vector = describe(image).reshape(1, -1)
    results = []
    for key, name in NAMES.items():
        model = models[key]
        if key == "cnn":
            probability = model.predict_proba([image])[0]
            pick = model.classes_[int(probability.argmax())]
            confidence = float(probability.max())
        else:
            probability = model.predict_proba(vector)[0]
            pick = model.classes_[int(probability.argmax())]
            confidence = float(probability.max())
        results.append({"model": name, "type": KINDS[key], "prediction": str(pick),
                        "confidence": round(confidence, 3)})
    cluster = int(clusterer.predict(vector)[0])
    results.append({"model": "K-Means", "type": KINDS["kmeans"],
                    "prediction": str(CLUSTER_NAMES.get(cluster, CLASSES[0])), "confidence": None})
    results.sort(key=lambda r: r["model"])
    return jsonify({"results": results, "classes": CLASSES})


CLUSTER_NAMES = {}


def label_clusters():
    """Name each cluster after the fruit that most of its training photos belong to."""
    import data
    from train import features
    train, _, _ = data.split()
    X, y = features(train)
    labels = clusterer.predict(X)
    for cluster in set(labels):
        fruits = [f for f, l in zip(y, labels) if l == cluster]
        if fruits:
            CLUSTER_NAMES[cluster] = max(set(fruits), key=fruits.count)


if __name__ == "__main__":
    label_clusters()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
