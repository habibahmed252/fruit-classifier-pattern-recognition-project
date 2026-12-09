"""Fruit recognition dashboard: one photo, six models side by side.

Run it with:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from features import describe

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Fruit Recognition", layout="wide")


@st.cache_resource
def load():
    model_file = BASE / "models.joblib"
    if not model_file.exists():
        model_file = BASE / "10-models.joblib"  # the copy committed on 8 December
    bundle = joblib.load(model_file)
    weights = ResNet18_Weights.DEFAULT
    backbone = resnet18(weights=weights).eval()
    backbone.fc = torch.nn.Identity()
    return bundle, backbone, weights.transforms(), json.loads((BASE / "metrics.json").read_text()), \
        json.loads((BASE / "per_model.json").read_text())


bundle, backbone, prep, metrics, per_model = load()
classes = bundle["classes"]
models = bundle["models"]
order = ["CNN", "SVM", "Random Forest", "Naive Bayes", "KNN", "K-Means"]


def embedding(image):
    with torch.no_grad():
        return backbone(torch.stack([prep(image.convert("RGB"))])).numpy()


def predict_all(image):
    """One pick per model, plus the probability behind it where the model gives one."""
    out = {}
    vector = describe(image).reshape(1, -1)
    for name, model in models.items():
        X = embedding(image) if name == "CNN" else vector
        probability = model.predict_proba(X)[0]
        best = int(probability.argmax())
        out[name] = (str(model.classes_[best]), float(probability[best]))
    cluster = int(bundle["kmeans"].predict(vector)[0])
    out["K-Means"] = (str(classes[cluster % len(classes)]), None)
    return out


st.title("Fruit Recognition")
st.caption(f"{len(classes)} fruit types · six models on the same photo · best model "
           f"{metrics['best']} at {metrics['rows'][0]['accuracy']:.0%} on {metrics['test_images']} unseen photos")

upload_tab, eval_tab = st.tabs(["Predict", "Evaluation"])

with upload_tab:
    upload = st.file_uploader("Upload a fruit photo", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        st.info("Pick a photo. Every model then shows its own pick, highlighted in the list of ten fruits.")
    else:
        image = Image.open(upload)
        left, right = st.columns([1, 1])
        left.image(image, caption=upload.name, width="stretch")
        picks = predict_all(image)
        best_name, best_conf = picks[metrics["best"]]
        with right:
            st.success(f"{metrics['best']} says {best_name}" +
                       (f" · {best_conf:.0%} confident" if best_conf is not None else ""))
            st.caption("This is the model the app relies on. The other five are shown below for comparison.")
        columns = st.columns(3)
        for column, name in zip(columns * 2, order):
            pick, confidence = picks[name]
            with column:
                with st.container(border=True):
                    st.markdown(f"**{name}**" + (" · best" if name == metrics["best"] else ""))
                    st.markdown(f"### {pick}")
                    if confidence is not None:
                        st.caption(f"{confidence:.0%} confident")
                    st.dataframe(pd.DataFrame({"fruit": classes,
                                               "pick": [("◀ " if c == pick else "") for c in classes]}),
                                 hide_index=True, width="stretch")

with eval_tab:
    table = pd.DataFrame(metrics["rows"]).rename(columns={
        "model": "Model", "accuracy": "Accuracy", "precision": "Precision",
        "recall": "Recall", "f1": "F1"})
    table["Model"] = [f"{m}  (best)" if m == metrics["best"] else m for m in table["Model"]]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"K-Means is clustering, not a classifier: adjusted Rand index {metrics['kmeans_ari']}. "
               f"Test split: {metrics['test_images']} photos never trained on.")
    st.caption("The CNN uses a ResNet18 backbone pretrained on ImageNet as a feature extractor with a "
               "logistic classifier on top. A CNN trained from scratch on this many photos reaches about 47%.")
    for name in order:
        if name not in per_model:
            continue
        with st.expander(f"{name} · confusion matrix (rows = truth, columns = prediction)"):
            st.dataframe(pd.DataFrame(per_model[name]["confusion"], index=classes, columns=classes),
                         width="stretch")
