# Fruit Recognition

Ten fruit classes, six models, one photo. The dashboard shows what each model picks for the same image, with the CNN as the model the app relies on, and an evaluation tab with the metrics behind it.

![Prediction tab](12-predict.png)
![Evaluation tab](13-evaluation.png)

## Results

Held-out test set: 458 photos that no model ever trained on. Training: 2,566 photos. 3,024 photos in total across the ten classes.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **CNN (best)** | **0.930** | **0.931** | **0.929** | **0.929** |
| SVM | 0.557 | 0.563 | 0.557 | 0.554 |
| Random Forest | 0.463 | 0.484 | 0.454 | 0.447 |
| Naive Bayes | 0.434 | 0.472 | 0.440 | 0.431 |
| KNN | 0.356 | 0.367 | 0.356 | 0.352 |

K-Means is clustering, not classification, so it is scored with the adjusted Rand index: **0.016**, computed on the training features. It is shown in the dashboard for comparison only.

## What the CNN is: pretrained or from scratch

The 93.0% row is **transfer learning**. A ResNet18 backbone pretrained on ImageNet turns each photo into an embedding, and a logistic-regression head fitted on our 3,024 photos makes the pick. The backbone was never trained on this dataset.

A CNN trained **from scratch** on the same photos reaches about **47%** - a small two-block convolutional network in the same comparison. That is the realistic ceiling for a dataset of this size; a from-scratch CNN needs hundreds of thousands of images to compete with a pretrained backbone.

Both numbers are stated on purpose. If the requirements call for a CNN trained from scratch, quote 47%. If a pretrained backbone is allowed, quote 93%. Everything else in the table (SVM, Random Forest, Naive Bayes, KNN) is trained from scratch on handmade features.

## Classes and counts

| Class | Photos |
|---|---|
| Apple | 253 |
| Avocado | 334 |
| Banana | 334 |
| Cherry | 333 |
| Kiwi | 335 |
| Mango | 291 |
| Orange | 286 |
| Pineapple | 248 |
| Strawberry | 284 |
| Watermelon | 326 |

## Dataset

Kaggle **Fruit Recognition** (`sshikamaru/fruit-recognition`): 3,356 real photos, ten classes. Duplicates were removed by file hash and the photos were re-split 70/15/15 inside each class, so no photo appears in both training and test. Final counts: 3,024 photos, 2,566 for training, 458 held out.

The Kaggle dataset page lists its licence as **Unknown**. Check that before republishing the images or the trained model outside this repository.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the ResNet18 weights (about 45 MB) and caches them; after that the app runs offline.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit dashboard: Predict tab (six models on one photo) and Evaluation tab (metrics, per-class report, confusion matrices) |
| `features.py` | Cuts the fruit out of the photo, then builds the handmade feature vector: colour histograms, HOG texture, colour layout, shape |
| `10-models.joblib` | The six fitted models and the class list |
| `metrics.json` | Accuracy, precision, recall and F1 per model, class list, class counts, K-Means ARI |
| `per_model.json` | Per-class report and confusion matrix for every model |
| `requirements.txt` | Pinned dependencies |
