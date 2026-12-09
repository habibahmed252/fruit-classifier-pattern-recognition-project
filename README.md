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

A CNN trained **from scratch** on the same photos reaches about **47%** - a small two-block convolutional network in the same comparison (`cnn.py`). That is the realistic ceiling for a dataset of this size; a from-scratch CNN needs hundreds of thousands of images to compete with a pretrained backbone.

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

Kaggle **Fruit Classification** (`jeckyhindrawan/fruit-classification`), version 7: 3,356 real photos in ten class folders (2,301 in `train/`, 1,025 in `test/`, and 30 in `predict/` which are not used). The dataset page lists the licence as **Unknown** - check that before republishing the images or the trained model outside this repository.

`clean_data.py` turns that download into the 3,024-photo set behind the numbers:

- 1 unreadable file dropped;
- 182 duplicates dropped - byte-identical ones by md5 of the file bytes, near-duplicates by dhash (a 64-bit difference hash, Hamming distance <= 2, compared inside each class);
- class folders normalised (`pinenapple` -> Pineapple, `stawberries` and `strawberries` -> Strawberry, `Apple` and `apple` -> Apple);
- 3,143 photos survive deduplication, and 3,024 files land in the cleaned tree: `train/` and `test/` sometimes hold the same file name for two different photos, so `shutil.copy` overwrites 119 of them. Every number here is computed on the 3,024 files that are actually on disk.

The split is 70/15/15 inside each class with `random.Random(42)`, and the models are fitted on train + val (2,566 photos) and scored on test (458). `splits.json` lists every photo with its class and its split, so the same 2,566 / 458 can be rebuilt.

## Rebuild the models

```
python clean_data.py --src data/raw/dataset-4 --out data/clean && python train.py --data data/clean
```

`clean_data.py` needs the unzipped Kaggle download (`dataset-4/` with `train/` and `test/` inside). `train.py` writes `splits.json`, `models.joblib`, `metrics.json` and `per_model.json`. The first full run downloads the ResNet18 weights (about 45 MB) and caches the features and embeddings in `.cache/`, so a second run is much faster. `python train.py --data data/clean --splits-only` writes `splits.json` alone and needs only numpy and Pillow.

## Run the dashboard

```
pip install -r requirements.txt
streamlit run app.py
```

`app.py` loads `models.joblib` when it is there and falls back to `10-models.joblib`, which is the copy committed on 8 December.

## Files

| File | What it does |
|---|---|
| `clean_data.py` | Deduplicates the raw Kaggle download by hash (md5 + dhash), normalises the class folders, writes the cleaned 70/15/15 tree |
| `train.py` | The whole training chain: split, handmade features, ResNet18 embeddings, the six models, `splits.json`, `metrics.json`, `per_model.json`, `models.joblib` |
| `features.py` | Cuts the fruit out of the photo, then builds the handmade feature vector: colour histograms, HOG texture, colour layout, shape |
| `cnn.py` | The small from-scratch CNN (two conv blocks) used for the 47% comparison |
| `splits.json` | Every photo, its class and its split (train / val / test), plus the counts per class |
| `app.py` | Streamlit dashboard: Predict tab (six models on one photo) and Evaluation tab (metrics, per-class report, confusion matrices) |
| `10-models.joblib` | The six fitted models and the class list |
| `metrics.json` | Accuracy, precision, recall and F1 per model, class list, class counts, K-Means ARI |
| `per_model.json` | Per-class report and confusion matrix for every model |
| `requirements.txt` | Pinned dependencies |

The scripts from the 8 December working run are kept as they were, with absolute paths: `data.py` (the earlier Hugging Face set, ten other classes), `merged10.py` (first pass over the merged set), `tune_all.py` (the grid that chose the SVM and KNN settings), `save_final.py` (the run that wrote the committed metrics) and `emb_resnet.py` (fills the embedding cache). `train.py` is those steps assembled into one script with the same seeds and hyperparameters.
