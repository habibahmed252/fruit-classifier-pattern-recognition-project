# Fruit Recognition

**Live demo:** https://fruit-classifier-pattern-recognition-project-odhspqhxvfjetpmhn.streamlit.app/ - upload a photo or take one with the camera, and the six models name the fruit.

Ten fruit classes, six models, one photo. The dashboard shows what each model picks for the same image, with the CNN as the model the app relies on, and an evaluation tab with the metrics behind it.

![The dashboard: ten classes, a photo, the pick with its runner-ups](1-12-predict-dark.png)
![The evaluation numbers behind the models](2-13-evaluation-dark.png)

## Results

Held-out test set: 458 photos that no model ever trained on. Training: 2,566 photos. 3,024 photos in total across the ten classes.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **CNN (best)** | **0.930** | **0.931** | **0.929** | **0.929** |
| SVM | 0.557 | 0.563 | 0.557 | 0.554 |
| Random Forest | 0.463 | 0.484 | 0.454 | 0.447 |
| Naive Bayes | 0.434 | 0.472 | 0.440 | 0.431 |
| KNN | 0.356 | 0.367 | 0.356 | 0.352 |

K-Means is clustering, not classification, so it is scored with the adjusted Rand index: **0.016**, computed on the training features. That number says the ten groups it finds line up with the ten fruit labels almost by chance. The dashboard names each group with the fruit that is most common inside it, using the post-hoc mapping in `kmeans_map.json`: the saved pipeline assigns a group to every training photo, and each group takes the majority true label among those photos. Overall purity (the share of a group's photos that carry that group's majority label) is **0.187**, against 0.111 if labels were handed out at random. Per-group purity runs from 0.126 to 0.475. This is a post-hoc mapping on an unsupervised grouping, not a classifier, and it carries no accuracy claim.

## What the CNN is: pretrained or from scratch

The 93.0% row is **transfer learning**. A ResNet18 backbone pretrained on ImageNet turns each photo into an embedding, and a logistic-regression head fitted on our 3,024 photos makes the pick. The backbone was never trained on this dataset.

`cnn.py` holds a small from-scratch CNN (two conv blocks, 64x64 crops, 8 epochs, no pretrained weights). Run on the same split, with 2,566 photos to fit and the 458 test photos scored once, it reaches **0.585** accuracy and a macro F1 of **0.584**, against **0.930** for the transfer-learning model above. The full report, including the confusion matrix, is in `scratch_cnn.json`.

Everything else in the table (SVM, Random Forest, Naive Bayes, KNN) is trained from scratch on handmade features.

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
| `cnn.py` | The small from-scratch CNN (two conv blocks) kept for the pretrained-versus-scratch comparison |
| `splits.json` | Every photo, its class and its split (train / val / test), plus the counts per class |
| `app.py` | Streamlit dashboard: the ten classes, a photo uploaded or taken with the camera, the six models on that photo with runner-up candidates, and the evaluation numbers |
| `10-models.joblib` | The six fitted models and the class list |
| `metrics.json` | Accuracy, precision, recall and F1 per model, class list, class counts, K-Means ARI |
| `scratch_cnn.json` | The measured from-scratch CNN run: accuracy 0.585, macro F1 0.584, per-class F1, confusion matrix, and the settings it ran with |
| `kmeans_map.json` | The post-hoc name for each K-Means group, that group's purity, the overall purity and ARI |
| `per_model.json` | Per-class report and confusion matrix for every model |
| `requirements.txt` | Pinned dependencies |

The scripts from the 8 December working run are kept as they were, with absolute paths: `data.py` (the earlier Hugging Face set, ten other classes), `merged10.py` (first pass over the merged set), `tune_all.py` (the grid that chose the SVM and KNN settings), `save_final.py` (the run that wrote the committed metrics) and `emb_resnet.py` (fills the embedding cache). `train.py` is those steps assembled into one script with the same seeds and hyperparameters.
