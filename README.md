# Fruit Recognition (10 fruit types)

Upload a photo, get the fruit. Handmade features and classical classifiers, no pretrained model.

**Ten classes:** Apple, Banana, Cherry, Grape, Kiwi, Lemon, Orange, Pear, Pineapple, Strawberry.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the link it prints, upload a photo, read the prediction and the confidence.

## What is in here

| File | What it does |
|---|---|
| `features.py` | Cuts the fruit out of the photo, then turns it into one fixed-length vector: colour, texture (HOG), colour layout and shape. |
| `data.py` | Finds the images and splits the real photos into train / validation / test. |
| `train.py` | Extracts features, compares four classifiers, picks the best on real-photo validation, refits and saves `artifacts/`. |
| `app.py` | The Streamlit dashboard. |
| `best_model.joblib`, `kmeans.joblib` | The trained model and the clustering. Committed on purpose so the app runs without the dataset. |
| `metrics.json`, `confusion_matrix.csv`, `classification_report.csv`, `model_comparison.csv` | The saved results the second tab shows. |

## Measured results

| Test set | Accuracy |
|---|---|
| Fruits-360 official studio Test (400 images) | **95%** |
| Real photos from Wikimedia Commons, never trained on (108 images) | **31%** |

Read that second row honestly: the model is reliable on studio photos and weak on random real photos. The cause is the photo source, not the pipeline. The free photos are titled by keyword ("apple fruit"), so the classes contain mislabelled images: tomatoes filed as Cherry, potatoes as Pear, a shop sign as Lemon. Even after dropping photos whose colour does not match the class, a large share of the labels are still wrong, and 60 photos per class is too few to train on.

I checked the 108 test photos one by one: about half are not the fruit their label says. Examples: a shop sign, a web-page screenshot, a rocky landscape and bananas all filed under Apple; a fruit tart, a text page and burlap under Kiwi; oranges and grapefruits under Lemon. With labels that are roughly 50% wrong, neither the training nor the score means much.

What that means in practice: this is a working pipeline with a clean demo, not a finished recogniser. The next step is a small hand-checked photo set, 30 per class, which is a few hours of work and would give a number worth quoting.

## What changed from the earlier team version

- 10 fruit types instead of 50 numbered varieties, so a photo of an apple has one right answer.
- The descriptor no longer contains the whole frame shrunk to 8x8, which was mostly background.
- The fruit is cut out of the frame before features are computed, the same way for training and for uploads.
- Real photos from outside the studio set are part of training and of the score.

## Data

- Fruits-360 (studio): https://www.kaggle.com/datasets/moltean/fruits, CC BY-SA 4.0. Not committed; put it in `data/fruits-360/Training` and `data/fruits-360/Test`.
- Real photos: Wikimedia Commons, CC0 / CC BY / CC BY-SA only, listed in `data/real/manifest.csv`. Not committed.

## Free hosting

Streamlit Community Cloud, free, no card:

1. Push this folder to a public GitHub repo.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. New app, pick the repo, branch `main`, main file `app.py`, deploy.

The model files are committed, so nothing else is needed. The app sleeps after a while idle and wakes on the next visit.

Hugging Face Spaces works the same way and also has a free tier: create a Space, SDK "Streamlit", upload the same files.
