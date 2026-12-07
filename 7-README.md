# Fruit Recognition

Ten fruit types, real photos, six models compared on the same held-out test split.

## Data

Real photographs from the **Food_Ingredients** dataset on Hugging Face
([SunnyAgarwal4274/Food_Ingredients](https://huggingface.co/datasets/SunnyAgarwal4274/Food_Ingredients)),
licence **CC BY 4.0**. Ten classes, 837 photos:

| Fruit | Photos | Fruit | Photos |
|---|---|---|---|
| Grapes | 100 | Mango | 86 |
| Pineapple | 99 | Lemon | 82 |
| Pear | 89 | Strawberry | 82 |
| Kiwi | 88 | Banana | 75 |
| Apple | 68 | Orange | 68 |

Split inside each class: 582 train, 124 validation, 131 test. The test photos are
never trained on.

## Results on the 131 test photos

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **SVM** | **0.611** | 0.626 | 0.597 | 0.591 |
| CNN | 0.588 | 0.602 | 0.581 | 0.560 |
| Random Forest | 0.573 | 0.600 | 0.558 | 0.545 |
| Naive Bayes | 0.519 | 0.548 | 0.508 | 0.495 |
| KNN | 0.473 | 0.534 | 0.458 | 0.457 |

K-means is clustering, not a classifier, so it is scored by the adjusted Rand
index: **0.10**. Per class precision, recall, F1 and every confusion matrix are in
`per_model.json`.

## How it works

- `features.py` estimates the background from the border of the photo, cuts the
  fruit out, and describes the 64x64 crop: HSV histograms, value histogram, Lab
  a/b histogram, HOG texture, a 4x4 Lab colour layout, and eight shape numbers.
  One photo becomes 1,940 numbers.
- `train.py` scales and reduces those to 128 components, then trains SVM, Naive
  Bayes, KNN and Random Forest on them. The CNN learns from the cropped photo
  itself. K-means clusters the same feature space.
- `app.py` is the dashboard: upload a photo, and each of the six models shows its
  own pick, highlighted in the list of ten fruits. The Evaluation tab carries the
  table above and a confusion matrix per model.

## Run it

```
pip install -r requirements.txt
python train.py     # optional, rebuilds every model file
python app.py       # then open http://localhost:5000
```

`train.py` needs the photos in `data/food_ingredients/Train/<Fruit>/*.jpg`. They
are not in the repo (563 MB); download the ten classes from the dataset link above.

## Hosting

`app.py` is a Flask app, so it needs a Python web host rather than Streamlit
Community Cloud. Hugging Face Spaces (Docker) or Render's free tier both run it
from this repo with the start command `python app.py`.

## Attribution

Food_Ingredients, CC BY 4.0. If you reuse the photos, credit the dataset and keep
the licence notice.
