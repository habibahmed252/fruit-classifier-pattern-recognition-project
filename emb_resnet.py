"""ResNet18 embeddings for the ten-class merged set, cached in chunks."""
import hashlib, random, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

CACHE = Path('/downloads/emb.npz')
KEEP = ['Apple','Avocado','Banana','Cherry','Kiwi','Mango','Orange','Pineapple','Strawberry','Watermelon']
KAGGLE = Path('/downloads/kaggle_clean'); HF = Path('/downloads/food_ingredients/Train')

items, seen = [], set()
for p in sorted(KAGGLE.rglob('*')):
    if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen or p.parent.name not in KEEP: continue
    seen.add(h); items.append((p, p.parent.name))
for p in sorted(HF.glob('*/*.jpg')):
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen or p.parent.name not in KEEP: continue
    seen.add(h); items.append((p, p.parent.name))

store = {}
if CACHE.exists():
    with np.load(CACHE, allow_pickle=True) as z: store = {k: z[k] for k in z.files}
todo = [p for p, _ in items if str(p) not in store]
print('cached', len(store), 'todo', len(todo), flush=True)

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).eval()
model.fc = torch.nn.Identity()
prep = weights.transforms()
budget = int(sys.argv[1]) if len(sys.argv) > 1 else 800
batch, buf, names = [], [], []
with torch.no_grad():
    for p in todo[:budget]:
        with Image.open(p) as im: batch.append(prep(im.convert('RGB')))
        names.append(str(p))
        if len(batch) == 32:
            out = model(torch.stack(batch)).numpy()
            for n, v in zip(names, out): store[n] = v.astype(np.float32)
            batch, names = [], []
    if batch:
        out = model(torch.stack(batch)).numpy()
        for n, v in zip(names, out): store[n] = v.astype(np.float32)
np.savez_compressed(CACHE, **store)
print('now cached', len(store), flush=True)
