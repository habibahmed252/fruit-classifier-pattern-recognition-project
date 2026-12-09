"""A small convolutional network, the fifth model in the comparison."""
import numpy as np
import torch
from torch import nn

from features import crop_fruit, open_image

SIZE = 64


def to_array(paths):
    """Photos -> one uint8 array of cropped 64x64 frames."""
    out = np.zeros((len(paths), SIZE, SIZE, 3), np.uint8)
    for i, item in enumerate(paths):
        image = item if hasattr(item, "convert") else open_image(item)
        out[i] = np.asarray(crop_fruit(image), dtype=np.uint8)
    return out


class SmallCNN:
    """Two conv blocks and a small head. Trains on CPU in a couple of minutes."""

    def __init__(self, classes, epochs=8, seed=42):
        torch.manual_seed(seed)
        self.classes_ = list(classes)
        self.epochs = epochs
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 16 * 16, 128), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(128, len(classes)))

    def fit(self, paths, labels, repeat=4):
        x = to_array(paths)
        y = np.array([self.classes_.index(k) for k in labels])
        x = np.concatenate([x] * repeat)
        y = np.concatenate([y] * repeat)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        rng = np.random.default_rng(0)
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            self.net.train()
            for start in range(0, len(x), 64):
                batch = x[order[start:start + 64]].copy()
                batch = np.where(rng.random((len(batch), 1, 1, 1)) < .5, batch[:, :, ::-1], batch)
                batch = np.clip(batch.astype(np.float32) * rng.uniform(.75, 1.25, (len(batch), 1, 1, 1)).astype(np.float32), 0, 255)
                tensor = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).float() / 255
                optimizer.zero_grad()
                loss = loss_fn(self.net(tensor), torch.from_numpy(y[order[start:start + 64]]))
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, paths):
        self.net.eval()
        x = torch.from_numpy(np.ascontiguousarray(to_array(paths).transpose(0, 3, 1, 2))).float() / 255
        with torch.no_grad():
            return torch.softmax(self.net(x), dim=1).numpy()

    def predict(self, paths):
        return [self.classes_[i] for i in self.predict_proba(paths).argmax(axis=1)]
