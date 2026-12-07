"""One photo in, one feature vector out. Handmade features, no pretrained model."""
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from skimage.feature import hog
from skimage.measure import label, regionprops

SIZE = 64


def open_image(source):
    with Image.open(source) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def crop_fruit(image):
    """Cut the fruit out, put it on white, make it square.

    The background is estimated from the border pixels, so this works on a studio
    frame and on a phone photo of a fruit lying on a table. If the outline comes out
    too small or covers everything, a centre crop is used instead.
    """
    image = image.convert("RGB")
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    lab = rgb2lab(np.asarray(image, dtype=np.float32) / 255)
    height, width = lab.shape[:2]
    band = max(2, int(min(height, width) * .06))
    border = np.zeros((height, width), dtype=bool)
    border[:band] = True
    border[-band:] = True
    border[:, :band] = True
    border[:, -band:] = True
    background = np.median(lab[border], axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    spread = np.median(np.abs(distance[border] - np.median(distance[border])))
    mask = (distance > float(np.clip(np.median(distance[border]) + 3 * spread, 8, 40))) & ~border
    regions = regionprops(label(mask))
    if regions:
        mask = label(mask) == max(regions, key=lambda r: r.area).label
    if .03 <= mask.mean() <= .85:
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    else:
        box = (int(width * .12), int(height * .12), int(width * .88), int(height * .88))
    crop = image.crop(box)
    side = int(max(crop.size) * 1.1)
    square = Image.new("RGB", (side, side), "white")
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def shape_features(mask):
    """8 numbers that describe the outline, so the model is not colour-only."""
    regions = regionprops(label(mask))
    if not regions:
        return np.zeros(8, np.float32)
    r = max(regions, key=lambda x: x.area)
    perimeter = r.perimeter or 1.0
    hu = getattr(r, "moments_hu", None)
    if hu is None:
        hu = getattr(r, "moment_hu", np.zeros(7))
    height, width = mask.shape
    return np.array([r.area / (height * width), r.extent, r.solidity, r.eccentricity,
                     min(r.major_axis_length / max(r.minor_axis_length, 1e-6), 10) / 10,
                     4 * np.pi * r.area / perimeter ** 2,
                     np.sign(hu[0]) * np.log1p(abs(hu[0])),
                     np.sign(hu[1]) * np.log1p(abs(hu[1]))], np.float32)


def describe(image):
    """Colour, texture, colour layout and shape, each block normalised to the same weight."""
    fruit = crop_fruit(image)
    rgb = np.asarray(fruit, dtype=np.float32) / 255
    hsv = rgb2hsv(rgb)
    mask = (hsv[..., 1] > .15) | (hsv[..., 2] < .8)
    if mask.sum() < 50:
        mask = np.ones_like(mask, dtype=bool)
    hue_sat = np.histogram2d(hsv[..., 0][mask], hsv[..., 1][mask], bins=(12, 4),
                             range=((0, 1), (0, 1)))[0].ravel()
    value = np.histogram(hsv[..., 2][mask], bins=8, range=(0, 1))[0]
    lab = rgb2lab(rgb)
    ab = np.histogram2d(lab[..., 1][mask], lab[..., 2][mask], bins=(8, 8),
                        range=((-60, 60), (-60, 60)))[0].ravel()
    texture = hog(rgb2gray(fruit), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys", feature_vector=True)
    layout = lab.reshape(4, SIZE // 4, 4, SIZE // 4, 3).mean(axis=(1, 3)).ravel()
    blocks = [np.sqrt(hue_sat / max(hue_sat.sum(), 1)), value / max(value.sum(), 1),
              np.sqrt(ab / max(ab.sum(), 1)), texture, layout, shape_features(mask)]
    return np.concatenate([b / max(np.linalg.norm(b), 1e-12) for b in blocks]).astype(np.float32)
