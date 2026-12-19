"""Image validation, normalization and inference for an exported MNIST MLP."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL = Path(__file__).resolve().parents[2] / 'models' / 'mnist.npz'
MAX_BYTES = 2 * 1024 * 1024
MAX_SIDE = 2048


@lru_cache(maxsize=1)
def _load():
    with np.load(MODEL, allow_pickle=False) as model:
        return tuple(model[key] for key in ('w1', 'w2', 'b1', 'b2'))


def preprocess(image_bytes: bytes) -> np.ndarray:
    if not image_bytes or len(image_bytes) > MAX_BYTES:
        raise ValueError('Image must be between 1 byte and 2 MiB.')
    try:
        with Image.open(io.BytesIO(image_bytes), formats=('PNG', 'JPEG')) as image:
            if max(image.size) > MAX_SIDE:
                raise ValueError('Image dimensions cannot exceed 2048×2048.')
            if getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Animated PNGs are not supported.')
            foreground = ImageOps.exif_transpose(image).convert('RGBA')
            background = Image.new('RGBA', foreground.size, 'white')
            gray = np.asarray(Image.alpha_composite(background, foreground).convert('L'), np.float32)
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Choose a valid PNG or JPEG image.') from exc
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    shade = float(np.median(border))
    delta = np.clip(shade - gray if shade >= 127 else gray - shade, 0, None)
    peak = float(delta.max())
    if peak < 28:
        raise ValueError('Draw one contrasting digit on a plain background.')
    ys, xs = np.nonzero(delta > max(17, peak * 0.2))
    if len(xs) < 6 or np.ptp(ys) < 3:
        raise ValueError('No sufficiently large digit was found.')
    crop = (delta[ys.min():ys.max()+1, xs.min():xs.max()+1] * (255.0 / peak)).clip(0, 255).astype('uint8')
    glyph = Image.fromarray(crop)
    glyph.thumbnail((20, 20), Image.Resampling.LANCZOS)
    # thumbnail does not enlarge; normalize small valid digit crops to MNIST scale.
    size = glyph.size
    if max(size) < 20:
        scale = 20 / max(size)
        glyph = glyph.resize(tuple(max(1, round(n * scale)) for n in size), Image.Resampling.LANCZOS)
    pixels = np.asarray(glyph, np.float32) / 255
    y, x = np.indices(pixels.shape)
    cx = float((pixels * x).sum() / pixels.sum())
    cy = float((pixels * y).sum() / pixels.sum())
    left = min(max(round(13.5 - cx), 0), 28 - glyph.width)
    top = min(max(round(13.5 - cy), 0), 28 - glyph.height)
    frame = np.zeros((28, 28), np.float32)
    frame[top:top+glyph.height, left:left+glyph.width] = pixels
    return frame.reshape(784)


def predict(image_bytes: bytes) -> dict:
    x = preprocess(image_bytes)
    w1, w2, b1, b2 = _load()
    logits = np.maximum(x @ w1 + b1, 0) @ w2 + b2
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    label = int(probs.argmax())
    return {'label': label, 'confidence': float(probs[label])}
