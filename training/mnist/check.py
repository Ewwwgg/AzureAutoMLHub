"""Synthetic independent strokes; run with python -m training.mnist.check."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .predict import predict, preprocess


def demo_digit():
    # Independent drawn glyph (not a font or an example from MNIST).
    im = Image.new('L', (256, 256), 255)
    d = ImageDraw.Draw(im)
    route = [(63, 69), (85, 67), (113, 67), (144, 65), (181, 61),
             (165, 90), (147, 122), (132, 157), (120, 191)]
    d.line(route, fill=12, width=16, joint='curve')
    for x, y in (route[0], route[-1]):
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=12)
    return im


def as_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def main():
    sample = demo_digit()
    raw, inverse = as_bytes(sample), as_bytes(ImageOps.invert(sample))
    result, inverted_result = predict(raw), predict(inverse)
    assert result['label'] == inverted_result['label'] == 7
    assert np.allclose(preprocess(raw), preprocess(inverse))
    assert 0 < result['confidence'] <= 1
    print('Independent stroke input, digit 7:', result)
    print('White-on-black image:', inverted_result)
    for bad in (b'', b'not a PNG', as_bytes(Image.new('L', (80, 80), 255)),
                as_bytes(Image.new('L', (2049, 48), 255))):
        try:
            predict(bad)
        except ValueError as exc:
            print('Rejected:', exc)
        else:
            raise AssertionError('Invalid image accepted.')
    print('All 6 input cases passed.')
    return raw


if __name__ == '__main__':
    raw = main()
    (Path(__file__).resolve().parent / 'demo-7.png').write_bytes(raw)
