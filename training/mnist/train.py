"""Train a compact MNIST MLP locally and export NumPy-only inference weights."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}
BASE = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
SEED = 42


def load(cache: Path, file: str):
    path = cache / file
    if not path.exists():
        print(f'Downloading {BASE}{file}', flush=True)
        with urllib.request.urlopen(BASE + file, timeout=60) as response:
            data = response.read(12_000_001)
        if hashlib.sha256(data).hexdigest() != FILES[file]:
            raise ValueError(f'SHA256 mismatch: {file}')
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[file]:
        raise ValueError(f'SHA256 mismatch: {file}')
    raw = gzip.decompress(data)
    magic, n = struct.unpack_from('>II', raw)
    if magic == 2051:
        rows, cols = struct.unpack_from('>II', raw, 8)
        assert (rows, cols) == (28, 28)
        return np.frombuffer(raw, np.uint8, offset=16).reshape(n, 784)
    if magic == 2049:
        return np.frombuffer(raw, np.uint8, offset=8).reshape(n)
    raise ValueError(f'Unsupported IDX format: {file}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, default=ROOT / '.cache' / 'mnist')
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    raw = load(args.cache, 'train-images-idx3-ubyte.gz')
    labels = load(args.cache, 'train-labels-idx1-ubyte.gz')
    tr, va = train_test_split(np.arange(len(labels)), test_size=6000,
                              random_state=SEED, stratify=labels)
    xtr, xva = raw[tr].astype(np.float32) / 255, raw[va].astype(np.float32) / 255
    ytr, yva = labels[tr], labels[va]
    print(f'MNIST | split seed {SEED} | train {len(tr):,} / validation {len(va):,} / official test 10,000', flush=True)
    print('Input preparation: official 28×28 grayscale images → flatten → float32 [0, 1]', flush=True)
    model = MLPClassifier(hidden_layer_sizes=(64,), solver='adam', activation='relu',
                          batch_size=256, random_state=SEED)
    best, log = None, []
    for epoch in range(1, 26):
        model.partial_fit(xtr, ytr, classes=np.arange(10))
        acc = float(accuracy_score(yva, model.predict(xva)))
        entry = {'epoch': epoch, 'loss': float(model.loss_), 'validation_accuracy': acc}
        log.append(entry)
        print(f'Epoch {epoch:02d}/25 | training loss {model.loss_:.6f} | validation accuracy {acc:.4%}', flush=True)
        if best is None or acc > best[0]:
            best = (acc, epoch, [x.copy() for x in model.coefs_], [x.copy() for x in model.intercepts_])
    score, epoch, weights, biases = best
    model.coefs_, model.intercepts_ = weights, biases

    # The official held-out test file does not participate in model selection.
    xt = load(args.cache, 't10k-images-idx3-ubyte.gz').astype(np.float32) / 255
    yt = load(args.cache, 't10k-labels-idx1-ubyte.gz')
    yp = model.predict(xt)
    acc = float(accuracy_score(yt, yp))
    matrix = confusion_matrix(yt, yp, labels=np.arange(10))
    out = ROOT / 'models'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'mnist.npz', w1=weights[0], w2=weights[1], b1=biases[0], b2=biases[1])
    metrics = {'model': 'MLP (784 → 64 ReLU → 10 softmax)', 'seed': SEED,
               'counts': {'train': len(tr), 'validation': len(va), 'test': len(yt)},
               'epoch_selected': epoch, 'validation_accuracy': score, 'test_accuracy': acc,
               'test_correct': int((yt == yp).sum()), 'confusion_matrix': matrix.tolist(), 'epochs': log}
    (ROOT / 'training/mnist/metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Selected epoch {epoch} | validation accuracy {score:.4%} | test accuracy {acc:.4%} ({(yt == yp).sum()}/{len(yt)})')
    print('Confusion matrix (true rows; predicted columns):\n' + str(matrix))
    print('Exported models/mnist.npz')


if __name__ == '__main__':
    main()
