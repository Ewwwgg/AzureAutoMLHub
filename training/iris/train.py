"""Train and evaluate three independent candidate pipelines on UCI Iris."""
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SEED = 42
LABELS = ["setosa", "versicolor", "virginica"]
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def read_data():
    path = HERE / "bezdekIris.data"
    with path.open(encoding="utf-8", newline="") as stream:
        raw = [row for row in csv.reader(stream) if row]
    unique = {}
    for *values, label in raw:
        key = tuple(float(value) for value in values)
        label = label.removeprefix("Iris-")
        if unique.setdefault(key, label) != label:
            raise ValueError("Inconsistent labels for identical measurements")
    return np.asarray(list(unique)), np.asarray(list(unique.values())), len(raw), hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    x, y, rows, digest = read_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print("AzureAutoMLHub | Iris classification | LOCAL training", flush=True)
    print(f"scikit-learn {sklearn.__version__} | random seed {SEED}", flush=True)
    print(f"UCI Iris: {rows} source rows, {len(y)} after removing exact duplicates", flush=True)
    print(f"Stratified split: {len(y_train)} training, {len(y_test)} held-out test", flush=True)
    print("Comparing candidates: stratified 5-fold CV on train only", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "K-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
    }
    comparison = {}
    for name, candidate in candidates.items():
        scores = cross_val_score(candidate, x_train, y_train, cv=cv, scoring="accuracy", error_score="raise")
        comparison[name] = {"folds": scores.tolist(), "mean_accuracy": float(scores.mean()), "std_accuracy": float(scores.std())}
        print(f"  {name:21s} | CV accuracy {scores.mean():.2%} | std {scores.std():.2%}", flush=True)

    name = max(comparison, key=lambda item: comparison[item]["mean_accuracy"])
    print(f"Selected by mean training CV accuracy: {name}", flush=True)
    best = candidates[name].fit(x_train, y_train)
    prediction = best.predict(x_test)
    accuracy = float(accuracy_score(y_test, prediction))
    macro = float(f1_score(y_test, prediction, average="macro"))
    matrix = confusion_matrix(y_test, prediction, labels=LABELS).tolist()
    artifact = ROOT / "models" / "iris.joblib"
    artifact.parent.mkdir(exist_ok=True)
    joblib.dump(best, artifact, compress=3)
    metrics = {
        "source_sha256": digest, "source_rows": rows, "unique_rows": len(y),
        "seed": SEED, "train_rows": len(y_train), "test_rows": len(y_test),
        "features_cm": FEATURES, "labels": LABELS, "train_cv": comparison, "selected": name,
        "test_accuracy": accuracy, "test_macro_f1": macro, "test_confusion_matrix": matrix,
        "model_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "scikit_learn_version": sklearn.__version__,
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Held-out test | accuracy {accuracy:.2%} | macro F1 {macro:.4f}")
    print("Confusion matrix (rows=true, columns=predicted):")
    print("  label        setosa  versicolor  virginica")
    for label, row in zip(LABELS, matrix):
        print(f"  {label:12s} {row[0]:6d} {row[1]:11d} {row[2]:10d}")
    print(f"Saved {artifact.relative_to(ROOT)} ({artifact.stat().st_size} bytes)")
    print(f"SHA-256 {metrics['model_sha256']}")


if __name__ == "__main__":
    main()
