"""Iris prediction interface for our local API and Azure scoring script."""
import math
from functools import lru_cache
from pathlib import Path

import joblib

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "iris.joblib"


@lru_cache(maxsize=2)
def load_model(path: Path):
    # joblib loads pickle; only deploy the verified artifact produced by this repo.
    return joblib.load(path)


def predict(values: list[float], model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    if len(values) != 4 or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 < value <= 20
        for value in values
    ):
        raise ValueError("Expected 4 finite lengths in centimeters, each above 0 and at most 20.")
    model = load_model(Path(model_path))
    probabilities = model.predict_proba([values])[0]
    index = probabilities.argmax()
    return {"label": str(model.classes_[index]), "confidence": float(probabilities[index])}
