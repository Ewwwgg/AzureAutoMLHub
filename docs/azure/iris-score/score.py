"""Map Azure AutoML's classification pipeline to the MVC JSON contract."""
from pathlib import Path
import json
import math
import os

from azureml_inference_server_http.api.aml_response import AMLResponse
import joblib
import pandas as pd

COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def init():
    global model
    artifacts = list(Path(os.environ["AZUREML_MODEL_DIR"]).rglob("model.pkl"))
    if len(artifacts) != 1:
        raise RuntimeError("Expected exactly one trusted AutoML model.pkl")
    model = joblib.load(artifacts[0])

def run(raw_data):
    try:
        v = json.loads(raw_data)["values"]
        if not isinstance(v, list) or len(v) != len(COLUMNS) or not all(
            type(x) in (int, float) and math.isfinite(x) and 0 < x <= 20 for x in v
        ):
            raise ValueError()
    except (ValueError, KeyError, TypeError, OverflowError):
        return AMLResponse({"error": "Expected four finite measurements between 0 and 20 cm"}, 400, json_str=True)
    x = pd.DataFrame([v], columns=COLUMNS)
    label = str(model.predict(x)[0])
    position = [str(value) for value in model.classes_].index(label)
    return {"label": label, "confidence": float(model.predict_proba(x)[0][position])}
