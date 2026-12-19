"""Serve the unchanged MNIST preprocessing and NumPy model on Azure ML."""
from pathlib import Path
import base64
import binascii
import json
import os

from azureml_inference_server_http.api.aml_response import AMLResponse
import predict

def init():
    artifacts = list(Path(os.environ["AZUREML_MODEL_DIR"]).rglob("mnist.npz"))
    if len(artifacts) != 1:
        raise RuntimeError("Expected exactly one mnist.npz artifact")
    predict.MODEL = artifacts[0]

def run(raw_data):
    try:
        encoded = json.loads(raw_data)["imageBase64"]
        if not isinstance(encoded, str) or len(encoded) > 4 * ((predict.MAX_BYTES + 2) // 3):
            raise ValueError()
        payload = base64.b64decode(encoded, validate=True)
        return predict.predict(payload)
    except (ValueError, KeyError, TypeError, binascii.Error):
        return AMLResponse({"error": "Expected a valid PNG/JPEG digit no larger than 2 MiB"}, 400, json_str=True)
