"""Two interchangeable ways to get a failure probability.

LocalPredictor  loads the model file in this process.
RemotePredictor calls the model-serving API over HTTP (used in Docker, where
                the model runs in its own container).
"""

import time

import joblib
import pandas as pd
import requests

from pdm.config import MODEL_PATH, SENSORS
from pdm.features import build_features


def readings_to_frame(readings):
    """list of {sensor: value or None} -> DataFrame with all sensor columns."""
    frame = pd.DataFrame(readings, columns=SENSORS)
    return frame.apply(pd.to_numeric, errors="coerce")


class LocalPredictor:
    def __init__(self, path=MODEL_PATH):
        self.bundle = joblib.load(path)
        # The forest was trained with n_jobs=-1. For one-row predictions the
        # thread start-up costs more than the work itself (about 4x slower).
        self.bundle["pipeline"].named_steps["forest"].n_jobs = 1

    def predict_proba(self, readings):
        """Failure probability for the most recent reading in the window."""
        features = build_features(readings_to_frame(readings)).iloc[[-1]]
        features = features[self.bundle["features"]]
        return float(self.bundle["pipeline"].predict_proba(features)[0, 1])

    def info(self):
        b = self.bundle
        return {"metrics": b["metrics"], "baseline": b["baseline"],
                "top_features": b["top_features"], "trained_at": b["trained_at"]}


class RemotePredictor:
    def __init__(self, base_url, timeout=3.0, startup_wait=60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.startup_wait = startup_wait

    def predict_proba(self, readings):
        clean = [{k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for r in readings]
        resp = requests.post(f"{self.base_url}/predict", json={"readings": clean}, timeout=self.timeout)
        resp.raise_for_status()
        return float(resp.json()["probability"])

    def info(self):
        """Fetch model details, waiting for the model container to come up."""
        deadline = time.time() + self.startup_wait
        while True:
            try:
                resp = requests.get(f"{self.base_url}/model-info", timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException:
                if time.time() > deadline:
                    raise
                time.sleep(2)
