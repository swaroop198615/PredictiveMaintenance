import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from pdm.alerts import AlertManager
from pdm.config import HORIZON_HOURS, SENSORS
from pdm.features import build_features
from pdm.model_api import create_app as create_model_app
from pdm.pipeline import Pipeline
from pdm.predictor import LocalPredictor, readings_to_frame
from pdm.simulator import MachineSimulator, generate_history

NOW = datetime(2026, 1, 1, 12, 0)


# ---- simulator ------------------------------------------------------------

def test_simulator_has_six_sensors_and_fails_eventually():
    sim = MachineSimulator("t", seed=1, missing_rate=0)
    readings = [sim.step() for _ in range(900)]
    assert len(readings[0]["sensors"]) >= 5
    assert any(r["failed"] for r in readings)


def test_simulator_drops_some_readings():
    sim = MachineSimulator("t", seed=2, missing_rate=0.3)
    values = [v for _ in range(200) for v in sim.step()["sensors"].values()]
    assert any(np.isnan(v) for v in values)


def test_degradation_moves_sensors():
    sim = MachineSimulator("t", seed=3, missing_rate=0)
    early = sim.step()["sensors"]
    sim.age_hours = sim.life_hours - 1          # one hour before failure
    late = sim.step()["sensors"]
    assert late["temperature_c"] > early["temperature_c"] + 10
    assert late["oil_quality_pct"] < early["oil_quality_pct"] - 10


def test_history_labels_match_horizon():
    df = generate_history(n_machines=3, n_steps=800, seed=5)
    assert ((df["hours_to_failure"] <= HORIZON_HOURS).astype(int) == df["label"]).all()
    assert 0 < df["label"].mean() < 0.5


# ---- features -------------------------------------------------------------

def test_features_tolerate_missing_values():
    sim = MachineSimulator("t", seed=4, missing_rate=0.5)
    window = readings_to_frame([sim.step()["sensors"] for _ in range(30)])
    feats = build_features(window)
    assert len(feats) == 30
    assert feats.shape[1] == len(SENSORS) * 4


# ---- alerts ---------------------------------------------------------------

def test_alert_fires_once_then_rearms():
    am = AlertManager(threshold=0.7, rearm_margin=0.15, webhook_url="")
    assert am.evaluate("M", 0.5, NOW) is None
    assert am.evaluate("M", 0.75, NOW) is not None          # crosses threshold
    assert am.evaluate("M", 0.90, NOW) is None              # already alerted
    assert am.evaluate("M", 0.65, NOW) is None              # hovering, still not re-armed
    assert am.evaluate("M", 0.40, NOW) is None              # drops well below -> re-arm
    assert am.evaluate("M", 0.80, NOW) is not None          # fires again
    am.shutdown()


def test_alert_is_posted_to_webhook():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200); self.end_headers()
        def log_message(self, *a): pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    am = AlertManager(threshold=0.7, webhook_url=f"http://127.0.0.1:{server.server_port}/alert")
    am.evaluate("M-09", 0.9, NOW)
    for _ in range(50):
        if received: break
        time.sleep(0.1)
    server.shutdown(); am.shutdown()
    assert received and received[0]["machine_id"] == "M-09"


# ---- model + API ----------------------------------------------------------

@pytest.fixture(scope="module")
def predictor():
    return LocalPredictor()


def _window(seconds_to_failure_hours, n=24):
    sim = MachineSimulator("t", seed=9, missing_rate=0)
    sim.age_hours = sim.life_hours - seconds_to_failure_hours - n * 0.5
    return [sim.step()["sensors"] for _ in range(n)]


def test_model_separates_healthy_from_failing(predictor):
    healthy = predictor.predict_proba(_window(200))
    failing = predictor.predict_proba(_window(3))
    assert healthy < 0.3 and failing > 0.7


def test_model_api_predict_and_validation(predictor):
    client = create_model_app(predictor).test_client()
    ok = client.post("/predict", json={"readings": _window(3)})
    assert ok.status_code == 200 and 0 <= ok.get_json()["probability"] <= 1
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"readings": []}).status_code == 400
    assert client.post("/predict", json={"readings": [{"unknown": 1}]}).status_code == 400
    assert client.get("/model-info").get_json()["metrics"]


# ---- pipeline -------------------------------------------------------------

class StubPredictor:
    """Returns a probability that rises with the number of readings seen."""
    def __init__(self): self.calls = 0
    def info(self): return {"baseline": None, "metrics": {}}
    def predict_proba(self, readings):
        self.calls += 1
        return min(self.calls / 40, 1.0)


def test_pipeline_raises_alert_and_survives_model_outage():
    stub = StubPredictor()
    pipe = Pipeline(stub, AlertManager(webhook_url=""), fleet=[{"machine_id": "A", "seed": 1}], tick_seconds=0)
    pipe.alerts.threshold = 0.7
    for _ in range(40):
        pipe.tick()
    snap = pipe.snapshot()
    assert snap["alerts"] and snap["machines"][0]["status"] == "ALERT"

    import requests
    def boom(_): raise requests.ConnectionError("down")
    stub.predict_proba = boom
    pipe.tick()                                                   # must not raise
    assert pipe.snapshot()["machines"][0]["model_error"] is True
    pipe.stop()
