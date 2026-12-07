"""Model-serving API.

POST /predict      {"readings": [{sensor: value, ...}, ...]}  ->  {"probability": 0.83}
GET  /model-info   metrics, baseline and top features of the loaded model
GET  /health

`readings` is the recent history of ONE machine, oldest first. The last item is
the reading being scored; earlier items feed the rolling features. Missing
sensor values can be sent as null.
"""

import logging

from flask import Flask, jsonify, request

from pdm.config import SENSORS
from pdm.predictor import LocalPredictor

MAX_READINGS = 500
log = logging.getLogger("model_api")


def create_app(predictor=None):
    app = Flask(__name__)
    model = predictor or LocalPredictor()

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/model-info")
    def model_info():
        return jsonify(model.info())

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        readings = body.get("readings") if isinstance(body, dict) else None
        if not isinstance(readings, list) or not readings:
            return jsonify(error="'readings' must be a non-empty list"), 400
        if len(readings) > MAX_READINGS:
            return jsonify(error=f"at most {MAX_READINGS} readings per request"), 400
        if not all(isinstance(r, dict) for r in readings):
            return jsonify(error="every reading must be an object of sensor values"), 400
        if not any(r.get(s) is not None for r in readings for s in SENSORS):
            return jsonify(error="no sensor values found"), 400

        try:
            probability = model.predict_proba(readings)
        except Exception:
            log.exception("prediction failed")
            return jsonify(error="prediction failed"), 500
        return jsonify(probability=round(probability, 4))

    return app


def get_app():
    """Factory used by gunicorn:  gunicorn 'pdm.model_api:get_app()'"""
    return create_app()


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5001)
