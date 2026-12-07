"""Web dashboard. Serves the page and the JSON it polls.

Run:  python -m pdm.dashboard      (http://localhost:5000)
"""

import logging
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

from pdm import config
from pdm.alerts import AlertManager
from pdm.pipeline import Pipeline
from pdm.predictor import LocalPredictor, RemotePredictor

TEMPLATE_DIR = Path(__file__).parent / "templates"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def build_predictor():
    if config.MODEL_API_URL:
        return RemotePredictor(config.MODEL_API_URL)
    return LocalPredictor()


def create_app(pipeline=None, start=True):
    app = Flask(__name__)
    pipe = pipeline or Pipeline(build_predictor(), AlertManager())
    if start:
        pipe.start()

    @app.get("/")
    def index():
        return send_from_directory(TEMPLATE_DIR, "index.html")

    @app.get("/api/state")
    def state():
        return jsonify(pipe.snapshot())

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", ticks=pipe.tick_count)

    return app


def get_app():
    """Factory used by gunicorn:  gunicorn 'pdm.dashboard:get_app()'"""
    return create_app()


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, threaded=True)
