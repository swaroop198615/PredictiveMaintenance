"""Live pipeline: sensor stream -> rolling window -> model -> alerts -> dashboard state.

One background thread produces a reading for every machine each tick, scores
it, and keeps a snapshot that the dashboard reads through /api/state.
"""

import logging
import math
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import requests

from pdm import config
from pdm.config import DRIFT_WINDOW, SENSORS, STEP_HOURS
from pdm.simulator import MachineSimulator

log = logging.getLogger("pipeline")

HISTORY_POINTS = 120          # points kept per machine for the dashboard charts
DRIFT_Z_LIMIT = 4.0           # how far from the healthy baseline counts as drift
DRIFT_MAX_PROBABILITY = 0.3   # only call it drift if the model does not see a failure

# demo fleet: M-04 has a drifting pressure sensor (calibration drift, not a fault)
DEFAULT_FLEET = [
    {"machine_id": "M-01", "seed": 11, "start_fraction": 0.55},
    {"machine_id": "M-02", "seed": 22, "start_fraction": 0.30},
    {"machine_id": "M-03", "seed": 33, "start_fraction": 0.70},
    {"machine_id": "M-04", "seed": 44, "start_fraction": 0.05,
     "drift_sensor": "pressure_bar", "drift_per_step": 0.004},
]


def _clean(value):
    """NaN -> None so the value is valid JSON."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), 3)


class MachineState:
    def __init__(self, simulator):
        self.sim = simulator
        self.window = deque(maxlen=DRIFT_WINDOW)      # recent sensor readings
        self.recent_probs = deque(maxlen=config.SMOOTHING)
        self.history = deque(maxlen=HISTORY_POINTS)
        self.probability = 0.0
        self.smoothed = 0.0
        self.status = "OK"
        self.drift = []
        self.failures = 0
        self.predicted_failures = 0
        self.first_alert_step = None                  # step counter at the first alert of this life
        self.steps_in_life = 0
        self.latest = {}
        self.model_error = False
        self.sim_time = None

    def start_new_life(self):
        self.window.clear()
        self.recent_probs.clear()
        self.first_alert_step = None
        self.steps_in_life = 0
        self.smoothed = 0.0
        self.probability = 0.0
        self.status = "OK"


class Pipeline:
    def __init__(self, predictor, alert_manager, fleet=None, tick_seconds=config.TICK_SECONDS):
        self.predictor = predictor
        self.alerts = alert_manager
        self.tick_seconds = tick_seconds
        self.machines = {}
        for spec in (fleet or DEFAULT_FLEET):
            spec = dict(spec)
            machine_id = spec.pop("machine_id")
            self.machines[machine_id] = MachineState(
                MachineSimulator(machine_id, start_time=datetime.now().replace(second=0, microsecond=0), **spec))
        self.events = deque(maxlen=30)
        self.tick_count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._model_info = {}

    # ---- lifecycle -------------------------------------------------------

    def start(self):
        self._model_info = self.predictor.info()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.alerts.shutdown()

    def _run(self):
        while not self._stop.is_set():
            started = time.time()
            try:
                self.tick()
            except Exception:
                log.exception("tick failed")
            self._stop.wait(max(self.tick_seconds - (time.time() - started), 0))

    # ---- one step of the stream -----------------------------------------

    def tick(self):
        with self._lock:
            self.tick_count += 1
            for machine_id, state in self.machines.items():
                self._process(machine_id, state)

    def _process(self, machine_id, state):
        reading = state.sim.step()
        state.window.append(reading["sensors"])
        state.steps_in_life += 1
        state.sim_time = reading["timestamp"]
        state.latest = reading["sensors"]

        self._score(machine_id, state, reading)

        state.history.append({
            "t": reading["timestamp"].strftime("%H:%M"),
            "probability": round(state.smoothed, 3),
            "sensors": {s: _clean(reading["sensors"][s]) for s in SENSORS},
        })

        if reading["failed"]:
            self._record_failure(machine_id, state, reading)

    def _score(self, machine_id, state, reading):
        try:
            state.probability = self.predictor.predict_proba(list(state.window))
            state.model_error = False
        except (requests.RequestException, ValueError, KeyError) as exc:
            # keep the stream alive if the model is briefly unavailable
            state.model_error = True
            log.warning("model unavailable for %s: %s", machine_id, exc)
            return

        state.recent_probs.append(state.probability)
        state.smoothed = float(np.mean(state.recent_probs))

        alert = self.alerts.evaluate(machine_id, state.smoothed, reading["timestamp"])
        if alert and state.first_alert_step is None:
            state.first_alert_step = state.steps_in_life

        if state.smoothed >= self.alerts.threshold:
            state.status = "ALERT"
        elif state.smoothed >= config.WATCH_THRESHOLD:
            state.status = "WATCH"
        else:
            state.status = "OK"
        state.drift = self._check_drift(state)

    def _check_drift(self, state):
        """Flag sensors far from their healthy baseline while the model sees no failure.

        A real failure moves sensors too, but then the probability is high. A
        sensor that is far off while the probability stays low is more likely
        miscalibrated, so it gets flagged for inspection instead of an alert.
        """
        baseline = self._model_info.get("baseline")
        if not baseline or len(state.window) < DRIFT_WINDOW or state.smoothed >= DRIFT_MAX_PROBABILITY:
            return []
        flagged = []
        for sensor in SENSORS:
            values = [r[sensor] for r in state.window if not math.isnan(r[sensor])]
            if len(values) < DRIFT_WINDOW // 2:
                continue
            z = (np.mean(values) - baseline[sensor]["mean"]) / baseline[sensor]["std"]
            if abs(z) >= DRIFT_Z_LIMIT:
                flagged.append({"sensor": sensor, "z_score": round(float(z), 1)})
        return flagged

    def _record_failure(self, machine_id, state, reading):
        state.failures += 1
        if state.first_alert_step is not None:
            state.predicted_failures += 1
            lead_hours = (state.steps_in_life - state.first_alert_step) * STEP_HOURS
            text = f"Machine failed. Alert had been sent {lead_hours:.1f} h earlier"
        else:
            text = "Machine failed. No alert had been sent"
        self._add_event(reading["timestamp"], machine_id, "failure", text)
        state.start_new_life()
        self.alerts.reset(machine_id)

    def _add_event(self, timestamp, machine_id, kind, text):
        self.events.appendleft({"time": timestamp.strftime("%Y-%m-%d %H:%M"),
                                "machine_id": machine_id, "kind": kind, "text": text})

    # ---- read side -------------------------------------------------------

    def snapshot(self):
        with self._lock:
            machines = []
            for machine_id, s in self.machines.items():
                machines.append({
                    "id": machine_id,
                    "status": s.status,
                    "probability": round(s.smoothed, 3),
                    "sim_time": s.sim_time.strftime("%Y-%m-%d %H:%M") if s.sim_time else None,
                    "sensors": {k: _clean(v) for k, v in s.latest.items()},
                    "drift": s.drift,
                    "failures": s.failures,
                    "predicted_failures": s.predicted_failures,
                    "model_error": s.model_error,
                    "history": list(s.history),
                })
            return {
                "tick": self.tick_count,
                "threshold": self.alerts.threshold,
                "watch_threshold": config.WATCH_THRESHOLD,
                "channels": self.alerts.channels,
                "sensors": SENSORS,
                "machines": machines,
                "alerts": list(self.alerts.history),
                "events": list(self.events),
                "model": {
                    "trained_at": self._model_info.get("trained_at"),
                    "metrics": self._model_info.get("metrics", {}).get("at_alert_threshold"),
                    "top_features": self._model_info.get("top_features", [])[:5],
                },
            }
