"""Simulated sensor stream for industrial machines.

Each machine lives through repeated life cycles. For most of a cycle the
sensors sit around their healthy level. During the last 36-72 hours before a
failure the machine degrades: temperature, vibration and current rise while
pressure, rpm and oil quality fall. After the failure the machine is "repaired"
and a new cycle starts.

The same simulator produces the historical training data and the live stream,
so the model is trained on data that looks like what it will be scored on.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from pdm.config import HORIZON_HOURS, SENSOR_SPEC, SENSORS, STEP_HOURS, STEP_MINUTES

START_TIME = datetime(2026, 1, 1)


class MachineSimulator:
    def __init__(self, machine_id, seed=None, missing_rate=0.02,
                 drift_sensor=None, drift_per_step=0.0, start_fraction=0.0,
                 start_time=START_TIME):
        self.machine_id = machine_id
        self.rng = np.random.default_rng(seed)
        self.missing_rate = missing_rate
        self.drift_sensor = drift_sensor
        self.drift_per_step = drift_per_step
        self._drift = 0.0
        self._steps = 0
        self._start_time = start_time
        self._new_life(start_fraction)

    def _new_life(self, start_fraction=0.0):
        self.life_hours = self.rng.uniform(150, 320)
        self.degrade_hours = self.rng.uniform(36, 72)
        self.age_hours = start_fraction * self.life_hours
        self._drift = 0.0                  # a repair also recalibrates the sensors
        # every machine sits slightly off the nominal level
        self.offsets = {s: self.rng.normal(0, SENSOR_SPEC[s]["noise"] * 0.8) for s in SENSORS}

    def _severity(self, hours_to_failure):
        into_degradation = self.degrade_hours - hours_to_failure
        if into_degradation <= 0:
            return 0.0
        return min(into_degradation / self.degrade_hours, 1.0) ** 1.5

    def step(self):
        """Advance one reading and return it as a dict."""
        self.age_hours += STEP_HOURS
        self._steps += 1
        self._drift += self.drift_per_step

        hours_to_failure = max(self.life_hours - self.age_hours, 0.0)
        severity = self._severity(hours_to_failure)

        sensors = {}
        for name, spec in SENSOR_SPEC.items():
            noise = spec["noise"] * (1 + severity)
            value = spec["base"] + self.offsets[name] + spec["effect"] * severity
            value += self.rng.normal(0, noise)
            if name == self.drift_sensor:
                value += self._drift           # slow calibration drift, not a real fault
            if self.rng.random() < self.missing_rate:
                value = np.nan                 # dropped reading
            sensors[name] = value

        failed = hours_to_failure <= 0
        reading = {
            "machine_id": self.machine_id,
            "timestamp": self._start_time + timedelta(minutes=STEP_MINUTES * self._steps),
            "sensors": sensors,
            "hours_to_failure": hours_to_failure,
            "failed": failed,
        }
        if failed:
            self._new_life()
        return reading


def generate_history(n_machines=30, n_steps=4000, seed=7, missing_rate=0.02):
    """Labelled historical data: label = 1 if the machine fails within 24 h."""
    rows = []
    rng = np.random.default_rng(seed)
    for i in range(n_machines):
        sim = MachineSimulator(f"H-{i:02d}", seed=seed + i, missing_rate=missing_rate,
                               start_fraction=rng.uniform(0, 0.8))
        for _ in range(n_steps):
            r = sim.step()
            rows.append({"machine_id": r["machine_id"], "timestamp": r["timestamp"],
                         **r["sensors"], "hours_to_failure": r["hours_to_failure"]})
    df = pd.DataFrame(rows)
    df["label"] = (df["hours_to_failure"] <= HORIZON_HOURS).astype(int)
    return df
