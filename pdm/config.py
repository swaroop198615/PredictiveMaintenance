"""Central settings. Anything that may change between environments is read
from environment variables so Docker can override it without code changes."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "failure_model.joblib"))

# Healthy level, normal noise, and how much the sensor moves as a machine
# approaches failure (effect = change at full degradation).
SENSOR_SPEC = {
    "temperature_c":   {"base": 70.0,   "noise": 1.5,   "effect": 28.0},
    "vibration_mm_s":  {"base": 2.0,    "noise": 0.25,  "effect": 5.0},
    "pressure_bar":    {"base": 6.0,    "noise": 0.12,  "effect": -1.4},
    "rpm":             {"base": 1500.0, "noise": 15.0,  "effect": -180.0},
    "current_a":       {"base": 40.0,   "noise": 1.0,   "effect": 9.0},
    "oil_quality_pct": {"base": 90.0,   "noise": 1.0,   "effect": -35.0},
}
SENSORS = list(SENSOR_SPEC)

STEP_MINUTES = 30                 # one reading every 30 simulated minutes
STEP_HOURS = STEP_MINUTES / 60
HORIZON_HOURS = 24                # label = "fails within the next 24 h"

WINDOW = 12                       # readings used for rolling features (6 h)
DRIFT_WINDOW = 48                 # readings used for the sensor drift check (24 h)
MAX_FFILL = 6                     # how many missing readings in a row we fill forward


def _float(name, default):
    return float(os.getenv(name, default))


# live pipeline
ALERT_THRESHOLD = _float("ALERT_THRESHOLD", 0.7)
WATCH_THRESHOLD = _float("WATCH_THRESHOLD", 0.4)
TICK_SECONDS = _float("TICK_SECONDS", 1.0)       # real seconds per simulated reading
SMOOTHING = int(_float("SMOOTHING", 3))          # readings averaged before alerting
MODEL_API_URL = os.getenv("MODEL_API_URL", "")   # empty -> load the model in-process

# alert channels (all optional)
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(_float("SMTP_PORT", 587))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_STARTTLS = os.getenv("SMTP_STARTTLS", "true").lower() == "true"
ALERT_EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM", "")
ALERT_EMAIL_TO = os.getenv("ALERT_EMAIL_TO", "")
