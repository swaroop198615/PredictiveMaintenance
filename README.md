# Predictive Maintenance Dashboard with Real-Time Alerts

A small end-to-end system that watches sensor data from industrial machines, predicts which
machine will fail in the next 24 hours, shows it on a live dashboard and sends an alert when
the predicted risk goes above a threshold.

```
 sensor simulator ──> rolling window ──> model API ──> probability ──> alert manager ──> webhook / email
 (6 sensors,           (last 24 h per    (Random        (smoothed)         (threshold,        │
  4 machines)           machine)          Forest)             │              no duplicates)    │
                                                              └────────────> dashboard <───────┘
```

## What is in the project

| Requirement | Where |
|---|---|
| Streaming sensor data, at least 5 metrics | `pdm/simulator.py` – 6 sensors, one reading per machine every tick |
| Binary classifier, failure within 24 h | `pdm/train.py` – Random Forest, trained on labelled history |
| Live dashboard (values, probability, alerts) | `pdm/dashboard.py` + `pdm/templates/index.html` |
| Alerts above a threshold (default 0.7) | `pdm/alerts.py` – dashboard, log, webhook, email |
| Docker + runbook | `Dockerfile`, `docker-compose.yml`, this file |

Other files: `pdm/features.py` (feature engineering shared by training and serving),
`pdm/pipeline.py` (the live loop), `pdm/model_api.py` (model serving API),
`pdm/webhook_receiver.py` (demo alert receiver), `tests/` (10 tests).

## How it works

**Data.** There is no real plant to connect to, so the simulator generates the stream (the task
allows a simulated generator). Every machine runs through life cycles of roughly 150–320 hours.
In the last 36–72 hours before a failure the temperature, vibration and motor current rise
and the pressure, speed and oil quality fall. After a failure the machine is "repaired" and a
new cycle starts. One reading represents 30 simulated minutes.

**Features.** For each sensor, the last value plus the mean, standard deviation and slope over
the last 12 readings (6 hours). 24 features in total.

**Model.** A Random Forest (inside a scikit-learn pipeline with a median imputer). The label is
1 if the machine fails within 24 hours. The test set is made of whole machines the model has
never seen, not random rows, because neighbouring readings are nearly identical and a random
split would leak the answer.

Result on the held-out machines at the 0.7 threshold: ROC AUC 0.998, precision 0.89,
recall 0.95. **These numbers come from simulated data, which is much cleaner than a real plant.
Real equipment would score lower.** In the live demo every simulated failure was preceded by an alert
roughly 19–34 hours earlier.

**Alerts.** An alert fires when the smoothed probability (average of the last 3 readings)
reaches the threshold. That machine will not alert again until the probability falls 0.15 below
the threshold, so a value hovering near 0.7 does not send a stream of duplicates. Delivery
happens in background threads and the webhook is retried 3 times, so a slow receiver never
holds up the data stream.

**Missing data, drift and speed.**
- *Missing data:* each sensor drops about 2% of readings. A missing value is carried forward for
  up to 6 readings, and anything still missing is filled with the training median. The dashboard
  shows "no reading" for that sensor.
- *Sensor drift:* machine M-04 has a pressure sensor that slowly drifts. If a sensor sits far
  (4+ standard deviations) from its healthy baseline while the model sees no failure
  (probability below 0.3), the card shows a "possible sensor drift – check calibration" note instead
  of raising a failure alert.
- *Speed:* a prediction takes about 15 ms, so one process comfortably handles dozens of readings per
  second. The model API runs 2 workers in Docker. For a truly high-velocity stream, replace the
  simulator call in `Pipeline._process` with a Kafka consumer and run several pipeline instances
  partitioned by machine.

## Run it

### Option A – Docker (recommended)

Needs Docker Desktop (or Docker Engine with the compose plugin).

```
docker compose up --build
```

The first build takes a few minutes (it installs the packages and trains the model). Then open:

- Dashboard: http://localhost:5000
- Model API: http://localhost:5001/health
- Alerts received by the demo webhook: http://localhost:5002/alerts

Within about a minute machines start to degrade and alerts appear. Stop with `Ctrl+C`, then
`docker compose down`.

### Option B – without Docker

Needs Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m pdm.train              # trains the model, about 20 seconds
python -m pdm.dashboard          # http://localhost:5000
```

Run the tests with `python -m pytest tests`.

## Runbook

### Configuration

All settings are environment variables (for Docker, put them in a `.env` file next to
`docker-compose.yml`).

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.7` | probability that triggers an alert |
| `TICK_SECONDS` | `1` | real seconds between readings (lower = faster demo) |
| `ALERT_WEBHOOK_URL` | – | where to POST alerts as JSON (set automatically in Docker) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` | – | email server; email is enabled when `SMTP_HOST` and `ALERT_EMAIL_TO` are set |
| `ALERT_EMAIL_FROM`, `ALERT_EMAIL_TO` | – | sender and recipient |
| `MODEL_API_URL` | – | use a remote model API; if empty the model is loaded in-process |

Example for Gmail: `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, `SMTP_USER=you@gmail.com`,
`SMTP_PASSWORD=<app password>`, `ALERT_EMAIL_TO=you@gmail.com`.

### Health checks

| Check | Healthy answer |
|---|---|
| `curl localhost:5001/health` | `{"status":"ok"}` |
| `curl localhost:5000/api/health` | `{"status":"ok","ticks":N}` and N keeps growing |
| `docker compose ps` | all services `running` / `healthy` |

### Day-to-day operations

- **Logs:** `docker compose logs -f pipeline` (alerts show as `ALERT ...` warnings).
- **Restart one service:** `docker compose restart pipeline`.
- **Change the threshold:** set `ALERT_THRESHOLD` in `.env`, then `docker compose up -d`.
- **Retrain the model:** `docker compose build --no-cache` (training runs during the build), then
  `docker compose up -d`. Without Docker: `python -m pdm.train` and restart.
- **Test the API by hand:**
  ```
  curl -X POST localhost:5001/predict -H "Content-Type: application/json" ^
    -d "{\"readings\":[{\"temperature_c\":95,\"vibration_mm_s\":6,\"pressure_bar\":4.8,\"rpm\":1340,\"current_a\":47,\"oil_quality_pct\":58}]}"
  ```

### Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Dashboard says "connection lost" | the pipeline container is down: `docker compose logs pipeline` |
| Cards show "Model unavailable" | the model API is unreachable. The stream keeps running and recovers by itself when the model comes back: `docker compose restart model-api` |
| `FileNotFoundError ... failure_model.joblib` | the model has not been trained (non-Docker run): `python -m pdm.train` |
| Alerts show on the dashboard but nothing arrives by email | check the SMTP variables; failures are logged as `email delivery failed` |
| Port already in use | change the left-hand port in `docker-compose.yml`, e.g. `"8000:5000"` |

## Limitations

- The data is simulated, so accuracy figures are optimistic and the failure pattern is much simpler than a
  real machine's.
- Kafka is not used; the simulator replaces it, as the assignment allows. The data source is a single call in
  `Pipeline._process`, so a Kafka consumer can replace it.
- The live state is held in memory in one process. Restarting the pipeline starts the machines over.
- The dashboard has no login. Put it behind authentication before exposing it outside a trusted network.
