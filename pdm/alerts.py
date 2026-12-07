"""Alerting: decide when to alert, then deliver by webhook and/or email.

An alert fires when a machine's failure probability crosses the threshold. It
will not fire again for that machine until the probability has dropped well
below the threshold (re-arming), so a value hovering around 0.7 does not
produce a stream of duplicate alerts.
"""

import logging
import smtplib
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage

import requests

from pdm import config

log = logging.getLogger("alerts")


class AlertManager:
    def __init__(self, threshold=config.ALERT_THRESHOLD, rearm_margin=0.15,
                 webhook_url=config.ALERT_WEBHOOK_URL, history_size=50):
        self.threshold = threshold
        self.rearm_margin = rearm_margin
        self.webhook_url = webhook_url
        self.history = deque(maxlen=history_size)
        self._armed = {}
        self._lock = threading.Lock()
        # delivery runs in the background so a slow webhook never stalls the stream
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="alert-send")

    @property
    def channels(self):
        names = ["dashboard", "log"]
        if self.webhook_url:
            names.append("webhook")
        if config.SMTP_HOST and config.ALERT_EMAIL_TO:
            names.append("email")
        return names

    def reset(self, machine_id):
        with self._lock:
            self._armed[machine_id] = True

    def evaluate(self, machine_id, probability, timestamp):
        """Return the alert dict if this reading triggers one, else None."""
        with self._lock:
            armed = self._armed.get(machine_id, True)
            if probability < self.threshold - self.rearm_margin:
                self._armed[machine_id] = True
            if not (armed and probability >= self.threshold):
                return None
            self._armed[machine_id] = False

            alert = {
                "machine_id": machine_id,
                "probability": round(probability, 3),
                "threshold": self.threshold,
                "time": timestamp.strftime("%Y-%m-%d %H:%M"),
                "message": (f"{machine_id}: failure probability {probability:.0%} within 24 h "
                            f"(threshold {self.threshold:.0%}). Schedule maintenance."),
            }
            self.history.appendleft(alert)

        log.warning("ALERT %s", alert["message"])
        self._pool.submit(self._deliver, alert)
        return alert

    def _deliver(self, alert):
        if self.webhook_url:
            self._send_webhook(alert)
        if config.SMTP_HOST and config.ALERT_EMAIL_TO:
            self._send_email(alert)

    def _send_webhook(self, alert):
        for attempt in range(1, 4):
            try:
                requests.post(self.webhook_url, json=alert, timeout=5).raise_for_status()
                return
            except requests.RequestException as exc:
                log.warning("webhook attempt %d failed: %s", attempt, exc)
        log.error("webhook delivery gave up for %s", alert["machine_id"])

    def _send_email(self, alert):
        msg = EmailMessage()
        msg["Subject"] = f"[Maintenance alert] {alert['machine_id']} at {alert['probability']:.0%}"
        msg["From"] = config.ALERT_EMAIL_FROM or config.SMTP_USER
        msg["To"] = config.ALERT_EMAIL_TO
        msg.set_content(alert["message"])
        try:
            with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=10) as smtp:
                if config.SMTP_STARTTLS:
                    smtp.starttls()
                if config.SMTP_USER:
                    smtp.login(config.SMTP_USER, config.SMTP_PASSWORD)
                smtp.send_message(msg)
        except (smtplib.SMTPException, OSError) as exc:
            log.error("email delivery failed: %s", exc)

    def shutdown(self):
        self._pool.shutdown(wait=False)
