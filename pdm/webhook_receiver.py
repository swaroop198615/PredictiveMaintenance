"""Tiny stand-in for Slack / Teams / PagerDuty so the webhook alert can be
demonstrated without an external account. It prints every alert it receives.
"""

from flask import Flask, jsonify, request

app = Flask(__name__)
received = []


@app.post("/alert")
def receive():
    alert = request.get_json(silent=True) or {}
    received.append(alert)
    print(f"WEBHOOK RECEIVED: {alert.get('message', alert)}", flush=True)
    return jsonify(status="received")


@app.get("/alerts")
def list_alerts():
    return jsonify(received)


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
