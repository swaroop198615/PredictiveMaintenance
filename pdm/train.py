"""Train the failure classifier on historical data and save it.

Run:  python -m pdm.train
"""

from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from pdm.config import ALERT_THRESHOLD, MODEL_PATH, SENSORS
from pdm.features import build_training_features
from pdm.simulator import generate_history


def evaluate(pipeline, X, y, threshold):
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
    }


def main():
    print("Generating historical data...")
    history = generate_history(n_machines=30, n_steps=4000, seed=7)
    X = build_training_features(history)
    y = history["label"]
    print(f"  {len(history):,} readings, {y.mean():.1%} labelled 'fails within 24 h'")

    # Split by machine, not by row. Neighbouring readings are almost identical,
    # so a random row split would leak the answer into the test set.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=history["machine_id"]))

    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("forest", RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
    ])
    print("Training Random Forest...")
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])

    metrics = {
        "at_0.5": evaluate(pipeline, X.iloc[test_idx], y.iloc[test_idx], 0.5),
        "at_alert_threshold": evaluate(pipeline, X.iloc[test_idx], y.iloc[test_idx], ALERT_THRESHOLD),
    }

    # Normal (healthy) behaviour of each sensor, used later by the drift check.
    healthy = history.loc[history["hours_to_failure"] > 72, SENSORS]
    baseline = {s: {"mean": float(healthy[s].mean()), "std": float(healthy[s].std())} for s in SENSORS}

    importances = sorted(zip(X.columns, pipeline.named_steps["forest"].feature_importances_),
                         key=lambda p: -p[1])[:8]

    bundle = {
        "pipeline": pipeline,
        "features": list(X.columns),
        "baseline": baseline,
        "metrics": metrics,
        "top_features": [(name, round(float(v), 4)) for name, v in importances],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    print(f"\nHeld-out machines ({len(test_idx):,} readings):")
    for name, m in metrics.items():
        print(f"  {name}: AUC {m['roc_auc']}  precision {m['precision']}  recall {m['recall']}  "
              f"(TP {m['true_positives']}, FP {m['false_positives']}, FN {m['false_negatives']})")
    print("Top features:", ", ".join(f"{n} ({v})" for n, v in bundle["top_features"][:5]))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    np.random.seed(42)
    main()
