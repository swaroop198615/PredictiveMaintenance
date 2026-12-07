"""Feature engineering shared by training and serving.

Using one function for both avoids train/serve skew: the model sees exactly
the same kind of features when it is scored live as when it was trained.
"""

import pandas as pd

from pdm.config import MAX_FFILL, SENSORS, WINDOW


def build_features(readings: pd.DataFrame) -> pd.DataFrame:
    """Turn the time-ordered readings of ONE machine into one feature row per reading.

    Missing values are carried forward for a few readings; anything still
    missing (e.g. at the very start) is filled by the model's imputer.
    """
    x = readings[SENSORS].astype(float).ffill(limit=MAX_FFILL)
    rolling = x.rolling(WINDOW, min_periods=3)

    return pd.concat(
        [
            x.add_suffix("_last"),
            rolling.mean().add_suffix("_mean"),
            rolling.std().add_suffix("_std"),
            ((x - x.shift(WINDOW - 1)) / (WINDOW - 1)).add_suffix("_slope"),
        ],
        axis=1,
    )


def build_training_features(history: pd.DataFrame) -> pd.DataFrame:
    """Apply build_features machine by machine so windows never mix machines."""
    parts = []
    for _, machine_df in history.groupby("machine_id", sort=False):
        parts.append(build_features(machine_df.sort_values("timestamp")))
    return pd.concat(parts).loc[history.index]
