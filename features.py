"""features.py -- shared feature building for Part B (training) and copilot.py (re-scoring).

Both use build_model_table(), so a subscriber is described in exactly the same way at training time and at scoring time.
The three recharge features are computed in SQL from the clean recharges table, as of 2026-03-31.
"""
import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "data/tataplay.db"
SNAPSHOT = "2026-03-31"
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]   # not known at prediction time -> never a feature
TARGET = "churned"

# One row per subscriber. LEFT JOIN keeps subscribers with no recharge rows; COALESCE turns their NULL sums into 0.
# recency_days stays NULL (missing) when there is no successful recharge.
FEATURE_SQL = f"""
SELECT s.*,
       COALESCE(SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END), 0) AS n_success_6m,
       COALESCE(SUM(CASE WHEN r.status = 'failed'  THEN 1 ELSE 0 END), 0) AS n_failed_6m,
       CAST(julianday('{SNAPSHOT}') - julianday(MAX(CASE WHEN r.status = 'success' THEN r.recharge_date END))
            AS INTEGER) AS recency_days
FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.recharge_date <= '{SNAPSHOT}'
{{where}}
GROUP BY s.subscriber_id
ORDER BY s.rowid          -- keep the clean-file row order (the split depends on it)
"""


def build_model_table(con, subscriber_ids=None):
    """Return the modelling table (all subscriber columns + n_success_6m, n_failed_6m, recency_days).

    con            -- an open sqlite3 connection to data/tataplay.db
    subscriber_ids -- optional list of ids; None means every subscriber
    SQLite NULLs arrive as None; they are converted to NaN so the pipeline's imputers treat them as missing.
    """
    params = []
    where = ""
    if subscriber_ids is not None:
        params = list(subscriber_ids)
        where = f"WHERE s.subscriber_id IN ({','.join('?' * len(params))})"
    df = pd.read_sql_query(FEATURE_SQL.format(where=where), con, params=params)
    df = df.replace({None: np.nan})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def load_model_table(db_path=DB_PATH, subscriber_ids=None):
    """Convenience wrapper: open the database, build the table, close the connection."""
    with sqlite3.connect(db_path) as con:
        return build_model_table(con, subscriber_ids)
