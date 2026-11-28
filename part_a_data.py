"""part_a_data.py -- Part A: audit the raw exports, clean them, store them in SQLite and run the SQL queries.

Run:  python part_a_data.py
Reads  data/raw/*.csv
Writes data/clean/{subscribers,recharges,plans}.csv and data/tataplay.db
No missing value is filled here: imputation happens inside the Part B pipeline, after the train/test split.
"""
import os
import re
import sqlite3

import pandas as pd

RAW, CLEAN, DB = os.path.join("data", "raw"), os.path.join("data", "clean"), os.path.join("data", "tataplay.db")
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def section(title):
    """Print a visible section header so the console output is easy to read."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def audit_table(df, name):
    """Print shape, data types and the missing-value count and percentage of every column."""
    print(f"\n--- {name}: shape {df.shape[0]} rows x {df.shape[1]} columns")
    report = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                           "missing_pct": (df.isna().mean() * 100).round(2)})
    print(report.to_string())


def is_plain_number(value):
    """True when a raw text value is a plain number such as 498 or 498.0 (no currency text)."""
    return bool(re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", str(value)))


def audit(subs_raw, rech_raw):
    """Task 2: audit figures for the two raw tables."""
    section("PART A - TASK 2: AUDIT OF THE RAW TABLES")
    audit_table(subs_raw, "subscribers.csv")
    audit_table(rech_raw, "recharges.csv")
    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    figures = {
        "subscribers rows": len(subs_raw),
        "subscribers exact duplicate rows": int(subs_raw.duplicated().sum()),
        "distinct subscriber_id": subs_raw["subscriber_id"].nunique(),
        "blank age": int(subs_raw["age"].isna().sum()),
        "age values outside 10-100": int(((age_num < 10) | (age_num > 100)).sum()),
        "blank payment_mode": int(subs_raw["payment_mode"].isna().sum()),
        "distinct raw city spellings": subs_raw["city"].nunique(),
        "distinct raw auto_renew spellings": subs_raw["auto_renew"].nunique(),
        "blank next_cycle_recharge_inr": int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
        "recharges rows": len(rech_raw),
        "recharges exact duplicate rows": int(rech_raw.duplicated().sum()),
        "distinct recharge_id": rech_raw["recharge_id"].nunique(),
        "amount_inr values that are not plain numbers": int((~rech_raw["amount_inr"].map(is_plain_number)).sum()),
        "distinct raw status spellings": rech_raw["status"].nunique(),
        "recharge rows with unknown subscriber_id": int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()),
    }
    print("\nKey audit figures:")
    for k, v in figures.items():
        print(f"  {k:<48} {v}")
    print("\nRaw city spellings:", sorted(subs_raw["city"].unique()))
    print("Raw auto_renew spellings:", sorted(subs_raw["auto_renew"].unique()))
    print("Raw status spellings:", sorted(rech_raw["status"].unique()))


def clean_subscribers(subs_raw):
    """Task 3: drop duplicates, standardise city and auto_renew, blank out impossible ages. Returns (df, change log)."""
    section("PART A - TASK 3: CLEAN SUBSCRIBERS")
    log = []
    df = subs_raw.drop_duplicates().copy()
    log.append(("Removed exact duplicate subscriber rows", len(subs_raw) - len(df)))

    before = df["city"].copy()
    key = df["city"].str.strip().str.lower()
    df["city"] = key.map(CITY_MAP).fillna(key.str.title())
    log.append(("City values changed (trim, case, alias map)", int((before != df["city"]).sum())))

    before = df["auto_renew"].copy()
    df["auto_renew"] = df["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    log.append(("auto_renew values changed to Yes / No", int((before != df["auto_renew"]).sum())))

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    bad_age = (df["age"] < 10) | (df["age"] > 100)
    df.loc[bad_age, "age"] = pd.NA
    log.append(("Ages outside 10-100 set to missing", int(bad_age.sum())))
    df["age"] = df["age"].astype("Int64")

    print("Rows after de-duplication:", len(df))
    print("\nCity counts:\n" + df["city"].value_counts().to_string())
    print("\nauto_renew counts:\n" + df["auto_renew"].value_counts().to_string())
    print("\nMissing age:", int(df["age"].isna().sum()), "| missing payment_mode:", int(df["payment_mode"].isna().sum()))
    n_churn = int(df["churned"].sum())
    print(f"Churned subscribers: {n_churn} of {len(df)} ({n_churn / len(df):.2%})")
    return df, log


def clean_recharges(rech_raw, subs):
    """Task 4: drop duplicates and orphans, lower-case status, convert / rebuild amounts, parse dates."""
    section("PART A - TASK 4: CLEAN RECHARGES")
    log = []
    df = rech_raw.drop_duplicates().copy()
    log.append(("Removed exact duplicate recharge rows", len(rech_raw) - len(df)))
    n = len(df)
    df = df[df["subscriber_id"].isin(subs["subscriber_id"])].copy()
    log.append(("Removed recharge rows whose subscriber does not exist", n - len(df)))

    before = df["status"].copy()
    df["status"] = df["status"].str.strip().str.lower()
    log.append(("Status values lower-cased", int((before != df["status"]).sum())))

    amount = pd.to_numeric(df["amount_inr"], errors="coerce")
    bad = amount.isna()
    monthly = df["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    df["amount_inr"] = amount.where(~bad, monthly).astype(float)
    log.append(("amount_inr rebuilt from monthly_recharge_inr (text such as 'INR 498')", int(bad.sum())))

    df["recharge_date"] = pd.to_datetime(df["recharge_date"], format="%Y-%m-%d").dt.date
    log.append(("recharge_date parsed as a date (all rows)", len(df)))

    print("Rows remaining:", len(df))
    print("\nStatus counts:\n" + df["status"].value_counts().to_string())
    total = df.loc[df["status"] == "success", "amount_inr"].sum()
    print(f"\nTotal successful recharge amount: INR {total:,.0f}")
    return df, log


def run_queries(con, subs, rech, plans):
    """Task 5: run every query in sql/queries.sql and print the results the brief asks for."""
    section("PART A - TASK 5: SQL QUERIES (sql/queries.sql)")
    text = open(os.path.join("sql", "queries.sql"), encoding="utf-8").read()
    blocks = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)[1:]
    queries = dict(zip(blocks[0::2], blocks[1::2]))
    res = {name: pd.read_sql_query(sql, con) for name, sql in queries.items()}

    q1 = res["Q1_revenue_by_plan"]
    print("\nQ1 - revenue by plan:\n" + q1.to_string(index=False))
    ok = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id") \
        .merge(plans[["plan_id", "plan_name"]], on="plan_id")
    g = ok.groupby("plan_name").agg(total=("amount_inr", "sum"), avg=("amount_inr", "mean"),
                                    subs=("subscriber_id", "nunique")).loc["Premium"]
    print(f"pandas groupby check for Premium: total {g['total']:,.0f} / avg {g['avg']:.2f} / subscribers {g['subs']}")

    q2 = res["Q2_never_recharged"]
    print(f"\nQ2 - subscribers who never successfully recharged: {len(q2)}, "
          f"of whom tenure_months = 0: {int((q2['tenure_months'] == 0).sum())}")

    q3 = res["Q3_rank_within_city"]
    print("\nQ3 - subscribers with RANK() = 1 per city:\n" +
          q3[q3["rnk"] == 1].groupby("city").size().to_string())
    print("ROW_NUMBER() = 1 per city:", q3[q3["row_num"] == 1].groupby("city").size().to_dict())
    print("Kolkata first four rows:\n" + q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    q4 = res["Q4_running_total_TP00010"]
    print("\nQ4 - running total for TP00010:\n" + q4.to_string(index=False))


def main():
    """Run the whole of Part A in order."""
    subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"), dtype={"age": "string"})
    rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": "string"})
    plans = pd.read_csv(os.path.join(RAW, "plans.csv"))

    audit(subs_raw, rech_raw)
    subs, log_s = clean_subscribers(subs_raw)
    rech, log_r = clean_recharges(rech_raw, subs)

    section("CLEANING RULES AND HOW MANY VALUES / ROWS EACH CHANGED")
    for rule, n in log_s + log_r:
        print(f"  {rule:<75} {n}")

    os.makedirs(CLEAN, exist_ok=True)
    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    plans.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)

    if os.path.exists(DB):
        os.remove(DB)
    with sqlite3.connect(DB) as con:
        subs.to_sql("subscribers", con, index=False)
        rech.assign(recharge_date=rech["recharge_date"].astype(str)).to_sql("recharges", con, index=False)
        plans.to_sql("plans", con, index=False)
        run_queries(con, subs, rech, plans)
    print(f"\nSaved data/clean/*.csv and {DB}")


if __name__ == "__main__":
    main()
