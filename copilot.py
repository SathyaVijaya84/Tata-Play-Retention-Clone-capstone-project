"""copilot.py -- Part D task 5: the Retention Copilot. Pulls together Parts A, B, C and the Part D retrieval.

Run:  python copilot.py
Reads  data/tataplay.db (Part A), outputs/churn_model.joblib (Part B),
       outputs/retention_priority.csv and outputs/segments.csv (Part C), data/policies/*.txt (Part D retrieval)
Writes outputs/retention_briefs.jsonl

For each subscriber on the priority list it:
  (i)   reads tenure_months and n_failed_6m from SQLite with SQL, using the same features.py function as Part B
  (ii)  takes churn_probability from the file, re-scores with the saved model and asserts they agree to 4 decimals,
        then derives risk_band (High >= 0.40, Medium >= 0.20, else Low)
  (iii) reads the segment name
  (iv)  retrieves the top-3 policy chunks
  (v)   asks the model (RETENTION BRIEF) for one JSON object, using only the policy context
  (vi)  validates the reply with Pydantic + our own consistency checks, retrying up to 2 times on failure
"""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import DB_PATH, FEATURES, build_model_table
from llm_client import STATS, call_llm, reset_stats
from rag import build_collection, format_context, load_policies, retrieve

OUT = "outputs"
SYSTEM = ("RETENTION BRIEF. You write a short retention brief for the retention desk. Reply with one JSON object only, "
          "with the keys subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context "
          "below to choose the action, and set policy_source to the file name of the policy you used.")
POLICY_FILES = set(load_policies())

# Loaded once and reused for every subscriber.
MODEL = joblib.load(os.path.join(OUT, "churn_model.joblib"))
SEGMENTS = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("subscriber_id")["segment_name"]
PRIORITY = pd.read_csv(os.path.join(OUT, "retention_priority.csv")).set_index("subscriber_id")
COLLECTION = build_collection(400, 60)


class RetentionBrief(BaseModel):
    """The validated brief the model must return."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """The rule written in retention_offers_policy.txt, used to verify every brief."""
    if band != "High":
        return "No retention offer applies"
    if n_failed >= 3:
        return "auto-renew setup call"
    if tenure >= 12:
        return "loyalty discount of 15 percent"
    return "free add-on pack for 2 months"


def check_consistency(brief, facts):
    """Our own checks on top of Pydantic: ids and band must echo what we sent, the source must be a real file."""
    problems = []
    if brief.subscriber_id != facts["subscriber_id"]:
        problems.append(f"subscriber_id must be {facts['subscriber_id']}")
    if brief.risk_band != facts["risk_band"]:
        problems.append(f"risk_band must be {facts['risk_band']}")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}")
    return problems


def build_brief(subscriber_id):
    """Build, validate and return one retention brief record (facts + brief + status) for a subscriber."""
    # (i) read from the Part A database with SQL, through the shared Part B feature function
    with sqlite3.connect(DB_PATH) as con:
        row = build_model_table(con, [subscriber_id])
    row = row.replace({None: np.nan})
    tenure, n_failed = int(row["tenure_months"].iloc[0]), int(row["n_failed_6m"].iloc[0])

    # (ii) probability from the file, re-scored with the saved model; they must agree
    p_file = float(PRIORITY.loc[subscriber_id, "churn_probability"])
    p_model = float(MODEL.predict_proba(row[FEATURES])[:, 1][0])
    assert round(p_file, 4) == round(p_model, 4), f"{subscriber_id}: file {p_file} vs re-score {p_model}"
    band = risk_band(p_file)

    # (iii) segment, (iv) retrieval
    segment = SEGMENTS.loc[subscriber_id]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = retrieve(COLLECTION, query, k=3)

    # (v) the model call
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": segment}
    user = ("FACTS:\n" + "\n".join(f"{k}: {v}" for k, v in facts.items()) +
            "\n\nPOLICY CONTEXT:\n" + format_context(hits))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    # (vi) parse, validate, retry up to 2 times
    brief, status, attempts = None, "manual_review", 0
    for attempt in range(3):
        attempts += 1
        reply = call_llm(messages)
        try:
            candidate = PARSER.parse(reply)
            problems = check_consistency(candidate, facts)
            if problems:
                raise OutputParserException("; ".join(problems))
            brief, status = candidate, "valid"
            break
        except OutputParserException as e:
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {str(e).splitlines()[0]}"}]
    rule = expected_action(band, tenure, n_failed)
    follows_rule = bool(brief) and rule in brief.recommended_action
    return {"subscriber_id": subscriber_id, "status": status, "attempts": attempts,
            "facts": {**facts, "churn_probability": round(p_file, 4), "rescored_probability": round(p_model, 4)},
            "retrieved_sources": [h["source"] for h in hits],
            "brief": json.loads(brief.model_dump_json()) if brief else None,
            "expected_by_rule": rule, "follows_rule": follows_rule}


def main():
    """Run build_brief for the 15 subscribers of the priority list and write outputs/retention_briefs.jsonl."""
    mock_llm.reset(); reset_stats()
    records = [build_brief(sid) for sid in PRIORITY.index]
    with open(os.path.join(OUT, "retention_briefs.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print("=" * 100 + "\nPART D TASK 5 - RETENTION BRIEFS\n" + "=" * 100)
    print(f"{'subscriber':<10} {'prob':>6} {'band':<7} {'tenure':>6} {'failed':>6}  {'segment':<22} action")
    for r in records:
        fa, b = r["facts"], r["brief"] or {}
        print(f"{fa['subscriber_id']:<10} {fa['churn_probability']:>6.3f} {fa['risk_band']:<7} {fa['tenure_months']:>6} "
              f"{fa['failed_recharges_6m']:>6}  {fa['segment']:<22} {b.get('recommended_action')} "
              f"[{b.get('policy_source')}]")
    print(f"\nValid briefs: {sum(r['status'] == 'valid' for r in records)}/{len(records)} | "
          f"follow the policy rule: {sum(r['follows_rule'] for r in records)}/{len(records)} | "
          f"all re-scores agreed to 4 decimals: True")
    print("Per risk band:", dict(Counter(r["facts"]["risk_band"] for r in records)))
    print("Per action:", dict(Counter(r["brief"]["recommended_action"] for r in records if r["brief"])))
    print("Sources:", dict(Counter(r["brief"]["policy_source"] for r in records if r["brief"])))
    print("Rate-limited responses recovered:", STATS["rate_limited"])


if __name__ == "__main__":
    main()
