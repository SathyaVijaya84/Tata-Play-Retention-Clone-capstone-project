"""part_d_rag.py -- Part D task 4: retrieval-augmented policy assistant and its evaluation.

Run:  python part_d_rag.py
Reads  data/policies/*.txt, data/raw/policy_eval.csv
Writes outputs/rag_eval.csv and outputs/rag_threshold.txt (the calibrated threshold, reused by copilot.py)
"""
import os
import re

import numpy as np
import pandas as pd

import mock_llm
from llm_client import STATS, reset_stats
from rag import FALLBACK, answer, build_collection, chunk_text, embedding_name, load_policies, retrieve

OUT = "outputs"


def section(title):
    """Print a visible section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def keyword_baseline(question, policies):
    """Pick the policy file sharing the most non-stop-words with the question (ties -> alphabetically first)."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {f: len(q & (set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP)) for f, t in policies.items()}
    best = max(scores.values())
    return sorted(f for f, s in scores.items() if s == best)[0]


def main():
    """Run task 4 (a)-(e)."""
    os.makedirs(OUT, exist_ok=True)
    policies = load_policies()
    ev = pd.read_csv(os.path.join("data", "raw", "policy_eval.csv"), keep_default_na=False)
    answerable = ev["expected_file"] != ""

    section("TASK 4a - CHUNKING (size=400, overlap=60)")
    for f, t in policies.items():
        print(f"  {f:<34} {len(t):>4} chars -> {len(chunk_text(t))} chunks")
    print("  total chunks:", sum(len(chunk_text(t)) for t in policies.values()))

    section(f"TASK 4b/c - EMBED, STORE, EVALUATE RETRIEVAL  [embedding: {embedding_name()}]")
    col = build_collection(400, 60)
    print("Collection size:", col.count(), "| distance:", col.metadata)
    rows = []
    for _, r in ev.iterrows():
        hits = retrieve(col, r["question"], k=3)
        rows.append({"question": r["question"], "expected_file": r["expected_file"],
                     "expected_fact": r["expected_fact"], "top1_source": hits[0]["source"],
                     "top1_similarity": round(hits[0]["similarity"], 4),
                     "hit_at_3": bool(r["expected_file"]) and r["expected_file"] in [h["source"] for h in hits],
                     "fact_in_top3": bool(r["expected_fact"]) and any(r["expected_fact"] in h["text"] for h in hits),
                     "keyword_top1": keyword_baseline(r["question"], policies)})
    res = pd.DataFrame(rows)
    a, u = res[answerable], res[~answerable]
    print(f"Answerable: top-3 file hits {int(a['hit_at_3'].sum())}/12 | top-1 file correct "
          f"{int((a['top1_source'] == a['expected_file']).sum())}/12")
    print(f"Answerable top-1 similarity: {a['top1_similarity'].min():.3f} to {a['top1_similarity'].max():.3f} "
          f"(mean {a['top1_similarity'].mean():.3f})")
    print("Unanswerable top-1 similarity:", [f"{s:.3f}" for s in u["top1_similarity"]])
    print(f"Keyword baseline top-1 correct: {int((a['keyword_top1'] == a['expected_file']).sum())}/12")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(res[["question", "expected_file", "top1_source", "top1_similarity", "keyword_top1"]].to_string())

    section("TASK 4d - CALIBRATE THE THRESHOLD AND ANSWER (grounded vs ungrounded)")
    lo_ans, hi_un = a["top1_similarity"].min(), u["top1_similarity"].max()
    threshold = round((lo_ans + hi_un) / 2, 3)
    print(f"Lowest answerable {lo_ans:.3f}, highest unanswerable {hi_un:.3f} -> threshold {threshold:.3f} "
          f"(window {lo_ans - hi_un:.3f} wide, margin +/-{(lo_ans - hi_un) / 2:.3f})")
    with open(os.path.join(OUT, "rag_threshold.txt"), "w") as f:
        f.write(f"{threshold}\n")

    mock_llm.reset(); reset_stats()
    grounded, ungrounded = [], []
    for q in ev["question"]:
        grounded.append(answer(col, q, threshold, grounded=True)[0])
        ungrounded.append(answer(col, q, threshold, grounded=False)[0])
    res["grounded_answer"], res["ungrounded_answer"] = grounded, ungrounded
    res["fact_in_answer"] = [bool(f) and f in g for f, g in zip(res["expected_fact"], res["grounded_answer"])]
    print(f"Grounded answers containing the expected fact: {int(res.loc[answerable, 'fact_in_answer'].sum())}/12")
    print(f"Unanswerable questions given the fallback: {int((res.loc[~answerable, 'grounded_answer'] == FALLBACK).sum())}/4")
    print(f"Distinct ungrounded answers: {res['ungrounded_answer'].nunique()} -> '{res['ungrounded_answer'].iloc[0]}'")
    print("Rate-limited responses recovered:", STATS["rate_limited"])
    for _, r in res.iterrows():
        print(f"  Q: {r['question']}\n     -> {r['grounded_answer'].replace(chr(10), ' ')}")
    res[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer",
         "ungrounded_answer"]].to_csv(os.path.join(OUT, "rag_eval.csv"), index=False)
    print("Wrote outputs/rag_eval.csv")

    section("TASK 4e - CHUNK SIZE MATTERS (size=200, overlap=30)")
    small = build_collection(200, 30)
    print("Chunks:", small.count())
    mock_llm.reset(); reset_stats()
    fact_top3, fact_ans, cmp_rows = 0, 0, []
    big = res.set_index("question")
    for _, r in ev[answerable].iterrows():
        hits = retrieve(small, r["question"], k=3)
        in_top3 = any(r["expected_fact"] in h["text"] for h in hits)
        fact_top3 += in_top3
        ans = answer(small, r["question"], threshold, grounded=True)[0]
        ok = r["expected_fact"] in ans
        fact_ans += ok
        cmp_rows.append({"question": r["question"], "expected_fact": r["expected_fact"],
                         "fact_in_top3_400": bool(big.loc[r["question"], "fact_in_top3"]),
                         "answer_has_fact_400": bool(big.loc[r["question"], "fact_in_answer"]),
                         "fact_in_top3_200": in_top3, "answer_has_fact_200": ok,
                         "top1_similarity_200": round(hits[0]["similarity"], 4), "answer_200": ans})
        if not ok:
            print(f"  missed: {r['question']} | fact '{r['expected_fact']}' | answer: {ans.replace(chr(10), ' ')}")
    pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT, "rag_chunk_size.csv"), index=False)
    print("Wrote outputs/rag_chunk_size.csv")
    print(f"200/30: fact in top-3 chunks {fact_top3}/12 | grounded answers with the fact {fact_ans}/12")
    print(f"400/60: fact in top-3 chunks {int(res.loc[answerable, 'fact_in_top3'].sum())}/12 | "
          f"grounded answers with the fact {int(res.loc[answerable, 'fact_in_answer'].sum())}/12")


if __name__ == "__main__":
    main()
