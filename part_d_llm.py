"""part_d_llm.py -- Part D tasks 1-3: reliable client demos, few-shot ticket classification, validated extraction.

Run:  python part_d_llm.py
Reads  data/raw/tickets.csv, data/raw/few_shot_examples.csv
Writes outputs/ticket_classification.csv, outputs/ticket_extractions.jsonl
"""
import json
import os
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, LLMError, call_llm, call_llm_raw, lc_messages_to_dicts, llm_from_prompt, reset_stats

OUT = "outputs"
LABELS = ["billing", "signal", "plan_change", "cancellation"]


def section(title):
    """Print a visible section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def fresh_run():
    """Restart the mock's call counter and our own counters before an independent run."""
    mock_llm.reset()
    reset_stats()


# ===================================================================================== task 1
def demo_client():
    """Task 1 demonstrations (a)-(d)."""
    section("TASK 1 - RELIABLE CLIENT DEMONSTRATIONS")
    msgs = [{"role": "user", "content": "Hello"}]

    fresh_run()
    try:
        call_llm(msgs, headers={"Content-Type": "application/json"})          # no Authorization header
    except LLMError as e:
        print(f"(a) no Authorization header -> HTTP {e.status_code}  ({e})")
    fresh_run()
    try:
        call_llm(msgs, url="https://openrouter.ai/api/v1/wrong-path")
    except LLMError as e:
        print(f"(a) wrong URL                -> HTTP {e.status_code}  ({e})")

    fresh_run()
    text, finish = call_llm_raw([{"role": "user", "content": "Tell me what you can do."}], max_tokens=3)
    print(f"(b) max_tokens=3 -> finish_reason '{finish}', text '{text}'")

    fresh_run()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history = call_llm([{"role": "user", "content": "My name is Asha."},
                             {"role": "assistant", "content": "Nice to meet you, Asha."},
                             {"role": "user", "content": "What is my name?"}])
    print(f"(c) no memory: alone -> '{alone}' | with the earlier turns resent -> '{with_history}'")

    fresh_run()
    for _ in range(30):
        call_llm([{"role": "user", "content": "ping"}])
    print(f"(d) 30 calls -> {STATS['rate_limited']} rate-limited responses recovered, "
          f"{mock_llm._state['calls']} calls to post in total")


# ===================================================================================== task 2
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV and broadband provider.\n"
          "Task: read one customer ticket and assign exactly one category.\n"
          "Allowed labels: billing, signal, plan_change, cancellation.\n"
          "Respond with only the label, in lower case, and nothing else.\n"
          "Do not create new labels; if unsure, choose the closest of the four allowed labels.")


def few_shot_prompt():
    """Strong prompt plus the 13 labelled examples in the exact 'Ticket: ... / Label: ...' form the mock reads."""
    ex = pd.read_csv(os.path.join("data", "raw", "few_shot_examples.csv"))
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(ex["text"], ex["label"]))
    return STRONG + "\n\nExamples:\n\n" + shots


def make_classifier(system_text):
    """prompt | our LLM function | StrOutputParser()  -- a LangChain runnable chain."""
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")),
                                               ("human", "{ticket}")])
    return prompt | llm_from_prompt | StrOutputParser()


def classify(tickets):
    """Task 2: run the three prompts and report validity / accuracy."""
    section("TASK 2 - PROMPT DESIGN AND FEW-SHOT CLASSIFICATION")
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    print("Readable tickets:", len(readable))
    results = {}
    for name, system in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt())]:
        fresh_run()
        chain = make_classifier(system)
        preds = [chain.invoke({"ticket": t}).strip() for t in readable["text"]]
        readable[name] = preds
        valid = sum(p in LABELS for p in preds)
        correct = int((readable[name] == readable["true_category"]).sum())
        results[name] = (valid, correct, STATS["rate_limited"])
        print(f"{name:<10} valid labels {valid:>3}/{len(readable)} | correct {correct:>3} "
              f"({correct / len(readable):.2%}) | rate limits recovered {STATS['rate_limited']}")
    print("Example weak output:", repr(readable["weak"].iloc[0]))
    readable[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv(
        os.path.join(OUT, "ticket_classification.csv"), index=False)
    wrong = readable[readable["few_shot"] != readable["true_category"]]
    print("\nTickets few-shot still gets wrong:")
    for _, r in wrong.iterrows():
        print(f"  {r['ticket_id']} true={r['true_category']:<12} pred={r['few_shot']:<12} | {r['text']}")
    zs_wrong = readable[readable["zero_shot"] != readable["true_category"]]
    print("\nZero-shot confusion (true -> predicted):")
    print(zs_wrong.groupby(["true_category", "zero_shot"]).size().to_string())


# ===================================================================================== task 3
class TicketRecord(BaseModel):
    """One validated record extracted from a support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo():
    """Show coercion and the two kinds of validation error."""
    section("TASK 3 - PYDANTIC BEHAVIOUR ON THREE HAND-MADE INPUTS")
    base = {"subscriber_id": "TP00001", "category": "billing", "wants_refund": False}
    r = TicketRecord(**base, urgency="3")
    print(f"urgency='3' -> accepted, converted to {r.urgency!r} ({type(r.urgency).__name__})")
    for label, data in [("urgency=9", {**base, "urgency": 9}), ("category='refund'", {**base, "urgency": 2,
                                                                                      "category": "refund"})]:
        try:
            TicketRecord(**data)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{label} -> ValidationError on field '{err['loc'][0]}', type '{err['type']}': {err['msg']}")


def failure_kind(text):
    """Classify a failed reply: 'not valid JSON' or 'valid JSON, breaks the schema'."""
    try:
        json.loads(text)
        return "schema"
    except Exception:
        return "json"


def extract(tickets):
    """Task 3: PydanticOutputParser chain with up to 2 self-correcting retries and a manual_review fallback."""
    section("TASK 3 - VALIDATED STRUCTURED EXTRACTION")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You extract structured fields from one customer support ticket of a satellite TV "
                   "provider. Return only one JSON object.\n{format_instructions}"),
        ("human", "{ticket}")]).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | llm_from_prompt | parser          # the plain chain, shown for clarity
    print("Chain:", " | ".join(type(s).__name__ if not callable(s) or hasattr(s, 'invoke') else s.__name__
                              for s in chain.steps))

    fresh_run()
    rows, first_fail = [], {"json": 0, "schema": 0}
    first_fail_detail = {"prose": 0, "unreadable": 0, "urgency": 0, "category": 0}
    for _, t in tickets.iterrows():
        messages = lc_messages_to_dicts(prompt.invoke({"ticket": t["text"]}))
        record, status, attempts = None, "manual_review", 0
        for attempt in range(3):                       # first try + 2 retries
            attempts += 1
            reply = call_llm(messages)
            try:
                record = parser.parse(reply)
                status = "valid_first_attempt" if attempt == 0 else "valid_after_retry"
                break
            except OutputParserException as e:
                if attempt == 0:
                    kind = failure_kind(reply)
                    first_fail[kind] += 1
                    if kind == "json":
                        first_fail_detail["unreadable" if t["text"].strip() == "..." else "prose"] += 1
                    else:
                        first_fail_detail["urgency" if '"urgency": 7' in reply else "category"] += 1
                messages = messages + [{"role": "assistant", "content": reply},
                                       {"role": "user", "content": f"VALIDATION ERROR: {str(e).splitlines()[0]} "
                                                                   "Return one corrected JSON object only."}]
        rows.append({"ticket_id": t["ticket_id"], "status": status, "attempts": attempts,
                     "record": json.loads(record.model_dump_json()) if record else None})

    with open(os.path.join(OUT, "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(rows)
    print("\nOutcome counts:\n" + df["status"].value_counts().to_string())
    print(f"First-attempt failures: {sum(first_fail.values())} | not valid JSON {first_fail['json']} "
          f"(chatty prose {first_fail_detail['prose']}, unreadable '...' {first_fail_detail['unreadable']}) | "
          f"valid JSON breaking the schema {first_fail['schema']} (urgency 7: {first_fail_detail['urgency']}, "
          f"category outside list: {first_fail_detail['category']})")
    print("Rate-limited responses recovered:", STATS["rate_limited"])
    valid = [r["record"] for r in rows if r["record"]]
    print(f"Valid records {len(valid)} | wants_refund true {sum(v['wants_refund'] for v in valid)} | "
          f"null subscriber_id {sum(v['subscriber_id'] is None for v in valid)}")
    print("manual_review tickets:", list(df.loc[df['status'] == 'manual_review', 'ticket_id']))


def main():
    """Run Part D tasks 1-3."""
    os.makedirs(OUT, exist_ok=True)
    tickets = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
    demo_client()
    classify(tickets)
    pydantic_demo()
    extract(tickets)


if __name__ == "__main__":
    main()
