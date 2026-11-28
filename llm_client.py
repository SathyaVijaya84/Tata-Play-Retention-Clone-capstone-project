"""llm_client.py -- one reliable function for talking to a chat-completion API.

By default every call goes to the offline mock (mock_llm.post): no key, no network, no cost.
Set the environment variable LLM_MODE=live to send the very same payload to a real OpenRouter-style endpoint
with requests.post; the key is then read from the environment variable LLM_API_KEY (keep it in a .env file that
is listed in .gitignore -- the code never contains a key).
"""
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05                  # seconds; retry n waits BASE_DELAY * 2**n  (0.05, 0.10, 0.20)
MAX_RETRIES = 3
LIVE_URL = os.environ.get("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
STATS = {"calls": 0, "rate_limited": 0, "length_cut": 0}     # simple counters for the README demonstrations


class LLMError(RuntimeError):
    """Raised for responses that must not be retried (400, 401, 404, other non-200) or when retries run out."""

    def __init__(self, status_code, message):
        super().__init__(f"LLM request failed with HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the counters in STATS (call next to mock_llm.reset())."""
    for k in STATS:
        STATS[k] = 0


def _transport():
    """Return (post_function, url, api_key) for the current mode: the mock by default, requests when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "mock").lower() == "live":
        import requests                                       # imported only in live mode
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but the LLM_API_KEY environment variable is empty")
        return requests.post, LIVE_URL, key
    return mock_llm.post, mock_llm.URL, "mock-key"


def build_request(messages, temperature=0.0, max_tokens=300, api_key="mock-key"):
    """Build the headers and JSON payload for one chat-completion request."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    return headers, payload


def _error_message(resp):
    """Pull a readable error message out of a failed response."""
    try:
        return resp.json().get("error", {}).get("message", resp.text)
    except Exception:                                         # non-JSON body
        return getattr(resp, "text", "")


def call_llm(messages, temperature=0.0, max_tokens=300, post=None, url=None, headers=None):
    """Send `messages` (list of {"role", "content"} dicts) and return the reply text.

    - returns the text only on HTTP 200
    - retries on 429 only: at most 3 retries, waiting BASE_DELAY * 2**n seconds before retry n (n = 0, 1, 2)
    - raises LLMError straight away (no retry) for 400, 401, 404 and any other status
    - prints a note when finish_reason is "length" (the reply was cut by max_tokens)
    The optional post / url / headers arguments exist only so the README demonstrations can send broken requests.
    """
    default_post, default_url, key = _transport()
    post, url = post or default_post, url or default_url
    h, payload = build_request(messages, temperature, max_tokens, key)
    if headers is not None:
        h = headers
    for attempt in range(MAX_RETRIES + 1):
        STATS["calls"] += 1
        resp = post(url, headers=h, json=payload, timeout=60)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length_cut"] += 1
                print(f"  [note] finish_reason='length': the reply was cut off at max_tokens={max_tokens}")
            return choice["message"]["content"]
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        raise LLMError(resp.status_code, _error_message(resp))
    raise LLMError(429, "still rate limited after 3 retries")       # pragma: no cover (loop always returns/raises)


def call_llm_raw(messages, temperature=0.0, max_tokens=300, **kw):
    """Like call_llm but returns (text, finish_reason); used by the max_tokens demonstration."""
    default_post, default_url, key = _transport()
    h, payload = build_request(messages, temperature, max_tokens, key)
    resp = default_post(default_url, headers=h, json=payload, timeout=60)
    if resp.status_code != 200:
        raise LLMError(resp.status_code, _error_message(resp))
    c = resp.json()["choices"][0]
    return c["message"]["content"], c["finish_reason"]


def lc_messages_to_dicts(prompt_value):
    """Convert a LangChain prompt value into the plain role/content dicts the API expects."""
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in prompt_value.to_messages()]


def llm_from_prompt(prompt_value):
    """LangChain-pipe-friendly step: prompt value in, reply text out (used as `prompt | llm_from_prompt | parser`)."""
    return call_llm(lc_messages_to_dicts(prompt_value))
