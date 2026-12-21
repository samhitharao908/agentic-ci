"""Chat client for Groq's free plan. The endpoint is OpenAI-compatible, so a later paid provider is a URL and key change."""

import json
import urllib.error
import urllib.request

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"


class LLMError(RuntimeError):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__("Model API {0}: {1}".format(status, body[:500]))


def complete(token, messages, model=DEFAULT_MODEL, max_tokens=400, url=None):
    if url is None:
        url = CHAT_URL
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    # gpt-oss reasons by default. Low effort keeps a short comment inside the free token quota.
    if "groq.com" in url and model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    # Cloudflare in front of Groq rejects urllib's default User-Agent with error 1010.
    request.add_header("User-Agent", "agentic-ci/0.1.0")
    request.add_header("Accept", "application/json")
    request.add_header("Authorization", "Bearer {0}".format(token))
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise LLMError(exc.code, raw) from exc
    try:
        content = body["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LLMError(200, json.dumps(body)[:500]) from exc
    content = content.strip()
    if not content:
        raise LLMError(200, "Model returned an empty comment.")
    return content
