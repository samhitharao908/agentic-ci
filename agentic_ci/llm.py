"""Chat client for Groq, Gemini, or any OpenAI-compatible chat-completions URL."""

import json
import os
import re
import socket
import urllib.error
import urllib.request

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"

# gpt-oss was trained with native tools. Groq returns 400 tool_use_failed when
# the model calls one and the request sent none. The verify agent declares these
# and the harness turns them back into fences it already knows how to run.
_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": (
                "Apply a unified diff in the sandbox. First, new test files only "
                "(--- /dev/null, +++ b/tests/test_name.py). "
                "Do not edit tests already in the repository. "
                "After those tests exit 1, a minimal production bugfix is allowed. "
                "Codex apply_patch (*** Begin Patch / *** Add File) is also accepted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "Unified diff or *** Begin Patch text.",
                    }
                },
                "required": ["patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite one file in the checkout. "
                "Use this for a new test file and for a root requirements file "
                "(requirements.txt, requirements-dev.txt, or requirements-test.txt). "
                "Do not overwrite a test file already in the checkout. "
                "After your tests exit 1, production files or requirements.txt. Do not rewrite tests then."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the checkout, such as tests/test_embed.py or requirements.txt.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full new text of the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "install_deps",
            "description": (
                "Install packages from a requirements file the agent wrote. "
                "This is the only sandbox step with network. "
                "Default file is requirements.txt. "
                "Lines are name and optional version pins. No URLs, git installs, or pip flags. "
                "torch, sentence-transformers, and openai are refused."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "requirements.txt, requirements-dev.txt, or requirements-test.txt.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run",
            "description": (
                "Run one allowlisted command in the sandbox. Allowed: ruff, pytest, "
                "python/python3 -m pytest|unittest|compileall|ruff. "
                "Pytest and unittest must name only the test files you wrote, for example "
                "python3 -m pytest -q tests/test_embed.py. "
                "Do not run pytest with no path. That would run the repository's existing tests. "
                "No pip and no network."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command to run."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Stop after the tests you wrote have passed, or when a production fix cannot be verified.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Optional short status."}
                },
            },
        },
    },
]


class LLMError(RuntimeError):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__("Model API {0}: {1}".format(status, body[:500]))


def resolve_llm(environ=None, model=None, url=None):
    """Pick token, model, and chat URL from the environment.

    GEMINI_API_KEY (or GOOGLE_API_KEY) selects Google AI Studio's OpenAI-compatible
    endpoint and ``gemini-3.5-flash-lite`` unless ``--model`` / ``LLM_BASE_URL`` say otherwise.
    """
    env = environ if environ is not None else os.environ
    chat_url = url or env.get("LLM_BASE_URL") or None
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    chosen = model or env.get("LLM_MODEL") or DEFAULT_MODEL
    if chat_url:
        if "generativelanguage.googleapis.com" in chat_url:
            token = gemini_key or env.get("LLM_API_KEY")
            if chosen == DEFAULT_MODEL:
                chosen = GEMINI_DEFAULT_MODEL
        elif "groq.com" in chat_url:
            token = env.get("GROQ_API_KEY") or env.get("LLM_API_KEY")
        elif "huggingface.co" in chat_url:
            token = env.get("HF_TOKEN") or env.get("LLM_API_KEY")
        else:
            token = (
                env.get("LLM_API_KEY")
                or env.get("GROQ_API_KEY")
                or gemini_key
                or env.get("HF_TOKEN")
            )
        return token or None, chosen, chat_url
    if gemini_key:
        if chosen == DEFAULT_MODEL:
            chosen = GEMINI_DEFAULT_MODEL
        return gemini_key, chosen, GEMINI_CHAT_URL
    token = env.get("GROQ_API_KEY") or env.get("HF_TOKEN") or env.get("LLM_API_KEY") or None
    return token, chosen, CHAT_URL


def _is_gemini(url):
    return "generativelanguage.googleapis.com" in (url or "")


def _timeout_seconds(url):
    # Gemini Flash thinking can sit silent until it finishes; 120s was not enough.
    return 180 if _is_gemini(url) else 120


def complete(token, messages, model=DEFAULT_MODEL, max_tokens=400, url=None, tools=False):
    if url is None:
        url = CHAT_URL
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    groq = "groq.com" in url
    gemini = _is_gemini(url)
    # gpt-oss and Gemini 3.x think by default. Low effort keeps latency inside the HTTP timeout.
    if (groq and model.startswith("openai/gpt-oss")) or gemini:
        payload["reasoning_effort"] = "low"
    if tools:
        payload["tools"] = _AGENT_TOOLS
        payload["tool_choice"] = "auto"
        if groq:
            payload["disable_tool_validation"] = True
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    # Cloudflare in front of Groq rejects urllib's default User-Agent with error 1010.
    request.add_header("User-Agent", "agentic-ci/0.1.0")
    request.add_header("Accept", "application/json")
    request.add_header("Authorization", "Bearer {0}".format(token))
    request.add_header("Content-Type", "application/json")
    timeout = _timeout_seconds(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        recovered = fences_from_failed_generation(raw)
        if recovered:
            return recovered
        raise LLMError(exc.code, raw) from exc
    except urllib.error.URLError as exc:
        if _is_timeout(getattr(exc, "reason", None)) or _is_timeout(exc):
            raise LLMError(408, _timeout_note(url, timeout)) from exc
        raise LLMError(0, "Could not reach the model API: {0}".format(exc.reason or exc)) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise LLMError(408, _timeout_note(url, timeout)) from exc
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(200, json.dumps(body)[:500]) from exc
    content = (message.get("content") or "").strip()
    converted = fences_from_tool_calls(message.get("tool_calls"))
    text = "\n\n".join(part for part in (content, converted) if part).strip()
    if not text:
        raise LLMError(200, "Model returned an empty comment.")
    return text


def _is_timeout(exc):
    if exc is None:
        return False
    if isinstance(exc, socket.timeout):
        return True
    if isinstance(exc, TimeoutError):
        return True
    return "timed out" in str(exc).lower()


def _timeout_note(url, timeout):
    host = "the model API"
    if "googleapis.com" in (url or ""):
        host = "Gemini"
    elif "groq.com" in (url or ""):
        host = "Groq"
    note = "Timed out after {0}s waiting for {1}.".format(timeout, host)
    if "googleapis.com" in (url or ""):
        note += " Retry, or use --model gemini-3.5-flash-lite."
    return note


def fences_from_failed_generation(raw):
    """Turn a Groq tool_use_failed 400 into the same fences a 200 tool call would produce.

    Groq may wrap the model output in valid JSON, or dump a truncated / invalid
    tool-call blob (raw newlines inside a JSON string). Recover either way.
    """
    if not raw:
        return None
    failed = None
    try:
        payload = json.loads(raw)
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            failed = error.get("failed_generation")
    except (TypeError, ValueError):
        failed = None
    if not failed:
        failed = _extract_jsonish_string(raw, "failed_generation")
    return fences_from_tool_payload(failed) or fences_from_tool_payload(raw)


def fences_from_tool_calls(calls):
    if not calls:
        return None
    parts = []
    for item in calls:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else item
        fence = _one_tool_to_fence(function.get("name") or item.get("name"), function.get("arguments"))
        if fence:
            parts.append(fence)
    return "\n\n".join(parts) or None


def fences_from_tool_payload(failed):
    if not failed:
        return None
    if isinstance(failed, str):
        text = failed.strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            return _fences_from_blob(text)
        return fences_from_tool_payload(parsed) or _fences_from_blob(text)
    if isinstance(failed, list):
        parts = []
        for item in failed:
            if not isinstance(item, dict):
                continue
            function = item.get("function") if isinstance(item.get("function"), dict) else item
            fence = _one_tool_to_fence(
                function.get("name") or item.get("name"),
                function.get("arguments") if "arguments" in function else item.get("arguments"),
            )
            if fence:
                parts.append(fence)
        return "\n\n".join(parts) or _fences_from_blob(json.dumps(failed))
    if not isinstance(failed, dict):
        return None
    function = failed.get("function") if isinstance(failed.get("function"), dict) else failed
    return _one_tool_to_fence(
        function.get("name") or failed.get("name"),
        function.get("arguments") if "arguments" in function else failed.get("arguments"),
    ) or _fences_from_blob(json.dumps(failed))


def _fences_from_blob(text):
    """Recover fences from a truncated or invalid tool-call string."""
    text = _maybe_unescape(text or "")
    if not text.strip():
        return None
    parts = []
    patch = _extract_apply_patch_text(text) or _extract_jsonish_string(text, "patch")
    if not patch and (
        "*** Add File:" in text
        or "*** Update File:" in text
        or "*** Delete File:" in text
        or text.lstrip().startswith("---")
    ):
        patch = text
    if patch:
        unified = patch_to_unified(patch)
        fence = _diff_fence(unified) if unified else None
        if fence:
            parts.append(fence)
    command = _extract_jsonish_string(text, "command") or _extract_jsonish_string(text, "cmd")
    lname = (_extract_jsonish_string(text, "name") or "").lower()
    if "write" in lname and "patch" not in lname:
        path = _extract_jsonish_string(text, "path") or _extract_jsonish_string(text, "filename")
        content = _extract_jsonish_string(text, "content")
        if path and content is not None:
            parts.append(_file_fence(path, content))
    if "install" in lname:
        path = _extract_jsonish_string(text, "path") or "requirements.txt"
        parts.append("```install\n{0}\n```".format(path))
    if command or any(token in lname for token in ("run", "shell", "bash", "exec")):
        if command:
            parts.append("```run\n{0}\n```".format(command.strip()))
    if "```done" in text or re.search(r'"name"\s*:\s*"done"', text, re.I):
        parts.append("```done\n```")
    return "\n\n".join(parts) or None


def _maybe_unescape(text):
    """Turn a one-line JSON-escaped blob into the apply_patch text the model wrote."""
    if not text or "\\n" not in text:
        return text
    if text.count("\n") > 2:
        return text
    return (
        text.replace("\\\\", "\x00")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\x00", "\\")
    )


def _extract_jsonish_string(raw, key):
    """Read a JSON string value even when the surrounding JSON is truncated or invalid."""
    if not raw or not key:
        return None
    match = re.search(r'"{0}"\s*:\s*"'.format(re.escape(key)), raw)
    if not match:
        return None
    i = match.end()
    out = []
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            out.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt))
            i += 2
            continue
        if ch == '"':
            break
        out.append(ch)
        i += 1
    value = "".join(out).strip()
    return value or None


def _extract_apply_patch_text(text):
    if not text:
        return None
    start = -1
    for marker in (
        "*** Begin Patch",
        "*** Add File:",
        "*** Update File:",
        "*** Delete File:",
    ):
        start = text.find(marker)
        if start >= 0:
            break
    if start < 0:
        return None
    end = text.find("*** End Patch", start)
    chunk = text[start:] if end < 0 else text[start : end + len("*** End Patch")]
    return chunk.strip() or None


def _file_marker(line, label):
    token = "*** {0}:".format(label)
    if token not in line:
        return None
    path = line.split(token, 1)[1].strip()
    path = path.strip("\"'`").split()[0] if path else ""
    path = path.strip("\"'`{},")
    return path or None


def _file_fence(path, content):
    body = "" if content is None else str(content).replace("\r\n", "\n").strip("\n")
    return "```write\n{0}\n{1}\n```".format(str(path).strip(), body)


def _one_tool_to_fence(name, arguments):
    lname = (name or "").lower()
    args = arguments
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            if "install" in lname:
                args = {"path": args.strip() or "requirements.txt"}
            elif "write" in lname and "patch" not in lname:
                args = {"content": args}
            else:
                args = {"patch": args} if args.strip() else {}
    if not isinstance(args, dict):
        args = {}
    if "done" in lname and "apply" not in lname:
        note = args.get("note") or args.get("message") or ""
        body = note.strip()
        return "```done\n{0}\n```".format(body) if body else "```done\n```"
    if "write" in lname and "patch" not in lname:
        path = args.get("path") or args.get("filename") or args.get("file")
        content = args.get("content")
        if content is None:
            content = args.get("text")
        if path and content is not None:
            return _file_fence(path, content)
        return None
    if "install" in lname:
        path = args.get("path") or args.get("requirements") or "requirements.txt"
        path = str(path).strip() or "requirements.txt"
        return "```install\n{0}\n```".format(path)
    if any(token in lname for token in ("run", "shell", "bash", "exec", "command")):
        command = args.get("command") or args.get("cmd") or args.get("code") or args.get("argv")
        if isinstance(command, list):
            command = " ".join(str(part) for part in command)
        if command:
            return "```run\n{0}\n```".format(str(command).strip())
        return None
    patch = args.get("patch") or args.get("diff") or args.get("code") or args.get("content")
    if patch or "patch" in lname or "diff" in lname:
        unified = patch_to_unified(patch or "")
        if unified:
            return _diff_fence(unified)
    return None


def _diff_fence(unified):
    text = (unified or "").strip("\n")
    if not text:
        return None
    return "```diff\n{0}\n```".format(text)


def patch_to_unified(text):
    """Turn Codex apply_patch text into a git-apply unified diff, or pass a unified diff through."""
    text = text or ""
    if (
        "*** Add File:" in text
        or "*** Update File:" in text
        or "*** Delete File:" in text
        or "Begin Patch" in text
    ):
        converted = _from_apply_patch(text)
        if converted:
            return converted
    return text if text.strip() else ""


def _from_apply_patch(text):
    files = []
    kind = None
    path = None
    body = []

    def flush():
        if path and kind:
            files.append((kind, path, list(body)))

    text = _maybe_unescape(text)
    extracted = _extract_apply_patch_text(text)
    if extracted:
        text = extracted
    for line in text.splitlines():
        stripped = line.strip()
        if "Begin Patch" in stripped:
            continue
        if stripped == "*** End Patch" or stripped.startswith("*** End of File"):
            flush()
            kind = None
            path = None
            body = []
            continue
        if (
            kind is None
            and stripped.endswith(".py")
            and " " not in stripped
            and not stripped.startswith("*")
        ):
            flush()
            kind = "update"
            path = stripped.lstrip("./")
            body = []
            continue
        added = _file_marker(stripped, "Add File")
        if added:
            flush()
            kind = "add"
            path = added
            body = []
            continue
        updated = _file_marker(stripped, "Update File")
        if updated:
            flush()
            kind = "update"
            path = updated
            body = []
            continue
        deleted = _file_marker(stripped, "Delete File")
        if deleted:
            flush()
            kind = "delete"
            path = deleted
            body = []
            continue
        if kind:
            body.append(line)
    flush()

    chunks = []
    for kind, path, rows_in in files:
        path = path.lstrip("./")
        if not path:
            continue
        if kind == "add":
            rows = []
            for row in rows_in:
                if row.startswith("@@") or row.startswith("***"):
                    continue
                if row.startswith("+"):
                    rows.append(row)
                elif row.startswith("-"):
                    continue
                elif row.startswith(" "):
                    rows.append("+" + row[1:])
                elif row == "":
                    rows.append("+")
                else:
                    rows.append("+" + row)
            if not rows:
                continue
            header = "@@ -0,0 +1,{0} @@".format(len(rows))
            chunks.append(
                "--- /dev/null\n+++ b/{0}\n{1}\n{2}\n".format(path, header, "\n".join(rows))
            )
        elif kind == "delete":
            rows = []
            for row in rows_in:
                if row.startswith("@@") or row.startswith("***"):
                    continue
                if row.startswith("-"):
                    rows.append(row)
                elif row.startswith("+"):
                    continue
                elif row.startswith(" "):
                    rows.append("-" + row[1:])
                elif row == "":
                    rows.append("-")
                else:
                    rows.append("-" + row)
            if rows:
                header = "@@ -1,{0} +0,0 @@".format(len(rows))
                chunks.append(
                    "--- a/{0}\n+++ /dev/null\n{1}\n{2}\n".format(path, header, "\n".join(rows))
                )
            else:
                chunks.append("--- a/{0}\n+++ /dev/null\n".format(path))
        else:
            formatted = _counted_update_hunks(rows_in)
            if not formatted:
                continue
            chunks.append("--- a/{0}\n+++ b/{0}\n{1}\n".format(path, "\n".join(formatted)))
    return "".join(chunks)


def _normalize_hunk_row(row):
    if row.startswith("+") or row.startswith("-") or row.startswith(" ") or row.startswith("\\"):
        return row
    if row == "":
        return " "
    return " " + row


def _counted_update_hunks(rows_in):
    hunks = []
    current = []
    header = None
    for row in rows_in:
        if row.startswith("@@"):
            if current or header:
                hunks.append((header, current))
            header = row if re.match(r"^@@\s+-\d+", row) else None
            current = []
            continue
        current.append(_normalize_hunk_row(row))
    if current or header:
        hunks.append((header, current))
    formatted = []
    for header, rows in hunks:
        if not rows and not header:
            continue
        if header:
            formatted.append(header)
            formatted.extend(rows)
            continue
        old_n = sum(1 for row in rows if row.startswith(" ") or row.startswith("-"))
        new_n = sum(1 for row in rows if row.startswith(" ") or row.startswith("+"))
        formatted.append("@@ -1,{0} +1,{1} @@".format(old_n or 1, new_n or 1))
        formatted.extend(rows)
    return formatted
