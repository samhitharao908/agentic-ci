"""Verify agent. The model picks the tool. The harness enforces the gate.

Tools, in the order one reply is applied:
    write_file     create or overwrite a file (tests, or a root requirements.txt)
    install_deps   pip-install that requirements file; the only networked step
    apply_patch    unified diff, tests until pytest exits 1, then production only
    run            one allowlisted command, no network and no pip
    done           end the session

A pull request is opened only after a command exits 0. Nothing is merged.
"""

import re

from agentic_ci.sandbox import SandboxError, _REQ_FILES, _safe_work_path

_AGENT_STEPS = 14
_DONE_FENCE = re.compile(r"```done\b", re.IGNORECASE)
_WRITE_FENCE = re.compile(r"```write\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_INSTALL_FENCE = re.compile(r"```install\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_MISSING_MODULE = re.compile(r"No module named|ModuleNotFoundError", re.IGNORECASE)

_VERIFY_AGENT_SYSTEM = (
    "You are a gated verification agent. You operate a sandbox yourself. "
    "You are not a code reviewer. Do not comment on style or refactor production code. "
    "Call only apply_patch, write_file, install_deps, run, and done. "
    "Do not call repo_browser or any other function. "
    "If a tool call fails to parse, write the matching fence instead.\n"
    "1. write_file / ```write: the first line is the path and the rest is the file. "
    "Use it for requirements.txt and for new test files. "
    "Before pytest exits 1, only test files and a root requirements.txt "
    "(requirements.txt, requirements-dev.txt, requirements-test.txt). "
    "After pytest exits 1, production files or requirements.txt. Do not rewrite tests then.\n"
    "2. install_deps / ```install: install the requirements file you wrote. "
    "The default path is requirements.txt. This is the only step with network. "
    "One package per line, with an optional pin (pymupdf==1.24.0). "
    "No URLs, no git installs, and no pip flags. "
    "torch, sentence-transformers, and openai are refused; stub those in tests/conftest.py.\n"
    "3. apply_patch / ```diff: tests first "
    "(tests/test_*.py, test_*.py, *_test.py, tests/conftest.py, conftest.py). "
    "New files: --- /dev/null, +++ b/tests/test_name.py, @@ -0,0 +1,N @@, every line starts with +. "
    "Patches stack. A full --- /dev/null file overwrites. "
    "After pytest exits 1, a minimal production bugfix is allowed. Do not change test files then.\n"
    "4. run / ```run: one allowlisted command, usually python3 -m pytest -q. "
    "Allowed: ruff, pytest, python/python3 -m pytest|unittest|compileall|ruff. "
    "No shell and no pip. The command has no network.\n"
    "5. done / ```done after pytest has passed, or if a production fix cannot be verified.\n"
    "The sandbox venv already has numpy, faiss-cpu, and pytest. PYTHONPATH includes src/. "
    "Do not stub numpy or faiss. "
    "Stub sentence_transformers, torch, or openai in tests/conftest.py when production code imports them. "
    "For any other missing package, write requirements.txt and call install_deps, then run pytest again. "
    "If pytest exits 2 (import or syntax), fix the tests or install the missing package and run again. "
    "Do not stop. "
    "If pytest exits 1 (assertions), do not rewrite tests to pass. Patch production source, then run pytest again. "
    "If pytest exits 0, use done."
)


def _pipeline():
    from agentic_ci import pipeline

    return pipeline


def extract_writes(text):
    """Every ```write fence as (path, content). The first line is the path."""
    found = []
    for match in _WRITE_FENCE.finditer(text or ""):
        body = match.group(1)
        if body.startswith("\n"):
            body = body[1:]
        lines = body.split("\n")
        if not lines or not lines[0].strip():
            continue
        path = lines[0].strip()
        content = "\n".join(lines[1:]).strip("\n")
        found.append((path, content))
    return found


def extract_install(text):
    """Path from a ```install fence, or None when the fence is absent."""
    match = _INSTALL_FENCE.search(text or "")
    if not match:
        return None
    body = (match.group(1) or "").strip()
    line = body.splitlines()[0].strip() if body else ""
    return line or "requirements.txt"


def _paths_are_tests_or_requirements(diff):
    """True when a diff only adds tests and root requirements files."""
    pipe = _pipeline()
    paths = pipe._diff_paths(diff)
    if not paths:
        return False
    return all(path in _REQ_FILES or pipe._TEST_FILE.search(path) for path in paths)


def _verify_purpose(diff):
    """tests when no production source changed. requirements.txt does not count as production."""
    pipe = _pipeline()
    paths = pipe._diff_paths(diff)
    if any(path not in _REQ_FILES and not pipe._TEST_FILE.search(path) for path in paths):
        return "fix"
    return "tests"


def _write_allowed(path, assertion_failed):
    """requirements.txt is always allowed. Tests and production swap at pytest exit 1."""
    if path in _REQ_FILES:
        return True
    test = _pipeline()._TEST_FILE.search(path)
    if assertion_failed:
        return not test
    return bool(test)


def _tool_write(session, state, reply, turn):
    notes = []
    for path, content in extract_writes(reply):
        try:
            relative = _safe_work_path(path)
        except SandboxError as exc:
            notes.append(str(exc))
            continue
        if not _write_allowed(relative, state["assertion_failed"]):
            if state["assertion_failed"]:
                notes.append(
                    "Refused: after pytest exit 1, write production files or requirements.txt. "
                    "Do not rewrite tests."
                )
            else:
                notes.append(
                    "Refused: write_file may create test files or a root requirements.txt."
                )
            continue
        try:
            session.write_file(relative, content)
        except SandboxError as exc:
            notes.append("File not written: {0}".format(exc))
            continue
        turn["wrote"] = True
        notes.append("Wrote {0}.".format(relative))
    return notes


def _tool_install(session, reply, turn):
    path = extract_install(reply)
    if path is None:
        return []
    try:
        note = session.install_deps(path)
    except SandboxError as exc:
        return ["Dependencies not installed: {0}".format(exc)]
    turn["installed"] = True
    return [str(note)]


def _tool_apply_patch(session, state, reply, turn):
    pipe = _pipeline()
    diff = pipe.extract_diff(reply)
    if not diff:
        return []
    if not state["assertion_failed"]:
        if not _paths_are_tests_or_requirements(diff):
            session.reset()
            return ["Refused: the diff is not tests-only. Worktree reset."]
        try:
            session.apply_diff(diff)
        except SandboxError as exc:
            return [pipe._apply_failure_note(session, diff, exc)]
        turn["applied"] = True
        return ["Applied the test diff in the sandbox."]
    if not pipe._diff_only_production(diff):
        return [
            "Refused: after pytest exit 1, patch production files only. Do not rewrite tests."
        ]
    try:
        session.apply_diff(diff)
    except SandboxError as exc:
        return [pipe._apply_failure_note(session, diff, exc)]
    turn["applied"] = True
    return ["Applied the production fix in the sandbox."]


def _tool_run(session, state, reply, turn):
    pipe = _pipeline()
    argv = pipe.extract_run(reply)
    raw_run = pipe._RUN_FENCE.search(reply or "") is not None
    if raw_run and argv is None:
        return ["Refused: that command is not allowlisted."]
    if not argv:
        return []
    try:
        result = session.run(argv)
    except SandboxError as exc:
        return ["Command not run: {0}".format(exc)]
    turn["ran"] = True
    code = result.get("returncode")
    output = (result.get("output") or "")[-1500:]
    notes = ["`{0}` exit {1}\n{2}".format(" ".join(argv), code, output)]
    state["last_passed"] = code == 0
    fake = {"applied": True, "results": [result]}
    if code != 0 and pipe._BROKEN_STUB.search(output):
        state["last_passed"] = False
        notes.append(
            "Do not stub numpy or faiss. Remove those stubs from tests/conftest.py "
            "(--- /dev/null rewrite), keep only sentence_transformers/torch/openai "
            "stubs, and run pytest again. Do not change production for this."
        )
    elif code == 1 and not pipe._pytest_needs_repair(fake):
        state["assertion_failed"] = True
        state["last_passed"] = False
        notes.append(
            "Tests ran and failed. Do not rewrite assertions. "
            "Apply a minimal production fix with ```diff, then run pytest again."
        )
    elif code != 0 and pipe._STUB_HINT.search(output):
        notes.append(
            "numpy and faiss-cpu should already be in the sandbox venv. "
            "Do not stub numpy or faiss. Re-run python3 -m pytest. "
            "Stub only sentence_transformers, torch, or openai in tests/conftest.py. "
            "For any other missing package, write requirements.txt and call install_deps. "
            "Do not run pip. Do not use ```done yet."
        )
    elif code != 0 and pipe._HEAVY_IMPORT.search(output):
        notes.append(
            "Stub sentence_transformers, torch, and openai in tests/conftest.py "
            "(set SentenceTransformer). Do not stub numpy or faiss. "
            "install_deps refuses those three packages. "
            "Rewrite conftest as --- /dev/null and run pytest again. Do not run pip."
        )
    elif code != 0 and _MISSING_MODULE.search(output):
        notes.append(
            "A package is missing. Write requirements.txt with write_file "
            "(one name per line, optional pin) and call install_deps. "
            "Do not run pip. torch, sentence-transformers, and openai are refused; stub those."
        )
    return notes


def verify_user_prompt(pull, files, failures=None, checks_note=None):
    pipe = _pipeline()
    title = pull.get("title") or ""
    author = (pull.get("user") or {}).get("login") or "unknown"
    description = (pull.get("body") or "").strip()[:2000]
    chunks = []
    for item in files:
        header = "{0} ({1}, +{2}/-{3})".format(
            item["filename"], item["status"], item["additions"], item["deletions"]
        )
        if item["patch"]:
            chunks.append(header + "\n" + item["patch"])
        else:
            chunks.append(header)
    prompt = (
        "Choose the tools yourself. Write tests with ```diff or ```write, "
        "write requirements.txt and ```install it when a package is missing, "
        "then ```run python3 -m pytest -q. "
        "If pytest exits 1, apply a minimal production fix and run pytest again.\n\n"
        "Title: {0}\nAuthor: {1}\nDescription:\n{2}\n\nDiff excerpts:\n{3}"
    ).format(
        title,
        author,
        description or "(none)",
        "\n\n".join(chunks) or "(none)",
    )
    if failures:
        prompt += "\n\nOptional failure context (regression test, not a review):\n{0}".format(
            pipe._failure_block(failures, checks_note)
        )
    return prompt


def drive_verify_agent(session, llm_token, model, user_prompt, url=None):
    """One sandbox session. Each model reply is dispatched to the tools it named."""
    pipe = _pipeline()
    deps = getattr(session, "deps_note", None)
    transcript = []
    if isinstance(deps, str) and deps.strip():
        user_prompt = "Sandbox setup:\n{0}\n\n{1}".format(deps.strip(), user_prompt)
        transcript.append("Sandbox setup: {0}".format(deps.strip()))
    messages = [
        {"role": "system", "content": _VERIFY_AGENT_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    state = {"last_passed": False, "assertion_failed": False}
    for step in range(_AGENT_STEPS):
        reply = pipe.complete(
            llm_token, messages, model=model, max_tokens=900, url=url, tools=True
        )
        transcript.append("### Agent step {0}\n\n{1}".format(step + 1, reply))
        messages.append({"role": "assistant", "content": reply})
        turn = {"wrote": False, "installed": False, "applied": False, "ran": False}
        notes = []
        notes.extend(_tool_write(session, state, reply, turn))
        notes.extend(_tool_install(session, reply, turn))
        notes.extend(_tool_apply_patch(session, state, reply, turn))
        notes.extend(_tool_run(session, state, reply, turn))
        done = _DONE_FENCE.search(reply or "") is not None
        if notes:
            observation = "Sandbox:\n" + "\n\n".join(notes)
            transcript.append(observation)
            messages.append({"role": "user", "content": observation})
        elif done:
            break
        elif turn["applied"] and not turn["ran"]:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The diff was applied. Run an allowlisted command:\n"
                        "```run\npython3 -m pytest -q\n```"
                    ),
                }
            )
        elif turn["wrote"] and not turn["installed"] and not turn["ran"]:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The file was written. If it is a requirements file, call install_deps. "
                        "Otherwise run:\n```run\npython3 -m pytest -q\n```"
                    ),
                }
            )
        else:
            if state["assertion_failed"]:
                nudge = (
                    "No tool used. Write a ```diff of a production fix and a ```run of pytest, "
                    "or ```done```."
                )
            else:
                nudge = (
                    "No tool used. Write tests with ```diff or ```write, "
                    "```install a requirements.txt if you wrote one, "
                    "```run python3 -m pytest -q, or ```done```."
                )
            messages.append({"role": "user", "content": nudge})
        if done:
            break
    return {
        "transcript": "\n\n".join(transcript),
        "passed": state["last_passed"],
        "assertion_failed": state["assertion_failed"],
    }


def run_verify(
    owner,
    name,
    number,
    token,
    llm_token,
    model,
    dry_run,
    chat_url,
    open_pr,
    pull,
    files,
    sha,
    failures,
    checks_note,
):
    """Open one sandbox, let the agent pick tools, and open a PR only if a run passed."""
    pipe = _pipeline()
    header = "\n".join(
        [
            "### agentic-ci",
            "",
            "_Use case: verify (the agent writes tests, installs what it needs, runs them, and if they fail, a production fix)._",
            "",
        ]
    )
    footer = (
        "\n\n_Use case `verify`. The agent chose the sandbox tools. "
        "Network was on only while install_deps ran. "
        "The original branch was not updated._\n"
    )
    clone_url, head_sha = pipe._clone_target(pull, owner, name)
    session = pipe.SandboxSession(clone_url, head_sha, token)
    verified = None
    purpose = "tests"
    try:
        session.open()
        driven = drive_verify_agent(
            session,
            llm_token,
            model,
            verify_user_prompt(pull, files, failures, checks_note),
            url=chat_url,
        )
        body = header + driven["transcript"] + footer
        if driven.get("passed"):
            diff_text = session.diff_text()
            if diff_text:
                verified = diff_text
                purpose = _verify_purpose(diff_text)
            else:
                body = body.rstrip() + (
                    "\n\n- pytest passed but the sandbox had no diff. A PR was not opened.\n"
                )
        elif driven.get("assertion_failed"):
            body = body.rstrip() + (
                "\n\n- pytest ran and failed. That is a verification finding. "
                "Tests were not rewritten to pass. A production fix was not verified. "
                "A PR was not opened.\n"
            )
        else:
            body = body.rstrip() + (
                "\n\n- The agent did not get a passing sandbox run. A PR was not opened.\n"
            )
    finally:
        session.close()
    body = pipe._maybe_open_pr(
        body, pull, owner, name, number, token, sha, verified, dry_run, open_pr, purpose=purpose
    )
    return pipe._finish(
        owner, name, number, token, body, "llm", dry_run, True, "verify"
    )
