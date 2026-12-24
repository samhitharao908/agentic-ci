"""Verify agent. The model picks the tool. The harness enforces the gate.

The agent reads the pull request, writes its own tests for the changed files,
and runs only those tests. It does not run test files that were already in
the checkout. If its tests fail on an assertion, it may patch production code.
A pull request is opened only for that production fix, after the agent's tests
pass. Nothing is merged.
"""

import os
import re

from agentic_ci.sandbox import SandboxError, _REQ_FILES, _safe_work_path

_AGENT_STEPS = 14
_DONE_FENCE = re.compile(r"```done\b", re.IGNORECASE)
_WRITE_FENCE = re.compile(r"```write\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_INSTALL_FENCE = re.compile(r"```install\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_MISSING_MODULE = re.compile(r"No module named|ModuleNotFoundError", re.IGNORECASE)
_EMPTY_SUITE = re.compile(r"no tests ran|collected 0 item", re.IGNORECASE)
_PYTEST_VALUE_FLAGS = {
    "-k",
    "-m",
    "--tb",
    "-p",
    "-c",
    "-o",
    "-W",
    "--ignore",
    "--import-mode",
    "--rootdir",
    "--confcutdir",
    "--override-ini",
    "--maxfail",
    "--durations",
    "--junitxml",
    "--cov",
    "--cov-report",
    "-n",
    "--pdbcls",
}
_OWN_TEST_RUN = (
    "Refused: run only the test files you wrote. "
    "Do not run the repository's existing tests."
)
_NOT_NEW_TESTS = "Refused: the diff is not your own new tests. Worktree reset."
_EXISTING_TEST = (
    "Refused: do not edit test files already in the checkout. Write a new test."
)
_PRODUCTION_ONLY = "Refused: patch production files only. Do not rewrite tests."
_RECHECK = (
    "Your tests passed and production code has not been changed. "
    "Read the full changed files again before you stop. "
    "A test that only checks that a call returns does not prove the logic. "
    "If a function promises an order, a nearest match, or a score direction, "
    "assert that with inputs you control. "
    "If the code says best match first, the first hit must be the closest input, not the farthest. "
    "Do not stub sentence_transformers, torch, or openai with random values. "
    "Return fixed vectors. "
    "If that assertion fails, the pull request logic is wrong: patch the production file and run the same test again. "
    "If the tests already lock that behavior, use ```done```."
)

_VERIFY_AGENT_SYSTEM = (
    "You are a gated verification agent. You operate a sandbox yourself. "
    "Read the pull request and the files it changes. Write your own tests for that behavior. "
    "You are not a code reviewer. Do not comment on style or refactor beyond a bug your tests show. "
    "Do not run, edit, or rewrite test files that were already in the checkout. "
    "Call only apply_patch, write_file, install_deps, run, and done. "
    "Do not call repo_browser or any other function. "
    "If a tool call fails to parse, write the matching fence instead.\n"
    "1. write_file / ```write: the first line is the path and the rest is the file. "
    "Use it for a new test file and for a root requirements file "
    "(requirements.txt, requirements-dev.txt, requirements-test.txt). "
    "After your tests exit 1, use it for a production file or requirements.txt. "
    "Do not overwrite a test file that already exists, and do not rewrite tests after they fail.\n"
    "2. install_deps / ```install: install the requirements file you wrote. "
    "The default path is requirements.txt. This is the only step with network. "
    "install_deps does not read pyproject.toml. "
    "One package per line, with an optional pin (pymupdf==1.24.0). "
    "No URLs, no git installs, and no pip flags. "
    "torch, sentence-transformers, and openai are refused; stub those in a new conftest.py you write.\n"
    "3. apply_patch / ```diff: new tests first "
    "(--- /dev/null, +++ b/tests/test_name.py, @@ -0,0 +1,N @@, every line starts with +). "
    "Do not edit tests already in the repository. Patches stack. "
    "After your tests exit 1, a minimal production bugfix is allowed. Do not change your tests then.\n"
    "4. run / ```run: one allowlisted command that names only the test files you wrote. "
    "Example: python3 -m pytest -q tests/test_name.py. "
    "Do not run pytest or unittest with no path. That runs the repository's existing tests. "
    "Allowed programs: ruff, pytest, python/python3 -m pytest|unittest|compileall|ruff. "
    "No shell and no pip. The command has no network.\n"
    "5. done / ```done after your tests have passed, or if a production fix cannot be verified.\n"
    "The sandbox venv already has numpy, faiss-cpu, and pytest. PYTHONPATH includes src/. "
    "Do not stub numpy or faiss. "
    "Stub sentence_transformers, torch, or openai in a new conftest.py when production code imports them. "
    "That stub must be deterministic. Do not return random vectors. "
    "encode() must map each input to a fixed vector the test can predict, "
    "so a nearer item can be told apart from a farther one. "
    "For any other missing package, write requirements.txt and call install_deps, then run your test file again. "
    "If pytest exits 2 (import or syntax), fix the test you wrote or install the missing package and run it again. "
    "If pytest exits 1 (assertions), do not rewrite tests to pass. "
    "Patch the production file whose logic is wrong, then run the same test file again. "
    "A passing test that only checks that a call returns does not prove the logic. "
    "If the code says best match first, the first result must be the closest input, not the farthest. "
    "If pytest exits 0 after a production fix, use done. "
    "If pytest exits 0 and the tests already lock the claimed order or score, use done. A PR is not opened."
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


def _is_test_path(path):
    return _pipeline()._TEST_FILE.search(path or "") is not None


def _normalize_target(path):
    text = (path or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    if "::" in text:
        text = text.split("::", 1)[0]
    return text


def _checkout_has(session, relative):
    work = getattr(session, "work", None)
    if not isinstance(work, str) or not work:
        return False
    full = os.path.join(work, *relative.split("/"))
    return os.path.isfile(full)


def _remember_test(state, path):
    if path and _is_test_path(path) and path not in state["own_tests"]:
        state["own_tests"].append(path)


def _diff_pairs(diff):
    """(old, new) paths from each --- / +++ pair."""
    pairs = []
    old = None
    for line in (diff or "").splitlines():
        if line.startswith("--- "):
            old = line[4:].strip()
            if old.startswith("a/"):
                old = old[2:]
        elif line.startswith("+++ ") and old is not None:
            new = line[4:].strip()
            if new.startswith("b/"):
                new = new[2:]
            if new and new != "/dev/null":
                pairs.append((old, new))
            old = None
    return pairs


def _diff_is_new_tests(session, diff):
    """True when every file is a new test or a root requirements file."""
    pairs = _diff_pairs(diff)
    if not pairs:
        return False
    for old, new in pairs:
        if new in _REQ_FILES:
            continue
        if not _is_test_path(new) or old != "/dev/null" or _checkout_has(session, new):
            return False
    return True


def _production_diff(diff):
    """Drop test-file sections. Empty when the diff has no production change."""
    text = diff or ""
    if not text.strip():
        return ""
    if re.search(r"^diff --git ", text, re.M):
        chunks = re.split(r"(?=^diff --git )", text, flags=re.M)
    else:
        chunks = re.split(r"(?=^--- )", text, flags=re.M)
    kept = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        paths = _pipeline()._diff_paths(chunk)
        if not paths or any(_is_test_path(path) for path in paths):
            continue
        kept.append(chunk if chunk.endswith("\n") else chunk + "\n")
    return "".join(kept)


def _pytest_command(state):
    owned = [
        path
        for path in state["own_tests"]
        if path != "conftest.py" and not path.endswith("/conftest.py")
    ]
    target = owned[-1] if owned else "path/to/your_test.py"
    return "python3 -m pytest -q {0}".format(target)


def _runner_tail(argv):
    """('pytest'|'unittest', args after the module) or (None, None)."""
    if not argv:
        return None, None
    program = os.path.basename(str(argv[0]))
    if program in ("pytest", "py.test"):
        return "pytest", list(argv[1:])
    if program in ("python", "python3") and len(argv) >= 3 and argv[1] == "-m":
        if argv[2] in ("pytest", "unittest"):
            return argv[2], list(argv[3:])
    return None, None


def _positional_targets(kind, rest):
    paths = []
    skip = False
    value_flags = _PYTEST_VALUE_FLAGS if kind == "pytest" else set()
    for token in rest:
        if skip:
            skip = False
            continue
        if token == "--":
            continue
        if str(token).startswith("-"):
            if "=" not in str(token):
                name = str(token).split("=", 1)[0]
                if name in value_flags:
                    skip = True
            continue
        paths.append(str(token))
    return paths


def _matches_owned(path, owned):
    target = _normalize_target(path)
    if target in owned:
        return True
    if target.endswith(".py") or "/" in target:
        return False
    return target.replace(".", "/") + ".py" in owned


def _refuse_unowned_tests(argv, owned):
    kind, rest = _runner_tail(argv)
    if kind is None:
        return None
    paths = _positional_targets(kind, rest)
    if paths and all(_matches_owned(path, owned) for path in paths):
        return None
    return _OWN_TEST_RUN


def _tool_write(session, state, reply, turn):
    notes = []
    for path, content in extract_writes(reply):
        try:
            relative = _safe_work_path(path)
        except SandboxError as exc:
            notes.append(str(exc))
            continue
        if _is_test_path(relative) and relative not in _REQ_FILES:
            if state["assertion_failed"]:
                notes.append(_PRODUCTION_ONLY)
                continue
            if _checkout_has(session, relative):
                notes.append(_EXISTING_TEST)
                continue
        elif relative not in _REQ_FILES and not state["assertion_failed"]:
            notes.append(
                "Refused: write your own tests for the changed files before editing production."
            )
            continue
        try:
            session.write_file(relative, content)
        except SandboxError as exc:
            notes.append("File not written: {0}".format(exc))
            continue
        _remember_test(state, relative)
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
    pairs = _diff_pairs(diff)
    if not pairs:
        return ["Refused: the diff has no file paths."]
    if not state["assertion_failed"]:
        if not _diff_is_new_tests(session, diff):
            if any(new not in _REQ_FILES and not _is_test_path(new) for _, new in pairs):
                session.reset()
                return [_NOT_NEW_TESTS]
            return [_EXISTING_TEST]
        try:
            session.apply_diff(diff)
        except SandboxError as exc:
            return [pipe._apply_failure_note(session, diff, exc)]
        for _, new in pairs:
            _remember_test(state, new)
        turn["applied"] = True
        return ["Applied the test diff in the sandbox."]
    if any(_is_test_path(new) for _, new in pairs):
        return [_PRODUCTION_ONLY]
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
    refusal = _refuse_unowned_tests(argv, state["own_tests"])
    if refusal:
        return [refusal]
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
            "Do not stub numpy or faiss. Those packages are already installed. "
            "Fix the test file you wrote and run that file again. "
            "Do not run the repository's existing tests. Do not change production for this."
        )
    elif code == 1 and not pipe._pytest_needs_repair(fake):
        state["assertion_failed"] = True
        state["last_passed"] = False
        notes.append(
            "Your tests ran and failed. Do not rewrite assertions. "
            "Apply a minimal production fix with ```diff, then run the same test file again."
        )
    elif code != 0 and pipe._STUB_HINT.search(output):
        notes.append(
            "numpy and faiss-cpu should already be in the sandbox venv. "
            "Do not stub numpy or faiss. Re-run the test file you wrote. "
            "For any other missing package, write requirements.txt and call install_deps. "
            "Do not run pip. Do not run the repository's existing tests. Do not use ```done yet."
        )
    elif code != 0 and pipe._HEAVY_IMPORT.search(output):
        notes.append(
            "Stub sentence_transformers, torch, and openai in a new conftest.py you write. "
            "The stub must return fixed vectors, not random ones, so a nearer chunk "
            "can be distinguished from a farther one. "
            "Do not edit tests already in the checkout. Do not stub numpy or faiss. "
            "install_deps refuses those three packages. Do not run pip."
        )
    elif code != 0 and _MISSING_MODULE.search(output):
        notes.append(
            "A package is missing. Write requirements.txt with write_file "
            "(one name per line, optional pin) and call install_deps. "
            "Do not run pip. torch, sentence-transformers, and openai are refused; "
            "stub those in a new conftest.py you write."
        )
    elif code == 5 or (code != 0 and _EMPTY_SUITE.search(output)):
        notes.append(
            "Your test file collected nothing. Fix that file and run it again. "
            "Do not run the repository's existing tests."
        )
    if code == 0 and not state["assertion_failed"] and not state.get("rechecked"):
        state["rechecked"] = True
        state["hold_done"] = True
        notes.append(_RECHECK)
    return notes


def verify_user_prompt(pull, files, failures=None, checks_note=None):
    pipe = _pipeline()
    title = pull.get("title") or ""
    author = (pull.get("user") or {}).get("login") or "unknown"
    description = (pull.get("body") or "").strip()[:2000]
    names = [item.get("filename") or "" for item in files]
    names = [name for name in names if name]
    prompt = (
        "Changed files: {0}\n\n"
        "1. Read each full file below. It is the version on the pull request branch, not only the diff hunk.\n"
        "2. Decide whether the logic matches what that file claims.\n"
        "3. Write your own test for that behavior and run only that file. "
        "A test that only checks that a call returns is not enough. "
        "If the code promises an order, a nearest match, or a score direction, assert it with inputs you control. "
        "If it says best match first, the first result must be the closest input, not the farthest. "
        "If you stub sentence_transformers, torch, or openai, return fixed vectors, not random ones.\n"
        "4. If an assertion fails, the pull request logic is wrong. "
        "Patch the production file and run the same test again. "
        "A pull request is opened only for that production fix.\n"
        "Example run: ```run python3 -m pytest -q tests/test_name.py```. "
        "Do not run pytest with no path, and do not run test files that were already in the repository.\n\n"
        "Title: {1}\nAuthor: {2}\nDescription:\n{3}\n\n{4}"
    ).format(
        ", ".join(names) or "(none)",
        title,
        author,
        description or "(none)",
        pipe.describe_changed_files(files),
    )
    if failures:
        prompt += (
            "\n\nOptional failure context (for your own regression test, not a review):\n{0}".format(
                pipe._failure_block(failures, checks_note)
            )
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
    state = {"last_passed": False, "assertion_failed": False, "own_tests": []}
    for step in range(_AGENT_STEPS):
        reply = pipe.complete(
            llm_token, messages, model=model, max_tokens=1600, url=url, tools=True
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
        if done and state.get("hold_done"):
            done = False
        state["hold_done"] = False
        command = _pytest_command(state)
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
                        "The diff was applied. Run only the test file you wrote:\n"
                        "```run\n{0}\n```\n"
                        "Do not run the repository's existing tests."
                    ).format(command),
                }
            )
        elif turn["wrote"] and not turn["installed"] and not turn["ran"]:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The file was written. If it is a requirements file, call install_deps. "
                        "Otherwise run only that test file:\n```run\n{0}\n```\n"
                        "Do not run the repository's existing tests."
                    ).format(command),
                }
            )
        elif state["assertion_failed"]:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "No tool used. Write a ```diff of a production fix and rerun the test file you wrote:\n"
                        "```run\n{0}\n```\n"
                        "Or ```done```. Do not rewrite your tests."
                    ).format(command),
                }
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "No tool used. Write your own tests for the changed files with ```diff or ```write, "
                        "then ```run {0}```. Do not run the repository's existing tests."
                    ).format(command),
                }
            )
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
    """Open one sandbox. The agent writes its own tests and a PR is only a production fix."""
    pipe = _pipeline()
    header = "\n".join(
        [
            "### agentic-ci",
            "",
            "_Use case: verify (the agent writes its own tests for the changed files, runs only those tests, and proposes a production fix if they fail)._",
            "",
        ]
    )
    footer = (
        "\n\n_Use case `verify`. The agent wrote its own tests and did not run the repository's existing tests. "
        "Network was on only while install_deps ran. "
        "The original branch was not updated._\n"
    )
    clone_url, head_sha = pipe._clone_target(pull, owner, name)
    session = pipe.SandboxSession(clone_url, head_sha, token)
    verified = None
    purpose = "fix"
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
            production = _production_diff(diff_text)
            if production:
                verified = production
            elif diff_text:
                body = body.rstrip() + (
                    "\n\n- The agent's tests passed. The changed code did not need a fix. "
                    "A PR was not opened.\n"
                )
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
