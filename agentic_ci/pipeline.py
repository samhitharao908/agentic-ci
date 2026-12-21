"""Read one pull request. When its checks fail, re-run the command and report the verdict."""

import re

from agentic_ci.sandbox import (
    SandboxError,
    commands_from_log,
    files_after_diff,
    reproduce,
    verify_diff,
)
from agentic_ci.github import (
    GitHubError,
    create_fix_pr,
    fetch_annotations,
    fetch_check_runs,
    fetch_file,
    fetch_files,
    fetch_job_log,
    fetch_pull,
    fetch_status,
    post_comment,
)
from agentic_ci.llm import DEFAULT_MODEL, complete

_PATCH_BUDGET = 6000
_FILE_LIMIT = 20
_CHECK_TEXT_LIMIT = 1500
_CHECK_LIST_LIMIT = 240
_ANNOTATION_LIMIT = 5
_LOG_EXCERPT_LIMIT = 2500
_JOB_ID = re.compile(r"/job/(\d+)")
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z\s?")
_FINDING = re.compile(
    r"(\.py:\d+:)|(Would reformat:)|(files would be reformatted)|(Found \d+ error)",
    re.IGNORECASE,
)
_RULE = re.compile(r"\b[A-Z]{1,4}\d{3}\b")
_PY_PATH = re.compile(r"((?:[\w.-]+/)*[\w.-]+\.py):(\d+)")
_DIFF_FENCE = re.compile(r"```(?:diff)?\s*\n(.*?)```", re.DOTALL)
_HUNK = re.compile(r"(^@@[^\n]*\n(?:[ +\-\\].*\n?)*)", re.MULTILINE)
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ENV_LABEL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*:\s")
_ARROW_PATH = re.compile(r"-->\s*((?:[\w.-]+/)*[\w.-]+\.py):(\d+)")


def parse_repo(spec):
    owner, sep, repo = spec.partition("/")
    if not sep or not owner or not repo or "/" in repo:
        raise ValueError("Repository must look like owner/name, got {0!r}".format(spec))
    return owner, repo


def summarize_files(files):
    lines = []
    used = 0
    for item in files[:_FILE_LIMIT]:
        patch = item.get("patch") or ""
        if used < _PATCH_BUDGET and patch:
            room = _PATCH_BUDGET - used
            snippet = patch[:room]
            used += len(snippet)
        else:
            snippet = ""
        lines.append(
            {
                "filename": item.get("filename", ""),
                "status": item.get("status", ""),
                "additions": item.get("additions", 0),
                "deletions": item.get("deletions", 0),
                "patch": snippet,
            }
        )
    return lines


def _one_line(text, limit):
    flat = " ".join((text or "").split())
    return flat[:limit]


def _check_detail(output):
    parts = []
    for key in ("summary", "text", "title"):
        value = (output.get(key) or "").strip()
        if value and value not in parts:
            parts.append(value)
    return _one_line(" ".join(parts), _CHECK_TEXT_LIMIT)


def failing_checks(check_runs, status):
    """Failed check runs, plus commit statuses that are not already listed."""
    rows = []
    seen = set()
    for run in (check_runs or {}).get("check_runs") or []:
        if run.get("conclusion") != "failure":
            continue
        name = run.get("name") or "check"
        rows.append(
            {
                "id": run.get("id"),
                "name": name,
                "conclusion": "failure",
                "detail": _check_detail(run.get("output") or {}),
                "url": run.get("html_url") or "",
                "details_url": run.get("details_url") or "",
                "annotations": [],
                "log": "",
                "log_note": "",
            }
        )
        seen.add(name)
    for item in (status or {}).get("statuses") or []:
        if item.get("state") not in ("failure", "error"):
            continue
        name = item.get("context") or "status"
        if name in seen:
            continue
        rows.append(
            {
                "name": name,
                "conclusion": item.get("state") or "failure",
                "detail": _one_line(item.get("description") or "", _CHECK_TEXT_LIMIT),
                "url": item.get("target_url") or "",
                "details_url": item.get("target_url") or "",
                "annotations": [],
                "log": "",
                "log_note": "",
            }
        )
    return rows


def _annotations_from(payload):
    rows = []
    for note in payload or []:
        if note.get("annotation_level") != "failure":
            continue
        message = _one_line(note.get("message") or "", 300)
        if not message:
            continue
        rows.append(
            {
                "path": note.get("path") or "",
                "line": note.get("start_line") or "",
                "message": message,
            }
        )
        if len(rows) >= _ANNOTATION_LIMIT:
            break
    return rows


def _attach_annotations(owner, repo, token, rows):
    for row in rows:
        run_id = row.get("id")
        if not run_id:
            continue
        try:
            payload = fetch_annotations(owner, repo, run_id, token)
        except GitHubError:
            continue
        row["annotations"] = _annotations_from(payload)


def extract_failure_excerpt(log_text, limit=_LOG_EXCERPT_LIMIT):
    """Keep failed steps. Drop steps that finished without an error."""
    lines = []
    for line in (log_text or "").splitlines():
        lines.append(_STAMP.sub("", line).rstrip())
    groups = []
    current = []
    for line in lines:
        if line.startswith("##[group]") or line.startswith("## step "):
            if current:
                groups.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        groups.append(current)
    chosen = []
    for group in groups:
        blob = "\n".join(group)
        if "##[error]" in blob or _FINDING.search(blob):
            chosen.append(group)
    if not chosen:
        chosen = [lines[-40:]] if lines else []
    kept = []
    for group in chosen:
        for line in group:
            if line.startswith("shell:") or line.startswith("##[endgroup]"):
                continue
            kept.append(line)
        kept.append("")
    excerpt = "\n".join(kept).strip()
    if len(excerpt) > limit:
        excerpt = excerpt[-limit:]
    return excerpt


def _noise_line(line):
    """Hosted-runner env dumps that sit next to the real diagnostic."""
    if ".py:" in line or line.startswith("-->") or line.startswith("|"):
        return False
    return bool(_ENV_ASSIGN.match(line) or _ENV_LABEL.match(line))


def log_findings(log_text):
    """Diagnostic lines from a job log, plus the nearby source line."""
    raw = []
    for line in (log_text or "").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("##"):
            raw.append(stripped)
    keep = set()
    for index, line in enumerate(raw):
        if _FINDING.search(line) or _RULE.search(line):
            start = max(0, index - 3)
            end = min(len(raw), index + 6)
            keep.update(range(start, end))
    return [raw[index] for index in sorted(keep) if not _noise_line(raw[index])][:30]


def _attach_logs(owner, repo, token, rows):
    for row in rows:
        job_id = None
        match = _JOB_ID.search(row.get("details_url") or "")
        if match:
            job_id = match.group(1)
        if not job_id:
            continue
        try:
            raw = fetch_job_log(owner, repo, job_id, token)
        except GitHubError as exc:
            row["log_note"] = "Job log could not be read (GitHub API {0}).".format(exc.status)
            continue
        row["log"] = extract_failure_excerpt(raw)


def load_failures(owner, repo, sha, token):
    """Return (failures, note). note is set when neither checks endpoint could be read."""
    if not sha:
        return [], "Pull request has no head commit."
    check_runs = None
    status = None
    errors = []
    try:
        check_runs = fetch_check_runs(owner, repo, sha, token)
    except GitHubError as exc:
        errors.append(exc)
    try:
        status = fetch_status(owner, repo, sha, token)
    except GitHubError as exc:
        errors.append(exc)
    if check_runs is None and status is None:
        return [], "Checks could not be read (GitHub API {0}).".format(errors[0].status)
    rows = failing_checks(check_runs, status)
    _attach_annotations(owner, repo, token, rows)
    _attach_logs(owner, repo, token, rows)
    return rows, None


def _check_lines(failures, checks_note):
    if checks_note:
        return ["- {0}".format(checks_note)]
    if not failures:
        return ["- No failing checks on the head commit."]
    lines = []
    for item in failures:
        line = "- `{0}` ({1})".format(item["name"], item["conclusion"])
        if item["detail"]:
            line += " — {0}".format(item["detail"][:_CHECK_LIST_LIMIT])
        lines.append(line)
        for note in item.get("annotations") or []:
            where = note.get("path") or "annotation"
            if note.get("line"):
                where = "{0}:{1}".format(where, note["line"])
            lines.append("  - {0} — {1}".format(where, note.get("message") or ""))
        findings = log_findings(item.get("log") or "")
        if findings:
            lines.append("  Reported by the job log:")
            for finding in findings:
                lines.append("  - {0}".format(finding))
        elif item.get("log"):
            lines.append("  Log:")
            for log_line in item["log"].splitlines():
                lines.append("  {0}".format(log_line))
        if item.get("log_note"):
            lines.append("  - {0}".format(item["log_note"]))
        if item["url"]:
            lines.append("  {0}".format(item["url"]))
    return lines


def _proposal_lines(failures):
    if not failures:
        return []
    named = []
    for item in failures:
        named.extend(log_findings(item.get("log") or ""))
    if named:
        return [
            "",
            "Proposed fix:",
            "- Update the files named in the job log. Re-run with `--llm` for a short proposal. "
            "Nothing in the repository was modified.",
        ]
    return [
        "",
        "Proposed fix:",
        "- Not drafted. Re-run with `--llm` to propose a change from the failed checks. "
        "Nothing in the repository was modified.",
    ]


def _reproduction_lines(results):
    if not results:
        return []
    lines = ["", "Local reproduction:"]
    for item in results:
        if not item.get("argv"):
            lines.append("- {0}".format(item.get("note") or "Nothing was executed."))
            continue
        command = " ".join(item["argv"])
        code = item.get("returncode")
        if code == 0:
            verdict = "passed"
        elif code is None:
            verdict = item.get("note") or "did not finish"
        else:
            verdict = "failed, exit {0}".format(code)
        lines.append("- `{0}` {1}".format(command, verdict))
        output = (item.get("output") or "").strip()
        if output and code != 0:
            for log_line in output.splitlines()[-12:]:
                lines.append("  {0}".format(log_line))
        if item.get("diff") and item.get("after") == 0:
            lines.append("  Fix, re-run passed:")
            lines.append("```diff")
            lines.append(item["diff"].rstrip())
            lines.append("```")
        for snippet in item.get("snippets") or []:
            lines.append("  `{0}:{1}`".format(snippet["path"], snippet["line"]))
            lines.append("```")
            lines.append(snippet["body"])
            lines.append("```")
    lines.append("")
    lines.append("_Temporary checkout deleted. The repository was not modified._")
    return lines


def _clone_target(pull, owner, repo):
    head = pull.get("head") or {}
    clone_url = ((head.get("repo") or {}).get("clone_url")) or "https://github.com/{0}/{1}.git".format(
        owner, repo
    )
    sha = head.get("sha") or ""
    return clone_url, sha


def _snippets_from_api(owner, repo, sha, token, failures):
    """Read cited files through the API when git checkout did not run."""
    snippets = []
    seen = set()
    for item in failures or []:
        for match in _PY_PATH.finditer(item.get("log") or ""):
            path, line_no = match.group(1), int(match.group(2))
            if path in seen:
                continue
            seen.add(path)
            try:
                text = fetch_file(owner, repo, path, sha, token)
            except GitHubError:
                continue
            if not text:
                continue
            lines = text.splitlines()
            if line_no < 1 or line_no > len(lines):
                continue
            start = max(1, line_no - 3)
            end = min(len(lines), line_no + 3)
            body = "\n".join(
                "{0}|{1}".format(number, lines[number - 1]) for number in range(start, end + 1)
            )
            snippets.append({"path": path, "line": line_no, "body": body})
            if len(snippets) >= 4:
                return snippets
    return snippets


def local_reproduction(pull, owner, repo, token, failures):
    """Re-run allowlisted commands from the job logs. Never raises."""
    commands = []
    seen = set()
    for item in failures or []:
        for argv in commands_from_log(item.get("log") or ""):
            key = tuple(argv)
            if key in seen:
                continue
            seen.add(key)
            commands.append(argv)
    if not commands:
        return [
            {
                "argv": None,
                "returncode": None,
                "output": "",
                "note": "No allowlisted command in the job log. Nothing was executed.",
            }
        ]
    clone_url, sha = _clone_target(pull, owner, repo)
    if not sha:
        return [
            {
                "argv": None,
                "returncode": None,
                "output": "",
                "note": "No head commit to check out.",
            }
        ]
    try:
        return reproduce(clone_url, sha, token, commands)
    except SandboxError as exc:
        return [
            {
                "argv": None,
                "returncode": None,
                "output": "",
                "note": str(exc),
                "snippets": _snippets_from_api(owner, repo, sha, token, failures),
            }
        ]


def plain_comment(pull, files, failures=None, checks_note=None, reproduction=None):
    """Comment built only from the pull request, with no model call."""
    title = pull.get("title") or "(no title)"
    author = (pull.get("user") or {}).get("login") or "unknown"
    body = (pull.get("body") or "").strip()
    rows = []
    for item in files:
        rows.append(
            "- `{0}` ({1}, +{2}/-{3})".format(
                item["filename"], item["status"], item["additions"], item["deletions"]
            )
        )
    if not rows:
        rows.append("- No changed files returned.")
    if len(files) > _FILE_LIMIT:
        rows.append("- …and more files not listed.")
    description = body if body else "_No description._"
    return "\n".join(
        [
            "### agentic-ci",
            "",
            "Read pull request **{0}** by @{1}.".format(title, author),
            "",
            description,
            "",
            "Changed files:",
            *rows,
            "",
            "Failing checks:",
            *_check_lines(failures or [], checks_note),
            *_reproduction_lines(reproduction),
            *_proposal_lines(failures or []),
            "",
            "_Posted from the pull-request read step. No model was called._",
        ]
    )


def _failure_block(failures, checks_note):
    if checks_note:
        return checks_note
    if not failures:
        return "(no failing checks)"
    lines = []
    for item in failures:
        lines.append(
            "{0} ({1}): {2}".format(item["name"], item["conclusion"], item["detail"] or "(no detail)")
        )
        for note in item.get("annotations") or []:
            where = note.get("path") or "annotation"
            if note.get("line"):
                where = "{0}:{1}".format(where, note["line"])
            lines.append("  {0}: {1}".format(where, note.get("message") or ""))
        findings = log_findings(item.get("log") or "")
        if findings:
            lines.append("Job log:")
            lines.extend(findings)
        elif item.get("log"):
            lines.append("Job log:")
            lines.append(item["log"])
        elif item.get("log_note"):
            lines.append(item["log_note"])
    return "\n".join(lines)


def _reported_lines(failures):
    lines = []
    seen = set()
    for item in failures or []:
        findings = tuple(log_findings(item.get("log") or ""))
        if not findings or findings in seen:
            continue
        seen.add(findings)
        lines.append("Reported by `{0}`:".format(item.get("name") or "check"))
        for finding in findings:
            lines.append("- {0}".format(finding))
        lines.append("")
    return lines


def model_comment(pull, files, token, model, failures=None, checks_note=None, reproduction=None, url=None):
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
    if failures:
        task = (
            "You are reporting a pull request whose checks failed. "
            "The job log is the source of truth. "
            "Quote the files and messages the log reports, and name the step that failed. "
            "Do not blame a workflow file when the log shows that checkout and setup passed "
            "and a later step failed on other files. "
            "The files to change are the ones named in the log, even when they are not in the pull request diff. "
            "Do not say the code should be left unchanged when the log names source files. "
            "Do not invent files, rules, or errors that the log does not show. "
            "When a local re-run is included, its exit code is the verdict: "
            "a non-zero exit means the failure is real and the code is not correct. "
            "Do not call the code correct when a re-run failed. "
            "When source lines are shown and no passing fix is shown, write one fenced block "
            "exactly like this, with the --- and +++ headers, then one @@ hunk:\n"
            "```diff\n--- a/src/file.py\n+++ b/src/file.py\n@@ -25,3 +25,3 @@\n"
            " context\n-old line\n+new line\n```\n"
            "That fenced diff is the fix. A prose description or a hunk without --- / +++ is not enough. "
        )
        system = (
            "You report failed CI checks. The job log decides which files are wrong. "
            "You do not blame a file the log does not name."
        )
    else:
        task = (
            "You are reviewing a GitHub pull request for a teammate. "
            "Write a short comment in Markdown: two or three sentences on what changed, "
            "then one concrete thing a reviewer should check. "
        )
        system = "You write brief, concrete pull request comments."
    prompt = (
        task
        + "Do not claim the change is verified or safe to merge. "
        "Do not invent files or checks that are not listed.\n\n"
        "Title: {0}\nAuthor: {1}\nDescription:\n{2}\n\nFailing checks:\n{3}\n\nDiff excerpts:\n{4}"
    ).format(
        title,
        author,
        description or "(none)",
        _failure_block(failures or [], checks_note),
        "\n\n".join(chunks) or "(none)",
    )
    if reproduction:
        prompt += "\n\n" + "\n".join(_reproduction_lines(reproduction))
    text = complete(
        token,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        model=model,
        max_tokens=700 if failures else 400,
        url=url,
    )
    if failures:
        footer = "_Drafted by `{0}`. Proposal only. The original branch was not updated._".format(
            model
        )
    else:
        footer = "_Drafted by `{0}`._".format(model)
    parts = ["### agentic-ci", ""]
    reported = _reported_lines(failures)
    if reported:
        parts.extend(reported)
    reproduced = _reproduction_lines(reproduction)
    if reproduced:
        parts.extend(reproduced)
    parts.extend([text, "", footer])
    return "\n".join(parts)


def _path_from_text(text):
    """Prefer the last path in the window, which sits closest to the hunk."""
    arrows = list(_ARROW_PATH.finditer(text or ""))
    if arrows:
        match = arrows[-1]
        return match.group(1), int(match.group(2))
    paths = list(_PY_PATH.finditer(text or ""))
    if paths:
        match = paths[-1]
        return match.group(1), int(match.group(2))
    return None, None


def _as_unified_diff(raw, whole):
    """Turn a fence, a ---/+++ patch, or a bare @@ hunk into a git-apply diff."""
    raw = (raw or "").strip("\n")
    if not raw:
        return None
    if "---" in raw and "+++" in raw and "@@" in raw:
        return raw + "\n"
    if not re.search(r"^[-+]", raw, re.MULTILINE):
        return None
    path, line_no = _path_from_text(raw)
    if not path and whole:
        start = whole.find(raw)
        if start >= 0:
            path, line_no = _path_from_text(whole[max(0, start - 2000) : start + len(raw)])
    if not path:
        path, line_no = _path_from_text(whole)
    if not path:
        return None
    hunk = raw if raw.startswith("@@") else "@@\n" + raw
    old = new = 0
    body = []
    for row in hunk.splitlines():
        if row.startswith("@@"):
            continue
        if row.startswith("\\"):
            body.append(row)
            continue
        if row.startswith("-"):
            old += 1
            body.append(row)
        elif row.startswith("+"):
            new += 1
            body.append(row)
        elif row.startswith(" "):
            old += 1
            new += 1
            body.append(row)
        else:
            old += 1
            new += 1
            body.append(" " + row)
    if not body or (old == 0 and new == 0):
        return None
    start = line_no or 1
    header = "@@ -{0},{1} +{0},{2} @@".format(start, old, new)
    return "--- a/{0}\n+++ b/{0}\n{1}\n{2}\n".format(path, header, "\n".join(body))


def extract_diff(text):
    """Return one unified diff from a model comment, or None."""
    text = text or ""
    candidates = [match.group(1).strip("\n") for match in _DIFF_FENCE.finditer(text)]
    candidates.extend(match.group(1).strip("\n") for match in _HUNK.finditer(text))
    found = None
    for raw in candidates:
        diff = _as_unified_diff(raw, text)
        if diff:
            found = diff
    return found


def _needs_model_fix(reproduction):
    for item in reproduction or []:
        if item.get("after") == 0 and item.get("diff"):
            continue
        if item.get("snippets"):
            return True
    return False


def _append_verification(body, verdict):
    if not verdict.get("applied"):
        extra = "Fix check:\n\n- The diff was not applied. {0}".format(verdict.get("note") or "")
    else:
        lines = ["Fix check:", ""]
        if not verdict.get("results"):
            lines.append(
                "- The sandbox did not finish the re-run. {0}".format(verdict.get("note") or "")
            )
            extra = "\n".join(lines)
            return body.rstrip() + "\n\n" + extra + "\n"
        passed = True
        for item in verdict.get("results") or []:
            command = " ".join(item.get("argv") or [])
            code = item.get("returncode")
            if code == 0:
                lines.append("- `{0}` passed after the diff.".format(command))
            elif code is None:
                passed = False
                lines.append(
                    "- `{0}` did not finish ({1}).".format(
                        command, item.get("note") or "no exit code"
                    )
                )
            else:
                passed = False
                lines.append(
                    "- `{0}` still failed after the diff (exit {1}).".format(command, code)
                )
        if passed and verdict.get("results"):
            lines.append("")
            lines.append("The diff clears the failed command. It was not pushed.")
        extra = "\n".join(lines)
    return body.rstrip() + "\n\n" + extra + "\n"


def _verdict_passed(verdict):
    results = (verdict or {}).get("results") or []
    if not results:
        return False
    return all(item.get("returncode") == 0 for item in results)


def _verified_diff(reproduction, model_diff, verdict):
    """Return (diff, origin) when a sandbox re-run has already passed."""
    for item in reproduction or []:
        if item.get("after") == 0 and item.get("diff"):
            return item["diff"], "mechanical"
    if model_diff and _verdict_passed(verdict):
        return model_diff, "model"
    return None, None


def propose_fix_pr(owner, repo, token, pull, number, diff_text, sha):
    """Open a new pull request with a verified diff. Does not merge."""
    head = pull.get("head") or {}
    base_branch = head.get("ref") or ""
    head_repo = ((head.get("repo") or {}).get("full_name")) or ""
    expected = "{0}/{1}".format(owner, repo)
    if head_repo and head_repo.lower() != expected.lower():
        return {
            "url": None,
            "note": "The pull request head is a fork. A fix PR was not opened.",
        }
    if not base_branch:
        return {
            "url": None,
            "note": "The pull request head has no branch name. A fix PR was not opened.",
        }
    clone_url, _ = _clone_target(pull, owner, repo)
    try:
        changes = files_after_diff(clone_url, sha, token, diff_text)
        opened = create_fix_pr(
            owner, repo, token, sha, base_branch, changes, number, diff_text
        )
    except SandboxError as exc:
        return {"url": None, "note": str(exc)}
    except GitHubError as exc:
        if exc.status in (401, 403, 404):
            return {
                "url": None,
                "note": (
                    "A fix PR was not opened (GitHub API {0}). "
                    "The token needs Contents: Write and Pull requests: Write."
                ).format(exc.status),
            }
        return {
            "url": None,
            "note": "A fix PR was not opened (GitHub API {0}).".format(exc.status),
        }
    return {
        "url": (opened or {}).get("html_url"),
        "number": (opened or {}).get("number"),
        "note": "",
    }


def _append_fix_pr(body, proposal, dry_run, base_branch):
    lines = ["Fix PR:", ""]
    if dry_run:
        target = base_branch or "the original branch"
        lines.append(
            "- Would open a pull request into `{0}` with the verified diff. "
            "Nothing was opened (dry run).".format(target)
        )
    elif proposal.get("url"):
        target = base_branch or "the original branch"
        lines.append(
            "- Opened {0} into `{1}`. Merge it by hand. Nothing was merged.".format(
                proposal["url"], target
            )
        )
    else:
        lines.append("- {0}".format(proposal.get("note") or "A fix PR was not opened."))
    return body.rstrip() + "\n\n" + "\n".join(lines) + "\n"


def run(
    repo,
    number,
    token,
    llm_token=None,
    model=DEFAULT_MODEL,
    use_llm=None,
    dry_run=False,
    chat_url=None,
    execute=True,
    open_pr=True,
):
    """Read the pull request and either print or post one comment.

    use_llm: True forces a model call, False skips it, None uses the model only
    when llm_token is set.
    """
    owner, name = parse_repo(repo)
    if use_llm is None:
        use_llm = bool(llm_token)
    if use_llm and not llm_token:
        raise ValueError(
            "A model comment needs GROQ_API_KEY from a free Groq account. "
            "Pass --no-llm to post the plain summary."
        )

    pull = fetch_pull(owner, name, number, token)
    files = summarize_files(fetch_files(owner, name, number, token))
    sha = ((pull.get("head") or {}).get("sha")) or ""
    failures, checks_note = load_failures(owner, name, sha, token)
    reproduction = local_reproduction(pull, owner, name, token, failures) if execute and failures else None
    if use_llm:
        body = model_comment(
            pull,
            files,
            llm_token,
            model,
            failures=failures,
            checks_note=checks_note,
            reproduction=reproduction,
            url=chat_url,
        )
        source = "llm"
    else:
        body = plain_comment(
            pull, files, failures=failures, checks_note=checks_note, reproduction=reproduction
        )
        source = "plain"

    model_diff = extract_diff(body) if use_llm else None
    commands = [item["argv"] for item in (reproduction or []) if item.get("argv")]
    verdict = None
    if model_diff and _needs_model_fix(reproduction):
        if commands:
            clone_url, fix_sha = _clone_target(pull, owner, name)
            try:
                verdict = verify_diff(clone_url, fix_sha, token, commands, model_diff)
            except SandboxError as exc:
                verdict = {"applied": False, "note": str(exc), "results": []}
            body = _append_verification(body, verdict)
        else:
            body = body.rstrip() + "\n\nFix check:\n\n- The diff was not re-run because the checkout failed.\n"

    verified_diff, _origin = _verified_diff(reproduction, model_diff, verdict)
    if verified_diff and open_pr:
        head_ref = ((pull.get("head") or {}).get("ref")) or ""
        if dry_run:
            body = _append_fix_pr(body, {}, True, head_ref)
        elif not token:
            body = _append_fix_pr(
                body, {"note": "A fix PR needs GITHUB_TOKEN."}, False, head_ref
            )
        else:
            proposal = propose_fix_pr(
                owner, name, token, pull, number, verified_diff, sha
            )
            body = _append_fix_pr(body, proposal, False, head_ref)

    if dry_run:
        return {
            "source": source,
            "body": body,
            "url": None,
            "dry_run": True,
            "reproduced": reproduction is not None,
        }

    if not token:
        raise ValueError("Posting a comment needs GITHUB_TOKEN. Re-run with --dry-run to print it.")
    posted = post_comment(owner, name, number, token, body)
    return {
        "source": source,
        "body": body,
        "url": posted.get("html_url"),
        "dry_run": False,
        "reproduced": reproduction is not None,
    }
