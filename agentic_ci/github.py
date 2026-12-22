"""GitHub adapter: read a pull request, its checks, and a failed job log."""

import base64
import io
import json
import uuid
import zipfile
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
_MAX_ERROR_BODY = 500


class GitHubError(RuntimeError):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__("GitHub API {0}: {1}".format(status, body[:_MAX_ERROR_BODY]))


def _request(method, path, token, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(API + path, data=data, method=method)
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("User-Agent", "agentic-ci-poc")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    if token:
        request.add_header("Authorization", "Bearer {0}".format(token))
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise GitHubError(exc.code, body) from exc


def fetch_pull(owner, repo, number, token):
    return _request("GET", "/repos/{0}/{1}/pulls/{2}".format(owner, repo, number), token)


def fetch_files(owner, repo, number, token):
    path = "/repos/{0}/{1}/pulls/{2}/files?per_page=50".format(owner, repo, number)
    return _request("GET", path, token)


def fetch_check_runs(owner, repo, sha, token):
    path = "/repos/{0}/{1}/commits/{2}/check-runs?per_page=50".format(owner, repo, sha)
    return _request("GET", path, token)


def fetch_status(owner, repo, sha, token):
    path = "/repos/{0}/{1}/commits/{2}/status".format(owner, repo, sha)
    return _request("GET", path, token)


def fetch_annotations(owner, repo, check_run_id, token):
    path = "/repos/{0}/{1}/check-runs/{2}/annotations".format(owner, repo, check_run_id)
    return _request("GET", path, token)


class _KeepRedirect(urllib.request.HTTPErrorProcessor):
    """Return 302 responses so the log download can drop the GitHub token."""

    def http_response(self, request, response):
        return response

    https_response = http_response


def text_from_log_zip(payload):
    """Concatenate the text files in a GitHub Actions job-log archive."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile:
        return payload.decode("utf-8", errors="replace")
    parts = []
    used = 0
    for name in sorted(archive.namelist()):
        info = archive.getinfo(name)
        if info.file_size > 200000:
            continue
        text = archive.read(name).decode("utf-8", errors="replace")
        parts.append("## step {0}\n{1}".format(name, text))
        used += len(text)
        if used > 500000:
            break
    return "\n".join(parts)


def _download(url):
    request = urllib.request.Request(url, method="GET")
    request.add_header("User-Agent", "agentic-ci-poc")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def fetch_job_log(owner, repo, job_id, token):
    """Return the text of one Actions job log. The token is not sent to the log host."""
    url = API + "/repos/{0}/{1}/actions/jobs/{2}/logs".format(owner, repo, job_id)
    request = urllib.request.Request(url, method="GET")
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("User-Agent", "agentic-ci-poc")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    if token:
        request.add_header("Authorization", "Bearer {0}".format(token))
    opener = urllib.request.build_opener(_KeepRedirect)
    with opener.open(request, timeout=60) as response:
        status = getattr(response, "status", None) or response.getcode()
        if status in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            if not location:
                raise GitHubError(status, "Job log redirect had no Location header.")
            payload = _download(location)
        elif status >= 400:
            body = response.read().decode("utf-8", errors="replace")
            raise GitHubError(status, body)
        else:
            payload = response.read()
    return text_from_log_zip(payload)


def fetch_archive(owner, repo, sha, token):
    """Download one commit as a zip. Uses the API token, not git's credentials."""
    safe = urllib.parse.quote(sha, safe="")
    url = API + "/repos/{0}/{1}/zipball/{2}".format(owner, repo, safe)
    request = urllib.request.Request(url, method="GET")
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("User-Agent", "agentic-ci-poc")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    if token:
        request.add_header("Authorization", "Bearer {0}".format(token))
    opener = urllib.request.build_opener(_KeepRedirect)
    with opener.open(request, timeout=120) as response:
        status = getattr(response, "status", None) or response.getcode()
        if status in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            if not location:
                raise GitHubError(status, "Archive redirect had no Location header.")
            return _download(location)
        if status >= 400:
            body = response.read().decode("utf-8", errors="replace")
            raise GitHubError(status, body)
        return response.read()


def fetch_file(owner, repo, path, ref, token):
    """Return a file's text at one commit, or None when the path is not a file."""
    safe = urllib.parse.quote(path, safe="/")
    payload = _request(
        "GET",
        "/repos/{0}/{1}/contents/{2}?ref={3}".format(owner, repo, safe, ref),
        token,
    )
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        return None
    raw = base64.b64decode(payload.get("content") or "")
    return raw.decode("utf-8", errors="replace")


def post_comment(owner, repo, number, token, body):
    path = "/repos/{0}/{1}/issues/{2}/comments".format(owner, repo, number)
    return _request("POST", path, token, {"body": body})


def create_fix_pr(
    owner, repo, token, head_sha, base_branch, changes, number, diff_text, purpose="fix"
):
    """Commit verified file changes on a new branch and open a pull request into base_branch.

    The original branch is not updated. The pull request is not merged.
    """
    if not token:
        raise GitHubError(401, "A fix PR needs GITHUB_TOKEN.")
    if not base_branch:
        raise GitHubError(400, "The pull request head has no branch name.")
    if not changes:
        raise GitHubError(400, "The verified diff did not change any files.")
    if len(changes) > 20:
        raise GitHubError(400, "The verified diff changes too many files.")

    commit = _request(
        "GET",
        "/repos/{0}/{1}/git/commits/{2}".format(owner, repo, head_sha),
        token,
    )
    tree_sha = ((commit or {}).get("tree") or {}).get("sha")
    if not tree_sha:
        raise GitHubError(500, "Could not read the commit tree for {0}.".format(head_sha))

    entries = []
    for item in changes:
        path = item.get("path") or ""
        if not path or path.startswith("/") or ".." in path.split("/"):
            raise GitHubError(400, "Refusing to write a path outside the repository.")
        if item.get("deleted"):
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
            continue
        blob = _request(
            "POST",
            "/repos/{0}/{1}/git/blobs".format(owner, repo),
            token,
            {"content": item.get("content") or "", "encoding": "utf-8"},
        )
        blob_sha = (blob or {}).get("sha")
        if not blob_sha:
            raise GitHubError(500, "GitHub did not return a blob sha for {0}.".format(path))
        entries.append(
            {
                "path": path,
                "mode": item.get("mode") or "100644",
                "type": "blob",
                "sha": blob_sha,
            }
        )

    new_tree = _request(
        "POST",
        "/repos/{0}/{1}/git/trees".format(owner, repo),
        token,
        {"base_tree": tree_sha, "tree": entries},
    )
    new_tree_sha = (new_tree or {}).get("sha")
    if not new_tree_sha:
        raise GitHubError(500, "GitHub did not return a tree sha.")

    if purpose == "tests":
        message = "test: sandbox-verified tests for #{0}".format(number)
        title = "agentic-ci: tests for #{0}".format(number)
        kind = "tests"
    else:
        message = "fix: verified sandbox change for #{0}".format(number)
        title = "agentic-ci: verified fix for #{0}".format(number)
        kind = "fix"
    new_commit = _request(
        "POST",
        "/repos/{0}/{1}/git/commits".format(owner, repo),
        token,
        {"message": message, "tree": new_tree_sha, "parents": [head_sha]},
    )
    new_sha = (new_commit or {}).get("sha")
    if not new_sha:
        raise GitHubError(500, "GitHub did not return a commit sha.")

    branch = "agentic-ci/pr-{0}-{1}-{2}".format(number, head_sha[:7], uuid.uuid4().hex[:6])
    _request(
        "POST",
        "/repos/{0}/{1}/git/refs".format(owner, repo),
        token,
        {"ref": "refs/heads/{0}".format(branch), "sha": new_sha},
    )

    excerpt = (diff_text or "").strip()
    if len(excerpt) > 4000:
        excerpt = excerpt[:4000] + "\n..."
    body = (
        "Verified {0} in the sandbox against `{1}`.\n\n"
        "Merge this into `{2}` to update #{3}. Nothing was merged.\n\n"
        "```diff\n{4}\n```\n"
    ).format(kind, head_sha, base_branch, number, excerpt)
    return _request(
        "POST",
        "/repos/{0}/{1}/pulls".format(owner, repo),
        token,
        {
            "title": title,
            "head": branch,
            "base": base_branch,
            "body": body,
        },
    )
