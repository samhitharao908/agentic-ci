"""Re-run a failed command in an ephemeral container, then delete the checkout.

The checkout is a temporary directory on the host. The command runs in
``agentic-ci-sandbox:local`` with no network, a read-only root, and no
Docker socket. The container is removed after the run. ``run_command`` is
the host executor the tests use. The pipeline does not fall back to it.
"""

import io
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
import zipfile

from agentic_ci.github import GitHubError, fetch_archive

_ALLOWED = {"ruff", "pytest"}
_PYTHON = {"python", "python3"}
_PYTHON_MODULES = {"pytest", "unittest", "compileall", "ruff"}
_SHELL = set("|&;<>$`")
_MAX_LOG_COMMANDS = 4
_MAX_COMMANDS = 14
_OUTPUT_LIMIT = 2000
_VENV = ".agentic-venv"
_PIP_ALLOW = {
    "numpy",
    "faiss-cpu",
    "faiss",
    "pymupdf",
    "python-dotenv",
    "pytest",
    "pytest-cov",
}
# Always installed when a verify session opens. The agent adds other packages
# later with install_deps. These names are too large for the sandbox, so that
# tool refuses them and the agent stubs the import instead.
_PIP_HEAVY = {
    "torch",
    "torchvision",
    "torchaudio",
    "sentence-transformers",
    "openai",
    "tensorflow",
    "tensorflow-cpu",
}
_REQ_FILES = ("requirements.txt", "requirements-dev.txt", "requirements-test.txt")
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_REQ_SPEC = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?P<extra>\[[A-Za-z0-9._,-]+\])?"
    r"(?P<ver>\s*(?:==|>=|<=|!=|~=|>|<)\s*[A-Za-z0-9.*+!_,-]+)?"
    r"(?P<marker>\s*;\s*[A-Za-z0-9_.<>=!\s'\"(),]+)?"
    r"$"
)
_MAX_WRITE = 200000
_PY_LINE = re.compile(r"(?P<path>(?:[\w.-]+/)*[\w.-]+\.py):(?P<line>\d+)")
SANDBOX_IMAGE = "agentic-ci-sandbox:local"
_DOCKER_MISSING = (
    "Docker is not available, so the failed command was not run. "
    "Install Docker and build the sandbox image: docker build -t {0} sandbox"
).format(SANDBOX_IMAGE)
_IMAGE_MISSING = (
    "The sandbox image {0} is not built, so the failed command was not run. "
    "From the repo root: docker build -t {0} sandbox"
).format(SANDBOX_IMAGE)


class SandboxError(RuntimeError):
    pass


def commands_from_log(log_text):
    """Allowlisted commands that appear in a failed job log, in order."""
    found = []
    seen = set()
    for line in (log_text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("##[group]Run "):
            stripped = stripped[len("##[group]Run ") :].strip()
        argv = _safe_argv(stripped)
        if not argv:
            continue
        key = tuple(argv)
        if key in seen:
            continue
        seen.add(key)
        found.append(argv)
        if len(found) >= _MAX_LOG_COMMANDS:
            break
    return found


def _safe_argv(text):
    if not text or any(char in text for char in _SHELL):
        return None
    try:
        argv = shlex.split(text)
    except ValueError:
        return None
    if not argv or len(argv) > 20:
        return None
    program = os.path.basename(argv[0])
    if program in _ALLOWED:
        return argv
    if (
        program in _PYTHON
        and len(argv) >= 3
        and argv[1] == "-m"
        and argv[2] in _PYTHON_MODULES
    ):
        return argv
    return None


def _accepted_clone_url(url):
    if url.startswith("https://github.com/") and url.endswith(".git"):
        return
    if url.startswith("file://"):
        return
    raise SandboxError("Refusing to clone a URL outside GitHub or a local file path.")


def _github_repo(clone_url):
    rest = clone_url[len("https://github.com/") :]
    if rest.endswith(".git"):
        rest = rest[: -len(".git")]
    owner, sep, repo = rest.partition("/")
    if not sep or not owner or not repo or "/" in repo:
        raise SandboxError("Could not read the owner and repository from {0}.".format(clone_url))
    return owner, repo


def fix_argv(argv):
    """A command that writes the mechanical fix, or None when there is not one."""
    program = os.path.basename(argv[0])
    if program != "ruff":
        return None
    if "check" in argv and "--fix" not in argv:
        rest = [arg for arg in argv[1:] if arg != "check"]
        return ["ruff", "check", "--fix"] + rest
    if "format" in argv and "--check" in argv:
        rest = [arg for arg in argv[1:] if arg not in ("format", "--check")]
        return ["ruff", "format"] + rest
    return None


def _child_env():
    env = os.environ.copy()
    for key in (
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "LLM_API_KEY",
    ):
        env.pop(key, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git(argv, cwd, token):
    command = ["git", "-c", "credential.helper="]
    command.extend(argv)
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=_child_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxError("git timed out") from exc
    except OSError as exc:
        raise SandboxError("git could not be started: {0}".format(exc)) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "git failed").strip()
        if token:
            detail = detail.replace(token, "***")
        line = detail.splitlines()[-1] if detail else "git failed"
        if "Authentication failed" in line or "could not read Username" in line:
            raise SandboxError(
                "Could not check out the repository. The token needs Contents: Read."
            )
        raise SandboxError(line[:300])


def _extract_archive(payload, dest):
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise SandboxError("GitHub did not return a zip of the commit.") from exc
    names = [name for name in archive.namelist() if name]
    if not names:
        raise SandboxError("The commit archive was empty.")
    prefix = names[0].split("/")[0] + "/"
    for info in archive.infolist():
        name = info.filename
        if not name.startswith(prefix):
            continue
        relative = name[len(prefix) :]
        if not relative or relative.endswith("/"):
            continue
        parts = relative.split("/")
        if ".." in parts or os.path.isabs(relative):
            continue
        target = os.path.join(dest, *parts)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with archive.open(info) as source, open(target, "wb") as output:
            shutil.copyfileobj(source, output)


def _baseline(dest):
    """Make one local commit so later diffs have something to compare."""
    _git(["init", "--quiet"], cwd=dest, token=None)
    _git(["add", "-A"], cwd=dest, token=None)
    _git(
        [
            "-c",
            "user.email=agentic-ci@localhost",
            "-c",
            "user.name=agentic-ci",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "checkout",
        ],
        cwd=dest,
        token=None,
    )


def _checkout_git(clone_url, sha, token, dest):
    _git(["init", "--quiet", dest], cwd=None, token=None)
    _git(["remote", "add", "origin", clone_url], cwd=dest, token=token)
    shallow = True
    try:
        _git(["fetch", "--quiet", "--depth", "1", "origin", sha], cwd=dest, token=token)
    except SandboxError:
        shallow = False
        _git(["fetch", "--quiet", "origin"], cwd=dest, token=token)
    ref = "FETCH_HEAD" if shallow else sha
    _git(["checkout", "--quiet", ref], cwd=dest, token=None)


def _checkout_archive(clone_url, sha, token, dest):
    owner, repo = _github_repo(clone_url)
    try:
        payload = fetch_archive(owner, repo, sha, token)
    except GitHubError as exc:
        if exc.status in (401, 403, 404):
            raise SandboxError(
                "Could not download the commit (GitHub API {0}). The token needs Contents: Read.".format(
                    exc.status
                )
            ) from exc
        raise SandboxError(
            "Could not download the commit (GitHub API {0}).".format(exc.status)
        ) from exc
    _extract_archive(payload, dest)
    _baseline(dest)


def checkout(clone_url, sha, token, dest):
    """Put one commit into dest. GitHub clones use the API token, not git's login."""
    _accepted_clone_url(clone_url)
    if clone_url.startswith("https://github.com/"):
        _checkout_archive(clone_url, sha, token, dest)
        return
    _checkout_git(clone_url, sha, token, dest)


def _trim(text):
    flat = (text or "").strip()
    if len(flat) > _OUTPUT_LIMIT:
        return flat[-_OUTPUT_LIMIT:]
    return flat


def run_command(argv, cwd, timeout=60):
    """Run one command on the host. Tests inject this; the pipeline does not."""
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=_child_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        output = _trim("{0}\n{1}".format(exc.stdout or "", exc.stderr or ""))
        return {"argv": list(argv), "returncode": None, "output": output, "note": "timed out"}
    except OSError as exc:
        return {
            "argv": list(argv),
            "returncode": None,
            "output": "",
            "note": "could not start {0}: {1}".format(argv[0], exc.strerror or exc),
        }
    output = _trim("{0}\n{1}".format(completed.stdout or "", completed.stderr or ""))
    return {"argv": list(argv), "returncode": completed.returncode, "output": output, "note": ""}


def _command_allowed(argv):
    try:
        tokens = [str(part) for part in argv]
    except TypeError:
        return False
    if not tokens:
        return False
    return _safe_argv(shlex.join(tokens)) == tokens


def _docker_cli_env():
    """Environment for the docker client. Secrets stay out; the container still gets none of this."""
    env = os.environ.copy()
    for key in (
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "LLM_API_KEY",
    ):
        env.pop(key, None)
    return env


def docker_argv(
    argv,
    work,
    name,
    network="none",
    memory="512m",
    tmpfs_size="64m",
):
    """Build a restricted ``docker run`` for one allowlisted command.

    The checkout is mounted at ``/work``. Test runs have no network, a
    read-only root, and no Docker socket. Mounting the socket would give the
    command root-equivalent control of the host. Dependency install may use
    ``network='bridge'`` so pip can fetch allowlisted wheels.
    """
    mount = "{0}:/work:rw".format(os.path.abspath(work))
    user = "{0}:{1}".format(os.getuid(), os.getgid())
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        network,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "128",
        "--memory",
        memory,
        "--cpus",
        "1",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,mode=1777,size={0}".format(tmpfs_size),
        "--pull",
        "never",
        "-w",
        "/work",
        "-v",
        mount,
        "--user",
        user,
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "RUFF_CACHE_DIR=/tmp/ruff",
        "-e",
        "XDG_CACHE_HOME=/tmp",
        "-e",
        "PYTHONPATH={0}".format(_sandbox_pythonpath(work)),
        SANDBOX_IMAGE,
        *list(argv),
    ]


def _assert_restricted(command, allow_network=False):
    if "--privileged" in command or "docker.sock" in " ".join(command):
        raise SandboxError("Refusing to start a sandbox with host Docker access.")
    network = command[command.index("--network") + 1]
    if allow_network:
        if network not in ("none", "bridge"):
            raise SandboxError("Refusing to start a sandbox with network access.")
        return
    if network != "none":
        raise SandboxError("Refusing to start a sandbox with network access.")


def _run_docker(command, timeout):
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env=_docker_cli_env(),
        )
    except FileNotFoundError as exc:
        raise SandboxError(_DOCKER_MISSING) from exc
    except subprocess.TimeoutExpired:
        raise
    except OSError as exc:
        raise SandboxError("Docker could not be started: {0}".format(exc.strerror or exc)) from exc


def _ensure_sandbox_image():
    try:
        completed = _run_docker(
            ["docker", "image", "inspect", "--format", "{{.Id}}", SANDBOX_IMAGE],
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxError("Docker did not answer while checking the sandbox image.") from exc
    if completed.returncode != 0:
        raise SandboxError(_IMAGE_MISSING)


def _remove_container(name):
    try:
        _run_docker(["docker", "rm", "-f", name], timeout=30)
    except (SandboxError, subprocess.TimeoutExpired):
        return


def _container_name():
    return "agentic-ci-{0}".format(uuid.uuid4().hex[:12])


def run_in_docker(argv, cwd, timeout=60):
    """Run one allowlisted command in a throwaway container and remove it."""
    if not _command_allowed(argv):
        raise SandboxError("Refusing to run a command outside the allowlist.")
    _ensure_sandbox_image()
    name = _container_name()
    command = docker_argv(argv, cwd, name)
    _assert_restricted(command)
    try:
        completed = _run_docker(command, timeout)
    except subprocess.TimeoutExpired as exc:
        _remove_container(name)
        output = _trim("{0}\n{1}".format(exc.stdout or "", exc.stderr or ""))
        return {"argv": list(argv), "returncode": None, "output": output, "note": "timed out"}
    output = _trim("{0}\n{1}".format(completed.stdout or "", completed.stderr or ""))
    if completed.returncode == 125:
        detail = output or "Docker failed to start the sandbox."
        raise SandboxError(detail[:300])
    if completed.returncode == 127:
        raise SandboxError(
            "The sandbox image has no {0}. Rebuild it with: docker build -t {1} sandbox".format(
                argv[0], SANDBOX_IMAGE
            )
        )
    return {"argv": list(argv), "returncode": completed.returncode, "output": output, "note": ""}


def _git_diff(cwd):
    completed = subprocess.run(
        ["git", "-c", "credential.helper=", "diff", "--no-ext-diff", "--"],
        cwd=cwd,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if completed.returncode != 0:
        return ""
    return _trim(completed.stdout)


def source_snippets(root, text, window=3, limit=4):
    """Lines around each path:line mentioned in command output."""
    found = []
    seen = set()
    root_abs = os.path.abspath(root)
    for match in _PY_LINE.finditer(text or ""):
        path = match.group("path")
        line_no = int(match.group("line"))
        if path in seen:
            continue
        seen.add(path)
        full = os.path.abspath(os.path.join(root, path))
        if full != root_abs and not full.startswith(root_abs + os.sep):
            continue
        if not os.path.isfile(full):
            continue
        with open(full, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
        if line_no < 1 or line_no > len(lines):
            continue
        start = max(1, line_no - window)
        end = min(len(lines), line_no + window)
        body = "\n".join("{0}|{1}".format(number, lines[number - 1]) for number in range(start, end + 1))
        found.append({"path": path, "line": line_no, "body": body})
        if len(found) >= limit:
            break
    return found


def _with_fix(result, work, timeout, runner):
    """Try a mechanical fix and keep the diff when the command then passes."""
    result["snippets"] = source_snippets(work, result.get("output") or "")
    result["diff"] = ""
    result["after"] = None
    fixer = fix_argv(result["argv"])
    if not fixer:
        return result
    runner(fixer, work, timeout=timeout)
    diff = _git_diff(work)
    result["fix_argv"] = fixer
    result["diff"] = diff
    if not diff:
        return result
    again = runner(result["argv"], work, timeout=timeout)
    result["after"] = again["returncode"]
    result["after_output"] = again["output"]
    return result


def reproduce(clone_url, sha, token, commands, timeout=60, runner=None, apply_fix=True):
    """Check out one commit, re-run commands, and delete the tree.

    ``apply_fix`` runs ruff's writing form in that same checkout. Direct
    callers keep that. The heal router passes False and calls
    ``run_mechanical_fix`` only when the failure is ruff.
    """
    if not commands:
        return []
    _accepted_clone_url(clone_url)
    execute = runner or run_in_docker
    work = tempfile.mkdtemp(prefix="agentic-ci-")
    try:
        if execute is run_in_docker:
            _ensure_sandbox_image()
        checkout(clone_url, sha, token, work)
        results = []
        for argv in commands:
            result = execute(argv, work, timeout=timeout)
            if result["returncode"] not in (0, None):
                if apply_fix:
                    result = _with_fix(result, work, timeout, execute)
                else:
                    result["snippets"] = source_snippets(work, result.get("output") or "")
            else:
                result["snippets"] = []
                result["diff"] = ""
                result["after"] = None
            results.append(result)
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_mechanical_fix(clone_url, sha, token, commands, timeout=60, runner=None):
    """Check out a fresh tree, run ruff --fix or ruff format, re-run, delete the tree."""
    fixable = [list(argv) for argv in commands if fix_argv(argv)]
    if not fixable:
        return []
    _accepted_clone_url(clone_url)
    execute = runner or run_in_docker
    work = tempfile.mkdtemp(prefix="agentic-ci-")
    try:
        if execute is run_in_docker:
            _ensure_sandbox_image()
        checkout(clone_url, sha, token, work)
        results = []
        for argv in fixable:
            failed = {"argv": list(argv), "returncode": 1, "output": "", "note": ""}
            results.append(_with_fix(failed, work, timeout, execute))
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)


def verify_diff(clone_url, sha, token, commands, diff_text, timeout=60, runner=None):
    """Apply a diff in a fresh checkout and re-run the commands in the sandbox."""
    _accepted_clone_url(clone_url)
    execute = runner or run_in_docker
    work = tempfile.mkdtemp(prefix="agentic-ci-")
    try:
        if execute is run_in_docker:
            _ensure_sandbox_image()
        checkout(clone_url, sha, token, work)
        applied = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=work,
            input=diff_text if diff_text.endswith("\n") else diff_text + "\n",
            text=True,
            capture_output=True,
            timeout=30,
        )
        if applied.returncode != 0:
            detail = (applied.stderr or "git apply failed").strip()
            if token:
                detail = detail.replace(token, "***")
            return {"applied": False, "note": detail[:300], "results": []}
        try:
            results = [execute(argv, work, timeout=timeout) for argv in commands]
        except SandboxError as exc:
            return {"applied": True, "note": str(exc), "results": []}
        return {"applied": True, "note": "", "results": results}
    except SandboxError as exc:
        return {"applied": False, "note": str(exc), "results": []}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _apply_diff(work, diff_text, token=None):
    if not (diff_text or "").strip():
        raise SandboxError("No diff to apply.")
    payload = diff_text if diff_text.endswith("\n") else diff_text + "\n"
    last_detail = "git apply failed"
    for extra in ([], ["--recount"]):
        applied = subprocess.run(
            ["git", "apply", "--whitespace=nowarn"] + extra + ["-"],
            cwd=work,
            input=payload,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if applied.returncode == 0:
            return
        last_detail = (applied.stderr or "git apply failed").strip()
        if token:
            last_detail = last_detail.replace(token, "***")
    if _apply_by_content(work, diff_text):
        return
    raise SandboxError(last_detail[:300])


def _changed_blocks(diff_text):
    """(path, old, new) replacement blocks from a unified diff, without context lines."""
    blocks = []
    path = None
    old_lines = []
    new_lines = []

    def flush():
        if path and old_lines:
            old = "\n".join(old_lines) + "\n"
            new = "\n".join(new_lines) + ("\n" if new_lines else "")
            blocks.append((path, old, new))
        old_lines[:] = []
        new_lines[:] = []

    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git "):
            flush()
            path = None
            continue
        if line.startswith("--- "):
            flush()
            continue
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw.startswith("b/"):
                raw = raw[2:]
            path = None if (not raw or raw == "/dev/null") else raw.replace("\\", "/")
            continue
        if line.startswith("@@"):
            flush()
            continue
        if not path:
            continue
        if line.startswith("+"):
            new_lines.append(line[1:])
        elif line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith("\\"):
            continue
        else:
            flush()
    flush()
    return blocks


def _apply_by_content(work, diff_text):
    """Replace unique removed line blocks when git apply cannot match hunk headers."""
    updates = _changed_blocks(diff_text)
    if not updates:
        return False
    root = os.path.abspath(work)
    applied = 0
    for path, old, new in updates:
        full = os.path.abspath(os.path.join(work, path))
        if full != root and not full.startswith(root + os.sep):
            raise SandboxError("Refusing to write a path outside the checkout.")
        if not os.path.isfile(full):
            continue
        with open(full, "r", encoding="utf-8") as handle:
            text = handle.read()
        if old not in text or text.count(old) != 1:
            continue
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(text.replace(old, new, 1))
        applied += 1
    return applied == len(updates) and applied > 0


def file_excerpts(work, diff_text, limit=50):
    """Numbered prefix of files a failed patch tried to change."""
    paths = []
    seen = set()
    for line in (diff_text or "").splitlines():
        if not line.startswith("+++ "):
            continue
        path = line[4:].strip()
        if path.startswith("b/"):
            path = path[2:]
        path = path.replace("\\", "/")
        if not path or path == "/dev/null" or path in seen:
            continue
        seen.add(path)
        paths.append(path)
    chunks = []
    for path in paths[:4]:
        full = os.path.join(work, path)
        if not os.path.isfile(full):
            chunks.append("{0}: (missing)".format(path))
            continue
        with open(full, "r", encoding="utf-8") as handle:
            rows = handle.read().splitlines()
        numbered = ["{0:4d}|{1}".format(index, row) for index, row in enumerate(rows[:limit], 1)]
        chunks.append("{0}\n{1}".format(path, "\n".join(numbered)))
    return "\n\n".join(chunks)


def _read_changes(work):
    _git(["add", "-A"], cwd=work, token=None)
    listed = subprocess.run(
        ["git", "-c", "credential.helper=", "diff", "--cached", "--name-status", "--"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if listed.returncode != 0:
        raise SandboxError("Could not list files changed by the diff.")
    changes = []
    root = os.path.abspath(work)
    for line in listed.stdout.splitlines():
        if not line.strip() or "\t" not in line:
            continue
        status, path = line.split("\t", 1)
        path = path.strip()
        if status.startswith("R") and "\t" in path:
            path = path.split("\t")[-1]
        full = os.path.abspath(os.path.join(work, path))
        if full != root and not full.startswith(root + os.sep):
            raise SandboxError("Refusing to read a path outside the checkout.")
        if status.startswith("D"):
            changes.append({"path": path, "content": None, "deleted": True, "mode": "100644"})
            continue
        try:
            with open(full, "r", encoding="utf-8") as handle:
                content = handle.read()
        except UnicodeDecodeError as exc:
            raise SandboxError("The diff changed a non-text file: {0}".format(path)) from exc
        mode = "100755" if os.access(full, os.X_OK) else "100644"
        changes.append({"path": path, "content": content, "deleted": False, "mode": mode})
    return changes


def _cached_diff(work):
    _git(["add", "-A"], cwd=work, token=None)
    listed = subprocess.run(
        ["git", "-c", "credential.helper=", "diff", "--cached", "--"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if listed.returncode != 0:
        raise SandboxError("Could not read the sandbox diff.")
    return listed.stdout or ""


def _reset_work(work):
    _git(["reset", "--hard", "HEAD"], cwd=work, token=None)
    _git(["clean", "-fd", "-e", _VENV], cwd=work, token=None)


def _ignore_venv(work):
    exclude = os.path.join(work, ".git", "info", "exclude")
    os.makedirs(os.path.dirname(exclude), exist_ok=True)
    marker = _VENV + "/"
    try:
        with open(exclude, "r", encoding="utf-8") as handle:
            current = handle.read()
    except OSError:
        current = ""
    if marker not in current:
        with open(exclude, "a", encoding="utf-8") as handle:
            handle.write("\n{0}\n".format(marker))


def pip_packages(work):
    """Wheels installed when a verify session opens.

    numpy, faiss-cpu, and pytest, plus small names already listed in
    requirements*.txt. Heavy packages are left out. The agent adds other
    packages with install_deps after writing a requirements file.
    """
    wanted = ["numpy", "faiss-cpu", "pytest"]
    seen = {name.lower().replace("_", "-") for name in wanted}
    for filename in _REQ_FILES:
        path = os.path.join(work, filename)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                raw = handle.read()
        except OSError:
            continue
        for line in raw.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            match = _REQ_NAME.match(line)
            if not match:
                continue
            name = match.group(1).lower().replace("_", "-")
            if name in _PIP_ALLOW and name not in seen:
                wanted.append(name)
                seen.add(name)
    return wanted


def _venv_python(work, inside_container):
    if inside_container:
        return "/work/{0}/bin/python".format(_VENV)
    return os.path.join(work, _VENV, "bin", "python")


def _venv_present(work):
    """True when the sandbox venv exists. python may be a container-only symlink."""
    bindir = os.path.join(work, _VENV, "bin")
    for name in ("python", "python3"):
        try:
            os.lstat(os.path.join(bindir, name))
            return True
        except OSError:
            continue
    return False


def _venv_site_inside(work):
    lib = os.path.join(work, _VENV, "lib")
    if not os.path.isdir(lib):
        return None
    try:
        names = os.listdir(lib)
    except OSError:
        return None
    for name in sorted(names):
        if name.startswith("python") and os.path.isdir(os.path.join(lib, name, "site-packages")):
            return "/work/{0}/lib/{1}/site-packages".format(_VENV, name)
    return None


def _sandbox_pythonpath(work):
    parts = []
    site = _venv_site_inside(work)
    if site:
        parts.append(site)
    if os.path.isdir(os.path.join(work, ".agentic-site")):
        parts.append("/work/.agentic-site")
    parts.extend(["/work/src", "/work"])
    return ":".join(parts)


def _bind_venv(argv, work, inside_container):
    if not argv or not _venv_present(work):
        return list(argv)
    python = _venv_python(work, inside_container)
    program = os.path.basename(argv[0])
    if program in _PYTHON:
        return [python] + list(argv[1:])
    if program == "pytest":
        return [python, "-m", "pytest"] + list(argv[1:])
    return list(argv)


def _docker_once(argv, work, timeout, network="none", memory="512m", tmpfs_size="64m"):
    name = _container_name()
    command = docker_argv(
        argv, work, name, network=network, memory=memory, tmpfs_size=tmpfs_size
    )
    _assert_restricted(command, allow_network=(network != "none"))
    try:
        completed = _run_docker(command, timeout)
    except subprocess.TimeoutExpired as exc:
        _remove_container(name)
        output = _trim("{0}\n{1}".format(exc.stdout or "", exc.stderr or ""))
        return None, output, "timed out"
    output = _trim("{0}\n{1}".format(completed.stdout or "", completed.stderr or ""))
    return completed.returncode, output, ""


def _requirements_filename(path):
    relative = (path or "requirements.txt").strip().replace("\\", "/")
    if relative.startswith("./"):
        relative = relative[2:]
    if relative not in _REQ_FILES:
        raise SandboxError(
            "install_deps only reads requirements.txt, requirements-dev.txt, or requirements-test.txt."
        )
    return relative


def _safe_work_path(path):
    """A relative checkout path. Rejects escapes, .git, and the sandbox venv."""
    relative = (path or "").strip().replace("\\", "/")
    if relative.startswith("./"):
        relative = relative[2:]
    if not relative or relative.startswith("/"):
        raise SandboxError("Refusing to write a path outside the checkout.")
    parts = [part for part in relative.split("/") if part not in ("", ".")]
    if not parts or any(part in ("..", ".git", _VENV) for part in parts):
        raise SandboxError("Refusing to write a path outside the checkout.")
    return "/".join(parts)


def parse_requirements_text(text):
    """Split a requirements file into pip specs and refusal notes.

    A spec is a package name, an optional extra, and an optional version pin.
    URLs, VCS installs, flags, and packages that do not fit the sandbox are refused.
    """
    specs = []
    refused = []
    seen = set()
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-") or "://" in line or line.startswith("git+") or "\\" in line:
            refused.append("{0}: only a name and an optional pin are installed.".format(line[:80]))
            continue
        match = _REQ_SPEC.match(line)
        if not match:
            refused.append("{0}: only a name and an optional pin are installed.".format(line[:80]))
            continue
        name = match.group("name").lower().replace("_", "-")
        if name in _PIP_HEAVY or name.startswith("nvidia-"):
            refused.append(
                "{0}: too large for the sandbox. Stub it in a new conftest.py that you write.".format(name)
            )
            continue
        spec = match.group("name")
        if match.group("extra"):
            spec += match.group("extra")
        if match.group("ver"):
            spec += re.sub(r"\s+", "", match.group("ver"))
        if match.group("marker"):
            spec += match.group("marker").rstrip()
        key = spec.lower()
        if key in seen:
            continue
        seen.add(key)
        specs.append(spec)
    return specs, refused


def install_requirements(work, relative="requirements.txt"):
    """Pip-install one requirements file. Network is on only for that pip call."""
    try:
        relative = _requirements_filename(relative)
    except SandboxError as exc:
        return str(exc)
    full = os.path.join(work, relative)
    if not os.path.isfile(full):
        return (
            "No {0} in the checkout. Write it with write_file, then call install_deps."
        ).format(relative)
    try:
        with open(full, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        return "Could not read {0}: {1}".format(relative, exc.strerror or exc)
    specs, refused = parse_requirements_text(text)
    if not specs:
        why = " ".join(refused) if refused else "The file has no package lines."
        return "Nothing installed from {0}. {1}".format(relative, why)
    _ignore_venv(work)
    venv_python = "/work/{0}".format(_VENV)
    if not _venv_present(work):
        code, output, note = _docker_once(
            ["python3", "-m", "venv", venv_python],
            work,
            timeout=60,
        )
        if code != 0:
            return "Could not create a sandbox venv. {0}".format(note or output[:400])
    pip = "/work/{0}/bin/pip".format(_VENV)
    try:
        code, output, note = _docker_once(
            [pip, "install", "--no-cache-dir", "--disable-pip-version-check"] + specs,
            work,
            timeout=180,
            network="bridge",
            memory="1g",
            tmpfs_size="256m",
        )
    except SandboxError as exc:
        return str(exc)
    if code != 0:
        return "Could not install {0}. {1}".format(", ".join(specs), note or output[:400])
    message = "Installed into the sandbox venv: {0}.".format(", ".join(specs))
    if refused:
        message += " Refused: {0}".format(" ".join(refused))
    return message


def install_project_deps(work):
    """Create /work/.agentic-venv and pip-install the default wheels. Network only here."""
    _ignore_venv(work)
    packages = pip_packages(work)
    code, output, note = _docker_once(
        ["python3", "-m", "venv", "/work/{0}".format(_VENV)],
        work,
        timeout=60,
    )
    if code != 0:
        return "Could not create a sandbox venv. {0}".format(note or output[:400])
    pip = "/work/{0}/bin/pip".format(_VENV)
    code, output, note = _docker_once(
        [pip, "install", "--no-cache-dir", "--disable-pip-version-check"] + packages,
        work,
        timeout=180,
        network="bridge",
        memory="1g",
        tmpfs_size="256m",
    )
    if code != 0:
        return "Could not install {0}. {1}".format(
            ", ".join(packages), note or output[:400]
        )
    return "Installed in the sandbox venv: {0}.".format(", ".join(packages))


def _new_file_bodies(diff_text):
    """Path and content for --- /dev/null files in a unified diff."""
    files = []
    lines = (diff_text or "").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            old = line[4:].strip()
            new = lines[index + 1][4:].strip()
            if new.startswith("b/"):
                new = new[2:]
            index += 2
            if index < len(lines) and lines[index].startswith("@@"):
                index += 1
            body = []
            while index < len(lines):
                nxt = lines[index]
                if nxt.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
                    break
                if nxt.startswith("+") and not nxt.startswith("+++"):
                    body.append(nxt[1:])
                index += 1
            if old == "/dev/null" or old.endswith("/dev/null"):
                files.append((new, "\n".join(body) + ("\n" if body else "")))
            continue
        index += 1
    return files


def _materialize_new_files(work, diff_text):
    """Write --- /dev/null files from a diff when git apply cannot (file already exists)."""
    bodies = _new_file_bodies(diff_text)
    if not bodies:
        return False
    root = os.path.abspath(work)
    for path, content in bodies:
        if not path or path == "/dev/null":
            continue
        full = os.path.abspath(os.path.join(work, path))
        if full != root and not full.startswith(root + os.sep):
            raise SandboxError("Refusing to write a path outside the checkout.")
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)
    return True


def files_after_diff(clone_url, sha, token, diff_text):
    """Apply a diff in a throwaway checkout and return the changed files."""
    _accepted_clone_url(clone_url)
    work = tempfile.mkdtemp(prefix="agentic-ci-")
    try:
        checkout(clone_url, sha, token, work)
        _apply_diff(work, diff_text, token)
        changes = _read_changes(work)
        if not changes:
            raise SandboxError("The diff did not change any files.")
        return changes
    finally:
        shutil.rmtree(work, ignore_errors=True)


class SandboxSession:
    """One checkout. The agent applies diffs and runs allowlisted commands, then the tree is deleted."""

    def __init__(self, clone_url, sha, token, runner=None, timeout=60):
        self.clone_url = clone_url
        self.sha = sha
        self.token = token
        self.runner = runner or run_in_docker
        self.timeout = timeout
        self.work = None
        self.runs = 0
        self.deps_note = ""

    def open(self):
        _accepted_clone_url(self.clone_url)
        if self.runner is run_in_docker:
            _ensure_sandbox_image()
        self.work = tempfile.mkdtemp(prefix="agentic-ci-")
        checkout(self.clone_url, self.sha, self.token, self.work)
        if self.runner is run_in_docker:
            self.deps_note = install_project_deps(self.work)

    def close(self):
        if self.work:
            shutil.rmtree(self.work, ignore_errors=True)
            self.work = None

    def reset(self):
        if not self.work:
            raise SandboxError("The sandbox session is closed.")
        _reset_work(self.work)

    def apply_diff(self, diff_text):
        """Apply a patch on the current tree. The worktree is not reset.

        A full ``--- /dev/null`` file that already exists is overwritten.
        """
        if not self.work:
            raise SandboxError("The sandbox session is closed.")
        try:
            _apply_diff(self.work, diff_text, self.token)
        except SandboxError:
            if _materialize_new_files(self.work, diff_text):
                return
            raise

    def run(self, argv):
        if not self.work:
            raise SandboxError("The sandbox session is closed.")
        if not _command_allowed(argv):
            raise SandboxError("Refusing to run a command outside the allowlist.")
        self.runs += 1
        if self.runs > _MAX_COMMANDS:
            raise SandboxError("The sandbox allows at most {0} commands.".format(_MAX_COMMANDS))
        inside = self.runner is run_in_docker
        argv = _bind_venv(list(argv), self.work, inside)
        return self.runner(list(argv), self.work, timeout=self.timeout)

    def changes(self):
        if not self.work:
            return []
        return _read_changes(self.work)

    def diff_text(self):
        if not self.work:
            return ""
        return _cached_diff(self.work)

    def write_file(self, path, content):
        """Create or overwrite one text file inside the checkout."""
        if not self.work:
            raise SandboxError("The sandbox session is closed.")
        relative = _safe_work_path(path)
        root = os.path.abspath(self.work)
        full = os.path.abspath(os.path.join(root, *relative.split("/")))
        if full != root and not full.startswith(root + os.sep):
            raise SandboxError("Refusing to write a path outside the checkout.")
        text = "" if content is None else str(content)
        if len(text) > _MAX_WRITE:
            raise SandboxError(
                "Refusing to write a file larger than {0} characters.".format(_MAX_WRITE)
            )
        if text and not text.endswith("\n"):
            text += "\n"
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(text)

    def install_deps(self, path="requirements.txt"):
        """Install from a requirements file. Network is on only inside that pip call."""
        if not self.work:
            raise SandboxError("The sandbox session is closed.")
        return install_requirements(self.work, path)
