import json
import unittest
from unittest import mock

from agentic_ci.github import GitHubError
from agentic_ci.pipeline import (
    _append_verification,
    _reported_lines,
    extract_diff,
    extract_failure_excerpt,
    failing_checks,
    load_failures,
    log_findings,
    model_comment,
    parse_repo,
    plain_comment,
    propose_fix_pr,
    run,
    summarize_files,
)


PULL = {
    "title": "Fix the login timeout",
    "body": "Retries once when the session call fails.",
    "user": {"login": "ada"},
    "html_url": "https://github.com/acme/app/pull/7",
    "head": {
        "sha": "abc123",
        "ref": "fix-login",
        "repo": {"full_name": "acme/app"},
    },
}
FAILED = [
    {
        "name": "test",
        "conclusion": "failure",
        "detail": "ValueError: naive datetime",
        "url": "https://github.com/acme/app/runs/1",
        "annotations": [
            {"path": "auth.py", "line": 12, "message": "ValueError: naive datetime"}
        ],
    }
]
FILES = [
    {
        "filename": "auth.py",
        "status": "modified",
        "additions": 4,
        "deletions": 1,
        "patch": "@@ -1 +1 @@\n-timeout = 1\n+timeout = 5",
    }
]
RUFF_LOG = "\n".join(
    [
        "##[group]Run actions/checkout@v4",
        "Syncing repository",
        "##[endgroup]",
        "##[group]Run actions/setup-python@v5",
        "Setting up python",
        "##[endgroup]",
        "##[group]Run pip install ruff",
        "Successfully installed ruff",
        "##[endgroup]",
        "##[group]Run ruff check .",
        "ruff check .",
        "src/ingest.py:1:1: I001 [*] Import block is un-sorted or un-formatted",
        "Found 1 error.",
        "##[error]Process completed with exit code 1.",
        "##[endgroup]",
        "##[group]Run ruff format --check .",
        "Would reformat: src/chunk.py",
        "Would reformat: src/config.py",
        "Would reformat: src/ingest.py",
        "3 files would be reformatted",
        "##[error]Process completed with exit code 1.",
        "##[endgroup]",
    ]
)


class ParseRepoTest(unittest.TestCase):
    def test_owner_and_name(self):
        self.assertEqual(parse_repo("acme/app"), ("acme", "app"))

    def test_rejects_a_bare_name(self):
        with self.assertRaises(ValueError):
            parse_repo("app")


class SummarizeTest(unittest.TestCase):
    def test_keeps_a_short_patch(self):
        summarized = summarize_files(FILES)
        self.assertEqual(summarized[0]["filename"], "auth.py")
        self.assertIn("timeout = 5", summarized[0]["patch"])

    def test_drops_patches_after_the_budget(self):
        huge = [
            {
                "filename": "a.py",
                "status": "modified",
                "additions": 1,
                "deletions": 0,
                "patch": "x" * 7000,
            },
            {
                "filename": "b.py",
                "status": "added",
                "additions": 1,
                "deletions": 0,
                "patch": "should-not-appear",
            },
        ]
        summarized = summarize_files(huge)
        self.assertEqual(summarized[1]["patch"], "")


class FailingChecksTest(unittest.TestCase):
    def test_keeps_failures_and_skips_a_duplicate_status(self):
        runs = {
            "check_runs": [
                {
                    "name": "test",
                    "conclusion": "failure",
                    "html_url": "https://example/test",
                    "output": {"summary": "ValueError: naive datetime"},
                },
                {"name": "lint", "conclusion": "success", "output": {"summary": "ok"}},
            ]
        }
        status = {
            "statuses": [
                {
                    "context": "ci/build",
                    "state": "error",
                    "description": "Module not found",
                    "target_url": "https://example/build",
                },
                {"context": "test", "state": "failure", "description": "duplicate"},
            ]
        }
        rows = failing_checks(runs, status)
        self.assertEqual([row["name"] for row in rows], ["test", "ci/build"])
        self.assertIn("naive datetime", rows[0]["detail"])

    def test_both_endpoints_down_is_a_note(self):
        with mock.patch(
            "agentic_ci.pipeline.fetch_check_runs", side_effect=GitHubError(403, "no")
        ), mock.patch("agentic_ci.pipeline.fetch_status", side_effect=GitHubError(403, "no")):
            rows, note = load_failures("acme", "app", "abc123", "token")
        self.assertEqual(rows, [])
        self.assertIn("403", note)

    def test_status_is_used_when_check_runs_fail(self):
        status = {
            "statuses": [
                {"context": "ci/build", "state": "failure", "description": "boom", "target_url": ""}
            ]
        }
        with mock.patch(
            "agentic_ci.pipeline.fetch_check_runs", side_effect=GitHubError(403, "no")
        ), mock.patch("agentic_ci.pipeline.fetch_status", return_value=status):
            rows, note = load_failures("acme", "app", "abc123", "token")
        self.assertIsNone(note)
        self.assertEqual(rows[0]["name"], "ci/build")

    def test_annotations_are_attached_to_a_failed_check(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "test",
                    "conclusion": "failure",
                    "html_url": "https://example/test",
                    "output": {"summary": "failed", "text": "E   AssertionError: expected 5"},
                }
            ]
        }
        notes = [
            {
                "path": "auth.py",
                "start_line": 12,
                "annotation_level": "failure",
                "message": "AssertionError: expected 5",
            },
            {
                "path": "auth.py",
                "start_line": 1,
                "annotation_level": "notice",
                "message": "style nit",
            },
        ]
        with mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=notes) as fetch:
            rows, note = load_failures("acme", "app", "abc123", "token")
        fetch.assert_called_once_with("acme", "app", 99, "token")
        self.assertIsNone(note)
        self.assertEqual(rows[0]["annotations"], [
            {"path": "auth.py", "line": 12, "message": "AssertionError: expected 5"}
        ])
        self.assertIn("AssertionError", rows[0]["detail"])

    def test_annotation_lookup_failure_keeps_the_check(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "test",
                    "conclusion": "failure",
                    "html_url": "https://example/test",
                    "output": {"summary": "boom"},
                }
            ]
        }
        with mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch(
            "agentic_ci.pipeline.fetch_annotations", side_effect=GitHubError(403, "no")
        ):
            rows, note = load_failures("acme", "app", "abc123", "token")
        self.assertIsNone(note)
        self.assertEqual(rows[0]["name"], "test")
        self.assertEqual(rows[0]["annotations"], [])


class JobLogTest(unittest.TestCase):
    def test_excerpt_keeps_the_ruff_steps_and_drops_setup(self):
        excerpt = extract_failure_excerpt(RUFF_LOG)
        self.assertIn("src/ingest.py:1:1: I001", excerpt)
        self.assertIn("Would reformat: src/chunk.py", excerpt)
        self.assertIn("Would reformat: src/config.py", excerpt)
        self.assertNotIn("actions/checkout", excerpt)
        self.assertNotIn("setup-python", excerpt)
        findings = log_findings(excerpt)
        self.assertIn("src/ingest.py:1:1: I001 [*] Import block is un-sorted or un-formatted", findings)
        self.assertIn("Would reformat: src/config.py", findings)

    def test_findings_keep_the_source_line_under_the_arrow(self):
        log = "\n".join(
            [
                "F821 Undefined name `embeddings`",
                "--> src/embed.py:25:12",
                "|",
                "25 |     if len(embeddings) != len(chunks):",
                "|",
                "Found 1 error.",
            ]
        )
        findings = log_findings(log)
        self.assertIn("F821 Undefined name `embeddings`", findings)
        self.assertIn("25 |     if len(embeddings) != len(chunks):", findings)

    def test_findings_drop_runner_env_lines(self):
        log = "\n".join(
            [
                "Python2_ROOT_DIR: /opt/hostedtoolcache/Python/3.12.16/x64",
                "Python3_ROOT_DIR: /opt/hostedtoolcache/Python/3.12.16/x64",
                "LD_LIBRARY_PATH: /opt/hostedtoolcache/Python/3.12.16/x64/lib",
                "F821 Undefined name embeddings",
                "--> src/embed.py:25:12",
                "|",
                "25 |     if len(embeddings) != len(chunks):",
                "Found 1 error.",
            ]
        )
        findings = log_findings(log)
        joined = "\n".join(findings)
        self.assertNotIn("Python3_ROOT_DIR", joined)
        self.assertNotIn("LD_LIBRARY_PATH", joined)
        self.assertIn("F821 Undefined name embeddings", findings)
        self.assertIn("--> src/embed.py:25:12", findings)
        self.assertIn("25 |     if len(embeddings) != len(chunks):", findings)
        reported = "\n".join(
            _reported_lines([{"name": "Lint", "log": log}, {"name": "Lint", "log": log}])
        )
        self.assertEqual(reported.count("Reported by"), 1)

    def test_extract_diff_accepts_a_bare_hunk(self):
        comment = "\n".join(
            [
                "Reported by `Lint`:",
                "- --> src/embed.py:25:12",
                "- 25 |     if len(embeddings) != len(chunks):",
                "",
                "Replace embeddings with vectors.",
                "",
                "@@",
                "-    vectors = embed_texts(texts, model_name=model_name)",
                "-    if len(embeddings) != len(chunks):",
                "-        raise RuntimeError(\"embedding count does not match chunk count\")",
                "+    vectors = embed_texts(texts, model_name=model_name)",
                "+    if len(vectors) != len(chunks):",
                "+        raise RuntimeError(\"embedding count does not match chunk count\")",
                "     return vectors",
                "This change resolves the lint error.",
            ]
        )
        diff = extract_diff(comment)
        self.assertIsNotNone(diff)
        self.assertIn("--- a/src/embed.py", diff)
        self.assertIn("+++ b/src/embed.py", diff)
        self.assertIn("-    if len(embeddings) != len(chunks):", diff)
        self.assertIn("+    if len(vectors) != len(chunks):", diff)

    def test_job_log_is_attached_from_the_actions_url(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        with mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ) as fetch:
            rows, note = load_failures("acme", "app", "abc123", "token")
        fetch.assert_called_once_with("acme", "app", "42", "token")
        self.assertIsNone(note)
        self.assertIn("src/ingest.py:1:1: I001", rows[0]["log"])
        self.assertNotIn("actions/checkout", rows[0]["log"])

    def test_log_lookup_failure_is_reported_on_the_check(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        with mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", side_effect=GitHubError(403, "no")
        ):
            rows, note = load_failures("acme", "app", "abc123", "token")
        self.assertIsNone(note)
        self.assertEqual(rows[0]["log"], "")
        self.assertIn("403", rows[0]["log_note"])


class CommentTest(unittest.TestCase):
    def test_plain_comment_names_the_file(self):
        text = plain_comment(PULL, summarize_files(FILES))
        self.assertIn("Fix the login timeout", text)
        self.assertIn("@ada", text)
        self.assertIn("auth.py", text)
        self.assertIn("No model was called", text)
        self.assertIn("No failing checks", text)
        self.assertNotIn("Proposed fix", text)

    def test_plain_comment_names_a_failed_check(self):
        text = plain_comment(PULL, summarize_files(FILES), failures=FAILED)
        self.assertIn("`test`", text)
        self.assertIn("naive datetime", text)
        self.assertIn("auth.py:12", text)
        self.assertIn("https://github.com/acme/app/runs/1", text)
        self.assertIn("Not drafted", text)
        self.assertIn("Nothing in the repository was modified", text)

    def test_plain_comment_quotes_the_ruff_log(self):
        failed = dict(FAILED[0])
        failed["log"] = extract_failure_excerpt(RUFF_LOG)
        text = plain_comment(PULL, summarize_files(FILES), failures=[failed])
        self.assertIn("src/ingest.py:1:1: I001", text)
        self.assertIn("Would reformat: src/chunk.py", text)
        self.assertIn("Would reformat: src/config.py", text)
        self.assertIn("Would reformat: src/ingest.py", text)
        self.assertNotIn("actions/checkout", text)
        self.assertIn("files named in the job log", text)

    def test_model_comment_wraps_the_draft(self):
        with mock.patch("agentic_ci.pipeline.complete", return_value="Check the retry count.") as complete:
            text = model_comment(PULL, summarize_files(FILES), "hf-token", "demo-model")
        self.assertIn("Check the retry count.", text)
        self.assertIn("demo-model", text)
        messages = complete.call_args.args[1]
        self.assertIn("auth.py", messages[1]["content"])

    def test_model_comment_asks_for_a_diagnosis_when_a_check_failed(self):
        with mock.patch("agentic_ci.pipeline.complete", return_value="Pin the timezone.") as complete:
            text = model_comment(
                PULL, summarize_files(FILES), "hf-token", "demo-model", failures=FAILED
            )
        prompt = complete.call_args.args[1][1]["content"]
        self.assertIn("naive datetime", prompt)
        self.assertIn("auth.py:12", prompt)
        self.assertIn("source of truth", prompt)
        self.assertNotIn("No code change proposed", prompt)
        self.assertIn("The original branch was not updated", text)

    def test_model_comment_quotes_the_log_even_when_the_draft_is_wrong(self):
        failed = dict(FAILED[0], name="lint", log=extract_failure_excerpt(RUFF_LOG))
        with mock.patch(
            "agentic_ci.pipeline.complete", return_value="The workflow file is the problem."
        ) as complete:
            text = model_comment(
                PULL, summarize_files(FILES), "hf-token", "demo-model", failures=[failed]
            )
        prompt = complete.call_args.args[1][1]["content"]
        self.assertIn("src/ingest.py:1:1: I001", prompt)
        self.assertIn("Would reformat: src/config.py", prompt)
        self.assertIn("do not blame a workflow file", prompt.lower())
        self.assertIn("Reported by `lint`:", text)
        self.assertIn("src/ingest.py:1:1: I001", text)
        self.assertIn("Would reformat: src/chunk.py", text)
        self.assertLess(text.index("src/ingest.py:1:1: I001"), text.index("workflow file is the problem"))


def _quiet_checks():
    return (
        mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value={"check_runs": []}),
        mock.patch("agentic_ci.pipeline.fetch_status", return_value={"statuses": []}),
    )


class RunTest(unittest.TestCase):
    def test_dry_run_without_a_token_does_not_post(self):
        checks, status = _quiet_checks()
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), checks, status, mock.patch("agentic_ci.pipeline.post_comment") as post:
            result = run("acme/app", 7, token=None, use_llm=False, dry_run=True)
        post.assert_not_called()
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["source"], "plain")
        self.assertIn("auth.py", result["body"])
        self.assertIn("No failing checks", result["body"])

    def test_dry_run_includes_a_failed_check(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "test",
                    "conclusion": "failure",
                    "html_url": "https://example/test",
                    "output": {"summary": "ValueError: naive datetime"},
                }
            ]
        }
        notes = [
            {
                "path": "dates.py",
                "start_line": 4,
                "annotation_level": "failure",
                "message": "ValueError: naive datetime",
            }
        ]
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=notes):
            result = run("acme/app", 7, token=None, use_llm=False, dry_run=True)
        self.assertIn("`test`", result["body"])
        self.assertIn("dates.py:4", result["body"])
        self.assertIn("Not drafted", result["body"])
        self.assertIn("Nothing was executed", result["body"])

    def test_ruff_commands_are_re_run_and_the_verdict_is_quoted(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        reproduced = [
            {
                "argv": ["ruff", "check", "."],
                "returncode": 1,
                "output": "src/ingest.py:1:1: I001 Import block is un-sorted",
                "note": "",
            },
            {
                "argv": ["ruff", "format", "--check", "."],
                "returncode": 1,
                "output": "Would reformat: src/chunk.py\nWould reformat: src/config.py",
                "note": "",
            },
        ]
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ), mock.patch("agentic_ci.pipeline.reproduce", return_value=reproduced) as repro:
            result = run("acme/app", 7, token=None, use_llm=False, dry_run=True)
        commands = repro.call_args.args[3]
        self.assertEqual(commands[0], ["ruff", "check", "."])
        self.assertEqual(commands[1], ["ruff", "format", "--check", "."])
        self.assertEqual(repro.call_args.args[0], "https://github.com/acme/app.git")
        self.assertIn("`ruff check .` failed, exit 1", result["body"])
        self.assertIn("src/ingest.py:1:1: I001", result["body"])
        self.assertIn("`ruff format --check .` failed, exit 1", result["body"])
        self.assertIn("Would reformat: src/config.py", result["body"])
        self.assertIn("The repository was not modified.", result["body"])
        self.assertTrue(result["reproduced"])

    def test_a_model_diff_is_applied_and_checked_again(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        reproduced = [
            {
                "argv": ["ruff", "check", "."],
                "returncode": 1,
                "output": "F821 Undefined name `embeddings`",
                "note": "",
                "snippets": [
                    {
                        "path": "src/embed.py",
                        "line": 25,
                        "body": "25|    if len(embeddings) != len(chunks):",
                    }
                ],
                "diff": "",
                "after": None,
            }
        ]
        draft = "\n".join(
            [
                "Use the name that was assigned.",
                "",
                "@@",
                "-    if len(embeddings) != len(chunks):",
                "+    if len(vectors) != len(chunks):",
            ]
        )
        verdict = {
            "applied": True,
            "note": "",
            "results": [
                {"argv": ["ruff", "check", "."], "returncode": 0, "output": "", "note": ""}
            ],
        }
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ), mock.patch("agentic_ci.pipeline.reproduce", return_value=reproduced), mock.patch(
            "agentic_ci.pipeline.complete", return_value=draft
        ), mock.patch("agentic_ci.pipeline.verify_diff", return_value=verdict) as verify:
            result = run("acme/app", 7, token="gh", llm_token="gsk", dry_run=True)
        verify.assert_called_once()
        applied = verify.call_args.args[4]
        self.assertIn("--- a/src/embed.py", applied)
        self.assertIn("+    if len(vectors) != len(chunks):", applied)
        self.assertIn("`ruff check .` passed after the diff.", result["body"])
        self.assertIn("It was not pushed.", result["body"])
        self.assertIn("Would open a pull request into `fix-login`", result["body"])
        self.assertIn("Nothing was opened (dry run).", result["body"])

    def test_a_passing_mechanical_diff_would_open_a_pr(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        reproduced = [
            {
                "argv": ["ruff", "check", "."],
                "returncode": 1,
                "output": "src/ingest.py:1:1: I001",
                "note": "",
                "diff": "--- a/src/ingest.py\n+++ b/src/ingest.py\n@@ -1 +1 @@\n-import b\n+import a\n",
                "after": 0,
                "snippets": [],
            }
        ]
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ), mock.patch("agentic_ci.pipeline.reproduce", return_value=reproduced), mock.patch(
            "agentic_ci.pipeline.propose_fix_pr"
        ) as propose:
            result = run("acme/app", 7, token=None, use_llm=False, dry_run=True)
        propose.assert_not_called()
        self.assertIn("Would open a pull request into `fix-login`", result["body"])

    def test_a_verified_diff_opens_a_new_pr(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        reproduced = [
            {
                "argv": ["ruff", "check", "."],
                "returncode": 1,
                "output": "F821 Undefined name `embeddings`",
                "note": "",
                "snippets": [
                    {
                        "path": "src/embed.py",
                        "line": 25,
                        "body": "25|    if len(embeddings) != len(chunks):",
                    }
                ],
                "diff": "",
                "after": None,
            }
        ]
        draft = "\n".join(
            [
                "Use the name that was assigned.",
                "",
                "```diff",
                "--- a/src/embed.py",
                "+++ b/src/embed.py",
                "@@ -25 +25 @@",
                "-    if len(embeddings) != len(chunks):",
                "+    if len(vectors) != len(chunks):",
                "```",
            ]
        )
        verdict = {
            "applied": True,
            "note": "",
            "results": [
                {"argv": ["ruff", "check", "."], "returncode": 0, "output": "", "note": ""}
            ],
        }
        opened = {
            "url": "https://github.com/acme/app/pull/8",
            "number": 8,
            "note": "",
        }
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ), mock.patch("agentic_ci.pipeline.reproduce", return_value=reproduced), mock.patch(
            "agentic_ci.pipeline.complete", return_value=draft
        ), mock.patch("agentic_ci.pipeline.verify_diff", return_value=verdict), mock.patch(
            "agentic_ci.pipeline.propose_fix_pr", return_value=opened
        ) as propose, mock.patch(
            "agentic_ci.pipeline.post_comment",
            return_value={"html_url": "https://github.com/acme/app/pull/7#issuecomment-1"},
        ) as post:
            result = run("acme/app", 7, token="gh", llm_token="gsk", dry_run=False)
        propose.assert_called_once()
        self.assertEqual(propose.call_args.args[0], "acme")
        self.assertIn("if len(vectors)", propose.call_args.args[5])
        post.assert_called_once()
        self.assertIn("https://github.com/acme/app/pull/8", result["body"])
        self.assertIn("Merge it by hand", result["body"])
        self.assertIn("Nothing was merged", result["body"])

    def test_no_pr_skips_opening(self):
        runs = {
            "check_runs": [
                {
                    "id": 99,
                    "name": "lint",
                    "conclusion": "failure",
                    "details_url": "https://github.com/acme/app/actions/runs/5/job/42",
                    "html_url": "https://example/lint",
                    "output": {"summary": "Process completed with exit code 1."},
                }
            ]
        }
        reproduced = [
            {
                "argv": ["ruff", "check", "."],
                "returncode": 1,
                "output": "src/ingest.py:1:1: I001",
                "note": "",
                "diff": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a\n+b\n",
                "after": 0,
                "snippets": [],
            }
        ]
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), mock.patch("agentic_ci.pipeline.fetch_check_runs", return_value=runs), mock.patch(
            "agentic_ci.pipeline.fetch_status", return_value={"statuses": []}
        ), mock.patch("agentic_ci.pipeline.fetch_annotations", return_value=[]), mock.patch(
            "agentic_ci.pipeline.fetch_job_log", return_value=RUFF_LOG
        ), mock.patch("agentic_ci.pipeline.reproduce", return_value=reproduced), mock.patch(
            "agentic_ci.pipeline.propose_fix_pr"
        ) as propose:
            result = run("acme/app", 7, token="gh", use_llm=False, dry_run=True, open_pr=False)
        propose.assert_not_called()
        self.assertNotIn("Fix PR:", result["body"])

    def test_a_fork_head_does_not_open_a_pr(self):
        fork = {
            "title": "Fix the login timeout",
            "body": "",
            "user": {"login": "ada"},
            "html_url": "https://github.com/acme/app/pull/7",
            "head": {
                "sha": "abc123",
                "ref": "fix-login",
                "repo": {"full_name": "other/app"},
            },
        }
        with mock.patch("agentic_ci.pipeline.files_after_diff") as materialize:
            proposal = propose_fix_pr(
                "acme", "app", "gh", fork, 7, "--- a/a.py\n+++ b/a.py\n", "abc123"
            )
        materialize.assert_not_called()
        self.assertIsNone(proposal["url"])
        self.assertIn("fork", proposal["note"])

    def test_a_missing_write_token_is_reported(self):
        with mock.patch(
            "agentic_ci.pipeline.files_after_diff",
            return_value=[{"path": "a.py", "content": "x = 1\n", "deleted": False}],
        ), mock.patch(
            "agentic_ci.pipeline.create_fix_pr",
            side_effect=GitHubError(403, '{"message":"Resource not accessible by personal access token"}'),
        ):
            proposal = propose_fix_pr(
                "acme", "app", "gh", PULL, 7, "--- a/a.py\n+++ b/a.py\n", "abc123"
            )
        self.assertIsNone(proposal["url"])
        self.assertIn("Contents: Write", proposal["note"])

    def test_a_sandbox_stop_is_not_called_a_passing_fix(self):
        missing = _append_verification(
            "comment",
            {"applied": True, "note": "Docker is not available", "results": []},
        )
        self.assertIn("Docker is not available", missing)
        self.assertNotIn("clears the failed command", missing)
        timed_out = _append_verification(
            "comment",
            {
                "applied": True,
                "note": "",
                "results": [
                    {"argv": ["ruff", "check", "."], "returncode": None, "note": "timed out"}
                ],
            },
        )
        self.assertIn("did not finish", timed_out)
        self.assertIn("timed out", timed_out)
        self.assertNotIn("clears the failed command", timed_out)

    def test_post_requires_a_github_token(self):
        checks, status = _quiet_checks()
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), checks, status:
            with self.assertRaises(ValueError):
                run("acme/app", 7, token=None, use_llm=False, dry_run=False)

    def test_llm_is_used_when_a_groq_token_is_set(self):
        posted = {"html_url": "https://github.com/acme/app/pull/7#issuecomment-1"}
        checks, status = _quiet_checks()
        with mock.patch("agentic_ci.pipeline.fetch_pull", return_value=PULL), mock.patch(
            "agentic_ci.pipeline.fetch_files", return_value=FILES
        ), checks, status, mock.patch(
            "agentic_ci.pipeline.complete", return_value="Look at the timeout."
        ) as complete, mock.patch("agentic_ci.pipeline.post_comment", return_value=posted) as post:
            result = run("acme/app", 7, token="gh", llm_token="gsk")
        complete.assert_called_once()
        body = post.call_args.args[4]
        self.assertIn("Look at the timeout.", body)
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["url"], posted["html_url"])

    def test_llm_flag_without_a_token_fails_before_any_request(self):
        with mock.patch("agentic_ci.pipeline.fetch_pull") as fetch:
            with self.assertRaises(ValueError):
                run("acme/app", 7, token="gh", llm_token=None, use_llm=True)
        fetch.assert_not_called()


class JobLogDownloadTest(unittest.TestCase):
    def test_zip_text_includes_the_step_file(self):
        import io
        import zipfile

        from agentic_ci.github import text_from_log_zip

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("4_Run ruff check.txt", "src/ingest.py:1:1: I001 unsorted\n")
        text = text_from_log_zip(buf.getvalue())
        self.assertIn("src/ingest.py:1:1: I001 unsorted", text)
        self.assertIn("4_Run ruff check.txt", text)

    def test_redirect_is_downloaded_without_the_token(self):
        import io
        import zipfile

        from agentic_ci.github import fetch_job_log

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("4_Run ruff check.txt", "src/ingest.py:1:1: I001 unsorted\n")
        blob = buf.getvalue()

        class Response:
            def __init__(self, status, headers, body):
                self.status = status
                self.headers = headers
                self._body = body

            def read(self):
                return self._body

            def getcode(self):
                return self.status

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        seen = {}

        class Opener:
            def open(self, request, timeout=60):
                seen["first"] = request.get_header("Authorization")
                return Response(302, {"Location": "https://logs.example/blob"}, b"")

        def urlopen(request, timeout=60):
            seen["second_auth"] = request.get_header("Authorization")
            seen["second_url"] = request.full_url
            return Response(200, {}, blob)

        with mock.patch(
            "agentic_ci.github.urllib.request.build_opener", return_value=Opener()
        ), mock.patch("agentic_ci.github.urllib.request.urlopen", urlopen):
            text = fetch_job_log("acme", "app", "42", "secret-token")
        self.assertIn("src/ingest.py:1:1: I001 unsorted", text)
        self.assertIn("secret-token", seen["first"])
        self.assertIsNone(seen["second_auth"])
        self.assertEqual(seen["second_url"], "https://logs.example/blob")


class GitHubRequestTest(unittest.TestCase):
    def test_create_fix_pr_builds_a_commit_and_opens_a_pull(self):
        from agentic_ci.github import create_fix_pr

        calls = []

        def fake_request(method, path, token, payload=None):
            calls.append((method, path, payload))
            if method == "GET" and "/git/commits/" in path:
                return {"sha": "abc123", "tree": {"sha": "tree0"}}
            if path.endswith("/git/blobs"):
                return {"sha": "blob1"}
            if path.endswith("/git/trees"):
                return {"sha": "tree1"}
            if path.endswith("/git/commits"):
                return {"sha": "commit1"}
            if path.endswith("/git/refs"):
                return {"ref": payload["ref"]}
            if path.endswith("/pulls"):
                return {"html_url": "https://github.com/acme/app/pull/8", "number": 8}
            return {}

        with mock.patch("agentic_ci.github._request", side_effect=fake_request):
            opened = create_fix_pr(
                "acme",
                "app",
                "tok",
                "abc123def",
                "fix-login",
                [{"path": "src/embed.py", "content": "x = 1\n", "deleted": False}],
                7,
                "--- a/src/embed.py\n+++ b/src/embed.py\n",
            )
        self.assertEqual(opened["number"], 8)
        self.assertEqual([item[0] for item in calls], ["GET", "POST", "POST", "POST", "POST", "POST"])
        ref_payload = calls[4][2]
        self.assertTrue(ref_payload["ref"].startswith("refs/heads/agentic-ci/pr-7-"))
        self.assertEqual(ref_payload["sha"], "commit1")
        pull_payload = calls[5][2]
        self.assertEqual(pull_payload["base"], "fix-login")
        self.assertTrue(pull_payload["head"].startswith("agentic-ci/pr-7-"))
        self.assertIn("Nothing was merged", pull_payload["body"])
        self.assertNotIn("tok", json.dumps(pull_payload))

    def test_error_includes_status(self):
        import io
        import urllib.error

        from agentic_ci.github import GitHubError, fetch_pull

        payload = json.dumps({"message": "Not Found"}).encode("utf-8")
        error = urllib.error.HTTPError(
            url="https://api.github.com/repos/acme/app/pulls/1",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=io.BytesIO(payload),
        )
        with mock.patch("agentic_ci.github.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(GitHubError) as caught:
                fetch_pull("acme", "app", 1, None)
        self.assertEqual(caught.exception.status, 404)


class LLMRequestTest(unittest.TestCase):
    def test_free_plan_request_keeps_reasoning_short(self):
        from agentic_ci.llm import complete

        class Response:
            def read(self):
                return json.dumps(
                    {"choices": [{"message": {"content": "Check the timeout."}}]}
                ).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch("agentic_ci.llm.urllib.request.urlopen", return_value=Response()) as opened:
            text = complete("key", [{"role": "user", "content": "hi"}])
        self.assertEqual(text, "Check the timeout.")
        sent = json.loads(opened.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(sent["model"], "openai/gpt-oss-20b")
        self.assertEqual(sent["reasoning_effort"], "low")
        request = opened.call_args.args[0]
        self.assertIn("api.groq.com", request.full_url)
        self.assertEqual(request.get_header("User-agent"), "agentic-ci/0.1.0")


if __name__ == "__main__":
    unittest.main()
