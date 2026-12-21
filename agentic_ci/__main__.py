"""CLI: python -m agentic_ci --repo owner/name --pr 12"""

import argparse
import os
import sys

from agentic_ci.github import GitHubError
from agentic_ci.llm import DEFAULT_MODEL, LLMError
from agentic_ci.pipeline import run
from agentic_ci.sandbox import SandboxError


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read a GitHub pull request. When checks fail, re-run the command and comment the result."
    )
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the comment instead of posting it",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--llm",
        dest="use_llm",
        action="store_true",
        default=None,
        help="Draft the comment with Groq's free plan (needs GROQ_API_KEY)",
    )
    mode.add_argument(
        "--no-llm",
        dest="use_llm",
        action="store_false",
        help="Post a summary built only from the pull request",
    )
    parser.add_argument(
        "--no-execute",
        action="store_true",
        help="Do not re-run failed commands in the sandbox container",
    )
    parser.add_argument(
        "--no-pr",
        action="store_true",
        help="Do not open a new pull request when a fix passes in the sandbox",
    )
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    args = parser.parse_args(argv)

    try:
        result = run(
            args.repo,
            args.pr,
            token=os.environ.get("GITHUB_TOKEN") or None,
            llm_token=os.environ.get("GROQ_API_KEY") or None,
            model=args.model,
            use_llm=args.use_llm,
            dry_run=args.dry_run,
            chat_url=os.environ.get("LLM_BASE_URL") or None,
            execute=not args.no_execute,
            open_pr=not args.no_pr,
        )
    except (GitHubError, LLMError, SandboxError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if result["dry_run"]:
        print(result["body"])
        sys.stdout.flush()
        note = "(dry run, source={0}, nothing posted)".format(result["source"])
        if result.get("reproduced"):
            note += "; failed commands were re-run in a temporary container"
        print("\n" + note, file=sys.stderr)
    else:
        print("Posted {0} comment: {1}".format(result["source"], result["url"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
