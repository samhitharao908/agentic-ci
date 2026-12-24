"""CLI: python -m agentic_ci --repo owner/name --pr 12"""

import argparse
import os
import sys

from agentic_ci.github import GitHubError
from agentic_ci.llm import DEFAULT_MODEL, LLMError, resolve_llm
from agentic_ci.pipeline import run
from agentic_ci.sandbox import SandboxError


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Gated agentic CI harness. "
            "heal: re-run a failed check and propose a verified fix. "
            "verify: read the pull request, generate tests for the changed files, and propose a PR with a production fix only if those tests fail."
        )
    )
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    parser.add_argument(
        "--use-case",
        choices=["heal", "verify"],
        default="heal",
        help="heal (default) repairs a failed check. verify generates its own tests for the changed files and proposes a production fix if they fail.",
    )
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
        help="Draft the comment with a model (needs GEMINI_API_KEY, GROQ_API_KEY, HF_TOKEN, or LLM_API_KEY)",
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
    llm_token, model, chat_url = resolve_llm(
        os.environ, model=args.model, url=os.environ.get("LLM_BASE_URL")
    )

    try:
        result = run(
            args.repo,
            args.pr,
            token=os.environ.get("GITHUB_TOKEN") or None,
            llm_token=llm_token,
            model=model,
            use_llm=args.use_llm,
            dry_run=args.dry_run,
            chat_url=chat_url,
            execute=not args.no_execute,
            open_pr=not args.no_pr,
            use_case=args.use_case,
        )
    except (GitHubError, LLMError, SandboxError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if result["dry_run"]:
        print(result["body"])
        sys.stdout.flush()
        note = "(dry run, use_case={0}, source={1}, nothing posted)".format(
            result.get("use_case") or "heal", result["source"]
        )
        if result.get("reproduced") and result.get("use_case") == "verify":
            note += "; the agent's own tests were run in a temporary container"
        elif result.get("reproduced"):
            note += "; failed commands were re-run in a temporary container"
        print("\n" + note, file=sys.stderr)
    else:
        print("Posted {0} comment: {1}".format(result["source"], result["url"]))
    _print_tools(result)
    return 0


def _print_tools(result):
    tools = result.get("tools") or []
    if tools:
        print("Tools: {0}".format(" → ".join(tools)), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
