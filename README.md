# agentic-ci

Fourth slice of the self-healing pipeline: **when a pull request's checks fail, re-run the failed command and report whether it still fails.**

Nothing merges, and there is no `skill.md` yet. The comment still quotes the failed job log. It then checks that commit out in a temporary directory, re-runs the failed command in an ephemeral container, and records the exit code. Exit 0 means that command passed in the sandbox. Any other exit means the failure reproduced and the code is not correct. The container and the temporary directory are deleted. When a verified diff passes in the sandbox, a **new** pull request is opened onto the original branch. The original branch is not updated directly. Nothing is merged. Pass `--no-pr` to keep the comment only.

Only `ruff`, `pytest`, and `python -m pytest|unittest|compileall|ruff` are executed. Other log lines are ignored. When `ruff check` or `ruff format --check` fails, the tool runs the writing form (`ruff check --fix`, `ruff format`) in that temporary checkout. If that clears the failure, the diff is included in the comment. If it does not, the model is asked for one ```diff```, that diff is applied in a fresh checkout, and the command is run again. A diff is reported as the fix only when the second run passes. That diff is then opened as a new pull request. Nothing is merged. `git` must be installed on the host. The failed command runs in a throwaway container (`agentic-ci-sandbox:local`), as your user id, not on the host. The container has no network, a read-only root filesystem, dropped capabilities, and no host Docker socket. It is deleted when the command finishes. Build it once from the repo root: `docker build -t agentic-ci-sandbox:local sandbox`. If Docker or that image is missing, the tool stops and says so. It does not run the command on the host instead. Checkout still downloads that commit through the GitHub API with the same token, into a temporary directory on the host, and does not use git's stored login. The token needs **Contents: Read** to check the commit out, and **Contents: Write** plus **Pull requests: Write** to open the fix PR. The token is not passed into the container. The tool talks to your local Docker daemon from the host process. It does not mount the Docker socket into the sandbox. The model is [Groq's free plan](https://console.groq.com/settings/billing/plans). That plan is $0. It does not ask for a card or prepaid credits. It is rate limited (for `openai/gpt-oss-20b`, on the order of 100 requests a day and 8,000 tokens a minute).

A fine-grained token that can post comments still needs **Checks: Read** and **Commit statuses: Read**, or the comment will say the checks could not be read. Quoting the job log also needs **Actions: Read**. Public repositories can be read with no token when you pass `--dry-run`.

## Run

```bash
export GITHUB_TOKEN=github_pat_...   # required only when posting
export GROQ_API_KEY=gsk_...          # optional; turns on the model

# Build the sandbox once. Commands are not run on the host.
docker build -t agentic-ci-sandbox:local sandbox

# Re-run the failed command in the sandbox and print the verdict. Nothing is posted.
python3 -m agentic_ci --repo owner/name --pr 12 --dry-run --no-llm

# Same reproduction, then post the comment.
python3 -m agentic_ci --repo owner/name --pr 12 --no-llm

# Re-run first, then let the model explain that verdict.
python3 -m agentic_ci --repo owner/name --pr 12 --llm

# Skip the sandbox re-run.
python3 -m agentic_ci --repo owner/name --pr 12 --dry-run --no-llm --no-execute

# Comment on the original PR, but do not open a fix PR.
python3 -m agentic_ci --repo owner/name --pr 12 --no-pr
```

Create the Groq key at [console.groq.com/keys](https://console.groq.com/keys) while the account is on the Free plan. If `GROQ_API_KEY` is set and you pass neither flag, the model writes the comment. If it is unset, the plain summary is used.

The default model is `openai/gpt-oss-20b`. Override it with `--model` or `LLM_MODEL`. When you have a paid provider, set `LLM_BASE_URL` to that provider's chat-completions URL and put its key in `GROQ_API_KEY`.

## Tests

```bash
python3 -m unittest discover -s tests
```
