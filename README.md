# agentic-ci

A **gated agentic CI harness** with two use cases. It is not an unsolicited review bot: it only proposes a change after that change has been run in the sandbox, and nothing is merged.

| `--use-case` | What it does |
|---|---|
| `heal` (default) | When checks fail, re-run the failed command in Docker. If a verified fix passes, open a new PR. |
| `verify` | The model drives a sandbox session itself: `apply_patch` / ```diff of tests first, then `run` / ```run (`python3 -m pytest -q`, `ruff`, …). On session open the harness pip-installs **allowlisted** wheels (`numpy`, `faiss-cpu`, plus matching names from `requirements.txt`; not torch or sentence-transformers) into a venv and puts that venv on `PYTHONPATH`. The agent cannot run pip. Pytest still has no network. If pytest exits 2, the agent repairs tests (stub `sentence_transformers`/`torch`/`openai` only — not numpy/faiss). If pytest exits 1, it must not weaken assertions; it applies a minimal production fix and re-runs pytest. A PR opens only if a command exits 0 (`purpose=tests` when the diff is tests-only, `purpose=fix` when production files changed). Nothing is merged. |

Nothing merges, and there is no `skill.md` yet. The comment still quotes the failed job log. It then checks that commit out in a temporary directory, re-runs the failed command in an ephemeral container, and records the exit code. Exit 0 means that command passed in the sandbox. Any other exit means the failure reproduced and the code is not correct. The container and the temporary directory are deleted. When a verified diff passes in the sandbox, a **new** pull request is opened onto the original branch. The original branch is not updated directly. Nothing is merged. Pass `--no-pr` to keep the comment only.

Only `ruff`, `pytest`, and `python -m pytest|unittest|compileall|ruff` are executed. Other log lines are ignored. When `ruff check` or `ruff format --check` fails, the tool runs the writing form (`ruff check --fix`, `ruff format`) in that temporary checkout. If that clears the failure, the diff is included in the comment. If it does not, the model is asked for one ```diff```, that diff is applied in a fresh checkout, and the command is run again. A diff is reported as the fix only when the second run passes. That diff is then opened as a new pull request. Nothing is merged. `git` must be installed on the host. The failed command runs in a throwaway container (`agentic-ci-sandbox:local`), as your user id, not on the host. The container has no network, a read-only root filesystem, dropped capabilities, and no host Docker socket. It is deleted when the command finishes. Build it once from the repo root: `docker build -t agentic-ci-sandbox:local sandbox`. If Docker or that image is missing, the tool stops and says so. It does not run the command on the host instead. Checkout still downloads that commit through the GitHub API with the same token, into a temporary directory on the host, and does not use git's stored login. The token needs **Contents: Read** to check the commit out, and **Contents: Write** plus **Pull requests: Write** to open the fix PR. The token is not passed into the container. The tool talks to your local Docker daemon from the host process. It does not mount the Docker socket into the sandbox. The model is [Groq's free plan](https://console.groq.com/settings/billing/plans). That plan is $0. It does not ask for a card or prepaid credits. It is rate limited (for `openai/gpt-oss-20b`, on the order of 100 requests a day and 8,000 tokens a minute).

A fine-grained token that can post comments still needs **Checks: Read** and **Commit statuses: Read**, or the comment will say the checks could not be read. Quoting the job log also needs **Actions: Read**. Public repositories can be read with no token when you pass `--dry-run`.

## Run

```bash
export GITHUB_TOKEN=github_pat_...   # required only when posting
export GROQ_API_KEY=gsk_...          # optional; turns on the model
# or: export GEMINI_API_KEY=...       # Google AI Studio (Flash-Lite by default)
# or: export HF_TOKEN=hf_...          # Hugging Face Inference Providers
# or: export LLM_API_KEY=sk-or-...    # any OpenAI-compatible host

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

# Generate tests, run pytest, and if they fail, a production fix. Print the verdict.
python3 -m agentic_ci --repo owner/name --pr 12 --use-case verify --dry-run --llm
```

A model key in `GEMINI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`, or `LLM_API_KEY` turns the model on (or pass `--llm`). If none is set, the plain summary is used.

`GEMINI_API_KEY` (from [aistudio.google.com](https://aistudio.google.com/)) uses Google's OpenAI-compatible endpoint and defaults to `gemini-3.5-flash-lite` (more generous free-tier rate limits). Stronger Flash models are tighter:

```bash
export GEMINI_API_KEY=...
python3 -m agentic_ci --repo owner/name --pr 12 --use-case verify --dry-run --llm
# or: --model gemini-3.8-flash
```

Free-tier Gemini prompts can be used to improve Google's products. Do not send secrets.

The Groq default model is `openai/gpt-oss-20b`. Override any provider with `--model` or `LLM_MODEL`. Point `LLM_BASE_URL` at any OpenAI-compatible chat-completions URL.

Hugging Face Inference Providers (`https://router.huggingface.co/v1/chat/completions`) uses `HF_TOKEN` with **Make calls to Inference Providers**. A free Hub account has **no** included inference credits; you buy credits or use PRO.

OpenRouter `:free` models are a no-credit hosted option (50 requests/day):

```bash
export LLM_BASE_URL=https://openrouter.ai/api/v1/chat/completions
export LLM_API_KEY=sk-or-...
python3 -m agentic_ci --repo owner/name --pr 12 --use-case verify --dry-run --llm \
  --model openrouter/free
```

## Tests

```bash
python3 -m unittest discover -s tests
```
