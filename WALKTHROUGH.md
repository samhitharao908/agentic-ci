# agentic-ci — presentation walkthrough

A live demo plus a short story. The story is: a PR fails lint → an agent re-runs the failing command in a locked box → if a fix passes, it opens a second PR. A human merges.

---

## Overview

CI already fails on a GitHub runner and leaves a log. This repo is a small Python CLI that reads that log, checks the commit out, re-runs the same command in a throwaway Docker container, and if the fix passes, opens a **new** pull request. Nothing is merged. It runs on a laptop today; the same process is what a GitHub Actions job would run later.

---

## 1. The problem

A PR on `rag-project` failed **Ruff check**. The job log said:

```
F821 Undefined name embeddings
--> src/embed.py:25:12
```

The line above it assigns `vectors = embed_texts(...)`. The name `embeddings` does not exist.

CI already told the truth. People still have to clone, reproduce, patch, and push. That last mile is what the agent does.

Show: the GitHub Checks tab on that PR, then the agent comment quoting the same lines.

---

## 2. Runners

A **runner** is a machine GitHub starts for one job, then throws away.

When `rag-project` has a workflow like “on pull_request, run Ruff”:

1. Someone pushes a PR.
2. GitHub starts a **GitHub-hosted runner** (a fresh Ubuntu VM in their cloud).
3. The runner checks out the PR, installs Ruff, runs `ruff check .`.
4. Ruff exits 1. GitHub stores a failed check and the job log.
5. The VM is deleted.

The log lines `Python3_ROOT_DIR: /opt/hostedtoolcache/Python/3.12.16/x64` are **that VM**, not a laptop.

GitLab CI and Azure Pipelines do the same thing (runner / agent): a rented machine, a job, a log.

```
You push a PR
    → GitHub starts a fresh Ubuntu VM  (“runner”)
    → runner: checkout, setup-python, ruff check
    → ruff exits 1, log stored
    → VM deleted
```

`agentic-ci` does not replace the runner. It is **another job** that can run on the same kind of machine after the first job fails.

| Piece | Who | Where it runs today | Where it runs in the design |
|---|---|---|---|
| Lint job (`ruff check`) | `rag-project` workflow | GitHub-hosted runner | same |
| Agent (`python3 -m agentic_ci`) | this repo | a laptop | a second job on a runner, `if: failure()` |
| Sandbox (`docker run … ruff`) | this repo | Docker Desktop on that laptop | Docker **on that same runner** |

**Today the laptop is the runner.** Docker Desktop is how a Mac gets a Linux container engine. Ubuntu runners already have Docker; they do not use Docker Desktop.

---

## 3. What we built: two processes

```
AGENT                         SANDBOX
python3 -m agentic_ci         docker run --rm ... ruff check .
has GITHUB_TOKEN              no token, no network, no Docker socket
talks to GitHub + Groq        only the PR files at /work
lives until the CLI exits     deleted when ruff finishes
```

The agent is trusted. The PR code is not. So ruff runs in a throwaway container.

### One run, six shipped slices

1. **Read the PR** — GitHub REST, fine-grained PAT. `--dry-run` prints a comment.
2. **Failing checks** — check runs + statuses + annotations.
3. **Job log is source of truth** — download the Actions zip; quote Ruff, not the workflow file.
4. **Checkout without git login** — `GET .../zipball/{sha}` with the same token (Contents: Read). No `git clone`.
5. **Re-run in Docker** — allowlist only (`ruff`, `pytest`, `python -m pytest\|unittest\|compileall\|ruff`). No network, read-only root, dropped caps, 512 MB / 1 CPU. Image: `agentic-ci-sandbox:local`.
6. **Verified fix → new PR** — `ruff --fix` if it applies; otherwise Groq emits a patch; apply in a **fresh** checkout; re-run; only then open `agentic-ci/pr-N-…` into the original branch. Nothing is merged.

Human gate the whole way: comment + optional second PR. Merge is a person.

---

## 4. Docker

| Word | Meaning here |
|---|---|
| **Image** | Recipe. Built once: `agentic-ci-sandbox:local` = Python 3.12 + ruff + pytest. No repo files inside it. |
| **Container** | One use of that recipe. Created for `ruff check .`, then deleted (`--rm`). |
| **Daemon** (`dockerd`) | Background engine that actually creates containers. The `docker` command only talks to it. |
| **Docker Desktop** | Mac app that starts that daemon inside a tiny Linux VM. Quit it → `Cannot connect to the Docker daemon`. |

```
you type: docker run ... ruff check .
        ↓
   docker client  (a remote control)
        ↓  unix socket ~/.docker/run/docker.sock
   dockerd        (the engine, via Desktop on a Mac)
        ↓
   container      (ruff runs here, then the container is removed)
```

**Ephemeral** means a new container every command, gone after. The image stays so the next command is fast.

### What the sandbox does

Checkout is on the **host** (laptop, or later the runner):

1. `GET /repos/.../zipball/{sha}` with the PAT (Contents: Read).
2. Unzip into a temp directory.
3. `git init` + one local commit so `git diff` / `git apply` work.

Then, for each allowlisted command:

```
docker run --rm
  --network none
  --read-only
  --cap-drop ALL
  --security-opt no-new-privileges
  --memory 512m --cpus 1 --pids-limit 128
  --tmpfs /tmp
  --pull never
  --user $UID:$GID
  -v /tmp/agentic-ci-XXXX:/work:rw
  agentic-ci-sandbox:local
  ruff check .
```

Not in that box: `GITHUB_TOKEN`, `GROQ_API_KEY`, the Docker socket. Mounting the socket would let the command control Docker on the host. The agent talks to Docker; the sandbox does not.

If Docker or the image is missing, the agent stops with that error. It does not run ruff on the host instead.

On timeout: `docker rm -f` that named container (`agentic-ci-<random>`).

### Tokens vs containers

| Secret / power | Agent process | Sandbox container |
|---|---|---|
| `GITHUB_TOKEN` | yes (API only) | no |
| `GROQ_API_KEY` | yes | no |
| PR source code | yes (files on disk) | yes (mounted at `/work`) |
| Network | yes (GitHub + Groq) | none |
| Docker socket | client talks to daemon | not mounted |

### Laptop vs GitHub runner

**Laptop today**

```
[ Mac ]
  agentic-ci process  ──token──► GitHub.com (logs, zip, comment, new PR)
       │
       ├── temp dir (zip of rag-project@sha)
       └── docker client ──► Docker Desktop ──► sandbox container (ruff)
```

**GitHub runner later** (not built yet — that is deploy)

```
[ GitHub-hosted VM, ubuntu-latest ]
  job 1: ruff check          → fails, log stored
  job 2: if: failure()
         agentic-ci process  ──token──► GitHub API
              │
              ├── temp dir
              └── docker run ──► sandbox on *this same VM*
```

The runner already has a Docker daemon. No Desktop. Same `docker run` flags. Same zipball checkout.

---

## 5. Live demo script

### Before sharing the screen

- Docker Desktop is running (whale in the menu bar).
- Image exists: `docker images | grep agentic-ci-sandbox`
- If not: `docker build -t agentic-ci-sandbox:local sandbox`
- `GITHUB_TOKEN` and `GROQ_API_KEY` are set in the shell
- You know the PR number

### Show 1 — the failed check on GitHub

Open the PR → Checks → Ruff failed → `src/embed.py:25` `embeddings`.

### Show 2 — dry-run (nothing posted)

```bash
cd agentic-cicd
python3 -m agentic_ci --repo samhitharao908/rag-project --pr NUMBER --dry-run --llm
```

Point at the printed comment, in this order:

1. “Reported by Lint” (quoted log; no `Python3_ROOT_DIR` noise)
2. “Local reproduction: `ruff check .` failed, exit 1”
3. Source snippet around line 25
4. Model text
5. **Fix check:** `ruff check .` passed after the diff
6. **Fix PR:** would open into `branch` (dry run)

Say: the original branch was not updated. Dry-run never posts and never opens a PR.

### Show 3 — what Docker did (optional, 20 seconds)

```bash
docker ps -a | head
```

No leftover `agentic-ci-*` containers. `--rm` deleted them.

### Show 4 — live post (optional)

Drop `--dry-run`. A comment appears on the original PR. If the sandbox passed, a **second** PR appears. Do not merge it during the talk. Pass `--no-pr` if you only want the comment.

```bash
python3 -m agentic_ci --repo samhitharao908/rag-project --pr NUMBER --llm
python3 -m agentic_ci --repo samhitharao908/rag-project --pr NUMBER --llm --no-pr
```

Posting a comment needs **Issues** and **Pull requests** write. Opening the fix PR also needs **Contents: Write**.

---

## 6. Code walkthrough

Do not open every file. Open `agentic_ci/pipeline.py` function `run()` and talk to the calls:

```
__main__.py
    run()
        fetch_pull, fetch_files
        load_failures          → checks, annotations, job log
        local_reproduction     → sandbox.reproduce → docker run
        model_comment          → Groq
        extract_diff           → fenced ```diff or a bare @@ hunk
        verify_diff            → fresh checkout + docker run again
        propose_fix_pr         → Git Data API: blob, tree, commit, new PR
        post_comment
```

Then show `docker_argv` in `agentic_ci/sandbox.py`: `--network none`, `--read-only`, `--cap-drop ALL`, no socket, token stripped from the Docker client env.

### Repo map

| Path | Role |
|---|---|
| `agentic_ci/__main__.py` | CLI |
| `agentic_ci/pipeline.py` | Orchestrator |
| `agentic_ci/github.py` | GitHub REST |
| `agentic_ci/sandbox.py` | Checkout + Docker |
| `agentic_ci/llm.py` | Groq (`openai/gpt-oss-20b`) |
| `sandbox/Dockerfile` | Image recipe |
| `tests/` | `python3 -m unittest discover -s tests` |

The agent is stdlib only (`urllib`, `subprocess`, `argparse`, `unittest`, `zipfile`). `ruff` and `pytest` live **in the image**, not as pip deps of the CLI.

---

## 7. Done vs not done

**Done**

- Read a GitHub PR and post a comment (`--dry-run` to print)
- Failing checks, annotations, job log as source of truth
- Zipball checkout (Contents: Read; no git credentials)
- Ephemeral Docker sandbox for allowlisted commands
- Mechanical `ruff --fix` / `ruff format` when that clears the failure
- Model patch, including a bare `@@` hunk, re-run in a fresh sandbox
- New PR onto the original branch when that re-run passes
- Nothing is merged
- **`verify` use case:** the model drives one sandbox session with ```diff (tests first; production only after pytest exit 1), ```run (allowlisted), and ```done. Pytest stdout is fed back. If assertions fail, the agent patches production and re-runs pytest. A PR opens only if a command exits 0 (tests PR or Fix PR). Nothing is merged. Assertions are not rewritten to pass.

**Not done**

- GitHub Action / `if: failure()` (deploy)
- GitLab / Azure adapters
- `skill.md`
- Functional / evaluation harnesses (unit + regression first)
- Observability UI (there is only a dummy HTML mock)
- PyPI / Marketplace publish

This is a **gated harness**, not a review bot: `--use-case heal|verify` is explicit, the sandbox must pass before a PR is opened, and the original branch is never updated.

---

## 8. Questions you will get

**Is this like pip?**  
Same *shape* (you type a command). Different *job*. Pip installs packages. This inspects a failing PR. “Stdlib CLI” means the agent uses only Python’s built-in libraries.

**Why Docker Desktop?**  
On a Mac, Linux containers need an engine. Desktop starts that engine. The `docker` command is only a remote control. GitHub’s Ubuntu runners already have the engine.

**Isn’t Docker in CI unsafe?**  
The **sandbox** never gets the Docker socket. Only the agent process talks to the daemon. The container has no network and is deleted after the command.

**Why a new PR instead of pushing to my branch?**  
Human gate. You review and merge. That is Option A in `agentic-ci-self-healing 1.md`.

**Will this run on GitLab?**  
Same runner idea; different API. Not built. GitHub only.

---

## 9. What not to do in the talk

- Do not start from `Dockerfile` line 1. Start from the failed PR.
- Do not list the backlog until the last slide.
- Do not live-debug a stopped Docker daemon. Start Desktop first.
- Do not merge the fix PR during the talk.
