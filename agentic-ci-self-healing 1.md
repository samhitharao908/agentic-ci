# Agentic Self-Healing & Verification
 
> A human-gated, platform-agnostic agentic layer for CI/CD. It diagnoses failures, proposes verified fixes, generates verification code, and learns from outcomes. It ships as a Docker container or a lightweight SDK, so it runs in any client environment.
 
| | |
|---|---|
| **Status** | Draft for stakeholder review |
| **Delivery** | Docker image run as a pipeline job (primary) · SDK (optional) |
| **Platforms** | GitHub · GitLab · Azure DevOps · others via adapters |
| **Human gate** | No automatic merges. Memory changes need approval. |
 
**Contents**
1. [Objective](#1-objective)
2. [Business justification](#2-business-justification)
3. [Market landscape](#3-market-landscape)
4. [Advantages](#4-advantages)
5. [Architecture](#5-architecture)
6. [User flow](#6-user-flow)
7. [Observability UI](#7-observability-ui)
8. [Verification flow](#8-verification-flow)
9. [Trigger and routing](#9-trigger-and-routing)
10. [Memory: skill.md](#10-memory-skillmd)
11. [Permissions and security](#11-permissions-and-security)
12. [Deployment](#12-deployment)
13. [Decisions needed](#13-decisions-needed)
14. [Open questions](#14-open-questions)
 
---
 
## 1. Objective
 
Build a practical agentic workflow that does four things:
 
1. **Self-heals CI failures.** It diagnoses the issue, generates a minimal fix, re-verifies the fix in an isolated sandbox, and then raises a new pull request or posts a native suggestion, where the platform supports one.
2. **Generates verification code.** It writes targeted tests or assertions and attaches them the same way.
3. **Maintains governed memory.** A local `skill.md` makes repeated problems faster and cheaper to solve.
4. **Gives teams an observability UI.** Reviewers can see failures and outcomes, and manage the skill file with human approval.
 
It works across GitHub, GitLab, Azure DevOps, and similar platforms without lock-in. Humans stay in control of every merge.
 
---
 
## 2. Business justification
 
Teams lose significant time to repeated CI failures, flaky tests, missing coverage, and manual debugging. AI coding assistants help write code, but they often create new work: verifying the output, fixing broken pipelines, and reviewing large AI-generated diffs.
 
### Pain points addressed
 
| Pain point | How the solution helps |
|------------|------------------------|
| Repeated CI failures waste developer time | The agent diagnoses the failure, verifies a fix in a sandbox, and opens a PR or suggestion |
| Missing or weak tests on changes | The verification agent generates and attaches targeted tests |
| High token and API cost on similar problems | `skill.md` is searched first, so successful past fixes are reused instead of regenerated |
| Platform lock-in | The core service is platform-agnostic. Adapters handle GitHub, GitLab, Azure DevOps, and others |
| Uncontrolled AI memory growth | Size limits, scoring, and mandatory human review and cleanup of `skill.md` |
| No visibility into agent actions | The observability UI shows failures, outcomes, and cost, and lets users edit the skill file |
| Risk of running untrusted generated code | All execution happens in ephemeral, restricted Docker sandboxes |
 
### Stakeholder pitch
 
> We reduce the time developers spend on repeated CI failures and incomplete tests by adding a governed agent that proposes verified fixes. Because it reuses past solutions, cost and latency stay controlled. It works on the CI platforms we already use, keeps humans in the approval loop, and gives us clear observability.
 
---
 
## 3. Market landscape
 
| Capability | Existing products | What they typically do | Gap we target |
|------------|-------------------|------------------------|---------------|
| Self-healing CI | GitHub Copilot "Fix with Copilot", CircleCI Chunk, Atlassian Agentic Pipelines | Diagnose the failure and open a new PR or draft | Platform-agnostic, governed memory, Docker sandbox, observability UI |
| Test and verification generation | Atlassian coverage agents, Chunk, various coding agents | Open a new PR with tests | Attach via a new PR or a native suggestion, and reuse past patterns through `skill.md` |
| Persistent learning | Partial history in Chunk; memory primitives in some agentic workflows | Internal or limited | Explicit, size-limited, human-reviewed `skill.md` |
| Observability and evals | Arize, Braintrust, Langfuse, Promptfoo | Strong for LLM apps | Focused on agent actions, failures, and skill governance for CI |
 
We mix proven patterns rather than reinventing them. We fill the gaps around governance, portability, and cost control.
 
---
 
## 4. Advantages
 
- **Platform-agnostic.** It always raises a new PR, which works everywhere. Where the platform supports it, it also posts native suggestions on the original PR.
- **Governed memory.** `skill.md` has size limits, scoring, regular review, and requires user approval before cleanup or major updates. This prevents uncontrolled growth.
- **Lower latency, cost, and tokens.** The agent searches `skill.md` first. High-confidence matches are reused or lightly adapted instead of fully regenerated.
- **Observability UI.** One place to see all failures, agent actions, accept and reject outcomes, token and cost metrics, and to review and edit `skill.md`.
- **Easy client integration.** Primary delivery is a Docker image that runs as a pipeline job, with no inbound endpoint. An optional lightweight SDK supports tighter pipeline embedding.
- **Safe execution.** All code runs in ephemeral, restricted Docker sandboxes that are destroyed after each run.
- **Human oversight.** No automatic merges. Skill updates and cleanups need approval. Every action lands in a full audit trail.
 
---
 
## 5. Architecture
 
```mermaid
flowchart TD
  A["CI failure or PR event<br/>any platform"] --> B["In-pipeline trigger<br/>failure job or PR job"]
  B --> C["Agent orchestrator"]
  C --> D["Load logs and diff<br/>search skill.md"]
  D --> E{"Route"}
  E -->|failure| F["Self-healing agent"]
  E -->|verification needed| G["Verification agent"]
  F --> H["Generate candidate fix"]
  G --> I["Generate tests and assertions"]
  H --> J["Docker sandbox<br/>isolated re-run"]
  I --> J
  J -->|pass| K["Output adapter"]
  K --> L["Raise new PR"]
  K --> M["Post suggestion<br/>if platform supports it"]
  J -->|fail| N["Log and comment explanation"]
  L --> O(["Human review"])
  M --> O
  O -->|accept| P["Governed skill.md update"]
  O -->|reject| Q["Record reason"]
  P --> R["Observability UI"]
  Q --> R
```
 
The core service does not depend on any one CI platform. Platform-specific adapters handle authentication, PR creation, and suggestion comments.
 
### Component view
 
```mermaid
flowchart TB
  CI["CI platform<br/>runs the agent job"]
  EXT[("External LLM endpoint")]
  SK[("skill.md store")]
 
  subgraph HOST["Client network"]
    subgraph AGENT["Agent image, runs as a pipeline job"]
      ENTRY["Pipeline entry point<br/>action, job, or task"]
      ORCH["Orchestrator"]
      LLM["LLM client<br/>with redactor"]
      ADP["Platform adapters<br/>GitHub, GitLab, Azure DevOps"]
      DB[("Run store<br/>metrics and audit log")]
    end
    SB["Ephemeral sandbox containers"]
    UI["Observability UI container"]
  end
 
  CI -->|starts agent job on failure| ENTRY
  ENTRY --> ORCH
  ORCH --> LLM
  LLM -->|redacted only| EXT
  ORCH --> ADP
  ADP -->|PR or suggestion| CI
  ORCH --> SB
  ORCH <--> SK
  ORCH --> DB
  UI --> DB
```
 
---
 
## 6. User flow
 
```mermaid
sequenceDiagram
  autonumber
  actor Dev as Developer
  participant CI as CI platform
  participant Agent as Agent job
  participant Sandbox as Docker sandbox
  participant Skill as skill.md
  participant UI as Observability UI
 
  Dev->>CI: Opens PR or pushes commit
  CI->>Agent: Failed job starts the agent job in the same pipeline
  Agent->>Skill: Search for similar past fixes
  Agent->>Sandbox: Run candidate fix or tests in isolated container
  Sandbox-->>Agent: Pass or fail result
 
  alt Pass
    Agent->>CI: Raise new PR with fix or tests
    Agent->>CI: Post suggestion on original PR if supported
    CI-->>Dev: Review request
    Dev->>CI: Accept and merge
    Agent->>Skill: Append structured entry after approval
  else Fail
    Agent->>CI: Comment with explanation only
  end
 
  UI->>Skill: Human reviews and cleans up periodically
```
 
Developers stay in their normal PR workflow. The agent never merges automatically.
 
---
 
## 7. Observability UI
 
A lightweight web UI or internal dashboard, deployable alongside the agent or as its own container.
 
| Area | What it shows |
|------|---------------|
| **Failures overview** | Recent CI failures, the agent actions taken, and their outcomes |
| **Metrics** | Token usage, estimated cost, latency, and savings from `skill.md` hits |
| **Skill management** | Current `skill.md`, scores and age of each entry, and approve, edit, or delete actions. Changes are versioned. |
| **Audit trail** | Who accepted or rejected what, and when skill updates happened |
| **Filters** | Repository, platform, failure type, and time range |
 
The UI is the single place for observability and for governing the memory file.
 
> **Mock:** a clickable dummy console of this layout is in `agentic-ci-console-mock.html`. It uses illustrative data only.
 
---
 
## 8. Verification flow
 
1. The agent receives the diff and the failure context.
2. It searches `skill.md` for similar past verification patterns.
3. It generates targeted tests or assertions for the changed code.
4. The generated code is applied inside a fresh Docker sandbox.
5. Relevant checks or the new tests run.
6. On success, a new PR is raised, and a suggestion is posted if the platform allows it.
7. On failure, only an explanatory comment is left.
8. A human reviews and decides.
 
The same sandbox and output path serves both self-healing fixes and verification code.
 
---
 
## 9. Trigger and routing
 
### Triggers
- **On failure:** an agent job runs only when a pipeline job fails. GitHub Actions uses `if: failure()` with `needs`, GitLab uses `when: on_failure`, and Azure Pipelines uses a `failed()` condition. Confirm the exact syntax during the POC.
- **Proactive verification:** a pull-request pipeline runs the verification agent alongside the normal tests.
- **No inbound endpoint.** The agent makes only outbound calls, to the CI platform API and the LLM endpoint.
 
### Routing logic
- A failed check or test sends the run down the **self-healing** path.
- Low coverage, or an explicit verification request, sends it down the **verification** path.
- Both can run on the same event if configured.
- The orchestrator always checks `skill.md` before calling the LLM.
 
Platform adapters normalize the pipeline context (job, logs, diff) into a common internal format.
 
---
 
## 10. Memory: skill.md
 
`skill.md` is a structured, human-governed memory file. It lives in the repository or in a dedicated location.
 
### How it reduces latency, cost, and tokens
- At the start of every run, the agent searches it by keyword or lightweight retrieval.
- High-confidence matches are reused or lightly adapted instead of generated from scratch.
- Repeated problems avoid full LLM calls.
 
### Governance (prevents uncontrolled growth)
 
```mermaid
flowchart LR
  P["Agent proposes entry"] --> V{"Duplicate or over limit?"}
  V -->|duplicate| F["Flag for merge"]
  V -->|new| R["Pending review"]
  R --> A{"Reviewer decision"}
  A -->|approve| SAVE["Write to skill.md<br/>versioned"]
  A -->|reject| DROP["Discard and log reason"]
  SAVE --> AUD["Audit trail"]
  F --> AUD
  DROP --> AUD
  SCHED(["Scheduled review"]) -.->|surfaces stale entries| R
```
 
- **Hard limits** on entry count and file size.
- **Structured entries** with a failure signature, solution summary, success count, last-used date, and confidence.
- **Flags** for low-value, duplicate, or stale entries.
- **A configurable review cycle** that surfaces cleanup candidates.
- **Explicit approval** for every addition and deletion, through the observability UI or a dedicated PR.
- **Optional scoring**, so the most useful patterns stay at the top.
 
### How people read the memory
 
Developers and reviewers have three ways to see exactly what `skill.md` contains:
 
| Route | What they see | Best for |
|-------|---------------|----------|
| **The file in the repo** | Plain Markdown, the same text the agent reads. Every change is a commit or PR, so GitHub or GitLab shows the diff. | Auditing, code review, offline reading |
| **Observability UI: entry view** | One entry at a time, shown as the exact text the agent will reuse, with its score, hits, and verification record | Deciding whether to approve or delete one pattern |
| **Observability UI: full file view** | The whole file as stored, the version history, and a diff of any pending change | Seeing what changes if an entry is approved |
 
Each entry also shows its **verification record** (the run and sandbox result that proved it) and its **acceptance record** (who approved it and when). A reviewer can trace any fix that the agent applies back to the run that produced it.
 
Pending entries never reach the file until approved. The UI shows them as a diff, so reviewers see the exact additions before anything is written.
 
---
 
## 11. Permissions and security
 
| Area | Commitment |
|------|------------|
| Tokens | Least privilege, scoped to the repositories the agent needs |
| Execution | Ephemeral Docker containers with restricted network and filesystem |
| Data | Secrets and sensitive data are redacted before any external LLM call |
| Memory | `skill.md` updates and cleanups are human-approved |
| Audit | A full log of agent actions, PR creation, and skill changes |
| Merges | None automatic. Human approval is always required. |
| Hosting | The Docker image can run entirely inside the client's network |
 
### Risk to resolve before build: Docker access
 
The agent spawns sandbox containers, so it needs a Docker daemon. Mounting the host's Docker socket into the agent gives it root-equivalent control of the host. Before the POC, choose one of these:
 
- **Rootless Docker or Podman** for the sandbox runner.
- **A separate sandbox host** that the agent reaches over a restricted API, so the agent never touches the host daemon.
- **A stronger isolation runtime** such as gVisor or Kata, if the security team requires it.
 
This choice affects the deployment story and should be settled with the security team early.
 
---
 
## 12. Deployment
 
| Method | Best for | Notes |
|--------|----------|-------|
| Docker image run as a pipeline job | Most environments | No inbound endpoint. The pipeline starts the container on failure, and it exits when done. |
| Lightweight SDK | Tight CI integration | Python or JavaScript package called from existing jobs |
| Platform wrapper | GitHub Action or GitLab CI template first | A thin adapter around the core service |
 
### Typical setup
1. Add the agent as an on-failure job or step in each pipeline, with a credential that can read logs and open PRs.
2. Point the agent at a central run store, so the observability UI can show runs from every pipeline.
3. Provide storage for `skill.md`, either in the repo or on a volume.
4. Optional: expose the observability UI.
 
Sandboxing happens by spawning short-lived Docker containers from the agent job, so clients need only Docker available. The sandbox isolation choice in [section 11](#11-permissions-and-security) applies here.
 
---
 
## 13. Decisions needed
 
The two drafts this doc draws from disagree on one core design point. Settle it before the POC.
 
| Question | Option A | Option B |
|----------|----------|----------|
| How is a fix delivered? | **New PR every time.** Works on every platform, but adds review load. | **Native suggestion on the original PR** where supported, with a new PR as fallback. Lower friction, but platform-specific. |
| Where does the agent run? | **In the pipeline** as a job or step, with no server to host (current direction) | **A standalone service** that the pipeline calls. Not pursued in this version. |
 
The current draft assumes Option A for delivery and in-pipeline execution. If the team prefers suggestions as the default, the outcome columns in the UI mock and the sequence diagram change.
 
---
 
## 14. Open questions
 
- Which LLM provider, and must any calls stay fully on-prem or behind a redaction proxy?
- What is the exact retention and scoring policy for `skill.md` entries?
- Which platforms does the first POC support? GitHub plus one other is the suggested scope.
- Should the observability UI be a simple internal tool, or something more polished?
- What sandbox resource limits and network restrictions apply?
- How aggressively should the agent attempt fixes before falling back to "comment only"?
 