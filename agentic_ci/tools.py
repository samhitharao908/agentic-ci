"""Heal tools. The router picks repair tools. Gates always run.

Gates (not chosen):
    reproduce    checkout and re-run the failed command
    verify_diff  fresh checkout, apply a model diff, re-run — required before a PR
    comment      post the explanation on the original pull request

Repair tools (the router picks from the failure):
    mechanical_fix   ruff check --fix / ruff format, when the failed command is ruff
    model_patch      ask the model for a diff, when the failure is still open

open_pr runs only after a diff has been verified. It does not merge.
"""

from agentic_ci.sandbox import SandboxError, fix_argv, run_mechanical_fix


class HealContext:
    """State the heal tools share. Tools write their outputs here."""

    def __init__(
        self,
        owner,
        name,
        number,
        token,
        pull,
        files,
        sha,
        failures,
        llm_token=None,
        model=None,
        use_llm=False,
        dry_run=False,
        chat_url=None,
        execute=True,
        open_pr=True,
        checks_note=None,
    ):
        self.owner = owner
        self.name = name
        self.number = number
        self.token = token
        self.llm_token = llm_token
        self.model = model
        self.use_llm = use_llm
        self.dry_run = dry_run
        self.chat_url = chat_url
        self.execute = execute
        self.open_pr = open_pr
        self.pull = pull
        self.files = files
        self.sha = sha
        self.failures = failures
        self.checks_note = checks_note
        self.reproduction = None
        self.body = None
        self.source = "plain"
        self.model_diff = None
        self.model_done = False
        self.mechanical_done = False
        self.verdict = None
        self.verify_fallback = None
        self.verified_diff = None
        self.verified_origin = None
        self.proposal = None
        self.pr_dry_run = False
        self.pr_ready = False
        self.base_branch = ""
        self.result = None


def _pipeline():
    """Late import so pipeline can call the router while tools call pipeline."""
    from agentic_ci import pipeline

    return pipeline


def _pending_ruff(ctx):
    """Failed ruff commands whose checkout has not recorded a fix attempt."""
    pending = []
    for item in ctx.reproduction or []:
        argv = item.get("argv")
        if not argv or not fix_argv(argv):
            continue
        if item.get("returncode") in (0, None):
            continue
        if "diff" in item or "after" in item or "fix_argv" in item:
            continue
        # apply_fix=False sets snippets. A payload without them never checked out.
        if "snippets" not in item:
            continue
        pending.append(list(argv))
    return pending


def _merge_fix(reproduction, fixed):
    by_argv = {tuple(item["argv"]): item for item in fixed if item.get("argv")}
    for item in reproduction or []:
        argv = item.get("argv")
        if not argv:
            continue
        found = by_argv.get(tuple(argv))
        if not found:
            continue
        for key in ("diff", "after", "after_output", "fix_argv"):
            if key in found:
                item[key] = found[key]


def tool_reproduce(ctx):
    """Gate. Re-run allowlisted commands from the job log. No ruff --fix here."""
    if not (ctx.execute and ctx.failures):
        ctx.reproduction = None
        return
    ctx.reproduction = _pipeline().local_reproduction(
        ctx.pull, ctx.owner, ctx.name, ctx.token, ctx.failures
    )


def tool_mechanical_fix(ctx):
    """Rule. ruff check / ruff format --check gets the writing form in a fresh checkout."""
    ctx.mechanical_done = True
    pending = _pending_ruff(ctx)
    if not pending:
        return
    clone_url, sha = _pipeline()._clone_target(ctx.pull, ctx.owner, ctx.name)
    if not sha:
        return
    try:
        fixed = run_mechanical_fix(clone_url, sha, ctx.token, pending)
    except SandboxError:
        return
    _merge_fix(ctx.reproduction, fixed)


def tool_model_patch(ctx):
    """Ask the model for one diff. The draft is also the comment body."""
    ctx.model_done = True
    pipe = _pipeline()
    ctx.body = pipe.model_comment(
        ctx.pull,
        ctx.files,
        ctx.llm_token,
        ctx.model,
        failures=ctx.failures,
        checks_note=ctx.checks_note,
        reproduction=ctx.reproduction,
        url=ctx.chat_url,
    )
    ctx.source = "llm"
    ctx.model_diff = pipe.extract_diff(ctx.body)


def tool_verify_diff(ctx):
    """Gate. Apply the model diff in a fresh checkout and re-run the failed commands."""
    pipe = _pipeline()
    commands = [item["argv"] for item in (ctx.reproduction or []) if item.get("argv")]
    if not commands:
        ctx.verify_fallback = (
            "Fix check:\n\n- The diff was not re-run because the checkout failed."
        )
        return
    clone_url, fix_sha = pipe._clone_target(ctx.pull, ctx.owner, ctx.name)
    try:
        ctx.verdict = pipe.verify_diff(
            clone_url, fix_sha, ctx.token, commands, ctx.model_diff
        )
    except SandboxError as exc:
        ctx.verdict = {"applied": False, "note": str(exc), "results": []}


def tool_open_pr(ctx):
    """Open a pull request for a diff that a sandbox re-run has already passed."""
    pipe = _pipeline()
    ctx.base_branch = ((ctx.pull.get("head") or {}).get("ref")) or ""
    ctx.pr_ready = True
    if ctx.dry_run:
        ctx.proposal = {}
        ctx.pr_dry_run = True
        return
    ctx.pr_dry_run = False
    if not ctx.token:
        ctx.proposal = {"note": "A fix PR needs GITHUB_TOKEN."}
        return
    ctx.proposal = pipe.propose_fix_pr(
        ctx.owner,
        ctx.name,
        ctx.token,
        ctx.pull,
        ctx.number,
        ctx.verified_diff,
        ctx.sha,
        purpose="fix",
    )


def tool_comment(ctx):
    """Gate. Explain the run on the original pull request."""
    pipe = _pipeline()
    if ctx.body is None:
        if ctx.use_llm:
            ctx.body = pipe.model_comment(
                ctx.pull,
                ctx.files,
                ctx.llm_token,
                ctx.model,
                failures=ctx.failures,
                checks_note=ctx.checks_note,
                reproduction=ctx.reproduction,
                url=ctx.chat_url,
            )
            ctx.source = "llm"
        else:
            ctx.body = pipe.plain_comment(
                ctx.pull,
                ctx.files,
                failures=ctx.failures,
                checks_note=ctx.checks_note,
                reproduction=ctx.reproduction,
            )
            ctx.source = "plain"
    if ctx.verdict is not None:
        ctx.body = pipe._append_verification(ctx.body, ctx.verdict)
    elif ctx.verify_fallback:
        ctx.body = ctx.body.rstrip() + "\n\n" + ctx.verify_fallback + "\n"
    if ctx.pr_ready:
        ctx.body = pipe._append_fix_pr(
            ctx.body,
            ctx.proposal or {},
            ctx.pr_dry_run,
            ctx.base_branch,
            purpose="fix",
        )
    ctx.result = pipe._finish(
        ctx.owner,
        ctx.name,
        ctx.number,
        ctx.token,
        ctx.body,
        ctx.source,
        ctx.dry_run,
        ctx.reproduction is not None,
        "heal",
    )


# Repair tools the router may pick. Gates are not in this list.
# A new repair tool is one entry here plus a function above. The loop stays.
REPAIR_RULES = (
    ("mechanical_fix", lambda ctx: not ctx.mechanical_done and bool(_pending_ruff(ctx))),
    (
        "model_patch",
        lambda ctx: (
            not ctx.model_done
            and ctx.use_llm
            and _pipeline()._needs_model_fix(ctx.reproduction)
        ),
    ),
)

HEAL_TOOLS = {
    "reproduce": tool_reproduce,
    "mechanical_fix": tool_mechanical_fix,
    "model_patch": tool_model_patch,
    "verify_diff": tool_verify_diff,
    "open_pr": tool_open_pr,
    "comment": tool_comment,
}


def pick_repair_tool(ctx):
    """Next repair tool for this failure, or None when the choice is done."""
    for name, ready in REPAIR_RULES:
        if ready(ctx):
            return name
    return None


def _call(ctx, name, trace):
    HEAL_TOOLS[name](ctx)
    trace.append(name)


def _unverified_model_diff(ctx):
    if not ctx.model_diff:
        return False
    return _pipeline()._needs_model_fix(ctx.reproduction)


def run_heal(ctx):
    """Run the gates, and between them the repair tool the failure selects."""
    trace = []
    _call(ctx, "reproduce", trace)
    for _ in range(len(REPAIR_RULES)):
        name = pick_repair_tool(ctx)
        if not name:
            break
        _call(ctx, name, trace)
    if _unverified_model_diff(ctx):
        _call(ctx, "verify_diff", trace)
    ctx.verified_diff, ctx.verified_origin = _pipeline()._verified_diff(
        ctx.reproduction, ctx.model_diff, ctx.verdict
    )
    if ctx.verified_diff and ctx.open_pr:
        _call(ctx, "open_pr", trace)
    _call(ctx, "comment", trace)
    ctx.result["tools"] = trace
    if ctx.verified_origin:
        ctx.result["fix"] = ctx.verified_origin
    return ctx.result
