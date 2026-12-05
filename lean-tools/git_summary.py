"""git_summary - a one-call, read-only snapshot of the working dir's git state.

Collapses the usual status -> branch -> log -> diff round-trips into a single
tool call, so the model spends one turn instead of four to orient in a repo.
Read-only (only `git` query commands, no writes, no shared state), so it's
marked safe: it runs without a confirmation prompt and is safe to run
concurrently with other read-only tools.

Each section is capped independently so one pathological section (thousands of
untracked files, a giant diffstat) can't crowd out the others, and the most
useful section -- recent commits -- is emitted first so it always survives.
A single wall-clock deadline is shared across the underlying git calls so a
slow repo can't stack up many separate timeouts.
"""
import subprocess
import time

TOOL = {
    "name": "git_summary",
    "description": ("Read-only git snapshot: branch (+ ahead/behind), status, staged/unstaged "
                    "diffstat, recent commits."),
    "parameters": {"type": "object", "properties": {}},
    "safe": True,
}

_CAP = 4000          # overall result ceiling
_SECTION_CAP = 1500  # per-section ceiling, so no one section dominates
_DEADLINE = 20.0     # shared wall-clock budget across all git calls (seconds)


# The full git command behind each section: a clipped section names it, so "see the rest"
# is one exact run_command (piped narrower) instead of a guess.
_FULL_CMD = {"commits": "git log --oneline", "status": "git status --short",
             "staged": "git diff --cached --stat", "unstaged": "git diff --stat"}


def _clip(text, label):
    """Trim a section to _SECTION_CAP on a line boundary, noting how much was cut and the
    exact command that shows it all."""
    if len(text) <= _SECTION_CAP:
        return text
    head = text[:_SECTION_CAP]
    nl = head.rfind("\n")
    if nl > 0:
        head = head[:nl]
    dropped = text.count("\n", len(head)) + 1
    full = _FULL_CMD.get(label, "git " + label)
    return head + f"\n... ({label}: {dropped} more line(s); all of it: run_command `{full}`)"


def run(args, cwd):
    deadline = time.monotonic() + _DEADLINE
    timed_out = []          # git subcommands cut by the deadline - reported, not silent

    def _git(*gitargs):
        """Run a git query within the shared deadline; stdout or None on failure."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out.append(gitargs[0])
            return None
        try:
            r = subprocess.run(["git", *gitargs], cwd=cwd, capture_output=True,
                               text=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out.append(gitargs[0])
            return None
        except OSError:
            return None
        return r.stdout.rstrip() if r.returncode == 0 else None

    inside = _git("rev-parse", "--is-inside-work-tree")
    if timed_out:
        return (f"git_summary: git timed out after {_DEADLINE:g}s (slow repo/filesystem?); "
                "try run_command `git status --short`")
    if inside != "true":
        return "not a git repository (no snapshot)"

    parts = []
    # Commits first: most useful for orienting, and guaranteed to survive the cap.
    log = _git("log", "--oneline", "-5")
    if log:
        parts.append(_clip("recent commits:\n" + log, "commits"))
    status = _git("status", "--short", "--branch")
    if status is not None:
        # Branch/ahead-behind reflects the last fetch; run `git fetch` for live remote state.
        parts.append(_clip(status or "(clean)", "status"))
    staged = _git("diff", "--cached", "--stat")
    if staged:
        parts.append(_clip("staged:\n" + staged, "staged"))
    unstaged = _git("diff", "--stat")
    if unstaged:
        parts.append(_clip("unstaged:\n" + unstaged, "unstaged"))

    out = "\n\n".join(parts) if parts else "(no git output)"
    if timed_out:
        out += (f"\n\n(git timed out after {_DEADLINE:g}s total - skipped: "
                f"{', '.join(timed_out)}; run those via run_command)")
    if len(out) > _CAP:
        out = (out[:_CAP] + "\n... (summary cut at %d chars; for a section in full, run_command "
               "`git status --short` / `git diff --stat` / `git log --oneline`)" % _CAP)
    return out
