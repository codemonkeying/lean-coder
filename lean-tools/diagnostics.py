"""diagnostics - run the available linter / typechecker on a path and return its
findings, so the model SEES errors instead of parsing raw build output. This is
the feedback-loop tool: lint the file you just edited, fix what it reports.

Picks the first installed linter for the file's language, richest first (a
type-level one-shot checker like pyright/phpstan is preferred when present, else
it falls through to the always-available basics):
  Python: pyright -> ruff -> pyflakes -> py_compile   JS/TS: tsc / eslint
  Go: go vet                               Rust: cargo clippy
  PHP: phpstan -> psalm -> php -l          Shell: shellcheck -> bash -n
  Ruby: ruby -c                            C/C++: gcc/g++ -fsyntax-only
  Java: javac -Xlint                       CSS: stylelint
  JSON: python -m json.tool                YAML: yamllint
  Markdown: markdownlint
Read-only (safe): it never modifies files. Whatever linters are installed on the
machine that runs the tool (local, or the remote executor when /connect'd) are
what it uses - no linters are pushed or installed, only what's already there.
"""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = {
    "name": "diagnostics",
    "description": "Lint/typecheck a file or dir with the installed tool; return errors + warnings.",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    "safe": True,
}

_PY = sys.executable
_TMPDIR = "<tmpdir>"     # placeholder: run() swaps in a fresh temp dir, removed after
# project-level tools: run from the project root WITHOUT the file arg (they read
# go.mod / Cargo.toml / tsconfig.json; a lone file arg ignores or breaks that)
_ROOT_MARKERS = {"go": ("go.mod",), "cargo": ("Cargo.toml",), "tsc": ("tsconfig.json",)}
# Order = preference: a richer one-shot checker (type-level: pyright/phpstan/psalm)
# is tried BEFORE the plain syntax check, so if the box has it the model gets deeper
# findings; otherwise it falls through to the always-available basics. All must be
# ONE-SHOT (run-and-exit) - a persistent LSP server is deliberately NOT here (wrong
# shape for this stateless tool; see backlog 'tree-sitter / LSP navigation').
_LINTERS = {
    # Python: pyright (types) -> ruff -> pyflakes -> py_compile (stdlib, always works)
    ".py":   [["pyright", "--outputjson"], ["ruff", "check"],
              [_PY, "-m", "pyflakes"], [_PY, "-m", "py_compile"]],
    ".pyi":  [["pyright", "--outputjson"], ["ruff", "check"]],
    # JavaScript / TypeScript
    ".ts":   [["npx", "--no-install", "tsc", "--noEmit"]],
    ".tsx":  [["npx", "--no-install", "tsc", "--noEmit"]],
    ".js":   [["npx", "--no-install", "eslint"], ["node", "--check"]],
    ".jsx":  [["npx", "--no-install", "eslint"]],
    # Go / Rust
    ".go":   [["go", "vet", "./..."]],
    ".rs":   [["cargo", "clippy", "-q"]],
    # PHP: phpstan / psalm (static analysis) -> php -l (syntax only)
    ".php":  [["phpstan", "analyse", "--no-progress"], ["psalm", "--no-progress"],
              ["php", "-l"]],
    # Shell
    ".sh":   [["shellcheck"], ["bash", "-n"]],
    ".bash": [["shellcheck"], ["bash", "-n"]],
    ".zsh":  [["shellcheck", "-s", "bash"], ["zsh", "-n"]],
    # Ruby
    ".rb":   [["ruby", "-c"]],
    # C / C++
    ".c":    [["gcc", "-fsyntax-only", "-Wall"]],
    ".h":    [["gcc", "-fsyntax-only", "-Wall"]],
    ".cpp":  [["g++", "-fsyntax-only", "-Wall"]],
    ".cc":   [["g++", "-fsyntax-only", "-Wall"]],
    ".hpp":  [["g++", "-fsyntax-only", "-Wall"]],
    # Java
    ".java": [["javac", "-Xlint", "-d", _TMPDIR]],
    # CSS
    ".css":  [["npx", "--no-install", "stylelint"]],
    ".scss": [["npx", "--no-install", "stylelint"]],
    # Data formats
    ".json": [[_PY, "-m", "json.tool"]],
    ".yaml": [["yamllint"]],
    ".yml":  [["yamllint"]],
    # Markdown
    ".md":   [["markdownlint"]],
}
# tried when the target is a directory (project-wide); richer checkers first
_DIR_LINTERS = [["pyright", "--outputjson"], ["ruff", "check"],
                ["npx", "--no-install", "tsc", "--noEmit"],
                ["npx", "--no-install", "eslint", "."],
                ["phpstan", "analyse", "--no-progress"], ["psalm", "--no-progress"]]
# (shellcheck is NOT here: it takes files, not a directory)


def _module_available(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def pick_linter(ext, is_dir, which=shutil.which, have_module=_module_available):
    """First linter that is actually runnable for this extension / dir. For a
    'python -m MODULE' entry the binary (python) always exists, so we must check
    the MODULE is importable - otherwise we'd pick e.g. pyflakes when it isn't
    installed and fail at runtime instead of falling through to py_compile (which
    is stdlib and always available). `which`/`have_module` are injectable for
    tests."""
    for cmd in (_DIR_LINTERS if is_dir else _LINTERS.get(ext, [])):
        if len(cmd) >= 3 and cmd[0] == _PY and cmd[1] == "-m":
            if have_module(cmd[2]):
                return cmd
        elif which(cmd[0]):
            return cmd
    return None


def _root_tool(cmd):
    if cmd[:2] == ["go", "vet"]:
        return "go"
    if cmd[:2] == ["cargo", "clippy"]:
        return "cargo"
    if "tsc" in cmd:
        return "tsc"
    return None


def project_root(target, cwd, markers):
    """Nearest ancestor of target (up to and incl. cwd) holding a marker file; else cwd."""
    base = Path(cwd).resolve()
    p = Path(target).resolve()
    p = p if p.is_dir() else p.parent
    while True:
        if any((p / m).exists() for m in markers):
            return p
        if p == base or p.parent == p:
            return base
        p = p.parent


def run(args, cwd):
    rel = (args.get("path") or "").strip()
    target = Path(cwd) / rel
    if not target.exists():
        return f"error: {rel or '(empty)'} not found"
    is_dir = target.is_dir()
    cmd = pick_linter(target.suffix, is_dir)
    if not cmd:
        what = "directory" if is_dir else f"'{target.suffix or 'this file type'}'"
        return f"diagnostics: no linter installed for {what}"
    run_cwd, argv, tmp = cwd, cmd + [str(target)], None
    root_tool = _root_tool(cmd)
    if root_tool:
        run_cwd, argv = str(project_root(target, cwd, _ROOT_MARKERS[root_tool])), list(cmd)
    if _TMPDIR in argv:
        tmp = tempfile.mkdtemp(prefix="lc_diag_")
        argv = [tmp if a == _TMPDIR else a for a in argv]
    try:
        r = subprocess.run(argv, capture_output=True, text=True,
                           cwd=run_cwd, timeout=120)
    except Exception as e:
        return f"diagnostics: failed to run {cmd[0]}: {e}"
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    out = (r.stdout + r.stderr).strip()
    if not out:
        return (f"{cmd[0]}: no issues in {rel}" if r.returncode == 0
                else f"{cmd[0]}: exit {r.returncode} (no output)")
    if len(out) > 4000:
        # head + tail: linters print their summary/count LAST, so a head-only cut lost it.
        out = (out[:2800] + f"\n...[{len(out) - 4000} chars omitted; for all of it, run "
               f"diagnostics on ONE file (path=<file>) or `{cmd[0]}` via run_command "
               f"piped to grep/sed]...\n" + out[-1200:])
    return f"{cmd[0]} [{'clean' if r.returncode == 0 else 'issues'}]:\n{out}"
