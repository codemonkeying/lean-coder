"""ssh - run a non-interactive command on a remote host over SSH.

Moved out of the core tool set: it's network egress (reaching another machine,
not editing this repo), so it's opt-in. The model never sees it unless you
enable it via /tools. For an interactive remote *workspace* use /connect; this
tool is just one-shot `ssh host cmd`.

Not marked safe (it runs a remote command), so lean-coder confirms before each
call unless auto-approved. Enabling this also makes it available inside a /connect
workspace (it's pushed like any tool lean-tool) - the old built-in hid itself there;
as an opt-in lean-tool, that's now your choice.
"""
import os
import subprocess

# Output cap sized from the FREE context the core publishes (same pattern as web_fetch).
MAX_TEXT = 20_000
MIN_TEXT = 2_000
CHARS_PER_TOKEN = 3
CTX_FRACTION = 0.25
CTX_MAX_ENV = "LEANCODER_CTX_MAX"
CTX_USED_ENV = "LEANCODER_CTX_USED"


def _env_int(name):
    try:
        return int(os.environ.get(name) or 0)
    except ValueError:
        return 0


def char_budget():
    mx = _env_int(CTX_MAX_ENV)
    if not mx:
        return MAX_TEXT
    free = max(0, mx - _env_int(CTX_USED_ENV))
    return max(MIN_TEXT, min(int(free * CHARS_PER_TOKEN * CTX_FRACTION), MAX_TEXT))


def _trim(out, cap):
    """head + tail: errors and stderr land at the END, so a head-only cut hid them."""
    if len(out) <= cap:
        return out
    head, tail = int(cap * 0.7), int(cap * 0.3)
    return (out[:head] + f"\n...[{len(out) - head - tail} chars omitted (not kept); re-run "
            f"narrower on the remote: `| grep PATTERN`, `| sed -n 'A,Bp'`, `| tail -n N`]"
            f"...\n" + out[-tail:])


def _s(b):
    if b is None:
        return ""
    return b.decode("utf-8", "replace") if isinstance(b, bytes) else b

TOOL = {
    "name": "ssh",
    "description": "Run a non-interactive command on a remote host over SSH; returns stdout/stderr.",
    "parameters": {
        "type": "object",
        "properties": {
            "host": {"type": "string"},
            "cmd": {"type": "string"},
            "port": {"type": "integer", "default": 22, "description": "SSH port."},
            "identity": {"type": "string", "description": "Private key path (-i)."},
            "timeout": {"type": "integer", "default": 300, "description": "Seconds before the command is killed."},
        },
        "required": ["host", "cmd"],
    },
    # no "safe": runs a remote command, so it goes through the confirm gate
    "no_timeout": True,   # runs a remote command with its OWN `timeout` arg (default 300s)
}


def run(args, cwd):
    host, cmd = args.get("host", ""), args.get("cmd", "")
    if not host or not cmd:
        return "error: ssh needs both 'host' and 'cmd'"
    host = host.strip()
    if host.startswith("-"):
        return f"error: invalid host {host!r} (must not start with '-')"
    port = args.get("port")
    identity = (args.get("identity") or "").strip()
    try:
        cmd_timeout = max(10, int(args.get("timeout") or 300))
    except (TypeError, ValueError):
        cmd_timeout = 300
    # one-shot only: BatchMode fails fast instead of hanging on a prompt; no PTY.
    argv = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new"]
    if port:
        try:
            argv += ["-p", str(int(port))]
        except (TypeError, ValueError):
            return f"error: invalid port {port!r}"
    if identity:
        argv += ["-i", identity]
    argv += [host, cmd]
    try:
        r = subprocess.run(argv, shell=False, capture_output=True, stdin=subprocess.DEVNULL,
                           text=True, errors="replace", timeout=cmd_timeout)
    except subprocess.TimeoutExpired as e:
        part = (_s(e.stdout) + ("\n[stderr]\n" + _s(e.stderr) if e.stderr else "")).rstrip()
        tail = part[-min(len(part), char_budget() // 2):] if part else "(no output yet)"
        return (f"error: ssh timed out after {cmd_timeout}s - the command may still be running "
                f"remotely.\n[last output]\n{tail}")
    except Exception as e:
        return f"error running ssh: {e}"
    out = ""
    if r.stdout:
        out += r.stdout
    if r.stderr:
        out += ("\n[stderr]\n" if out else "") + r.stderr
    out = _trim(out.rstrip(), char_budget())
    return f"exit {r.returncode}\n{out}" if out else f"exit {r.returncode} (no output)"
