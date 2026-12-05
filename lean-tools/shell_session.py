"""shell_session - a PERSISTENT interactive shell the model can hold open across
many tool calls, instead of the one-shot, state-less run_command (fresh shell each
call, cwd/env gone the moment it returns).

WHY: some work needs a shell that STAYS open - an interactive prompt you keep
typing into: a reverse/bind shell caught on a listener, an `ssh` into another box,
`python -i` / a db shell / `mysql`, `sudo -s`, a REPL, watching an interactive
installer. run_command can LAUNCH such a thing (even detached with ' &') but it
can't type into it afterwards - each call is a new process with no handle to the
last. This tool keeps one child process behind a pty for its whole life, so the
model can send input, read what comes back, and keep going turn after turn.

HOW (stdlib ONLY - pty + os + select + subprocess; NO tmux/screen, so it works on
a phone / Termux / a stripped box just the same):
  - `start`  opens a pty (pty.openpty), spawns a child shell (or any command) on
             the far end, keeps the master fd + Popen in a per-session dict that
             lives in THIS process for the session's lifetime;
  - `send`   writes text (+ newline) into the pty, then drains the reply;
  - `read`   drains any output the child produced since last time;
  - `close`  ends the child and frees the fd;
  - `list`   shows live sessions.
Output handed to the model is shaped through core's _clean_captured (ANSI stripped;
a full-screen TUI becomes a short note, not escape-paint).

REMOTE / HTB: to hold an interactive shell on another box, START it with
command="ssh user@target" (or any reverse-shell handler like "nc -lvnp 4444").
The pty + all state stay HERE on the driver, so this tool is driver_only - it is
never pushed to a remote executor (that would put the fd on the wrong machine).

CAVEAT: a session lives only as long as this lean-coder process (the held fd is
the persistence - there's no external multiplexer to outlive a restart). For an
agent driving a shell across turns that's exactly the right lifetime. Output that
piles up between reads sits in the OS pty buffer (~64k); drain with `read` if a
child is chatty. This is a run-commands capability, so it is NOT safe (confirms
unless approval is auto/armed), and needs the 'rwe' leash like run_command.
"""
import os
import re
import select
import shlex
import signal
import subprocess
import time

import sys

def _dbg_swallow():
    """Debug bucket shim: hands a swallowed exception to lean-coder's _dbg_swallow
    (a no-op unless LEANCODER_DEBUG=1). Never raises."""
    for _m in ("__main__", "lean_coder"):
        _f = getattr(sys.modules.get(_m), "_dbg_swallow", None)
        if _f and _f is not _dbg_swallow:
            try:
                _f(2)
            except Exception:
                pass
            return


TOOL = {
    "name": "shell_session",
    "description": ("A shell that stays open across calls (run_command starts fresh each time). For "
                    "ssh, python -i, REPLs, sudo -s. Actions: start (optional command; returns id), "
                    "send (input, returns reply), read, close, list."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "send", "read", "close", "list"]},
            "id": {"type": "string",
                   "description": "Session id from start (send/read/close)."},
            "command": {"type": "string",
                        "description": ("start: command to run, e.g. 'ssh user@host', 'python3 -i', 'nc -lvnp 4444'. Omit "
                                        "for a plain shell.")},
            "input": {"type": "string",
                      "description": ("send: text to type. A newline is added unless you end with one (end with '' to "
                                      "send a bare keystroke).")},
            "timeout": {"type": "number", "default": 4,
                        "description": "send/read: seconds to wait for output. Raise for slow commands."},
            "raw": {"type": "boolean",
                    "description": ("start: drain mode. Omit to auto-detect; true for a REPL it missed, false to "
                                    "force marker mode. send: true = type the input as-is, no end marker (e.g. "
                                    "answering a prompt).")},
        },
        "required": ["action"],
    },
    "driver_only": True,   # the pty fd lives in the driver process; never run on a remote executor
    "no_timeout": True,    # drives a persistent live shell/REPL; blocking is expected (has its own per-call timeout)
    # NOT safe: this runs commands / drives a live shell, so it confirms unless
    # approval is auto/armed (same policy as run_command).
}

# Captured from core in setup(); a tool's run() gets no lc. setup() is driver-only,
# which is where run() also fires (driver_only tool), so these are always present.
_H = {}
# Live sessions: id -> {proc, fd, cmd, started, where}. Lives for this process's life.
_SESSIONS = {}
_SEQ = 0

# Tunables.
_READ_QUIET = 0.3      # once output has arrived, stop after this long with none more
_READ_DEFAULT = 4.0    # default overall wait for a send/read
_MAX_SESSIONS = 8      # guard against runaway session count
_TIMEOUT_MAX = 300.0   # hard cap on one send/read wait

# Output sized from the FREE context the core publishes (same pattern as web_fetch).
MAX_TEXT = 20_000
MIN_TEXT = 2_000
CHARS_PER_TOKEN = 3
CTX_FRACTION = 0.25
CTX_MAX_ENV = "LEANCODER_CTX_MAX"
CTX_USED_ENV = "LEANCODER_CTX_USED"

# Output ending in one of these means the child waits for a secret: the next send is
# the secret itself, so it must NOT get a shell marker appended (it'd become part of it).
_SECRET_PROMPT = re.compile(r"(password|passphrase|passcode|pin)[^\n]*[:?]\s*$", re.I)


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


def _cap(text):
    """Keep the TAIL (latest output / prompt / errors) within the context budget."""
    cap = char_budget()
    if len(text) <= cap:
        return text
    return f"...[{len(text) - cap} earlier chars dropped (not kept)]...\n" + text[-cap:]


def _timeout(args):
    try:
        t = float(args.get("timeout") or _READ_DEFAULT)
    except (TypeError, ValueError):
        t = _READ_DEFAULT
    return max(0.1, min(t, _TIMEOUT_MAX))

# Sentinel-marker draining (the pexpect / Ansible-shell technique). For a POSIX
# shell/ssh session we append a command that prints a UNIQUE end-marker plus the
# exit code AFTER the real command finishes; _drain then reads until it sees that
# marker instead of guessing with a quiet-gap timer. Completion becomes
# DETERMINISTIC: a command that pauses mid-flight (sleep, a slow remote, bursty
# output) no longer returns early or lands a call late, and we get the exit code
# for free. The nonce is per-session so a marker can't collide with real output.
# A raw/interactive session (python -i, nc, a REPL, a password prompt) has no
# shell to run the marker, so it keeps the quiet-gap/timeout path (mode="raw").
_MARK_PREFIX = "__LC_DONE_"

# Interactive/raw children we must NOT inject a shell marker into - they have no
# POSIX printf/$?. Matched against the basename of the start command's first word.
_RAW_HINTS = ("python", "python3", "python2", "node", "irb", "ruby", "psql",
              "mysql", "sqlite3", "mongo", "redis-cli", "nc", "ncat", "netcat",
              "telnet", "gdb", "lldb", "julia", "ghci", "iex", "php")


def _mode_for(command):
    """Decide a new session's drain mode from its start command. A plain shell or
    an ssh/sh -c lands on a POSIX prompt -> "shell" (marker draining). A REPL / raw
    listener has no shell to run the marker -> "raw" (quiet-gap draining). An
    unknown command errs to "raw" (never inject a marker where it'd echo as literal
    text). ssh is "shell": the far end is a login shell."""
    if not command:
        return "shell"                     # bare interactive shell
    try:
        first = os.path.basename(shlex.split(command)[0])
    except (ValueError, IndexError):
        return "raw"
    if first in ("ssh", "sh", "bash", "zsh", "dash", "ksh", "sudo", "su", "fish"):
        return "shell"
    return "raw"                           # REPL / listener / unknown -> no marker


def _collapse_cr(text):
    """Apply carriage-return overwrite semantics per line, the way a terminal shows
    it: an interactive shell's readline reprints the WHOLE line after every keystroke
    (each redraw prefixed by '\\r'), so a raw capture is '\\rp\\rpr\\rpri...'. Core's
    _clean_captured turns each '\\r' into a newline, exploding that into a wall of
    partial lines. We instead keep only the FINAL state of each line (the text after
    its last '\\r'), collapsing the redraws back to what the operator actually saw.
    A CRLF ('\\r\\n') is a real line break, not a redraw, so normalise it FIRST -
    else the trailing '\\r' would make us keep the empty string after it and drop
    the line's text entirely."""
    text = text.replace("\r\n", "\n")
    out = []
    for line in text.split("\n"):
        out.append(line.rsplit("\r", 1)[-1] if "\r" in line else line)
    return "\n".join(out)


def _clean(raw_bytes):
    """Shape raw pty bytes for the model: collapse readline CR-redraws (so a live
    shell's per-keystroke reprints don't explode), then core's _clean_captured (ANSI
    strip / TUI -> note). Falls back to a plain decode if the hook is missing."""
    text = _collapse_cr(raw_bytes.decode("utf-8", "replace"))
    cc = _H.get("_clean_captured")
    if cc:
        out = cc(text)
        return "" if out is None else out
    return text


def _beyond_echo(acc, echo):
    """True once `acc` (bytes read so far) contains anything BEYOND the pty's echo
    of the just-sent input. The pty echoes a typed line back within milliseconds;
    that echo must NOT be mistaken for the command's actual output (which, over ssh
    / a slow remote, lands hundreds of ms later). We strip one leading copy of the
    echoed bytes (CR-insensitive) and report whether non-whitespace remains."""
    a = acc.replace(b"\r", b"")
    e = (echo or b"").replace(b"\r", b"")
    if e:
        idx = a.find(e)
        if idx != -1:
            a = a[:idx] + a[idx + len(e):]
    return bool(a.strip())


def _drain(fd, timeout, echo=b""):
    """Read whatever the child has produced, up to `timeout` seconds. Returns bytes.

    Waits up to `timeout` for REAL output (anything past the pty echo of `echo`),
    then stops after a short quiet gap (_READ_QUIET) once that output has settled -
    so an idle prompt doesn't burn the whole timeout. Passing `echo` (the bytes just
    written by _send) is what fixes the latency race: the instant command echo no
    longer trips the quiet-gap early-exit before the command's output arrives, which
    made a slow/remote command return only its own echo (output landing a call late).
    With echo=b"" (a bare `read`) the first byte of anything counts, as before."""
    chunks = []
    deadline = time.time() + max(0.0, timeout)
    seen_real = False
    while time.time() < deadline:
        wait = _READ_QUIET if seen_real else (deadline - time.time())
        try:
            r, _, _ = select.select([fd], [], [], max(0.0, wait))
        except (OSError, ValueError):
            break
        if r:
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:                 # EOF - child's pty closed
                break
            chunks.append(data)
            if not seen_real and _beyond_echo(b"".join(chunks), echo):
                seen_real = True
        elif seen_real:                  # had real output, now quiet -> done
            break
    return b"".join(chunks)


def _drain_until(fd, mark, timeout, echo=b""):
    """Marker-aware drain: read until the end-marker `mark` appears (deterministic
    completion) OR `timeout` elapses (a hard safety ceiling, NOT the primary signal).
    Returns (raw_bytes, exit_code_or_None, done). `done` is True when the marker was
    seen; on a marker hit exit_code is parsed from the `<mark><rc>` line. On timeout
    we return what we have with done=False so the caller can say 'still running'.
    The echoed marker command (the line WE injected) is only ever printed once by the
    shell after the real command; the LAST occurrence is the true terminator, so we
    match on that and ignore the pty echo of our own injected text earlier in the
    stream."""
    buf = b""
    deadline = time.time() + max(0.0, timeout)
    mark_b = mark.encode()
    # <mark><rc> on its own line; rc is the shell's $? (digits, possibly 130 etc).
    pat = re.compile(re.escape(mark_b) + rb"(\d{1,3})")
    while time.time() < deadline:
        try:
            r, _, _ = select.select([fd], [], [], max(0.0, deadline - time.time()))
        except (OSError, ValueError):
            break
        if not r:
            continue
        try:
            data = os.read(fd, 65536)
        except OSError:
            break
        if not data:                        # EOF - child's pty closed
            break
        buf += data
        # The marker text appears TWICE in the raw stream: once as the pty echo of
        # our injected command, once when the shell actually runs it. Only the run
        # emits <mark><DIGITS>; the echo is <mark>$? (literal). Match the numeric one.
        m = None
        for m in pat.finditer(buf):
            pass                            # keep the last match (the real terminator)
        if m is not None:
            # Marker seen. Briefly consume the tail (rest of the marker line + the
            # next shell prompt the pty is about to echo) so it doesn't leak into the
            # NEXT command's output. Best-effort, short and bounded.
            tail_deadline = time.time() + 0.3
            while time.time() < tail_deadline:
                try:
                    r2, _, _ = select.select([fd], [], [], 0.1)
                except (OSError, ValueError):
                    break
                if not r2:
                    break
                try:
                    more = os.read(fd, 65536)
                except OSError:
                    break
                if not more:
                    break
                buf += more
            return buf, int(m.group(1)), True
    return buf, None, False


def _strip_marker(text, mark, sent=""):
    """Return just the command's own output from a marker-drained capture. The marker
    is its OWN line after the command, so the stream holds: the echo of the sent
    lines, OUTPUT, the echo of the marker line, the <mark><rc> terminator, the next
    prompt (echo order depends on readline vs kernel echo). Keep everything before
    the terminator, drop every mark-bearing line (any marker of this session, so a
    stale one from an earlier timed-out send can't leak), then drop the leading echo
    of each sent line (possibly prompt-prefixed)."""
    lines = text.split("\n")
    marked = [i for i, ln in enumerate(lines) if mark in ln]
    if marked:
        lines = lines[:marked[-1]]
    base = mark.split("#", 1)[0]
    lines = [ln for ln in lines if base not in ln]
    for want in [w.strip() for w in sent.split("\n") if w.strip()]:
        for i, ln in enumerate(lines[:3]):
            if ln.rstrip().endswith(want):
                del lines[i]
                break
    return "\n".join(lines)

def _alive(sess):
    return sess["proc"].poll() is None


def _reap(sid, sess):
    """Close a session's fd + drop it from the table. Returns any final output."""
    tail = b""
    try:
        tail = _drain(sess["fd"], 0.2)
    except Exception:
        _dbg_swallow()
    try:
        os.close(sess["fd"])
    except OSError:
        _dbg_swallow()
    _SESSIONS.pop(sid, None)
    return tail


def _start(args, cwd):
    global _SEQ
    for _sid, _s in list(_SESSIONS.items()):   # purge exited ones so they don't hold slots
        if not _alive(_s):
            _reap(_sid, _s)
    if len(_SESSIONS) >= _MAX_SESSIONS:
        return (f"error: too many live sessions ({_MAX_SESSIONS}). Close one first "
                f"(shell_session action=close).")
    try:
        import pty
    except ImportError:
        return "error: no pty support on this platform; shell_session is unavailable."
    command = (args.get("command") or "").strip()
    if command:
        try:
            child = shlex.split(command)
        except ValueError as e:
            return f"error: bad command: {e}"
        where = command
    else:
        shell = os.environ.get("SHELL") or "/bin/sh"
        child = [shell, "-i"]            # interactive so it shows a prompt + line-edits
        where = shell
    master, slave = pty.openpty()
    # Base env: prefer the gpg-agent TTY refresh (mirrors /connect) so a GPG-subkey
    # ssh key can draw pinentry-curses on the operator's terminal instead of failing
    # with 'agent refused operation' (or relying on a GUI popup that a headless /
    # Termux box doesn't have). It sets GPG_TTY + registers the tty; no-op without a
    # gpg-agent-backed key or a real tty. Falls back to plain os.environ.
    _grefresh = _H.get("_refresh_gpg_agent_tty")
    base_env = _grefresh() if _grefresh else dict(os.environ)
    # TERM=dumb so interactive programs (python's pyrepl, bash's readline, etc.)
    # don't emit cursor-control / line-redraw escapes we'd only have to scrub back
    # out. Kills the noise at the source, so captured output reads like a plain log.
    env = dict(base_env, TERM="dumb")
    try:
        proc = subprocess.Popen(
            child, stdin=slave, stdout=slave, stderr=slave,
            cwd=str(cwd) if cwd and not command.startswith("ssh") else None,
            env=env, start_new_session=True, close_fds=True)
    except (OSError, ValueError) as e:
        os.close(master); os.close(slave)
        return f"error: could not start session: {e}"
    os.close(slave)                      # parent keeps only the master end
    _SEQ += 1
    sid = f"s{_SEQ}"
    # Drain mode: "shell" -> deterministic marker draining; "raw" -> quiet-gap.
    # An explicit `raw` arg overrides the command-based guess (force one or the other).
    raw = args.get("raw")
    if raw is True:
        mode = "raw"
    elif raw is False:
        mode = "shell"
    else:
        mode = _mode_for(command)
    try:
        first = os.path.basename(shlex.split(command)[0]) if command else os.path.basename(where)
    except (ValueError, IndexError):
        first = ""
    _SESSIONS[sid] = {"proc": proc, "fd": master, "cmd": where,
                      "started": time.time(), "where": where,
                      "mode": mode, "nonce": f"{os.getpid()}_{_SEQ}",
                      "status_var": "$status" if first == "fish" else "$?",
                      "n": 0, "pending": None, "last": ""}
    banner = _clean(_drain(master, 1.5)) # let a prompt/banner appear
    _SESSIONS[sid]["last"] = banner
    head = f"session {sid} started ({where}, pid {proc.pid})."
    return head + (f"\n{banner}" if banner.strip() else "")


def _get(args):
    sid = (args.get("id") or "").strip()
    if not sid:
        return None, "error: this action needs an id (from a start)."
    sess = _SESSIONS.get(sid)
    if not sess:
        return None, f"error: no live session '{sid}' (start one, or list to see live ones)."
    return (sid, sess), None


def _send(args, cwd):
    got, err = _get(args)
    if err:
        return err
    sid, sess = got
    if not _alive(sess):
        tail = _clean(_reap(sid, sess))
        return (f"session {sid} has exited (rc {sess['proc'].returncode}); closed it."
                + (f"\n{tail}" if tail.strip() else ""))
    text = args.get("input", "")
    timeout = _timeout(args)

    # SHELL mode: after the command, send a SEPARATE marker line that prints
    # <mark><rc>. On its own line it runs after whatever the command was - a trailing
    # '&', a '# comment', a multi-line heredoc - none of which survive a '; printf'
    # suffix. We drain until the marker (deterministic completion + exit code), then
    # strip the echo + marker lines. Skipped (quiet-gap path instead) for raw mode, a
    # per-send raw=true, a bare keystroke, or when the last output is a password /
    # passphrase prompt (the input IS the secret; a marker line would be swallowed
    # into it or typed into the next prompt).
    last = sess.get("last") or ""
    secret = bool(_SECRET_PROMPT.search(last.rstrip("\n").rsplit("\n", 1)[-1]))
    marker_ok = (sess.get("mode") == "shell" and text.strip() != ""
                 and args.get("raw") is not True and not secret)
    if marker_ok:
        sess["n"] = sess.get("n", 0) + 1
        mark = f"{_MARK_PREFIX}{sess['nonce']}#{sess['n']}_"
        line = text.rstrip("\n")
        var = sess.get("status_var", "$?")
        full = f"{line}\nprintf '\\n{mark}%s\\n' \"{var}\"\n"
        echo = full.encode("utf-8", "replace")
        try:
            os.write(sess["fd"], echo)
        except OSError as e:
            return f"error: write to session {sid} failed: {e}"
        raw, rc, done = _drain_until(sess["fd"], mark, timeout, echo=echo)
        cleaned = _clean(raw)
        sess["last"] = cleaned
        out = _strip_marker(cleaned, mark, line).strip("\n")
        out = _cap(out)
        if not _alive(sess):
            _reap(sid, sess)
            return (out + f"\n[session {sid} exited (rc {sess['proc'].returncode})]").strip()
        if not done:
            sess["pending"] = (mark, line)
            sess["pend_misses"] = 0
            tail = f"[session {sid}: still running after {timeout:g}s - use read to get the rest]"
            return (out + "\n" + tail).strip() if out.strip() else tail
        sess["pending"] = None
        if rc == 0:
            return out.strip() if out.strip() else f"[session {sid}: ok, no output]"
        return (out + f"\n[exit {rc}]").strip()

    # RAW mode / bare keystroke / secret: quiet-gap drain, echo-aware.
    if not text.endswith("\n") and text != "":
        text += "\n"
    echo = text.encode("utf-8", "replace")
    try:
        os.write(sess["fd"], echo)
    except OSError as e:
        return f"error: write to session {sid} failed: {e}"
    out = _clean(_drain(sess["fd"], timeout, echo=b"" if secret else echo))
    sess["last"] = out
    out = _cap(out)
    if not _alive(sess):
        _reap(sid, sess)
        return (out + f"\n[session {sid} exited (rc {sess['proc'].returncode})]").strip()
    return out if out.strip() else f"[session {sid}: no output within {timeout:g}s]"


def _read(args, cwd):
    got, err = _get(args)
    if err:
        return err
    sid, sess = got
    timeout = _timeout(args)
    pend = sess.get("pending")
    rc_note = ""
    if pend:
        # A previous send timed out: its marker is still coming. Drain until it,
        # strip it, and report the exit code instead of leaking __LC_DONE_ lines.
        mark, line = pend
        raw, rc, done = _drain_until(sess["fd"], mark, timeout)
        out = _clean(raw)
        sess["last"] = out
        out = _strip_marker(out, mark, "").strip("\n")
        if done:
            sess["pending"] = None
            sess["pend_misses"] = 0
            rc_note = f"\n[done, exit {rc}]"
        else:
            misses = sess.get("pend_misses", 0) + 1
            if misses >= 2:
                # Second read timeout: stop waiting for the marker (a late one is still
                # filtered by the nonce-prefix strip on later reads). The command may
                # still be running, or it is waiting on input (prompt/heredoc left open).
                sess["pending"] = None
                sess["pend_misses"] = 0
                rc_note = (f"\n[session {sid}: no completion after 2 reads - stopped tracking "
                           "it; the command may still be running or waiting for input "
                           "(an open prompt/quote/heredoc). read again, send input, or Ctrl-C]")
            else:
                sess["pend_misses"] = misses
                rc_note = f"\n[session {sid}: still running after {timeout:g}s]"
    else:
        out = _clean(_drain(sess["fd"], timeout))
        sess["last"] = out
        base = _MARK_PREFIX + sess["nonce"]
        out = "\n".join(ln for ln in out.split("\n") if base not in ln)
    out = _cap(out)
    if not _alive(sess):
        _reap(sid, sess)
        return (out + f"\n[session {sid} exited (rc {sess['proc'].returncode})]").strip()
    if rc_note:
        return (out + rc_note).strip()
    return out if out.strip() else f"[session {sid}: no new output within {timeout:g}s]"


def _close(args, cwd):
    got, err = _get(args)
    if err:
        return err
    sid, sess = got
    proc = sess["proc"]
    if _alive(sess):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                _dbg_swallow()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                _dbg_swallow()
    _reap(sid, sess)
    return f"session {sid} closed."


def _list(args, cwd):
    if not _SESSIONS:
        return "no live sessions."
    now = time.time()
    lines = []
    for sid, sess in list(_SESSIONS.items()):
        state = "live" if _alive(sess) else f"exited(rc {sess['proc'].returncode})"
        age = int(now - sess["started"])
        lines.append(f"{sid}  {state}  (up {age}s)  {sess['cmd']}")
    return "\n".join(lines)


_ACTIONS = {"start": _start, "send": _send, "read": _read, "close": _close, "list": _list}


def run(args, cwd):
    action = (args.get("action") or "").strip()
    fn = _ACTIONS.get(action)
    if not fn:
        return f"error: unknown action '{action}' (start|send|read|close|list)."
    return fn(args, cwd)


def _sessions_cmd(agent, cfg, arg):
    print(_list({}, None))


def _close_all():
    for sid in list(_SESSIONS):
        try:
            _close({"id": sid}, None)
        except Exception:
            _dbg_swallow()


def setup(lc, cfg):
    # lc IS core's globals(); grab the output shaper (optional - we degrade to a
    # plain decode without it). setup runs driver-only = where run() also fires.
    if "_clean_captured" in lc:
        _H["_clean_captured"] = lc["_clean_captured"]
    # Same gpg-agent TTY refresh /connect uses: a GPG-subkey ssh key can then draw
    # its pinentry-curses prompt on the operator's terminal (works terminal-only +
    # Termux), not just a GUI popup. Optional - degrade to prior behaviour without it.
    if "_refresh_gpg_agent_tty" in lc:
        _H["_refresh_gpg_agent_tty"] = lc["_refresh_gpg_agent_tty"]
    # Operator-facing listing; tidy up any live sessions at exit.
    reg = lc.get("register_command")
    if reg:
        reg("/sessions", _sessions_cmd, "list live shell_session shells")
    try:
        import atexit
        atexit.register(_close_all)
    except Exception:
        _dbg_swallow()
