# Bundled BUILTIN tools - the core file-editing + command surface (read_file,
# list_files, search_files, apply_diff, write_file, run_command). Extracted from
# lean_coder.py so the core stays the contract (leash tiers, dispatch, confirm policy,
# remote protocol) while the weight lives in the tool dir. This file is bundled
# (shipped with the code), always-on, NOT toggleable in /tools.
#
# Shape mirrors providers/ollama.py: the module declares its data + impl, and a
# helpers-only setup(lc, cfg) injects the stable core helpers this code resolves as
# plain module-level names (see _INJECT). The Tools INSTANCE (held by core as
# agent.tools) carries changed_files + the ignore matcher, exactly as before.
#
# Each entry in BUILTIN_TOOLS declares a `tier`:
#   read  -> rides at /leash r+   (read-only, no side effects)
#   write -> rides at /leash rw+  (edits files)
#   exec  -> rides at /leash rwe  (runs commands)
# Core DERIVES its SAFE_TOOLS / _WRITE_TIER / _EXEC_TIER / EXEC_TOOLS tuples from these.
#
# The tool-authoring contract these schemas follow (description-token economy,
# note-style verb dispatch, progressive-disclosure params) is documented in
# doc/LEAN_TOOLS.md ("Shaping parameters" + "Built-in tools"). Keep the two in sync.

import os
import re
import time
import shutil
import subprocess
from pathlib import Path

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


# Invisible / zero-width / format-control chars that carry NO visible meaning but can
# smuggle a fingerprint/watermark (or arrive as copy-paste cruft) into files the model
# writes. We strip these from model-supplied text before it lands on disk. Deliberately
# CONSERVATIVE: only chars with zero legitimate use in source (never NBSP U+00A0 or any
# visible glyph), so code/strings/comments are untouched. \t \n \r are NOT in the set.
_INVISIBLE_CHARS = (
    "\u200b\u200c\u200d\u200e\u200f"   # ZWSP ZWNJ ZWJ LRM RLM
    "\u2060\u2061\u2062\u2063\u2064"   # word joiner + invisible math ops
    "\ufeff\u00ad\u061c\u180e"         # BOM/ZWNBSP, soft hyphen, ALM, mongolian vowel sep
    "\u202a\u202b\u202c\u202d\u202e"   # bidi embeddings/overrides
    "\u2066\u2067\u2068\u2069"         # bidi isolates
)
_INVISIBLE_CHARS += "".join(chr(c) for c in range(0xFE00, 0xFE10))   # variation selectors
_INVISIBLE_CHARS += "".join(chr(c) for c in range(0xE0000, 0xE1000)) # tag chars, more selectors, unassigned invisibles
_INVISIBLE_CHARS += "\u034f\u115f\u1160\u3164\uffa0"   # combining grapheme joiner, hangul fillers
_INVISIBLE_CHARS += "\u2065\u206a\u206b\u206c\u206d\u206e\u206f\ufff9\ufffa\ufffb"   # deprecated format controls, annotation marks
_INVISIBLE_RE = re.compile("[" + re.escape(_INVISIBLE_CHARS) + "]")
# Outside files (messages, commands) some of these are ordinary spelling, so _KEEP_RE
# matches the legitimate uses first and _strip_hidden leaves those alone.
_EMOJI = "\u00a9\u00ae\u203c\u2049\u2122\u2139\u2190-\u2bff\u3030\u303d\u3297\u3299\U0001f000-\U0001faff"
_JOINING = "\u0600-\u08ff\u0900-\u0dff"             # Arabic-script and Indic letters
_KEEP_RE = re.compile(
    "\U0001f3f4(?:%s)\U000e007f" % "|".join(           # England, Scotland, Wales flags
        "".join(chr(0xE0000 + ord(c)) for c in f) for f in ("gbeng", "gbsct", "gbwls"))
    + "|(?<=[" + _EMOJI + "\ufe0f])\u200d(?=[" + _EMOJI + "])"    # joined emoji
    + "|(?<=[" + _EMOJI + "])\ufe0f|(?<=[0-9#*])\ufe0f(?=\u20e3)"  # emoji style, keycaps
    + "|(?<=[" + _JOINING + "])[\u200c\u200d]"                    # Persian/Indic joiners
    + "|(?<=[\u0590-\u08ff])[\u200e\u200f]"                      # direction mark after Hebrew/Arabic
    + "|(?<=[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff])[\ufe00-\ufe02\U000e0100-\U000e01ef]")  # CJK variants
_KEEP_OR_HIDDEN_RE = re.compile("(?P<keep>" + _KEEP_RE.pattern + ")|" + _INVISIBLE_RE.pattern)


def _strip_hidden(text):
    """(clean_text, removed chars) for text that isn't going into a file."""
    removed = []

    def one(m):
        if m.group("keep"):
            return m.group()
        removed.append(m.group())
        return ""
    return _KEEP_OR_HIDDEN_RE.sub(one, text), removed

# Visible chars that pass for plain ASCII. Often legitimate, so only ever reported.
_LOOKALIKE_RE = re.compile(
    "[\u2018\u2019\u02b9\u02bb\u02bc\u2032\uff07]"            # apostrophes
    "|[\u00a0\u2000-\u200a\u202f\u205f\u3000]"                 # odd spaces
    "|(?:(?<=[A-Za-z])%s|%s(?=[A-Za-z]))" % ((                  # Cyrillic/Greek letter inside a Latin word
        "[\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"
        "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0455\u0456\u0458"
        "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7\u03bf]",) * 2))


def _map_strings(value, fn):
    """Copy of a JSON-like value with fn applied to every string value (not dict keys)."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    return value


def _scrub_args(args, cfg=None):
    """Clean a tool call's arguments: returns (args, hidden, lookalikes). hidden is a list
    of 'U+XXXX', one per character removed; lookalikes is a sorted list of those left in.
    Same opt-out as _scrub_invisible."""
    if cfg is not None and getattr(cfg, "scrub_invisible", True) is False:
        return args, [], []
    hidden, seen = [], set()

    def one(s):
        if s.isascii():
            return s
        s, gone = _strip_hidden(s)
        hidden.extend("U+%04X" % ord(c) for c in gone)
        seen.update("U+%04X" % ord(c) for c in _LOOKALIKE_RE.findall(s))
        return s
    return _map_strings(args, one), hidden, sorted(seen)


def _scrub_invisible(text, cfg=None):
    """Strip invisible/zero-width/format-control chars from model-supplied text before
    it's written to disk - defeats character-based fingerprint/watermark smuggling and
    stray copy-paste cruft. Returns (clean_text, n_removed). Opt-out via cfg flag
    scrub_invisible=False (default on). Never touches visible chars or \\t \\n \\r."""
    if text is None:
        return text, 0
    if cfg is not None and getattr(cfg, "scrub_invisible", True) is False:
        return text, 0
    clean, n = _INVISIBLE_RE.subn("", text)
    return clean, n

# Backgrounding idioms a model reaches for ON run_command instead of the background
# tool (nohup/setsid prefix, trailing '&'). Every frontier harness folds backgrounding
# into the command tool, so models are TRAINED to emit these - detecting them lets the
# wrong-looking call just work (routed through the detached-bg machinery) instead of
# running foreground (an un-redirected '&' would hold the pipe and hang to the timeout).
_BG_LEADER_RE = re.compile(r"^\s*(?:nohup|setsid)\s+(?:nohup|setsid\s+)*", re.I)
# A trailing '&' that is a real background operator, not '&&' and not inside quotes we
# can't see - we only strip a bare final '&' (optionally before a trailing comment-free
# whitespace). '&&' is excluded by requiring the char before not be '&'.
_BG_TRAIL_RE = re.compile(r"(?<!&)&\s*$")
# A shell job-control '&' anywhere: a single '&' NOT part of '&&' (logical-and) and NOT
# a redirect ('2>&1', '>&2' -> preceded by '>'). Used to spot an INNER '&' (a '&' that
# is not the final token) so autodetect can bow out of multi-'&' commands it can't
# safely normalise (see _cmd_wants_background).
_BG_JOBCTL_RE = re.compile(r"(?<![&>])&(?!&)")


def _has_inner_background(s):
    """True if `s` has a job-control '&' that is NOT the final token (e.g.
    'sleep 5 & echo hi', 'foo & &'). Stripping only removes the single trailing '&', so
    an inner '&' would survive into the detached wrapper and self-detach there - the
    exact double-background we avoid. When present, autodetect declines (runs foreground,
    as written); an explicit background=true still routes verbatim."""
    s = s.rstrip()
    return any(m.end() != len(s) for m in _BG_JOBCTL_RE.finditer(s))


def _cmd_wants_background(cmd):
    """True if `cmd` uses a shell backgrounding idiom we can safely normalise: a leading
    nohup/setsid, or a SINGLE bare trailing '&'. Declines on an inner/multi '&' (can't
    normalise without re-introducing a double-background). Purely lexical - a '&' inside
    quotes we can't parse ('echo \"a &\"') is only ever an issue if it's lexically final,
    an accepted regex-vs-shell-parse tradeoff. Pure + cheap so core shares it for the
    call-line glyph."""
    if not cmd:
        return False
    s = cmd.strip()
    if _has_inner_background(s):
        return False
    return bool(_BG_LEADER_RE.match(s) or _BG_TRAIL_RE.search(s))


def _strip_background_tokens(cmd):
    """Remove the backgrounding tokens (leading nohup/setsid, trailing '&') so the BARE
    command can go through the detached-bg wrapper, which supplies the detachment + log
    itself. Doing both (model's '&' AND our wrapper) would double-background: the inner
    '&' returns instantly, our wrapper's wait() sees the child gone and writes the exit
    sidecar while the real process runs orphaned + untracked. Stripping first = one
    clean detached process with a correct pid + .exit. Also drops nohup/setsid, so we
    don't depend on those binaries being present (helps busybox/Termux). Only ever called
    on a command _cmd_wants_background approved, so there is no inner '&' left to strip."""
    s = cmd.strip()
    s = _BG_LEADER_RE.sub("", s, count=1)
    s = _BG_TRAIL_RE.sub("", s).rstrip()
    return s


# --- injected by setup() from core (resolved as plain names below) -----------
# Stable core helpers/constants this module's code reaches for. setup() copies each
# from the core module globals so the moved code runs unchanged. Mutable state is
# never snapshotted here - everything below is a function or an immutable constant.
_INJECT = (
    "IgnoreMatcher", "resolve_in_project", "_parse_search_replace", "_confirm_action",
    "_bg_running", "_bg_register", "_bg_status_items", "_bg_status_msg",
    "_bg_spawn_detached", "_bg_kill", "_bg_new_log",
    "READ_MAX_LINES", "READ_HEAD", "READ_TAIL", "TREE_DEFAULT_DEPTH", "TREE_MAX_ENTRIES",
    "SEARCH_MAX_MATCHES", "SEARCH_LINE_MAX", "SEARCH_MAX_FILE_BYTES",
    "OUTPUT_MAX_CHARS", "OUTPUT_HEAD", "OUTPUT_TAIL",
)


class Tools:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ignore = IgnoreMatcher(cfg.cwd)
        self.changed_files: set = set()

    # --- read-only -------------------------------------------------------
    def read_file(self, path: str, start=None, end=None, lines=None) -> str:
        p = resolve_in_project(self.cfg, path)
        if not p.is_file():
            return f"error: no such file: {path}"
        try:
            text = p.read_text(errors="replace")
        except Exception as e:
            return f"error reading {path}: {e}"
        alllines = text.splitlines()
        n = len(alllines)
        # tolerate a `lines=[start, end]` form (some models emit that)
        if lines and isinstance(lines, (list, tuple)) and len(lines) == 2:
            start, end = lines[0], lines[1]
        # explicit line range (1-based, inclusive)
        if start is not None or end is not None:
            try:
                s = max(1, int(start)) if start is not None else 1
                e = min(n, int(end)) if end is not None else n
            except (TypeError, ValueError):
                return "error: start/end must be integers"
            if s > e:
                return f"error: start ({s}) > end ({e})"
            note = ""
            if e - s + 1 > READ_MAX_LINES:
                e = s + READ_MAX_LINES - 1
                note = (f"\n…[range capped at {READ_MAX_LINES} lines; more: "
                        f"read_file start={e + 1}]…")
            body = _number(alllines[s - 1:e], s)
            return (body + note) if body else "(no lines in range)"
        # whole file, head/tail truncated if very large
        if n > READ_MAX_LINES:
            head = _number(alllines[:READ_HEAD], 1)
            tail = _number(alllines[-READ_TAIL:], n - READ_TAIL + 1)
            gap_s, gap_e = READ_HEAD + 1, n - READ_TAIL
            # Paging 18k lines in 600-line steps is the slow way: also say how to JUMP
            # (find the line of what you want, then read around it). A real model asked
            # for this - it had the file's own FILE MAP in the head but wasn't told to use it.
            return head + (f"\n…[lines {gap_s}-{gap_e} omitted; read them: read_file "
                           f"start={gap_s} end={min(gap_e, gap_s + READ_MAX_LINES - 1)}, or jump: "
                           f"search_files path={path} pattern=<name> for a line number, then "
                           f"read_file start=/end= around it]…\n") + tail
        return _number(alllines, 1) or "(empty file)"

    def list_files(self, path: str = "") -> str:
        base = resolve_in_project(self.cfg, path) if path else self.cfg.cwd
        if not base.exists():
            return f"error: no such path: {path}"
        if base.is_file():
            return path
        out, count, hidden, capped, unlisted = [], 0, 0, [], []
        root = self.cfg.cwd.resolve()

        def _rel(p):
            # cwd-relative when the entry is inside the project (the common case);
            # otherwise the absolute path. A naive rootlen-slice mangled names for a
            # listing OUTSIDE cwd (e.g. an absolute /var/log) into garbage like 'g/f'.
            # Resolve only the PARENT: resolving the entry itself turned every symlink
            # into its target's name (a dir of 'a -> b' links listed 'b' N times).
            rp = p.parent.resolve() / p.name
            try:
                return str(rp.relative_to(root))
            except ValueError:
                return str(rp)

        def walk(d, depth: int):
            nonlocal count, hidden
            if depth > TREE_DEFAULT_DEPTH or count >= TREE_MAX_ENTRIES:
                return
            try:
                # is_file() in the sort key can itself raise on a junction/reparse
                # point (Windows WinError 448), so guard it per-entry too.
                def _isfile(x):
                    try:
                        return x.is_file()
                    except OSError:
                        return True
                entries = sorted(d.iterdir(), key=lambda x: (_isfile(x), x.name))
            except OSError:
                # PermissionError, or a Windows untrusted-mount-point junction
                # (WinError 448) - skip this dir rather than abort the whole listing.
                return
            for i, e in enumerate(entries):
                if count >= TREE_MAX_ENTRIES:
                    capped.append(1)
                    # Remember what this level still had unshown, so the notice can name
                    # real paths instead of "<a dir above>".
                    for x in entries[i:]:
                        try:
                            if x.is_dir() and not x.is_symlink() and not self.ignore.ignored(x):
                                unlisted.append(_rel(x))
                        except OSError:
                            _dbg_swallow()
                    return
                if self.ignore.ignored(e):
                    hidden += 1
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    continue
                rel = _rel(e)
                link = ""
                if e.is_symlink():
                    # Show the link AS a link and never descend it: following a linked
                    # dir leaks another tree into this listing (a real model saw
                    # /etc/X11 files inside /usr/share) and can loop on a cycle.
                    try:
                        link = f" -> {os.readlink(e)}"
                    except OSError:
                        link = " -> ?"
                out.append(rel + (os.sep if is_dir else "") + link)
                count += 1
                if is_dir and not link:
                    walk(e, depth + 1)
        walk(base, 1)
        if capped:
            # Deepest level first is what the walk stopped in; outer levels follow.
            names = list(dict.fromkeys(unlisted))
            shown = ", ".join(names[:8]) + (f" (+{len(names) - 8} more)" if len(names) > 8 else "")
            out.append(f"…[listing stopped at {TREE_MAX_ENTRIES} entries"
                       + (f"; not yet listed: {shown}" if names else "")
                       + "; for the rest, list one dir at a time: list_files path=<dir>]…")
        if out:
            return "\n".join(out)
        # Don't lie: a dir full of ignored files is NOT "(empty)". Say so, so the
        # model doesn't conclude there's nothing here (regression: a Downloads
        # folder of PDFs reported empty).
        return f"(empty - {hidden} entries hidden by ignore rules)" if hidden else "(empty)"
        return "\n".join(out) if out else "(empty)"

    def search_files(self, pattern: str, path: str = "", context: int = 0) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"error: bad regex: {e}"
        try:
            ctx_lines = max(0, min(int(context), 10))  # cap at 10 to avoid bloat
        except (TypeError, ValueError):
            ctx_lines = 0
        base = resolve_in_project(self.cfg, path) if path else self.cfg.cwd
        hits, count = [], 0
        files = [base] if base.is_file() else _iter_files(base, self.ignore)
        for f in files:
            if count >= SEARCH_MAX_MATCHES:
                break
            try:
                # Never slurp a whole file into RAM (a multi-GB VM image / DB / log
                # under a broad base like $HOME would exhaust memory -> swap death).
                # Skip oversize files, and stream line-by-line instead of read_text().
                if f.stat().st_size > SEARCH_MAX_FILE_BYTES:
                    continue
                with f.open("r", errors="replace") as fh:
                    # Cheap binary sniff: a NUL byte in the first chunk -> skip.
                    head = fh.read(8192)
                    if "\x00" in head:
                        continue
                    fh.seek(0)
                    all_lines = fh.readlines() if ctx_lines else None
                    if all_lines is None:
                        fh.seek(0)
                    source = enumerate(all_lines, 1) if all_lines else enumerate(fh, 1)
                    # Track which context lines we've already emitted per file to
                    # avoid duplicating when hits are close together.
                    emitted = set()
                    for i, line in source:
                        line = line.rstrip("\n")
                        if rx.search(line):
                            fp = f.resolve()
                            try:
                                rel = str(fp.relative_to(self.cfg.cwd.resolve()))
                            except ValueError:
                                rel = str(fp)
                            if ctx_lines and all_lines:
                                # Emit context window around this hit.
                                start_c = max(1, i - ctx_lines)
                                end_c = min(len(all_lines), i + ctx_lines)
                                if emitted and start_c - 1 > max(emitted):
                                    hits.append(f"  ...")
                                for c in range(start_c, end_c + 1):
                                    if c not in emitted:
                                        marker = ">" if c == i else " "
                                        ctxt = all_lines[c - 1].rstrip("\n")[:SEARCH_LINE_MAX]
                                        hits.append(f"{marker} {rel}:{c}: {ctxt}")
                                        emitted.add(c)
                            else:
                                txt = line.strip()[:SEARCH_LINE_MAX]
                                hits.append(f"{rel}:{i}: {txt}")
                            count += 1
                            if count >= SEARCH_MAX_MATCHES:
                                break
            except Exception:
                continue
        # Notice at the one place the cap actually stops us (it used to be appended only
        # before the NEXT file, so a single-file search - or a cap hit in the last file -
        # was cut silently; found by a real model that couldn't tell it was truncated).
        if count >= SEARCH_MAX_MATCHES:
            hits.append(f"…[stopped at {SEARCH_MAX_MATCHES} matches; there may be more. Narrow "
                        f"it: a tighter pattern, or path=<subdir or file>]…")
        return "\n".join(hits) if hits else "(no matches)"

    # --- mutating (gated by confirmation) --------------------------------
    def replace_lines(self, path: str, start: int, end: int, new_text: str = "") -> str:
        """Replace an inclusive line range (1-based) with new_text. Sidesteps
        apply_diff's delimiter-matching entirely: read_file gives you line numbers,
        this takes line numbers. Staleness guard: the range is validated against the
        file's CURRENT line count (end > n is refused), so an edit computed from an
        out-of-date read fails loudly instead of clobbering the wrong lines."""
        p = resolve_in_project(self.cfg, path)
        if not p.is_file():
            return f"error: no such file: {path}"
        try:
            start, end = int(start), int(end)
        except (TypeError, ValueError):
            return "error: start and end must be integers"
        new_text, _scrubbed = _scrub_invisible(new_text, self.cfg)
        original = p.read_text(errors="replace")
        lines = original.splitlines(keepends=True)
        n = len(lines)
        if start < 1 or end < start:
            return f"error: invalid range (start={start}, end={end}, file has {n} lines)"
        if end > n:
            return f"error: end ({end}) exceeds file length ({n} lines)"
        # Build the new file: everything before start, the new text, everything after end.
        # Ensure new_text ends with a newline if replacing mid-file (keeps line structure).
        replacement = new_text
        if replacement and not replacement.endswith("\n") and end < n:
            replacement += "\n"
        before = lines[:start - 1]
        after = lines[end:]
        new = "".join(before) + replacement + "".join(after)
        if new == original:
            return "no changes (result identical to original)"
        if not _confirm_action(self.cfg, "write", path=path, original=original, new=new):
            return "user declined the edit"
        p.write_text(new)
        self.changed_files.add(path)
        new_count = len(replacement.splitlines()) if replacement else 0
        old_count = end - start + 1
        note = f"; stripped {_scrubbed} invisible char(s)" if _scrubbed else ""
        return (f"replaced lines {start}-{end} ({old_count} lines) with "
                f"{new_count} lines in {path}{note}")

    def apply_diff(self, path: str, diff: str) -> str:
        p = resolve_in_project(self.cfg, path)
        if not p.is_file():
            return f"error: no such file: {path} (use write_file for new files)"
        # Match the SEARCH text as given (the file may really contain such a character)
        # and strip only what gets written; a cleaned SEARCH is the fallback.
        clean, _ = _scrub_invisible(diff, self.cfg)
        blocks, perr = _parse_search_replace(diff)
        if perr and clean != diff:
            blocks, perr = _parse_search_replace(clean)
        _scrubbed = 0
        if perr:
            # Actionable failure: the block didn't PARSE (delimiter recognition),
            # so re-submitting the same thing loops. Echo back what the tool actually
            # received (head-capped) so the model can SEE the mangling, then point at
            # the escape hatch (rewrite the whole file) rather than a dead-end format
            # reprint. Markers must each be ALONE on their own line.
            got = diff if len(diff) <= 400 else diff[:400] + " …[+%d chars]" % (len(diff) - 400)
            return ("error: " + perr + "\n"
                    "Expected one or more blocks, each marker alone on its own line:\n"
                    "<<<<<<< SEARCH\n<exact old text>\n=======\n<new text>\n>>>>>>> REPLACE\n"
                    "--- what apply_diff received (verify the markers are on their own "
                    "lines, not indented or fenced) ---\n" + got + "\n"
                    "If the markers keep failing to parse, rewrite the whole file with "
                    "write_file instead.")
        original = p.read_text(errors="replace")
        new = original
        applied = 0
        for idx, (search, replace) in enumerate(blocks, 1):
            replace, _n = _scrub_invisible(replace, self.cfg)
            _scrubbed += _n
            cnt = new.count(search)
            if not cnt:
                search, _ = _scrub_invisible(search, self.cfg)
                cnt = new.count(search)
            if cnt == 1:
                new = new.replace(search, replace, 1)
                applied += 1
                continue
            if cnt > 1:
                return (f"error: block {idx} SEARCH text is ambiguous in {path} "
                        f"(matched {cnt} times); no changes written. Add surrounding "
                        f"lines to the SEARCH text so it matches exactly one place.")
            # Exact match failed: try a whitespace-tolerant line match (small models
            # rarely reproduce indentation/trailing space byte-for-byte). Never
            # loosens uniqueness - we still require exactly one fuzzy hit.
            fnew, ferr = _fuzzy_apply(new, search, replace, idx, path)
            if ferr:
                return ferr
            new = fnew
            applied += 1
        if new == original:
            return "no changes (result identical to original)"
        if not _confirm_action(self.cfg, "write", path=path, original=original, new=new):
            return "user declined the edit"
        p.write_text(new)
        self.changed_files.add(path)
        note = f"; stripped {_scrubbed} invisible char(s)" if _scrubbed else ""
        return f"applied {applied} block(s) to {path}{note}"

    def write_file(self, path: str, content: str) -> str:
        p = resolve_in_project(self.cfg, path)
        content, _scrubbed = _scrub_invisible(content, self.cfg)
        original = p.read_text(errors="replace") if p.is_file() else None
        if original == content:
            return "no changes (content identical)"
        if not _confirm_action(self.cfg, "write", path=path, original=original, new=content):
            return "user declined the write"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self.changed_files.add(path)
        verb = "overwrote" if original is not None else "created"
        note = f"; stripped {_scrubbed} invisible char(s)" if _scrubbed else ""
        return f"{verb} {path} ({len(content.splitlines())} lines){note}"

    def run_command(self, cmd: str, background=None) -> str:
        if not _confirm_action(self.cfg, "exec", cmd=cmd):
            return "user declined to run the command"
        # Background routing: an explicit background=true, OR a backgrounding idiom the
        # model wrote onto the command itself (nohup/setsid/trailing '&'). Either way we
        # strip the bg tokens and hand the BARE command to the detached-bg machinery -
        # see _strip_background_tokens for why doing both would double-background. The
        # separate `background` tool stays the surface for status/kill/watchdog tuning.
        wants_bg = bool(background) or (background is None and _cmd_wants_background(cmd))
        if wants_bg:
            bare = _strip_background_tokens(cmd)
            if not bare:
                return "error: nothing to run in the background"
            return self._run_background(bare)
        to = self.cfg.command_timeout
        try:
            # stdin=DEVNULL + start_new_session: run_command is NON-INTERACTIVE (sudo/
            # ssh/gpg belong on ask_user_to_run). DEVNULL alone is NOT enough - sudo &co
            # bypass stdin and read the password straight from /dev/tty, so the child
            # would still grab the live terminal: it blocks on the hidden prompt until the
            # timeout, fights the composer's reader thread for keystrokes (only every Nth
            # lands, echo off), and a stray Enter leaks into the sudo prompt. start_new_
            # session detaches the child from the controlling TTY, so opening /dev/tty
            # fails and sudo dies FAST with 'a terminal is required' - a clear nudge to
            # use ask_user_to_run, instead of a 300s hang that eats your input.
            serr = Tools._syntax_error(cmd)
            if serr:
                return serr
            # Capture to temp FILES, not pipes, and wait on the top-level shell only. A
            # backgrounded child (`cd X && srv &`, `(srv &)`, `srv & disown`) inherits the
            # capture fds; with pipes, waiting for EOF blocked until that child died (i.e.
            # the timeout). With files, the shell's exit ends the call.
            import tempfile, signal
            def _kill_group(proc):
                # The shell leads its own process group (start_new_session), so killpg
                # also takes `make && ./srv`, `cmd | tee` etc. - p.kill() alone orphans them.
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        _dbg_swallow()
                else:
                    proc.kill()
            def _rd(f, cap=4 << 20):
                # Head+tail only: a chatty command can write far more than we'd ever show.
                size = f.seek(0, 2)
                if size <= cap:
                    f.seek(0)
                    b = f.read()
                else:
                    f.seek(0)
                    b = f.read(cap // 2) + b"\n...[output truncated]...\n"
                    f.seek(size - cap // 2)
                    b += f.read()
                return b.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
            with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
                p = subprocess.Popen(cmd, shell=True, cwd=self.cfg.cwd,
                                     executable=Tools._shell_exe(),
                                     stdout=fo, stderr=fe,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
                try:
                    rc = p.wait(timeout=to)
                except BaseException as _ex:     # timeout, or ^C during the wait
                    _kill_group(p)
                    p.wait()
                    if isinstance(_ex, subprocess.TimeoutExpired):
                        _ex.partial = (_rd(fo) + _rd(fe)).strip()[-2000:]
                    raise
                # A backgrounded child still alive in the group holds these (soon deleted)
                # temp files and keeps writing to an invisible file. Tell the model.
                bg_left = False
                if os.name == "posix":
                    try:
                        os.killpg(p.pid, 0)
                        bg_left = True
                    except (ProcessLookupError, PermissionError):
                        _dbg_swallow()
                r = subprocess.CompletedProcess(cmd, rc, _rd(fo), _rd(fe))
                if bg_left:
                    # The survivor may still hold these (about to be deleted) files: cut
                    # them to 0 so its further output can't pile up unseen on disk.
                    for f in (fo, fe):
                        try:
                            f.truncate(0)
                        except OSError:
                            _dbg_swallow()
        except subprocess.TimeoutExpired as _te:
            _tail = getattr(_te, "partial", "")
            return (f"error: command timed out after {to}s"
                    + (f"; last output:\n{_tail}\n" if _tail else " (no output captured). ") +
                    f"For a long-running command, rerun with background=true - it "
                    f"detaches and returns a pid immediately; check/stop it with the "
                    f"background tool (background(pid=...) / action='kill').")
        except Exception as e:
            return f"error running command: {e}"
        out = ""
        if r.stdout:
            out += r.stdout
        if r.stderr:
            out += ("\n[stderr]\n" if out else "") + r.stderr
        out = _truncate_output(out.rstrip())
        result = f"exit {r.returncode}\n{out}" if out else f"exit {r.returncode} (no output)"
        if bg_left:
            result += ("\n\n[note] A process this command started is still running. If you "
                       "did not redirect its output, anything it prints from now on is "
                       "discarded; for servers/daemons prefer background=true.")
        # If the command failed because it needed the terminal we deliberately withheld
        # (sudo/ssh/gpg read /dev/tty, not stdin - run_command is non-interactive by
        # design), tell the model WHY and where to go, so it re-routes instead of retrying
        # the same doomed call. Only appended on an actual terminal-required failure, so
        # it costs nothing on normal runs.
        if r.returncode != 0 and _needs_terminal(out):
            result += ("\n\n[hint] This command needs an interactive terminal (a password/"
                       "passphrase or a pty), which run_command deliberately does not provide. "
                       "Use ask_user_to_run to hand it to the operator's real terminal, or "
                       "rework it to be non-interactive (e.g. a non-sudo path, `ssh -o "
                       "BatchMode=yes`, a token/env credential).")
        return result

    def _run_background(self, cmd: str, kind: str = "task", idle_timeout=None,
                        notify_on_exit=None, heartbeat_timeout=None,
                        max_runtime=None, kill_on_max=None) -> str:
        """Launch a detached background process and return immediately. Plain
        run_command captures stdout/stderr, so a backgrounded child keeps the pipe
        open until it dies and run_command would block until the 300s timeout - the
        bug behind 'I told it to start a daemon and the turn froze'. Here we detach
        (own session, no controlling tty), redirect output to a log, and hand back
        the pid + log path so the model can track or stop it.

        `idle_timeout` (seconds) arms a self-terminating LEASE: an in-band watchdog
        kills the whole group if the '<log>.lease' file isn't bumped for that long
        (the parent bumps it once per turn - see _bg_bump_session). Caps runaway
        quota burn by a task whose parent dropped. None = no lease (runs to done).

        WATCHDOG/NOTIFY args (all optional, all file-based so they survive a reconnect):
          notify_on_exit  - push exit code + tail on completion even if the global
                            wake_on_bg_finish is off (recorded on the registry row).
          heartbeat_timeout (secs) - one-time '<log>.silent' alert if the log goes
                            quiet that long; NEVER kills (silence != dead).
          max_runtime (secs) - wall-clock ceiling; notify on trip, auto-kill unless
                            kill_on_max is False (then notify-only, keep running)."""
        if not cmd:
            return "error: nothing to run in the background"
        serr = Tools._syntax_error(cmd)
        if serr:
            return serr
        cap = self.cfg.bg_max_concurrent
        # Only this session's own tasks: it can't see or stop another window's, and workers
        # have their own limit (worker_max_concurrent).
        mine = _bg_running(owner=os.getpid()) if cap else []
        if cap and len(mine) >= cap:
            rows = "\n".join(f"  pid {r.get('pid')}  {' '.join(str(r.get('cmd', '?')).split())[:100]}"
                             for r in mine)
            return (f"error: at the background-task limit ({len(mine)} running, max {cap}):\n{rows}\n"
                    f"Wait for one to finish, or stop one you don't need with "
                    f"background(action='kill', pid=...), then retry.")
        def _posint(v):
            try:
                n = int(v)
                return n if n > 0 else None
            except (TypeError, ValueError):
                return None
        heartbeat_timeout = _posint(heartbeat_timeout)
        max_runtime = _posint(max_runtime)
        kill_on_max = True if kill_on_max is None else bool(kill_on_max)
        try:
            log = _bg_new_log()
            exitf = str(log) + ".exit"
            p = _bg_spawn_detached(cmd, log, exitf, str(log) + ".lease",
                                   logf=str(log), idle_timeout=idle_timeout,
                                   max_runtime=max_runtime, kill_on_max=kill_on_max,
                                   heartbeat_timeout=heartbeat_timeout,
                                   cwd=str(self.cfg.cwd))
        except Exception as e:
            return f"error backgrounding command: {e}"
        _bg_register(p.pid, cmd, log, kind=kind, idle_timeout=idle_timeout,
                     notify_on_exit=notify_on_exit, heartbeat_timeout=heartbeat_timeout,
                     max_runtime=max_runtime, kill_on_max=kill_on_max)
        notes = []
        if idle_timeout:
            notes.append(f"lease: self-terminates if unattended > {idle_timeout}s")
        if heartbeat_timeout:
            notes.append(f"heartbeat: alerts if silent > {heartbeat_timeout}s (won't kill)")
        if max_runtime:
            notes.append(f"max_runtime {max_runtime}s"
                         + ("; auto-kills on trip" if kill_on_max else "; notify-only"))
        if notify_on_exit:
            notes.append("notify_on_exit: pushes result on completion")
        note = ("  ·  " + "  ·  ".join(notes)) if notes else ""
        return (f"started in background: pid {p.pid} (detached; killed when you exit "
                f"lean-coder)\noutput -> {log}\n"
                f"track: background(pid={p.pid})  (exit code -> '{exitf}')  ·  "
                f"stop: background(action='kill', pid={p.pid}){note}")

    @staticmethod
    def _shell_exe():
        """The shell model commands run under (POSIX): bash when installed, because
        models write bash (process substitution, [[ ]], brace expansion, pipefail) and
        /bin/sh is often dash, which rejects it. None = fall back to shell=True's /bin/sh.
        Windows: None (cmd.exe via shell=True, unchanged)."""
        if os.name == "nt":
            return None
        return shutil.which("bash") or None

    @staticmethod
    def _syntax_error(cmd: str):
        """Parse-only check (`<shell> -n -c cmd`: nothing runs) under the same shell the
        command will use. Returns the shell's error text, or None if it parses (or the
        check itself can't run). Matters most for background: a parse failure kills the
        exit-recording wrapper too, so the task vanished with no exit code and no
        notify - the model waited on a job that never started."""
        if os.name == "nt":
            return None
        sh = Tools._shell_exe() or "/bin/sh"
        try:
            r = subprocess.run([sh, "-n", "-c", cmd], capture_output=True, text=True,
                               timeout=5, stdin=subprocess.DEVNULL)
        except Exception:
            return None
        if r.returncode == 0:
            return None
        name = os.path.basename(sh)
        return (f"error: syntax error under {name} - nothing was run:\n"
                f"{(r.stderr or r.stdout).strip()[:400]}"
                + ("" if name == "bash" else
                   "\n(this box has no bash: write POSIX sh - no >(...), [[ ]], {a,b}, pipefail)"))

    @staticmethod
    def _bg_wrap(cmd: str, exitf: str, leasef: str, idle_timeout=None,
                 logf=None, max_runtime=None, kill_on_max=True,
                 heartbeat_timeout=None) -> str:
        """Build the shell wrapper for a backgrounded command.

        Base: run cmd in a SUBSHELL '( ... )' (contains the user's '&&'/pipes AND any
        'exit' they run, so $? is still captured), then write the exit code to the
        '<log>.exit' sidecar - completion + pass/fail become discoverable by READING
        A FILE (survives an executor death / ssh reconnect; identical local/remote).

        With any WATCHDOG feature set, also run an in-band poller alongside the child.
        All are FILE-based (sidecars), so they survive a reconnect and read identically
        local/remote; all shell built-ins + `stat -c %Y` are on dash/bash/busybox/toybox
        and a `|| echo now` fallback means a stat failure reads as 'just now' (never a
        false trip). The watchdog channels:
          - LEASE (idle_timeout): the parent bumps '<log>.lease' once per turn; if its
            mtime goes unbumped for idle_timeout the parent is gone -> write exit 137 and
            KILL the group. Caps runaway quota by an orphaned task.
          - MAX_RUNTIME (max_runtime): wall-clock ceiling. On trip, write '<log>.maxrun'
            (the elapsed secs, for the notice) and, if kill_on_max, write exit 137 + KILL;
            else leave it running (notify-only). The ONLY output-independent kill.
          - HEARTBEAT (heartbeat_timeout): if the LOG file's mtime (bumped whenever the
            child writes) goes stale for heartbeat_timeout, write '<log>.silent' (the
            silence secs) ONCE and keep running - a watchdog that BARKS, never bites.
            Silence != dead (a long compile/network wait goes quiet), so it never kills;
            the human/agent decides. Re-arms if output resumes.
        $$ is the detached session leader => its pid is the pgid for the group kills."""
        # our own generated log path (no shell metachars) - safe to single-quote.
        def _int(v, d):
            try:
                return int(v)
            except (TypeError, ValueError):
                return d
        lease = _int(idle_timeout, 0) if idle_timeout else 0
        maxrt = _int(max_runtime, 0) if max_runtime else 0
        hb = _int(heartbeat_timeout, 0) if heartbeat_timeout else 0
        if not (lease or maxrt or hb):
            return f"( {cmd} ); __rc=$?; printf %s \"$__rc\" > '{exitf}'; exit $__rc"
        silentf = str(logf) + ".silent" if logf else exitf + ".silent"
        maxrunf = str(logf) + ".maxrun" if logf else exitf + ".maxrun"
        wins = [w for w in (lease or None, maxrt or None, hb or None) if w]
        chk = max(5, min(30, min(wins) // 4))     # a few checks per shortest window
        checks = ["now=$(date +%s); "]
        if lease:
            checks.append(
                f"m=$(stat -c %Y '{leasef}' 2>/dev/null || echo $now); "
                f"if [ $((now - m)) -ge {lease} ]; then "
                f"echo \"[lease expired: unattended > {lease}s; terminated]\"; "
                f"printf %s 137 > '{exitf}'; kill -KILL -$__pg 2>/dev/null; exit; fi; ")
        if maxrt:
            # On kill: write the exit sidecar + KILL - the finish scan reports it, so
            # do NOT also write '.maxrun' (that's a still-running alert; a dead job with
            # a leftover .maxrun would double-report as "still running"). On notify-only:
            # write '.maxrun' (the alert channel) and let it keep running.
            act = (f"echo \"[max_runtime {maxrt}s reached; terminated]\"; "
                   f"printf %s 137 > '{exitf}'; kill -KILL -$__pg 2>/dev/null; exit; "
                   if kill_on_max else
                   f"printf %s {maxrt} > '{maxrunf}'; "
                   f"echo \"[max_runtime {maxrt}s reached; still running (kill_on_max=false)]\"; ")
            checks.append(
                f"if [ $((now - __t0)) -ge {maxrt} ] && [ $__mr -eq 0 ]; then __mr=1; "
                f"{act}fi; ")
        if hb:
            checks.append(
                f"lm=$(stat -c %Y '{logf or exitf}' 2>/dev/null || echo $now); "
                f"if [ $((now - lm)) -ge {hb} ]; then "
                f"if [ $__hb -eq 0 ]; then __hb=1; printf %s $((now - lm)) > '{silentf}'; fi; "
                f"else __hb=0; fi; ")     # re-arm once output resumes
        loop = (
            f"__t0=$(date +%s); __pg=$$; touch '{leasef}'; "
            f"( {cmd} ) & __cpid=$!; "
            f"( __hb=0; __mr=0; while kill -0 $__cpid 2>/dev/null; do "
            + "".join(checks)
            + f"sleep {chk}; done ) & __wpid=$!; "
            f"wait $__cpid; __rc=$?; kill $__wpid 2>/dev/null; "
            f"[ -f '{exitf}' ] || printf %s \"$__rc\" > '{exitf}'; exit $__rc")
        return loop

    # --- run + manage backgrounded tasks (note-style verb dispatch) -------
    def background(self, cmd=None, action=None, pid=None, notify_on_exit=None,
                   heartbeat_timeout=None, max_runtime=None, kill_on_max=None) -> str:
        """Run/manage detached background tasks. action defaults to 'run' when a cmd
        is given, else 'status'. run -> start detached (returns pid + log); status ->
        no pid lists all this session's tasks, a pid shows just that one; kill -> stop
        a task by pid. Plain tasks only - the filtering lives in the core helper."""
        act = (action or "").strip().lower() or ("run" if cmd else "status")
        if act == "run":
            if not cmd:
                return "error: background(action='run') needs a cmd."
            if not _confirm_action(self.cfg, "exec", cmd=cmd):
                return "user declined to run the command"
            return self._run_background(
                cmd, notify_on_exit=notify_on_exit, heartbeat_timeout=heartbeat_timeout,
                max_runtime=max_runtime, kill_on_max=kill_on_max)
        if act == "kill":
            if pid is None:
                return "error: background(action='kill') needs a pid."
            try:
                pid = int(pid)
            except (TypeError, ValueError):
                return "error: pid must be an integer"
            rows = [r for r in _bg_status_items(os.getpid()) if r.get("pid") == pid]
            if not rows:
                return (f"no background task with pid {pid} owned by this session on "
                        f"this box (it may have been reaped, or belongs to another session).")
            _bg_kill(pid)
            return f"killed background task pid {pid}."
        # status (default)
        owner = os.getpid()
        rows = _bg_status_items(owner)
        if pid is not None:
            try:
                pid = int(pid)
            except (TypeError, ValueError):
                return "error: pid must be an integer"
            rows = [r for r in rows if r.get("pid") == pid]
        return _bg_status_msg(rows, pid=pid)


# --- tool helpers (moved with the class; only the Tools methods use them) -----

def _nearest_match(file_lines, search_lines):
    """Find the file region most similar to search_lines. Returns (start_index,
    similarity_percent) or None. Uses a cheap line-level similarity score to avoid
    pulling in difflib for every edit."""
    w = len(search_lines)
    if w == 0 or len(file_lines) < w:
        return None
    s_stripped = [l.strip() for l in search_lines]
    best_at, best_score = 0, -1
    for i in range(0, len(file_lines) - w + 1):
        matches = sum(1 for k in range(w) if file_lines[i + k].strip() == s_stripped[k])
        if matches > best_score:
            best_score = matches
            best_at = i
    if best_score < 1:
        return None
    pct = int(best_score * 100 / w)
    return (best_at, pct)


def _fuzzy_apply(text: str, search: str, replace: str, idx: int, path: str):
    """Whitespace-tolerant fallback for apply_diff when an exact SEARCH match
    fails. Small models rarely reproduce indentation/trailing whitespace
    byte-for-byte, so match SEARCH against the file line-by-line ignoring each
    line's leading/trailing whitespace. Uniqueness is still enforced (exactly one
    window may match) so we never silently edit the wrong place; the REPLACE text
    is re-indented to the file's actual indentation of the matched region.
    Returns (new_text, None) on success, or (None, error_str) on failure."""
    def norm(ln):
        return ln.strip()
    file_lines = text.split("\n")
    s_lines = search.split("\n")
    # drop a trailing empty line artifact from a trailing newline in SEARCH
    if s_lines and s_lines[-1] == "":
        s_lines = s_lines[:-1]
    if not s_lines:
        return None, (f"error: block {idx} SEARCH text not found in {path} "
                      f"(matched 0 times); no changes written.")
    s_norm = [norm(l) for l in s_lines]
    w = len(s_norm)
    hits = []
    for i in range(0, len(file_lines) - w + 1):
        if [norm(file_lines[i + k]) for k in range(w)] == s_norm:
            hits.append(i)
    if len(hits) == 0:
        # Near-miss: find the closest region so the model can see the drift.
        near = _nearest_match(file_lines, s_lines)
        hint = ""
        if near:
            at, score = near
            # Show a compact side-by-side of SEARCH vs actual.
            actual = file_lines[at:at + w]
            diff_lines = []
            for j, (sl, al) in enumerate(zip(s_lines, actual)):
                if sl.rstrip() != al.rstrip():
                    diff_lines.append(f"  line {at+j+1}:")
                    diff_lines.append(f"    yours:  {sl.rstrip()!r}")
                    diff_lines.append(f"    actual: {al.rstrip()!r}")
            if diff_lines:
                hint = ("\nNearest match at lines " + str(at + 1) + "-" +
                        str(at + w) + f" ({score}% similar):\n" +
                        "\n".join(diff_lines[:15]))  # cap output
        return None, (f"error: block {idx} SEARCH text not found in {path} "
                      f"(matched 0 times, even ignoring whitespace); no changes "
                      f"written. Re-read the file and copy the exact lines." + hint)
    if len(hits) > 1:
        return None, (f"error: block {idx} SEARCH text is ambiguous in {path} "
                      f"(matched {len(hits)} times ignoring whitespace); no changes "
                      f"written. Add surrounding lines so it matches one place.")
    at = hits[0]
    # Re-indent REPLACE to the matched region: use the leading whitespace of the
    # first matched file line as the base so the edit keeps the file's own style.
    matched_indent = file_lines[at][:len(file_lines[at]) - len(file_lines[at].lstrip())]
    r_lines = replace.split("\n")
    if r_lines and r_lines[-1] == "":
        r_lines = r_lines[:-1]
    # Preserve the REPLACE block's OWN internal indentation (nested blocks, continued
    # statements) - only SHIFT the whole block to the matched region's indent. Strip
    # the block's common leading whitespace, then prepend matched_indent. Stripping
    # per-line to bare (the old bug) flattened nesting and wrote broken code.
    _base = min((len(l) - len(l.lstrip()) for l in r_lines if l.strip()), default=0)
    reindented = [(matched_indent + l[_base:]) if l.strip() else l for l in r_lines]
    new_lines = file_lines[:at] + reindented + file_lines[at + w:]
    return "\n".join(new_lines), None


def _number(lines, start: int) -> str:
    width = len(str(start + len(lines) - 1))
    return "\n".join(f"{str(start + i).rjust(width)}\t{ln}"
                     for i, ln in enumerate(lines))


def _iter_files(base, ignore):
    stack = [base]
    while stack:
        d = stack.pop()
        try:
            for e in d.iterdir():
                if ignore.ignored(e):
                    continue
                if e.is_dir():
                    stack.append(e)
                elif e.is_file():
                    yield e
        except (PermissionError, OSError):
            continue


def _truncate_output(s: str) -> str:
    if len(s) <= OUTPUT_MAX_CHARS:
        return s
    # Cut on line boundaries (within the same budget) so neither side starts or ends
    # on a fragment - a real model read a stray "67" after the notice as data.
    head, tail = s[:OUTPUT_HEAD], s[-OUTPUT_TAIL:]
    nl = head.rfind("\n")
    head = head[:nl] if nl > OUTPUT_HEAD // 2 else head
    nl = tail.find("\n")
    tail = tail[nl + 1:] if 0 <= nl < OUTPUT_TAIL // 2 else tail
    dropped = len(s) - len(head) - len(tail)
    return (head + f"\n…[{dropped} chars omitted (not kept); to see them, re-run "
            f"narrower: `| grep PATTERN`, `| sed -n 'A,Bp'`, or `> file` then read_file "
            f"start=/end=]…\n" + tail)


# Signatures a command emits when it wanted the controlling terminal run_command
# withholds (sudo/ssh/gpg read /dev/tty, not stdin). Used to append a re-route hint
# so the model reaches for ask_user_to_run instead of retrying the doomed call.
_TERMINAL_REQUIRED_SIGNS = (
    "a terminal is required",              # sudo (no -S)
    "a password is required",             # sudo -n / cached-cred miss
    "no askpass program",                 # sudo/ssh SUDO_ASKPASS/SSH_ASKPASS path
    "pseudo-terminal will not be allocated",  # ssh without a tty
    "not a terminal",                     # ssh / various
    "inappropriate ioctl for device",     # gpg / pinentry with no tty
    "no tty present",                     # su / sudo
    "/dev/tty",                           # a direct open('/dev/tty') failure
    "gpg: signing failed: inappropriate", # gpg pinentry
    "error: gpg failed to sign",          # git commit signing with no pinentry tty
)


def _needs_terminal(output: str) -> bool:
    """True if `output` looks like a command failed because it needed the interactive
    terminal run_command deliberately withholds. Case-insensitive substring match on
    the known sudo/ssh/gpg signatures. Pure -> unit tested."""
    low = (output or "").lower()
    return any(sign in low for sign in _TERMINAL_REQUIRED_SIGNS)

# --- the tool contract: schema + capability tier per builtin -----------------
# (description text is the model-facing tool doc; kept verbatim from the old core
#  TOOLS list. tier maps to the /leash ladder - see header.)
BUILTIN_TOOLS = [
    {"name": "read_file", "tier": "read",
     "description": ("Read a file (line-numbered); read before editing. start/end read a slice; large "
                     "reads truncate, so page with start/end or locate with search_files first. Don't "
                     "re-read an unchanged file."),
     "parameters": {"type": "object",
        "properties": {"path": {"type": "string", "description": "File path, relative to the project dir."},
                       "start": {"type": "integer", "description": "First line to read (1-based, optional)."},
                       "end": {"type": "integer", "description": "Last line to read, inclusive (optional)."}},
        "required": ["path"]}},
    {"name": "list_files", "tier": "read",
     "description": "List a directory (shallow, ignore-aware) to discover structure. No path = project root.",
     "parameters": {"type": "object",
        "properties": {"path": {"type": "string", "description": "Directory to list (optional; defaults to project root)."}},
        "required": []}},
    {"name": "search_files", "tier": "read",
     "description": "Find text across files by regex; returns file:line matches (capped). Locate where something is defined/used.",
     "parameters": {"type": "object",
        "properties": {"pattern": {"type": "string", "description": "Regex to search for."},
                       "path": {"type": "string", "description": "File or directory to search (optional; defaults to project root)."},
                       "context": {"type": "integer", "description": "Lines of context around each match (0-10, like grep -C). Default 0."}},
        "required": ["pattern"]}},
    {"name": "apply_diff", "tier": "write",
     "description": ("Edit a file by replacing exact spans with SEARCH/REPLACE blocks (preferred edit "
                     "tool). SEARCH must match verbatim (read_file first); on mismatch nothing is written, "
                     "so re-read and retry. Block format, each marker on its own line: '<<<<<<< SEARCH', "
                     "old text, '=======', new text, '>>>>>>> REPLACE'. Multiple blocks apply in order."),
     "parameters": {"type": "object",
        "properties": {"path": {"type": "string", "description": "File to edit (must already exist)."},
                       "diff": {"type": "string", "description": "One or more SEARCH/REPLACE blocks."}},
        "required": ["path", "diff"]}},
    {"name": "replace_lines", "tier": "write",
     "description": ("Replace a 1-based inclusive line range, using the numbers read_file shows. Simpler "
                     "than apply_diff when you just read those lines."),
     "parameters": {"type": "object",
        "properties": {"path": {"type": "string", "description": "File to edit (must already exist)."},
                       "start": {"type": "integer", "description": "First line to replace (1-based)."},
                       "end": {"type": "integer", "description": "Last line to replace (inclusive)."},
                       "new_text": {"type": "string", "description": "Replacement text (omit or empty string to delete the lines)."}},
        "required": ["path", "start", "end"]}},
    {"name": "write_file", "tier": "write",
     "description": ("Create or overwrite a whole file. Use for new files or full rewrites; to change an "
                     "existing file prefer apply_diff."),
     "parameters": {"type": "object",
        "properties": {"path": {"type": "string", "description": "File path to create or overwrite."},
                       "content": {"type": "string", "description": "Full new contents of the file."}},
        "required": ["path", "content"]}},
    {"name": "run_command", "tier": "exec",
     "description": ("Run a non-interactive shell command (builds, tests, git, file ops); returns exit "
                     "code and stdout/stderr (truncated; if clipped, redirect to a file or "
                     "grep/head/tail). Fresh shell each call: cd/env don't persist, chain with '&&'. "
                     "Killed after {command_timeout}s; for slower jobs or servers/watchers pass "
                     "background=true."),
     "parameters": {"type": "object",
        "properties": {"cmd": {"type": "string", "description": "The shell command to run."},
                       "background": {"type": "boolean", "description": "Run detached, return a pid at once (servers, watchers, anything slow); manage via the background tool."}},
        "required": ["cmd"]}},
    {"name": "background", "tier": "exec",
     "description": ("Long-lived tasks beyond run_command's timeout (servers, watchers, slow builds). "
                     "run starts one detached and returns pid + log; status lists tasks (or one pid); "
                     "kill stops one. Tasks die with the session; use nohup/systemd to outlive it."),
     "parameters": {"type": "object",
        "properties": {"cmd": {"type": "string", "description": "Command (run)."},
                       "action": {"type": "string", "enum": ["run", "status", "kill"], "description": "Default: run if cmd given, else status."},
                       "pid": {"type": "integer", "description": "Task pid (status/kill)."},
                       "notify_on_exit": {"type": "boolean", "description": "Report exit code + output tail when done."},
                       "heartbeat_timeout": {"type": "integer", "description": "Alert once after N silent secs (doesn't kill)."},
                       "max_runtime": {"type": "integer", "description": "Kill after N secs (see kill_on_max)."},
                       "kill_on_max": {"type": "boolean", "description": "false = only notify at max_runtime."}},
        "required": []}},
]


def _schema(t):
    """The function-call tool schema the model sees (drops the internal `tier`)."""
    return {"type": "function", "function": {
        "name": t["name"], "description": t["description"], "parameters": t["parameters"]}}


# What core consumes: the model-facing schemas (in declared order) + a name->tier map.
TOOL_SCHEMAS = [_schema(t) for t in BUILTIN_TOOLS]
TIERS = {t["name"]: t["tier"] for t in BUILTIN_TOOLS}


def setup(lc, cfg=None):
    """Helpers-only: inject the stable core helpers/constants this module resolves as
    plain names (see _INJECT). Called once by core after its helpers are defined, and
    by the remote executor. Absent names are skipped (guarded), so a partial core
    (e.g. a test harness) still loads the data + schemas."""
    g = globals()
    for k in _INJECT:
        if k in lc:
            g[k] = lc[k]
