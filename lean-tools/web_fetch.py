"""web_fetch - read a web page (or local dev server) as clean text.

  - read a page:   web_fetch(url=...)            HTML -> readable text, links kept
                                                 inline as [text](url); JSON pretty
  - just links:    web_fetch(url=..., links=true)   the page's links only
  - find in page:  web_fetch(url=..., find="...")    only sections matching a regex
  - page long doc: web_fetch(url=..., start=N)       char offset (reply says where)
  - JS/bot-walled: web_fetch(url=..., browser=true)  headless Chromium (patchright/Playwright)

Fetchers, in order: curl_cffi (impersonate="chrome": a real Chrome TLS/JA4 + HTTP/2
fingerprint, cookies persisted in ~/.cache/leancoder/web_fetch-cookies) when installed
(`pip install curl_cffi`), else plain urllib. On HTTP 403/429/503 or a bot-wall page
(captcha, "Robot Check", tiny body) it retries in a browser chain, each step only if the
previous was blocked/crashed/unavailable: patchright Chromium (a stealthier drop-in
Playwright: `pip install patchright && patchright install chromium`; else playwright),
installed Chrome / Edge / Chromium (detected via view.py find_browser; never Brave),
Playwright Firefox, then Camoufox (`pip install camoufox[geoip] && python3 -m camoufox
fetch`). A crashed page ("Target crashed") is retried on a fresh page/context first.
The header names the fetcher: (curl_cffi) / (urllib) / (via browser: <engine>).
Identical consecutive lines are deduped (Amazon repeats bullets).

A page's <main>/<article> is preferred when present (nav/footer dropped). For
discovery use the brave_search tool to find URLs, then web_fetch one.

NETWORK EGRESS - not marked safe, so every call shows the URL and confirms
(auto-approve waives). It does NOT block private/localhost addresses - hitting your own
dev servers (http://localhost:3000, a LAN box) is a primary use. If the model has
read untrusted content it could *propose* a fetch you didn't intend; the visible-
URL confirm is your check. GET only, size-capped, timed out. Off by default.
"""
import atexit
import contextlib
import http.cookiejar
import json
import os
import shutil
import tempfile
import time
import re
import sys
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

TOOL = {
    "name": "web_fetch",
    "description": "Read a URL as readable text (HTML stripped, links kept inline).",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "page to fetch; a bare domain gets https:// prepended"},
            "find": {"type": "string", "description": "return only sections matching this regex/substring"},
            "links": {"type": "boolean", "description": "return just the page's links"},
            "start": {"type": "integer", "description": "char offset into the text (page long docs)"},
            "headers": {"type": "object", "description": "extra HTTP headers as {name: value} (e.g. Authorization, Cookie)."},
            "browser": {"type": "boolean", "description": "fetch via headless Chromium (JS pages, bot walls); auto-used on 403/429/503 or captcha"},
        },
        "required": ["url"],
    },
    # no "safe": egress always goes through the confirm gate
    # driver_only: pure network fetch with NO dependency on the connected workspace's
    # filesystem. Runs on the DRIVER, not the /connect remote, so egress is always from
    # the driver (never the target box) and the core's LEANCODER_CTX_MAX/USED env (set
    # per-dispatch on the driver only) is present, so the read is context-sized correctly
    # instead of falling back to full MAX_TEXT on a remote executor. Never pushed remote.
    "driver_only": True,
    # tier read: it only reads (the web), so it rides at /leash r - a read-only worker can
    # research. Still not "safe": each call keeps its egress confirmation (approval=ask).
    "tier": "read",
}

MAX_BYTES = 5_000_000   # raw bytes read (Amazon pages ~2.5MB)
MAX_TEXT = 80_000       # hard ceiling on chars returned per page (start= pages on)
MIN_TEXT = 2_000        # never return less than this, even on a tiny window
CHARS_PER_TOKEN = 3     # conservative chars/token for budgeting
CTX_FRACTION = 0.4      # share of the context window one read may use
LINK_CAP = 300
FIND_CTX = 2            # lines of context around a find match
TIMEOUT = 20
UA = "Mozilla/5.0 (X11; Linux x86_64) lean-coder/web_fetch"
CHROME_MAJOR = 131      # real-Chrome UA for browser mode (built, not a dotted literal)
BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              f"Chrome/{CHROME_MAJOR}.0.0.0 Safari/537.36")
BROWSER_TIMEOUT = 20    # s: whole browser navigation cap
BROWSER_DEADLINE = 120  # s: overall cap for the WHOLE browser phase (all engines/retries)
IDLE_WAIT = 4           # s: extra networkidle wait after domcontentloaded (best effort)
FALLBACK_CODES = {403, 429, 503}
MIN_BODY = 500          # html shorter than this (chars) looks like a wall/stub
_BOTWALL = re.compile(r"captcha|robot check|pardon our interruption|are you a robot|"
                      r"verify you are a human|access denied|unusual traffic", re.I)

# The core publishes the live context budget (tokens) before each lean-tool dispatch:
#   LEANCODER_CTX_MAX  - the active model's context window (num_ctx)
#   LEANCODER_CTX_USED - tokens already in use this turn
# free = MAX - USED. A weak model (small window) or a nearly-full big one won't add
# find=/start= itself, so the tool sizes the read to FREE or a full page evicts the
# model's own context (and it then hallucinates from memory). A fresh module is exec'd
# per load, so a setup()-set global wouldn't reach run() - the env vars are the carry.
# Any tool may read them. Unset on a remote executor / tests -> full MAX_TEXT.
CTX_MAX_ENV = "LEANCODER_CTX_MAX"
CTX_USED_ENV = "LEANCODER_CTX_USED"


def _env_int(name):
    try:
        return int(os.environ.get(name) or 0)
    except ValueError:
        return 0


def free_tokens():
    """Free context tokens (MAX - USED) the core published, or None if it didn't."""
    mx = _env_int(CTX_MAX_ENV)
    if not mx:
        return None
    return max(0, mx - _env_int(CTX_USED_ENV))


def char_budget():
    """Chars to return per page: CTX_FRACTION of the FREE context window, bounded
    MIN_TEXT..MAX_TEXT. Falls back to MAX_TEXT when the core published nothing
    (tests / remote executor). Big free window -> full chunk; little free -> safe slice."""
    free = free_tokens()
    if free is None:
        return MAX_TEXT
    return max(MIN_TEXT, min(int(free * CHARS_PER_TOKEN * CTX_FRACTION), MAX_TEXT))


def is_minimal():
    """True when free context is so low the budget hit the MIN_TEXT floor - the read
    may still strain the window, so run() warns the user to /compact."""
    free = free_tokens()
    return free is not None and int(free * CHARS_PER_TOKEN * CTX_FRACTION) < MIN_TEXT


class _Extract(HTMLParser):
    """HTML -> readable text + links. Headings get '#' prefixes, anchors become
    [text](url) inline, scripts/styles are dropped, and if any <main>/<article>
    is present only its content is kept (nav/footer boilerplate falls away)."""
    _SKIP = {"script", "style", "noscript", "template", "svg", "head"}
    _BREAK = {"p", "br", "div", "li", "tr", "section", "header", "footer",
              "ul", "ol", "table", "blockquote"}
    _H = {"h1", "h2", "h3", "h4", "h5", "h6"}
    _MAIN = {"main", "article"}

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.chunks = []          # (in_main, text)
        self.links = []           # (in_main, text, url)
        self.saw_main = False
        self._skip = 0
        self._main = 0
        self._a = None
        self._abuf = []

    def _push(self, text):
        self.chunks.append((self._main > 0, text))

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self._MAIN:
            self._main += 1
            self.saw_main = True
        elif tag == "a":
            href = dict(attrs).get("href")
            self._a = urljoin(self.base, href) if href else None
            self._abuf = []
        elif tag in self._H:
            self._push("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "br":
            self._push("\n")
        elif tag in self._BREAK:
            self._push("\n")

    def handle_startendtag(self, tag, attrs):
        if not self._skip and tag == "br":
            self._push("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if tag in self._MAIN and self._main:
            self._main -= 1
        elif tag == "a":
            txt = " ".join("".join(self._abuf).split())
            if self._a:
                self.links.append((self._main > 0, txt or self._a, self._a))
                self._push(f"[{txt}]({self._a})" if txt else f"({self._a})")
            elif txt:
                self._push(txt)
            self._a, self._abuf = None, []
        elif tag in self._H:
            self._push("\n")
        elif tag in self._BREAK:
            self._push("\n")

    def handle_data(self, data):
        if self._skip:
            return
        if self._a is not None:
            self._abuf.append(data)
        elif data.strip():
            self._push(data)


def render(html, base):
    """Pure: HTML -> (readable text, [(text, url)] links). Prefers <main>/<article>
    content when present. On parse error, returns (html, [])."""
    p = _Extract(base)
    try:
        p.feed(html)
        p.close()
    except Exception:
        return html, []
    keep_main = p.saw_main
    raw = "".join(t for (m, t) in p.chunks if m or not keep_main)
    lines, out, blank = [ln.strip() for ln in raw.splitlines()], [], False
    for ln in lines:
        if ln:
            prev = out[-2] if out and out[-1] == "" and len(out) > 1 else (out[-1] if out else None)
            if prev == ln:          # dedupe identical consecutive lines (blank-separated too)
                if out[-1] == "":
                    out.pop()
                    blank = False
                continue
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    text = "\n".join(out).strip()
    seen, links = set(), []
    for m, t, u in p.links:
        if (m or not keep_main) and u not in seen:
            seen.add(u)
            links.append((t, u))
    return text, links


def format_links(links):
    if not links:
        return "(no links found)"
    return "\n".join(f"- {t}  {u}" for t, u in links[:LINK_CAP])


def apply_find(text, pattern):
    """Return only the lines matching pattern (regex, else literal) + context."""
    try:
        rx = re.compile(pattern, re.I)
    except re.error:
        rx = re.compile(re.escape(pattern), re.I)
    lines = text.splitlines()
    keep = set()
    for i, ln in enumerate(lines):
        if rx.search(ln):
            keep.update(range(max(0, i - FIND_CTX), min(len(lines), i + FIND_CTX + 1)))
    if not keep:
        return f"(no sections match find={pattern!r})"
    out, prev = [], -2
    for i in sorted(keep):
        if i > prev + 1:
            out.append("...")
        out.append(lines[i])
        prev = i
    return "\n".join(out)


def window(text, start, limit=MAX_TEXT):
    """Slice up to `limit` chars from `start`; report total + whether more remains."""
    total = len(text)
    start = max(0, min(start, total))
    chunk = text[start:start + limit]
    return chunk, total, start + len(chunk) < total, start


def normalize_url(url):
    """A real http(s) URL passes through; a bare domain gets https:// prepended;
    anything else (a phrase, a non-http scheme) returns None (not fetchable - use
    brave_search for queries)."""
    url = (url or "").strip()
    if not url:
        return None
    if urlparse(url).scheme in ("http", "https"):
        return url
    if ("://" not in url and " " not in url and "." in url
            and not url.startswith(("/", "?"))):
        return "https://" + url
    return None


CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "leancoder")
COOKIE_FILE = os.path.join(CACHE_DIR, "web_fetch-cookies")


def _fcntl():
    """fcntl module, or None (Windows). Imported lazily so the tool loads everywhere."""
    try:
        import fcntl
        return fcntl
    except ImportError:
        return None


@contextlib.contextmanager
def _file_lock(path):
    """Exclusive blocking flock on `path` (POSIX); a no-op where fcntl is unavailable."""
    fc = _fcntl()
    if fc is None:
        yield
        return
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with open(path, "a") as lf:
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        fc.flock(lf, fc.LOCK_EX)
        try:
            yield
        finally:
            fc.flock(lf, fc.LOCK_UN)


def _fetch_urllib(url, extra_headers=None):
    hdrs = {"User-Agent": UA}
    if extra_headers and isinstance(extra_headers, dict):
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read(MAX_BYTES + 1), r.headers.get("Content-Type", "?"), r.geturl()


def _curl_requests():
    """curl_cffi.requests module, or None if not installed (silent urllib fallback)."""
    try:
        from curl_cffi import requests as creq
        return creq
    except Exception:
        return None


COOKIE_LOCK = COOKIE_FILE + ".lock"


def _read_jar():
    jar = http.cookiejar.MozillaCookieJar(COOKIE_FILE)
    try:
        jar.load(ignore_discard=False, ignore_expires=False)
    except (OSError, http.cookiejar.LoadError):
        pass
    return jar


def _load_jar():
    with _file_lock(COOKIE_LOCK):
        return _read_jar()


def _save_jar(cookies):
    """Persist cookies (iterable of http.cookiejar.Cookie) - dir 0700, file 0600, atomic.
    Under the cookie flock: re-reads the file and merges, so concurrent fetches don't
    clobber each other. Session (discard) cookies are not persisted."""
    os.makedirs(CACHE_DIR, mode=0o700, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(CACHE_DIR, 0o700)
    with _file_lock(COOKIE_LOCK):
        jar = _read_jar()
        for c in cookies:
            jar.set_cookie(c)
        fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, prefix=".cookies-")
        try:
            os.close(fd)
            os.chmod(tmp, 0o600)
            jar.save(tmp, ignore_discard=False, ignore_expires=False)
            os.chmod(tmp, 0o600)
            os.replace(tmp, COOKIE_FILE)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)


def _fetch_curl(creq, url, extra_headers=None):
    """curl_cffi Chrome-impersonating GET -> (bytes, ctype, final). HTTP >= 400 raises
    urllib.error.HTTPError (same handling as urllib); transport errors raise OSError."""
    hdrs = {str(k): str(v) for k, v in extra_headers.items()} \
        if isinstance(extra_headers, dict) else {}
    try:
        s = creq.Session(impersonate="chrome")
    except Exception as e:
        raise OSError(f"curl_cffi: {e}")
    try:
        jar = _load_jar()
        for c in jar:
            with contextlib.suppress(Exception):
                s.cookies.jar.set_cookie(c)
        try:
            r = s.get(url, headers=hdrs or None, timeout=TIMEOUT, stream=True,
                      allow_redirects=True)
            buf = bytearray()
            for chunk in r.iter_content():
                buf += chunk
                if len(buf) > MAX_BYTES:
                    break
            with contextlib.suppress(Exception):
                r.close()
        except Exception as e:
            raise OSError(str(e).splitlines()[0] if str(e) else type(e).__name__)
        with contextlib.suppress(Exception):
            _save_jar(list(s.cookies.jar))
        status = int(getattr(r, "status_code", 0) or 0)
        ctype = r.headers.get("content-type") or "?"
        final = str(getattr(r, "url", "") or url)
        if status >= 400:
            raise urllib.error.HTTPError(final, status, getattr(r, "reason", "") or "",
                                         None, None)
        return bytes(buf[:MAX_BYTES + 1]), ctype, final
    finally:
        with contextlib.suppress(Exception):
            s.close()


def _fetch(url, extra_headers=None):
    """-> (bytes, ctype, final, fetcher_name). curl_cffi when importable, else urllib."""
    creq = _curl_requests()
    if creq is not None:
        return _fetch_curl(creq, url, extra_headers) + ("curl_cffi",)
    return _fetch_urllib(url, extra_headers) + ("urllib",)


def looks_botwalled(html):
    """Pure: does this HTML look like an anti-bot wall / empty stub?"""
    if len(html.strip()) < MIN_BODY:
        return True
    head = html[:20_000]
    m = re.search(r"<title[^>]*>(.*?)</title>", head, re.I | re.S)
    title = m.group(1) if m else ""
    # a wall is a short page; big real pages may mention "captcha" in scripts
    return bool(_BOTWALL.search(title)) or (len(html) < 30_000 and bool(_BOTWALL.search(html)))


PROFILE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "leancoder", "web_fetch-profile")
_ERRPAGE = re.compile(r"something went wrong|\bSORRY\b|access denied|error page|"
                      r"pardon our interruption|request blocked", re.I)


class BlockedError(RuntimeError):
    """The browser got an error/block page (e.g. Akamai 403) instead of content."""


def blocked_reason(status, html):
    """Pure: why (str) a browser result is an error/block page, or None if it's content.
    A 4xx/5xx status, or a short page whose title/body reads like an error/wall."""
    head = html[:20_000]
    m = re.search(r"<title[^>]*>(.*?)</title>", head, re.I | re.S)
    title = " ".join((m.group(1) if m else "").split())
    short = len(html) < 30_000
    if status and status >= 400:
        return f"HTTP {status}" + (f" ({title})" if title else "")
    if (title and _ERRPAGE.search(title) and short) or (short and _ERRPAGE.search(html)
                                                        and len(html) < 8_000):
        return f"error page ({title or 'short body'})"
    return None


def _profile_dir():
    os.makedirs(PROFILE_DIR, mode=0o700, exist_ok=True)
    try:
        os.chmod(PROFILE_DIR, 0o700)
    except OSError:
        pass
    return PROFILE_DIR


XVFB_WAIT = 5            # s: max wait for Xvfb to report its display number
PROFILE_LOCK_WAIT = 30   # s: wait for the shared profile, then use a temp copy
_clock = time.monotonic  # swappable in tests


class DeadlineError(RuntimeError):
    """The overall browser-phase deadline (BROWSER_DEADLINE) ran out."""


class Deadline:
    """One overall budget for the browser phase, passed down the chain. Each step uses
    min(own timeout, remaining); expired() lets callers skip the remaining steps."""

    def __init__(self, seconds=None):
        self.end = _clock() + (BROWSER_DEADLINE if seconds is None else seconds)

    def remaining(self):
        return max(0.0, self.end - _clock())

    def expired(self):
        return self.remaining() <= 0

    def cap(self, own):
        """min(own, remaining); raises DeadlineError if nothing is left."""
        left = self.remaining()
        if left <= 0:
            raise DeadlineError(f"overall {BROWSER_DEADLINE}s browser deadline reached")
        return min(own, left)


_DL = [None]   # the active Deadline during _fetch_browser (None -> no overall cap)


def _cap(own):
    d = _DL[0]
    return own if d is None else d.cap(own)


def _expired():
    d = _DL[0]
    return d is not None and d.expired()


_XVFB_PROCS = set()


def _kill_xvfbs():
    """atexit: kill any Xvfb we started that is still alive (its own process group)."""
    for proc in list(_XVFB_PROCS):
        _kill_proc(proc)


def _kill_proc(proc):
    import signal
    _XVFB_PROCS.discard(proc)
    with contextlib.suppress(Exception):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=3)


atexit.register(_kill_xvfbs)


def _start_xvfb(wait=None):
    """Start a private Xvfb (for a headful retry) -> (proc, ':N') or (None, None).
    Polls the -displayfd pipe with a ~5s limit; kills Xvfb if it never answers."""
    import select
    import subprocess
    exe = shutil.which("Xvfb")
    if not exe:
        return None, None
    r, w = os.pipe()
    try:
        proc = subprocess.Popen([exe, "-displayfd", str(w), "-screen", "0", "1366x900x24",
                                 "-nolisten", "tcp"], pass_fds=(w,),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
    except OSError:
        os.close(r); os.close(w)
        return None, None
    _XVFB_PROCS.add(proc)
    os.close(w)
    num = b""
    deadline = time.monotonic() + (XVFB_WAIT if wait is None else wait)
    try:
        while b"\n" not in num:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            ready, _, _ = select.select([r], [], [], left)
            if not ready:
                break
            chunk = os.read(r, 64)
            if not chunk:
                break
            num += chunk
    finally:
        os.close(r)
    num = num.strip()
    if not num.isdigit():
        _kill_proc(proc)
        return None, None
    return proc, ":" + num.decode()


class CrashError(RuntimeError):
    """The page/renderer crashed (e.g. 'Target crashed') on every attempt."""


_CRASH = re.compile(r"target crashed|page crashed|crash|target (page, context or browser )?"
                    r"(has been )?closed", re.I)


def is_crash(exc):
    """Pure: does this exception mean the renderer/target died (retry on a new page)?"""
    return isinstance(exc, CrashError) or bool(_CRASH.search(str(exc) or ""))


CHROMIUM_ARGS = ["--disable-blink-features=AutomationControlled",
                 # /dev/shm can be tiny (containers) -> renderer crashes on heavy pages
                 "--disable-dev-shm-usage"]


def _browser_once(p, url, hdrs, headless, env=None, profile=None, launch=None):
    """One persistent-context navigation -> (status, html, ctype, final). On a block,
    visits the site's home page once (cookie warm-up) and retries. launch = extra
    launch kwargs (channel= / executable_path=); None -> bundled Chromium (system
    chromium only if the bundled binary is missing). A crashed target is retried once
    on a fresh page in the same context."""
    prof = profile or _profile_dir()
    kw = dict(headless=headless, locale="en-AU", viewport={"width": 1366, "height": 850},
              ignore_default_args=["--enable-automation"], args=list(CHROMIUM_ARGS))
    if env:
        kw["env"] = env
    kw["timeout"] = _cap(BROWSER_TIMEOUT) * 1000
    if launch:
        ctx = p.chromium.launch_persistent_context(prof, **launch, **kw)
    else:
        try:
            ctx = p.chromium.launch_persistent_context(prof, **kw)
        except Exception as e:
            # only when the bundled binary isn't installed; a real launch failure
            # propagates (the chain already has a system-Chromium step)
            sysc = shutil.which("chromium") or shutil.which("chromium-browser")
            if not sysc or not re.search(r"executable doesn't exist|playwright install",
                                         str(e), re.I):
                raise
            ctx = p.chromium.launch_persistent_context(prof, executable_path=sysc, **kw)
    try:
        def new_page(first):
            # headless advertises "HeadlessChrome" in the UA and sec-ch-ua; Akamai blocks
            # on that. Present the real engine version as plain Chrome instead.
            page = ctx.pages[0] if (first and ctx.pages) else ctx.new_page()
            try:
                major = re.search(r"Chrome/(\d+)", page.evaluate("navigator.userAgent")).group(1)
            except Exception:
                major = str(CHROME_MAJOR)
            ua = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  f"Chrome/{major}.0.0.0 Safari/537.36")
            h = {"sec-ch-ua": f'"Chromium";v="{major}", "Google Chrome";v="{major}", '
                              f'"Not.A/Brand";v="99"', "sec-ch-ua-platform": '"Linux"',
                 "sec-ch-ua-mobile": "?0", "Accept-Language": "en-AU,en;q=0.9"}
            h.update(hdrs)
            if headless:
                ctx.set_extra_http_headers(h)
                # context UA can't change after launch; patch per page via CDP
                try:
                    cdp = ctx.new_cdp_session(page)
                    cdp.send("Network.setUserAgentOverride", {"userAgent": ua,
                             "acceptLanguage": "en-AU,en", "platform": "Linux"})
                except Exception:
                    pass
            elif hdrs:
                ctx.set_extra_http_headers(hdrs)
            return page

        return _capture(new_page, url)
    finally:
        with contextlib.suppress(Exception):
            ctx.close()


def _capture(new_page, url, tries=2):
    """Navigate + read on a page from new_page(first) -> (status, html, ctype, final).
    A crashed target ('Page.content: Target crashed') gets a brand-new page, up to
    `tries` total; still crashing -> CrashError. Other errors propagate."""
    last = None
    for i in range(tries):
        if i and _expired():
            break
        try:
            page = new_page(i == 0)
            return _navigate(page, url)
        except Exception as e:
            if not is_crash(e):
                raise
            last = e
    raise CrashError(f"page crashed {tries}x: {str(last).splitlines()[0] if str(last) else last}")


def _navigate(page, url):
    def go(u):
        resp = page.goto(u, wait_until="domcontentloaded", timeout=_cap(BROWSER_TIMEOUT) * 1000)
        try:
            page.wait_for_load_state("networkidle", timeout=_cap(IDLE_WAIT) * 1000)
        except Exception as e:
            if is_crash(e):
                raise
            # long-polling pages never idle; take what we have
        return resp

    resp = go(url)
    html = page.content()
    status = resp.status if resp else 0
    if blocked_reason(status, html):
        pu = urlparse(url)
        home = f"{pu.scheme}://{pu.netloc}/"
        if url.rstrip("/") != home.rstrip("/") and not _expired():
            try:
                hr = go(home)
                if hr and hr.status < 400:
                    page.wait_for_timeout(1500)
                    resp = go(url)
                    html = page.content()
                    status = resp.status if resp else 0
            except Exception as e:
                if is_crash(e):
                    raise
    ctype = (resp.headers.get("content-type") if resp else None) or "text/html"
    if "html" not in ctype.lower():
        ctype = "text/html (rendered)"
    return status, html, ctype, page.url


def _sync_playwright():
    """sync_playwright from patchright (stealthier drop-in) if importable, else playwright."""
    try:
        from patchright.sync_api import sync_playwright
        return sync_playwright
    except ImportError:
        pass
    try:
        from playwright.sync_api import sync_playwright
        return sync_playwright
    except ImportError:
        raise RuntimeError("browser mode needs patchright or Playwright: pip install patchright "
                           "&& patchright install chromium")


# skipped when copying a busy profile: caches (big, regenerated) + lock files
_PROFILE_COPY_SKIP = ("Singleton*", "*.lock", "lockfile", "LOCK", "Cache", "Code Cache",
                      "GPUCache", "CacheStorage", "ScriptCache", "ShaderCache",
                      "GrShaderCache", "GraphiteDawnCache", "DawnCache", "DawnGraphiteCache",
                      "DawnWebGPUCache", "component_crx_cache", "extensions_crx_cache")


def _lockers():
    """-> (try_lock(f) -> bool, unlock(f)) using fcntl, else msvcrt, else None."""
    fc = _fcntl()
    if fc is not None:
        def try_lock(f):
            try:
                fc.flock(f, fc.LOCK_EX | fc.LOCK_NB)
                return True
            except (BlockingIOError, PermissionError):
                return False
        return try_lock, lambda f: fc.flock(f, fc.LOCK_UN)
    try:
        import msvcrt
    except ImportError:
        return None

    def try_lock(f):
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def unlock(f):
        with contextlib.suppress(OSError):
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    return try_lock, unlock


@contextlib.contextmanager
def _profile_lease(wait=None):
    """Hold an exclusive lock (flock / msvcrt) on the persistent profile for the whole
    browser fetch -> yields (profile_path, is_shared). Busy past ~30s (or no lock
    primitive at all) -> a temp copy (deleted after)."""
    prof = _profile_dir()
    lockpath = prof.rstrip("/") + ".lock"
    lf = open(lockpath, "a+")
    try:
        with contextlib.suppress(OSError):
            os.chmod(lockpath, 0o600)
        wait = PROFILE_LOCK_WAIT if wait is None else wait
        d = _DL[0]
        if d is not None:
            wait = min(wait, d.remaining())
        deadline = _clock() + wait
        got = False
        lk = _lockers()
        while lk is not None:
            if lk[0](lf):
                got = True
                break
            if _clock() >= deadline:
                break
            time.sleep(0.25)
        if got:
            try:
                yield prof, True
            finally:
                lk[1](lf)
            return
        tmp = tempfile.mkdtemp(prefix="web_fetch-profile-", dir=os.path.dirname(prof))
        try:
            dst = os.path.join(tmp, "p")
            try:
                shutil.copytree(prof, dst, symlinks=True, ignore_dangling_symlinks=True,
                                ignore=shutil.ignore_patterns(*_PROFILE_COPY_SKIP))
            except Exception:
                os.makedirs(dst, mode=0o700, exist_ok=True)
            yield dst, False
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        lf.close()



def _browser_chain(p, url, hdrs, profile, launch=None):
    """headless (+warm-up) -> headful under Xvfb. -> (status, html, ctype, final, why).
    A crashed headless run is retried once in a brand-new context (CrashError if again)."""
    try:
        status, html, ctype, final = _browser_once(p, url, hdrs, headless=True,
                                                   profile=profile, launch=launch)
    except Exception as e:
        if not is_crash(e) or _expired():
            raise
        status, html, ctype, final = _browser_once(p, url, hdrs, headless=True,
                                                   profile=profile, launch=launch)
    why = blocked_reason(status, html)
    if why and not _expired():
        try:
            xv, disp = _start_xvfb(wait=_cap(XVFB_WAIT))
        except DeadlineError:
            xv, disp = None, None
        if xv:
            try:
                env = dict(os.environ, DISPLAY=disp)
                s2, h2, c2, f2 = _browser_once(p, url, hdrs, headless=False, env=env,
                                               profile=profile, launch=launch)
                if not blocked_reason(s2, h2):
                    status, html, ctype, final = s2, h2, c2, f2
                    why = None
            except Exception:
                pass
            finally:
                _kill_proc(xv)
    return status, html, ctype, final, why


def _view_module():
    """lean-tools/view.py (sibling) for its per-OS browser detection, or None."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(globals().get("__file__") or ""))
    path = os.path.join(here, "view.py")
    if not os.path.isfile(path):
        path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0] or ".")), "lean-tools", "view.py")
    try:
        spec = importlib.util.spec_from_file_location("_wf_view", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def _engines():
    """Browser fallback order -> [(label, kind, launch_kwargs)]. kind: chromium (patchright,
    launch= channel/executable_path) | firefox (playwright) | camoufox. System Chromium
    comes from view.py's find_browser (per-OS tables there; Brave never - hangs headless)."""
    steps = [("Chromium (patchright)", "chromium", None),
             ("Chrome", "chromium", {"channel": "chrome"}),
             ("Edge", "chromium", {"channel": "msedge"})]
    vm = _view_module()
    if vm is not None:
        with contextlib.suppress(Exception):
            hit = vm.find_browser("chromium")
            if hit and hit[0] not in ("chrome", "edge", "brave"):
                steps.append((vm._LABEL.get(hit[0], hit[0]) + " (system)", "chromium",
                              {"executable_path": hit[2]}))
    steps += [("Firefox (playwright)", "firefox", None), ("Camoufox", "camoufox", None)]
    return steps


def _try_chromium(p, url, hdrs, prof, launch):
    return _browser_chain(p, url, hdrs, prof, launch)


def _try_page_browser(browser, url, hdrs):
    """Firefox/Camoufox: fresh context per attempt (crash -> new context, once)."""
    ctxs = []

    def new_page(first):
        ctx = browser.new_context(locale="en-AU", viewport={"width": 1366, "height": 850},
                                  extra_http_headers=hdrs or None)
        ctxs.append(ctx)
        return ctx.new_page()
    try:
        status, html, ctype, final = _capture(new_page, url)
    finally:
        for c in ctxs:
            with contextlib.suppress(Exception):
                c.close()
    return status, html, ctype, final, blocked_reason(status, html)


def _try_firefox(url, hdrs):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.firefox.launch(headless=True)
        try:
            return _try_page_browser(b, url, hdrs)
        finally:
            with contextlib.suppress(Exception):
                b.close()


def _try_camoufox(url, hdrs):
    from camoufox.sync_api import Camoufox
    with Camoufox(headless=True) as b:
        return _try_page_browser(b, url, hdrs)


def _fetch_browser(url, extra_headers=None, deadline=None):
    """Browser fetch -> (bytes, content-type, final url, engine label). Engines from
    _engines(), each tried only after the previous was blocked/crashed/unavailable:
    patchright Chromium (persistent profile - cookies carry across calls; flock-held, temp
    copy if busy >30s; no automation flags, real-Chrome client hints, home-page warm-up,
    headful retry under a private Xvfb; still blocked -> rerun once in a fresh temp
    profile, shared profile kept), installed Chrome/Edge/Chromium (temp profile), Firefox,
    Camoufox. One overall Deadline (BROWSER_DEADLINE) caps the whole chain: each step
    uses min(own timeout, remaining) and later steps are skipped once it expires.
    Raises BlockedError if every engine got an error page/crashed or time ran out."""
    hdrs = {str(k): str(v) for k, v in (extra_headers or {}).items()} \
        if isinstance(extra_headers, dict) else {}
    prev, _DL[0] = _DL[0], (deadline if deadline is not None else Deadline())
    try:
        return _fetch_browser_steps(url, hdrs, _DL[0])
    finally:
        _DL[0] = prev


def _fetch_browser_steps(url, hdrs, dl):
    steps = _engines()
    tried, html = [], ""

    def skip(label):
        tried.append(f"{label}: skipped (deadline)")

    chromium = [s for s in steps if s[1] == "chromium"]
    if chromium:
        try:
            sync_playwright = _sync_playwright()
        except RuntimeError as e:
            tried.append(f"Chromium: {e}")
            chromium = []
    if chromium and dl.expired():
        for label, _k, _l in chromium:
            skip(label)
        chromium = []
    if chromium:
        with _profile_lease() as (prof, _shared), sync_playwright() as p:
            for i, (label, _kind, launch) in enumerate(chromium):
                if dl.expired():
                    skip(label)
                    continue
                tmp = None
                try:
                    if i == 0:
                        r = _try_chromium(p, url, hdrs, prof, launch)
                        if r[4] and not dl.expired():
                            # blocked: retry once in a FRESH temp profile; the shared
                            # profile (and its good cookies) is never wiped
                            tried.append(f"{label}: {r[4]}")
                            label = f"{label}, fresh profile"
                            tmp = tempfile.mkdtemp(prefix="web_fetch-fresh-")
                            r = _try_chromium(p, url, hdrs, tmp, launch)
                    else:
                        tmp = tempfile.mkdtemp(prefix="web_fetch-eng-")
                        r = _try_chromium(p, url, hdrs, tmp, launch)
                except Exception as e:
                    tried.append(f"{label}: {_short(e)}")
                    continue
                finally:
                    if tmp:
                        shutil.rmtree(tmp, ignore_errors=True)
                status, html, ctype, final, why = r
                if not why:
                    return html.encode("utf-8")[:MAX_BYTES + 1], ctype, final, label.split(",")[0]
                tried.append(f"{label}: {why}")
    for label, kind, _launch in steps:
        if kind == "chromium":
            continue
        if dl.expired():
            skip(label)
            continue
        try:
            r = (_try_firefox if kind == "firefox" else _try_camoufox)(url, hdrs)
        except Exception as e:
            tried.append(f"{label}: {_short(e)}")
            continue
        status, h, ctype, final, why = r
        html = h or html
        if not why:
            return h.encode("utf-8")[:MAX_BYTES + 1], ctype, final, label
        tried.append(f"{label}: {why}")
    m = re.search(r"Reference\s*#?\s*([\w.]+)|\b(\d+\.[0-9a-f]{8}\.\d{10}\.[0-9a-f]+)\b", html)
    ref = f", ref {m.group(1) or m.group(2)}" if m else ""
    host = urlparse(url).netloc
    if dl.expired():
        raise BlockedError(f"{host}: overall {BROWSER_DEADLINE}s browser deadline reached{ref} "
                           f"- tried: {'; '.join(tried) or 'nothing'}")
    raise BlockedError(f"{host} blocked the fetch{ref} - anti-bot refused every browser "
                       f"engine ({'; '.join(tried) or 'none available'})")


def _short(e):
    s = str(e).strip()
    return (s.splitlines()[0][:120] if s else type(e).__name__)


def run(args, cwd):
    url = normalize_url(args.get("url"))
    if not url:
        return ("error: web_fetch needs a valid http(s) url "
                "(use brave_search to find one).")
    extra_headers = args.get("headers") or None
    via = ""
    data = None
    why = ""
    want_browser = bool(args.get("browser"))
    if not want_browser:
        try:
            data, ctype, final, fetcher = _fetch(url, extra_headers)
            via = f"  ({fetcher})"
        except urllib.error.HTTPError as e:
            if e.code not in FALLBACK_CODES:
                return f"error: HTTP {e.code} {e.reason}"
            want_browser, why = True, f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            return f"error fetching {url}: {e}"
        if data is not None and "html" in ctype.lower() and looks_botwalled(
                data[:MAX_BYTES].decode("utf-8", "replace")):
            want_browser, why = True, "bot wall"
    if want_browser:
        try:
            r = _fetch_browser(url, extra_headers)
            data, ctype, final = r[:3]
            via = f"  (via browser: {r[3]})" if len(r) > 3 else "  (via browser)"
        except Exception as e:
            msg = str(e).splitlines()[0] if str(e) else type(e).__name__
            if data is not None and not args.get("browser"):
                # first fetch got a (maybe bot-walled) page: return it, flagged
                via += f"  (note: may be a bot/block page; browser fallback failed: {msg})"
            elif isinstance(e, BlockedError):
                return f"error: {msg}"
            elif not args.get("browser"):
                return f"error: {why}; browser retry failed: {msg}"
            else:
                return f"error (browser) fetching {url}: {msg}"
    if len(data) > MAX_BYTES:
        via += f"  (truncated at {MAX_BYTES // 1_000_000}MB)"
    body = data[:MAX_BYTES].decode("utf-8", "replace")
    ct = ctype.lower()
    links = []
    if "html" in ct:
        text, links = render(body, final)
    elif "json" in ct:
        try:
            text = json.dumps(json.loads(body), indent=2, ensure_ascii=False)
        except Exception:
            text = body
    else:
        text = body

    where = (url if final == url else f"{url} -> {final}") + via
    budget = char_budget()
    if is_minimal():
        # stderr, not stdout: safe even on the remote executor (stdout is the protocol
        # channel there); lands above the input/ctx bar locally.
        sys.stderr.write(f"[web_fetch] low free context (~{free_tokens()} tok) - "
                         f"minimal read; /compact for fuller results.\n")
    if args.get("links"):
        return f"[{ctype}] links from {where}\n{format_links(links)}"
    if args.get("find"):
        found = apply_find(text, str(args['find']))
        if len(found) > budget:
            found = found[:budget] + f"\n... (truncated to {budget} chars; narrow find= or use start=)"
        return f"[{ctype}] from {where}  (find={args['find']!r})\n{found}"
    try:
        start = int(args.get("start") or 0)
    except (TypeError, ValueError):
        start = 0
    chunk, total, more, start = window(text, start, budget)
    if more or start:
        head = (f"[{ctype}] from {where} ({total} chars, showing {start}-{start + len(chunk)}"
                + (f"; more at start={start + len(chunk)})" if more else ")"))
    else:
        head = f"[{ctype}] from {where} ({total} chars)"
    return f"{head}\n{chunk}"
