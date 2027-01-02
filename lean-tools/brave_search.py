"""brave_search - web search via the Brave Search API; returns the top results
(title, url, snippet) so the model can then web_fetch the ones worth reading.

Stdlib only: a GET to Brave's JSON API. Needs a key (free tier: 2,000
queries/month, no card, at search.brave.com/app/keys) - put it in the chmod-600
file ~/.config/leancoder/brave.key, or set the LEANCODER_BRAVE_KEY env var (which
overrides the file). NOT config.toml: /save rewrites that and would drop it.
Keyless scraping of the big engines is blocked, so a key is the reliable lean
path. Pairs with web_fetch: brave_search (find URLs) -> web_fetch (read one).

NETWORK EGRESS - not marked safe, so each search shows the query and confirms
(auto-approve waives).
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

TOOL = {
    "name": "brave_search",
    "description": "Web search: returns title/url/snippet for the top hits; web_fetch one to read it.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "count": {"type": "integer", "default": 8, "description": "Max results, 1-20."},
            "freshness": {"type": "string", "description": ("Time filter: pd, pw, pm, py (past day/week/month/year) or "
                                                            "'YYYY-MM-DDtoYYYY-MM-DD'.")},
            "offset": {"type": "integer", "default": 0, "description": ("Page number 0-9 (0 = first page; "
                                                                        "1 = next `count` results).")},
        },
        "required": ["query"],
    },
    # no "safe": egress goes through the confirm gate
    # driver_only: pure network egress with NO dependency on the connected workspace's
    # filesystem. It must run on the DRIVER, not the /connect remote: the API key lives
    # in the driver's ~/.config/leancoder/brave.key, and search traffic should egress
    # from the driver, never from the target box. Never pushed to the remote executor.
    "driver_only": True,
    # tier read: it only reads (the web), so it rides at /leash r - a read-only worker can
    # research. Still not "safe": each call keeps its egress confirmation (approval=ask).
    "tier": "read",
}

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
KEY_ENV = "LEANCODER_BRAVE_KEY"
KEY_FILE = Path.home() / ".config" / "leancoder" / "brave.key"
TIMEOUT = 20
UA = "lean-coder/brave_search"


def key_source():
    """Where api_key() got the key from (for the 401/403 hint)."""
    if os.environ.get(KEY_ENV):
        return f"the {KEY_ENV} env var"
    return str(KEY_FILE)


def api_key():
    """The Brave key: env var wins (override / CI), else the chmod-600 key file in
    the config dir. NOT config.toml - /save rewrites that and would drop it."""
    k = os.environ.get(KEY_ENV)
    if k:
        return k.strip()
    try:
        return KEY_FILE.read_text().strip() or None
    except OSError:
        return None


def _clean(s):
    """Strip Brave's <strong> highlight tags (and any other) from a field."""
    return re.sub(r"<[^>]+>", "", s or "")


def format_results(payload, count):
    """Pure: Brave API JSON -> a compact, LLM-friendly result block."""
    results = (payload.get("web") or {}).get("results") or []
    if not results:
        return "(no results)"
    out = []
    for r in results[:count]:
        title = _clean(r.get("title")).strip() or "(untitled)"
        url = (r.get("url") or "").strip()
        desc = " ".join(_clean(r.get("description")).split())
        age = (r.get("age") or "").strip()
        block = f"- {title}  {url}" + (f"  ({age})" if age else "")
        if desc:
            block += f"\n  {desc}"
        for ex in (r.get("extra_snippets") or [])[:3]:
            ex = " ".join(_clean(ex).split())
            if ex:
                block += f"\n  + {ex}"
        out.append(block)
    return "\n".join(out)


def _int_arg(args, name, default, lo, hi):
    """Whole number in lo..hi, or `default` when not given. Anything else raises
    ValueError, so the caller hears about it instead of getting other results."""
    val = args.get(name)
    if val is None or val == "":
        return default
    try:
        num = int(val)
        ok = not isinstance(val, bool) and (isinstance(val, str) or num == val) and lo <= num <= hi
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a whole number from {lo} to {hi}, got {val!r}")
    return num


def run(args, cwd):
    query = (args.get("query") or "").strip()
    if not query:
        return "error: brave_search needs a 'query'"
    try:
        count = _int_arg(args, "count", 8, 1, 20)
        offset = _int_arg(args, "offset", 0, 0, 9)   # Brave: page index 0-9
    except ValueError as e:
        return f"error: brave_search {e}"
    key = api_key()
    if not key:
        return (f"error: brave_search needs a Brave API key - put it in "
                f"{KEY_FILE} (or set {KEY_ENV}). Free tier at "
                f"search.brave.com/app/keys.")
    params = {"q": query, "count": count}
    freshness = (args.get("freshness") or "").strip()
    if freshness:
        params["freshness"] = freshness
    if offset:
        params["offset"] = offset
    url = BRAVE_URL + "?" + urlencode(params)
    req = urllib.request.Request(url, headers={
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "X-Subscription-Token": key,
        "User-Agent": UA,
    })
    payload = None
    last_err = None
    net_retried = False
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                payload = json.loads(r.read(2_000_000).decode("utf-8", "replace"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                last_err = e
                continue
            hint = f" - check the key in {key_source()}" if e.code in (401, 403, 422) else ""
            return f"error: Brave search HTTP {e.code} {e.reason}{hint}"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if not net_retried:   # one retry on a transient network error / timeout
                net_retried = True
                time.sleep(1)
                continue
            return f"error: Brave search failed after retry: {e}"
        except Exception as e:
            return f"error: Brave search failed: {e}"
    if payload is None:
        return f"error: Brave search rate-limited after retries (HTTP {last_err.code})"
    return f"[search] {query}\n{format_results(payload, count)}"
