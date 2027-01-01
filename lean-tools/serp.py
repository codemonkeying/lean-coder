"""serp - live lookups through SerpApi. Seven shortcuts (places, events, directions,
shopping, flights, hotels, reviews) plus all 235 SerpApi engines:
  find   search the catalogue (free)      info   one engine's parameters (free)
  call   run any engine with its own parameters
  credits  searches left (free)

serp_catalog.json, beside this file, holds each engine's parameter names, a few search words of
ours, and its output layout. info reads the descriptions live from SerpApi's docs (free, no key).
Its "f" is the layout
("f"). Layout format, read by parse_spec():
  section[limit]: fields // next line > nested[limit]: fields ;; next section
  @ rating + reviews    #x long text    ##x full text    ~x minutes    ~s.x seconds
  label=x labelled      a,b first one present            . the value itself

Stdlib only. Key: ~/.config/leancoder/serpapi.key (chmod 600) or LEANCODER_SERPAPI_KEY.
Settings: ~/.config/leancoder/serp.json, changed with the /serp command:
  /serp                 status (credits, cap, defaults)
  /serp cap 20|off      daily search cap, 20 by default
  /serp location TEXT   default area for places/events/reviews (none until you set one)
  /serp country au      two-letter country for Google results
  /serp currency AUD    currency for prices; follows the country unless set
  /serp clear           empty the result cache
Results are cached for a short time so repeats are free. A failed or timed-out search is
never retried automatically, because the first attempt may already have been charged.

NETWORK EGRESS, and searches cost money - not marked safe, so calls go through the confirm
gate. Off by default: add a key, then enable it with /tools.
"""
import difflib
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

ACTIONS = ["places", "events", "directions", "shopping", "flights", "hotels", "reviews", "find", "info", "call", "credits"]

TOOL = {
    "name": "serp",
    "description": ("Live Google data; each new search costs a credit. Needs: places/events/shopping/reviews query; "
                    "hotels query + date; directions origin + destination; flights those + date. "
                    "Other sites (YouTube, eBay, jobs, stocks...): find (query) -> info (engine) -> call (engine + params); "
                    "find, info and credits are free. Use brave_search for ordinary web search."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ACTIONS},
            "query": {"type": "string", "description": "reviews: a place id from places (1 credit) or a venue name (2)."},
            "near": {"type": "string", "description": "Area; default is the saved location."},
            "origin": {"type": "string", "description": "Address; flights: airport code, e.g. SYD."},
            "destination": {"type": "string"},
            "mode": {"type": "string", "enum": ["driving", "walking", "transit", "cycling"]},
            "depart": {"type": "string", "description": "directions: 'YYYY-MM-DD HH:MM', default now."},
            "date": {"type": "string", "description": "YYYY-MM-DD, departure or check-in."},
            "end_date": {"type": "string", "description": "Return flight (omit = one way) or check-out (default 1 night)."},
            "when": {"type": "string", "enum": ["today", "tomorrow", "week", "weekend", "next_week", "month"],
                     "description": "events only."},
            "sort": {"type": "string", "enum": ["relevance", "price", "rating", "newest", "worst"],
                     "description": "price: shopping/hotels. rating: hotels/reviews. newest/worst: reviews."},
            "engine": {"type": "string"},
            "params": {"type": "object", "description": "call: the engine's own parameters."},
            "section": {"type": "string", "description": "call: return one part of the reply as raw JSON."},
            "page": {"type": "integer", "description": "call: page of a long output."},
            "count": {"type": "integer", "description": "Max results, default 6, up to 20."},
            "fresh": {"type": "boolean", "description": "Skip the cache."},
        },
        "required": ["action"],
    },
    "driver_only": True,   # the key lives on the driver
    "tier": "read",
}

API = "https://serpapi.com/"
KEY_ENV = "LEANCODER_SERPAPI_KEY"
DIR = Path.home() / ".config" / "leancoder"
TIMEOUT = 60
DEFAULTS = {"daily_cap": 20, "location": "", "country": "", "currency": ""}
CURRENCY = {"au": "AUD", "nz": "NZD", "gb": "GBP", "uk": "GBP", "us": "USD", "ca": "CAD", "jp": "JPY", "sg": "SGD",
            "in": "INR", "ch": "CHF", "se": "SEK", "no": "NOK", "dk": "DKK", "pl": "PLN", "cz": "CZK", "hu": "HUF",
            "za": "ZAR", "br": "BRL", "mx": "MXN", "hk": "HKD", "kr": "KRW", "tw": "TWD", "th": "THB", "id": "IDR",
            "my": "MYR", "ph": "PHP", "vn": "VND", "ae": "AED", "il": "ILS", "tr": "TRY", "fj": "FJD",
            **dict.fromkeys("at be cy de ee es fi fr gr hr ie it lt lu lv mt nl pt si sk".split(), "EUR")}
DOCS_TTL = 7 * 86400
LEFT_TTL = 600                     # SerpApi's own counter lags a few minutes, so count down locally
TTL = {"places": 1800, "events": 10800, "directions": 600, "shopping": 21600,
       "flights": 3600, "hotels": 3600, "reviews": 86400}
KEEP = ("place_results", "local_results", "events_results", "directions", "shopping_results",
        "best_flights", "other_flights", "price_insights", "properties", "place_info", "reviews")
META = ("search_metadata", "search_parameters", "error")
QUIET = {"serpapi_pagination", "pagination", "search_information", "filters", "menu_links"}
RESERVED = {"engine", "api_key", "output", "async", "no_cache", "zero_trace", "json_restrictor"}
NO_COUNTRY = {"google_jobs"}       # covers only some countries and rejects the rest
PAGE = 12000
_LOCK = threading.RLock()
_CATALOG = {}


class SerpError(Exception):
    charged = False                # True when the failed search may still have used a credit


# ---- files -----------------------------------------------------------------
def _paths():
    return {"key": DIR / "serpapi.key", "conf": DIR / "serp.json",
            "usage": DIR / "serp-usage.json", "cache": DIR / "serp-cache"}


def _read_json(path):
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def settings():
    s = dict(DEFAULTS)
    s.update({k: v for k, v in _read_json(_paths()["conf"]).items() if k in DEFAULTS})
    try:
        s["daily_cap"] = max(0, int(s["daily_cap"] or 0))
    except (TypeError, ValueError):
        s["daily_cap"] = DEFAULTS["daily_cap"]
    s["currency"] = s["currency"] or CURRENCY.get(str(s["country"]).lower(), "USD")
    return s


def save_setting(key, value):
    with _LOCK:
        d = _read_json(_paths()["conf"])
        d[key] = value
        _write_json(_paths()["conf"], d)


def api_key():
    k = os.environ.get(KEY_ENV)
    if k:
        return k.strip()
    try:
        return _paths()["key"].read_text().strip()
    except OSError:
        return ""


def used_today():
    d = _read_json(_paths()["usage"])
    try:
        return int(d.get("count") or 0) if d.get("day") == date.today().isoformat() else 0
    except (TypeError, ValueError):
        return 0


def _count_one():
    u = _read_json(_paths()["usage"])
    new = {"day": date.today().isoformat(), "count": used_today() + 1}
    if isinstance(u.get("left"), int):
        new.update(left=max(0, u["left"] - 1), at=time.time())
    _write_json(_paths()["usage"], new)


def credits_left(reported=None):
    """Credits left, or None. Trusts the local countdown while it is recent and lower than SerpApi's figure."""
    u = _read_json(_paths()["usage"])
    try:
        recent = isinstance(u.get("left"), int) and 0 <= time.time() - float(u.get("at") or 0) < LEFT_TTL
    except (TypeError, ValueError):
        recent = False
    if reported is None:
        if recent:
            return u["left"]
        try:
            reported = account().get("total_searches_left")
        except SerpError:
            return None
    if not isinstance(reported, int):
        return None
    if recent and u["left"] <= reported:
        return u["left"]
    _write_json(_paths()["usage"], {"day": date.today().isoformat(), "count": used_today(),
                                    "left": reported, "at": time.time()})
    return reported


def clear_cache(expired_only=False):
    n = 0
    for f in _paths()["cache"].glob("*.json"):
        if expired_only and _read_json(f).get("exp", 0) > time.time():
            continue
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n


# ---- network ---------------------------------------------------------------
def _http(path, params):
    """One GET -> parsed JSON. The only function that touches the network."""
    key = api_key()
    url = API + path + "?" + urlencode(dict(params, api_key=key))
    req = urllib.request.Request(url, headers={"User-Agent": "lean-coder/serp"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.loads(r.read(8_000_000).decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read(20_000).decode("utf-8", "replace")).get("error") or e.reason
        except Exception:
            msg = e.reason
        hint = {401: " (check the key)", 429: " (out of credits or over the hourly limit)"}.get(e.code, "")
        raise SerpError(f"SerpApi HTTP {e.code}{hint}: {str(msg).replace(key, '***')[:200]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        why = str(getattr(e, "reason", e)).replace(key, "***")[:200]
        slow = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
        sent = slow and "handshake" not in why and not isinstance(e, urllib.error.URLError)   # connecting: nothing sent yet
        err = SerpError(f"SerpApi {'timed out' if slow else 'unreachable'}: {why}. Not retried"
                        + (", it may already have used a credit" if sent else ""))
        err.charged = sent
        raise err from None
    except ValueError:
        raise SerpError("SerpApi sent a reply that isn't JSON") from None


def account():
    """Account info. This endpoint is free."""
    return _http("account.json", {})


def fetch(action, params, fresh=False, whole=False):
    """-> (data, spent). Cache first, then the cap, then one live search."""
    if not api_key():
        raise SerpError(f"no SerpApi key - put it in {_paths()['key']} or set {KEY_ENV}")
    params = {k: v for k, v in params.items() if v not in (None, "")}
    name = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:32] + ".json"
    path = _paths()["cache"] / name
    with _LOCK:
        if not fresh:
            hit = _read_json(path)
            if hit.get("exp", 0) > time.time() and isinstance(hit.get("data"), dict):
                return hit["data"], 0
        cap = settings()["daily_cap"]
        if cap and used_today() >= cap:
            raise SerpError(f"daily cap reached ({cap}). The user can change it with /serp cap N or /serp cap off")
        if credits_left() == 0:
            raise SerpError("no SerpApi credits left. Cached results, find and info still work")
        try:
            raw = _http("search.json", dict(params, no_cache="true") if fresh else params)
        except SerpError as e:
            if e.charged:
                _count_one()
            raise
        if not isinstance(raw, dict):
            raise SerpError("unexpected reply from SerpApi")
        err = str(raw.get("error") or "")
        if err and "returned any results" not in err:
            raise SerpError(err.replace(api_key(), "***")[:200])
        _count_one()
        data = {k: v for k, v in raw.items() if v and (k not in META if whole else k in KEEP)}
        clear_cache(expired_only=True)
        _write_json(path, {"exp": time.time() + TTL.get(action, 3600), "data": data})
        return data, 1


# ---- small pure helpers ----------------------------------------------------
def _s(v, limit=200):
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v if x)
    v = " ".join(str(v if v is not None else "").split())
    return v if len(v) <= limit else v[:limit - 3].rstrip() + "..."


def _join(*parts):
    return " | ".join(p for p in (_s(x) for x in parts) if p)


def _rows(v):
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _dict(v):
    return v if isinstance(v, dict) else {}


def _mins(n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        return ""
    return f"{n // 60}h {n % 60:02d}m" if n >= 60 else f"{n}m"


def _rating(r):
    if not r.get("rating"):
        return ""
    return f"{r['rating']}/5" + (f" ({r['reviews']} reviews)" if isinstance(r.get("reviews"), int) else "")


def parse_day(text, label):
    text = str(text or "").strip()
    if not text:
        raise SerpError(f"needs '{label}' as YYYY-MM-DD")
    try:
        d = datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise SerpError(f"bad {label} '{text}', use YYYY-MM-DD") from None
    if d < date.today():
        raise SerpError(f"{label} {text} is in the past")
    return d


def place_list(data):
    one = data.get("place_results")
    if isinstance(one, dict) and one:
        return [one]
    return _rows(one) or _rows(data.get("local_results"))


def today_hours(p):
    day = date.today().strftime("%A").lower()
    for hours in (p.get("operating_hours"), p.get("hours")):
        for h in ([hours] if isinstance(hours, dict) else _rows(hours)):
            if h.get(day):
                return _s(h[day])
    return ""


def _link(u):
    """Drop tracking parameters; '' when there is no usable link."""
    u = str(u or "")
    base, q, query = u.partition("?")
    if q:
        keep = [x for x in query.split("&") if not re.match(r"(utm_\w+|cm_mmc|gclid|fbclid|srsltid|y_source)=", x, re.I)]
        u = base + ("?" + "&".join(keep) if keep else "")
    return u if len(u) <= 400 else base if len(base) <= 400 else ""


# ---- formatters (pure: data -> lines) --------------------------------------
def fmt_places(data, n):
    out = []
    for p in place_list(data)[:n]:
        hrs = today_hours(p)
        out.append("- " + _join(p.get("title"), p.get("type"), _rating(p), p.get("price")))
        for line in (_join(p.get("open_state"), f"today: {hrs}" if hrs else ""),
                     _join(p.get("address"), p.get("phone"), _link(p.get("website")))):
            if line:
                out.append("  " + line)
        if p.get("place_id"):
            out.append(f"  id: {p['place_id']}")
    return out


WHEN_WORDS = (("today", r"today|tonight"), ("tomorrow", r"tomorrow"), ("weekend", r"(?:this |the )?weekend"),
              ("next_week", r"next week"), ("week", r"this week"), ("month", r"this month"))


def event_query(query, when=""):
    """-> (query, when). Google needs the word 'events' and finds nothing for 'this weekend', so dates are filtered here."""
    for name, words in WHEN_WORDS:
        cut = re.sub(rf"\b(?:{words})\b", " ", query, flags=re.I)
        if cut != query and " ".join(cut.split()):
            query, when = " ".join(cut.split()), when or name
            break
    if not re.search(r"\bevents?\b", query, re.I):
        m = re.search(r"\s(?:in|near|around|at)\s", query, re.I)
        query = f"{query[:m.start()]} events{query[m.start():]}" if m else f"{query} events"
    return query, when


def event_days(e, today):
    """-> (first, last) day, or None. Google gives 'Jan 3' with no year."""
    d = _dict(e.get("date"))
    found = []
    for text in (d.get("start_date"), d.get("when")):
        for mon, day in re.findall(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? (\d{1,2})\b", str(text or "")):
            for year in (today.year - 1, today.year, today.year + 1):
                try:
                    x = datetime.strptime(f"{year} {mon} {day}", "%Y %b %d").date()
                except ValueError:
                    continue
                if x >= today - timedelta(days=90):
                    found.append(x)
                    break
    return (found[0], max(found)) if found else None


def event_window(when, today):
    monday = today - timedelta(days=today.weekday())
    a, b = {"today": (0, 0), "tomorrow": (1, 1), "week": (0, 6), "month": (0, 30)}.get(when, (0, 0))
    if when == "weekend":
        return max(today, monday + timedelta(days=4)), monday + timedelta(days=6)       # Friday to Sunday
    if when == "next_week":
        return monday + timedelta(days=7), monday + timedelta(days=13)
    return today + timedelta(days=a), today + timedelta(days=b)


def fmt_events(data, n, when="", today=None):
    """Soonest first, finished ones dropped, limited to the 'when' window."""
    today = today or date.today()
    rows = [(event_days(e, today), i, e) for i, e in enumerate(_rows(data.get("events_results")))]
    rows = sorted((r for r in rows if not r[0] or r[0][1] >= today), key=lambda r: (r[0][0] if r[0] else date.max, r[1]))
    out, total = [], len(rows)
    if when and rows:
        a, b = event_window(when, today)
        later = next((r for r in rows if r[0] and r[0][0] > b), None)
        rows = [r for r in rows if r[0] and r[0][0] <= b and r[0][1] >= a]
        if not rows:
            return [f"none of the {total} events found are in that period ({a} to {b})"
                    + (f". Next: {_s(later[2].get('title'))}, {later[0][0]}" if later else "")]
    for _, _, e in rows[:n]:
        d, v = _dict(e.get("date")), _dict(e.get("venue"))
        out.append("- " + _join(e.get("title"), e.get("type"), d.get("when") or d.get("start_date"), v.get("name"), e.get("price")))
        for line in (_s(e.get("address")), _s(e.get("description")), _link(e.get("link"))):
            if line:
                out.append("  " + line)
    if len(rows) > n:
        out.append(f"... {len(rows) - n} more, raise count to see them (free while cached)")
    return out


def _step(d):
    extra = [x for x in d.get("extensions") or [] if isinstance(x, str)] if isinstance(d.get("extensions"), list) else []
    return _join(d.get("title"), extra, d.get("formatted_distance"))


def _via(v):
    v = _s(v)                      # transit puts its frequency here, e.g. "every 10 min"
    return v if not v or v.lower().startswith("every ") else f"via {v}"


def fmt_directions(data, n):
    """Every route in summary; turn-by-turn for the first. Transit legs are shown for all."""
    out = []
    for i, r in enumerate(_rows(data.get("directions"))[:min(n, 3)]):
        times = f"{r['start_time']} to {r['end_time']}" if r.get("start_time") and r.get("end_time") else ""
        usual = f"usually {r['typical_duration_range']}" if r.get("typical_duration_range") else ""
        out.append("- " + _join(r.get("travel_mode"), _via(r.get("via")), times,
                                r.get("formatted_duration"), usual, r.get("formatted_distance"), r.get("cost")))
        note = _s(r.get("extensions")) if isinstance(r.get("extensions"), list) else ""
        if note:
            out.append("  " + note)
        steps = []
        for t in _rows(r.get("trips")):
            a, b = _dict(t.get("start_stop")), _dict(t.get("end_stop"))
            stops = " -> ".join(_s(f"{x.get('name')} {x.get('time') or ''}") for x in (a, b) if x.get("name"))
            turns = [x for x in (_step(d) for d in _rows(t.get("details"))) if x]
            if stops or str(r.get("travel_mode")).lower() == "transit":
                steps.append(_join(t.get("travel_mode"), t.get("title"), stops, t.get("formatted_duration")))
            elif i == 0:
                steps += turns or ([_join(t["title"], t.get("formatted_distance"))] if t.get("title") else [])
        out += ["  " + s for s in steps[:25]]
        if len(steps) > 25:
            out.append(f"  ... {len(steps) - 25} more steps")
    return out


def fmt_shopping(data, n, by_price=False):
    out, rows = [], _rows(data.get("shopping_results"))
    if by_price:        # Google often ignores sort_by, so order what came back
        def cost(p):
            v = p.get("extracted_price")
            return v if isinstance(v, (int, float)) else float("inf")
        rows = sorted(rows, key=cost)
    for p in rows[:n]:
        was = f"was {p['old_price']}" if p.get("old_price") else ""
        out.append("- " + _join(p.get("price"), was, p.get("title"), p.get("source"), _rating(p), p.get("delivery")))
        link = str(p.get("link") or p.get("product_link") or "")
        if link and "ibp=oshop" not in link and _link(link):     # Google's own product links are huge and useless here
            out.append("  " + _link(link))
    return out


def fmt_flights(data, n, currency):
    out = []
    for f in (_rows(data.get("best_flights")) + _rows(data.get("other_flights")))[:n]:
        legs = _rows(f.get("flights"))
        if not legs:
            continue
        a, b = _dict(legs[0].get("departure_airport")), _dict(legs[-1].get("arrival_airport"))
        stops = len(legs) - 1
        airlines = list(dict.fromkeys(x.get("airline") for x in legs if x.get("airline")))
        price = f"{currency} {f['price']}" if f.get("price") else "no price"
        out.append("- " + _join(price, airlines, "nonstop" if not stops else f"{stops} stop" + "s" * (stops > 1),
                                _mins(f.get("total_duration")), f.get("type")))
        out.append("  " + _s(f"{a.get('id')} {a.get('time')} -> {b.get('id')} {b.get('time')}") + "  "
                   + _s([x.get("flight_number") for x in legs]))
        via = [_join(f"{x.get('id') or x.get('name')} {_mins(x.get('duration'))}".strip(), "overnight" if x.get("overnight") else "")
               for x in _rows(f.get("layovers"))]
        late = "often 30+ min late" if any(x.get("often_delayed_by_over_30_min") for x in legs) else ""
        extra = _join("stops: " + ", ".join(via) if via else "", late)
        if extra:
            out.append("  " + extra)
    info = _dict(data.get("price_insights"))
    level, usual = info.get("price_level"), info.get("typical_price_range")
    if out and level:
        out.append(f"Google rates current prices as: {_s(level)}"
                   + (f" (usually {currency} {usual[0]}-{usual[1]})" if isinstance(usual, list) and len(usual) == 2 else ""))
    if any(str(f.get("type")).lower() == "round trip" for f in _rows(data.get("best_flights")) + _rows(data.get("other_flights"))):
        out.append("prices are for the whole round trip; only the outbound flight is shown")
    return out


def fmt_hotels(data, n):
    out = []
    for h in _rows(data.get("properties"))[:n]:
        def money(k):
            m = _dict(h.get(k))
            return m.get("display_price") or m.get("lowest") or ""
        night, total = money("rate_per_night"), money("total_rate")
        score = _rating({"rating": h.get("overall_rating"), "reviews": h.get("reviews")})
        out.append("- " + _join(f"{night}/night" if night else "no price", f"{total} total" if total else "",
                                h.get("name"), h.get("hotel_class"), score, h.get("deal")))
        perks = h.get("amenities")
        for line in (_s(perks[:8]) if isinstance(perks, list) else "", _link(h.get("link"))):
            if line:
                out.append("  " + line)
    return out


def fmt_reviews(data, n):
    out = []
    p = _dict(data.get("place_info"))
    if p:
        out.append(_join(p.get("title"), p.get("address"), _rating(p)))
    rows = _rows(data.get("reviews"))[:n]
    for r in rows:
        out.append("- " + _join(f"{r['rating']}/5" if r.get("rating") else "", r.get("date")) + ": "
                   + (_s(r.get("snippet"), 400) or "(no text)"))
    return out if rows else []


# ---- catalogue -------------------------------------------------------------
def catalog():
    if not _CATALOG:
        try:
            _CATALOG.update(json.loads(Path(__file__).with_name("serp_catalog.json").read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise SerpError(f"can't read serp_catalog.json: {e}") from None
    return _CATALOG


def engine_entry(name):
    name, cat = str(name or "").strip().lower(), catalog()
    if name in cat:
        return name, cat[name]
    if not name:
        raise SerpError("needs 'engine' - use action=find to look one up")
    near = difflib.get_close_matches(name, cat, 5, 0.5) or [k for k in cat if name in k][:5]
    raise SerpError(f"no engine '{name}'" + (f", did you mean {', '.join(near)}?" if near else ", try action=find"))


ALSO = {"stock": ("finance",), "stocks": ("finance",), "share": ("finance",), "shares": ("finance",), "crypto": ("finance",),
        "house": ("zillow", "realtor"), "houses": ("zillow", "realtor"), "rent": ("rentals",), "apartment": ("rentals",),
        "restaurant": ("yelp", "maps"), "restaurants": ("yelp", "maps"), "paper": ("scholar",), "papers": ("scholar",),
        "photo": ("images",), "photos": ("images",), "app": ("apps",), "film": ("movies",)}
FILLER = {"a", "an", "the", "for", "of", "in", "on", "to", "and", "or", "search", "find", "engine", "api", "times", "cheap", "best"}


def find_engines(query, n):
    cat, words = catalog(), re.findall(r"[a-z0-9]+", str(query or "").lower())
    if not words:
        groups = {}
        for k, v in cat.items():
            groups.setdefault(v["g"], []).append(k)
        return [f"- {g} ({len(ks)}): {', '.join(ks)}" for g, ks in groups.items()]
    words = list(dict.fromkeys(x for w in words if w not in FILLER for x in (w, *ALSO.get(w, ()))))
    texts = {k: (set(re.findall(r"[a-z0-9]+", f"{k} {v['t']}".lower().replace("_", " "))), f"{k} {v['t']} {v['g']}".lower(),
                 set(re.findall(r"[a-z0-9]+", v.get("w", "").lower()))) for k, v in cat.items()}
    scores = dict.fromkeys(cat, 0.0)
    for w in words:
        forms = {w, w + "s", w[:-1] if len(w) > 3 and w.endswith("s") else w}
        hits = {k: 6 if forms & name else 3 if any(len(f) > 3 and f in text for f in forms) else 2 if forms & desc else 0
                for k, (name, text, desc) in texts.items()}
        common = sum(1 for x in hits.values() if x)
        for k, x in hits.items():
            scores[k] += x * (1 + 10 / (common + 4))           # a rare word says more than a common one
    ranked = sorted((-x - (1.5 if k.startswith("google") else 0), len(k), k) for k, x in scores.items() if x)
    return ([f"- {k}: " + cat[k]["t"] + (f" - {cat[k]['w']}" if cat[k].get("w") else "") for _, _, k in ranked[:n]]
            or ["no engine for that. engine=google (q) covers general questions, including weather and sports scores"])


def _docs(url):
    """The Markdown version of one SerpApi docs page. Free, and the key is not sent."""
    req = urllib.request.Request(url + ".md", headers={"User-Agent": "lean-coder/serp"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read(1_000_000).decode("utf-8", "replace")


def parse_docs(text):
    """-> {parameter: (required, description)} from a docs page's parameter tables."""
    part = text.split("## API parameters", 1)[-1].split("\n## ")[0]
    out = {}
    for m in re.finditer(r"^\| `([^`]+)` \| ([^|]+) \| (.*?) \|?\s*$", part, re.M):
        if m[1] not in RESERVED:
            d = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", m[3].replace("\\|", "|")).replace("`", "").replace("**", "")
            d = re.sub(r"^Parameter (?:defines |is )?(?:the )?", "", " ".join(d.split()))
            out[m[1]] = (m[2].strip("* ").lower() == "yes", d)
    return out


def engine_info(name):
    name, e = engine_entry(name)
    path = _paths()["cache"] / f"docs-{name}.json"
    hit, live, note = _read_json(path), {}, ""
    if hit.get("exp", 0) > time.time() and isinstance(hit.get("p"), dict):
        live = hit["p"]
    else:
        try:
            live = parse_docs(_docs(e["u"]))
            if live:
                _write_json(path, {"exp": time.time() + DOCS_TTL, "p": live})
        except (OSError, ValueError):
            pass
        if not live:
            note = "descriptions unavailable (couldn't read the docs page), names only:"
    known = dict(e["p"])
    out = [f"{name} - {e['t']}" + (f" ({e['w']})" if e.get("w") else ""), "docs: " + e["u"], note or "params (* = required):"]
    for k in [*known, *(k for k in live if k not in known)]:
        req, text = live.get(k) or (known[k], "")
        out.append(f"  {k}{'*' if req else ''}" + (f": {_s(text, 300)}" if text else ""))
    return out


def call_params(name, e, given):
    """Check params against the catalogue before anything is spent."""
    if isinstance(given, str):
        try:
            given = json.loads(given or "{}")
        except ValueError:
            given = None
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise SerpError("params must be an object, e.g. {\"q\": \"coffee\"}")
    known = dict(e["p"])
    out = {}
    for k, v in given.items():
        if k in RESERVED:
            raise SerpError(f"leave '{k}' out of params" + (", use fresh=true" if k == "no_cache" else ""))
        if k not in known:
            near = difflib.get_close_matches(k, known, 3, 0.5)
            raise SerpError(f"{name} has no parameter '{k}'"
                            + (f", did you mean {', '.join(near)}?" if near else f". It takes: {', '.join(known)}"))
        if isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, (list, tuple)):
            v = ",".join(str(x) for x in v)
        elif isinstance(v, dict):
            raise SerpError(f"'{k}' must be text or a number")
        if v not in (None, ""):
            out[k] = str(v)
    missing = [k for k, req in known.items() if req and k not in out]
    if missing:
        raise SerpError(f"{name} needs {', '.join(missing)}. See action=info engine={name}")
    if name.startswith("google"):
        conf = settings()
        for k, v in (("hl", "en"), ("gl", conf["country"]), ("currency", conf["currency"])):
            if k in known and not (k == "gl" and name in NO_COUNTRY):
                out.setdefault(k, v)
    return out


# ---- layout renderer -------------------------------------------------------
def _dig(v, path):
    """Dotted lookup that maps over lists and flattens them. '.' is the value itself."""
    if path == ".":
        return v
    for part in path.split("."):
        if isinstance(v, list):
            got = []
            for x in v:
                y = x.get(part) if isinstance(x, dict) else None
                if y not in (None, "", [], {}):
                    got.extend(y if isinstance(y, list) else [y])
            v = got
        elif isinstance(v, dict):
            v = v.get(part)
        else:
            return None
    return v


def _text(v):
    """Anything -> readable one-value text."""
    if isinstance(v, dict):
        for k in ("name", "title", "text", "raw", "value", "snippet"):
            if v.get(k) not in (None, "", [], {}):
                return _text(v[k])
        return ", ".join(f"{k}: {x}" for k, x in v.items() if isinstance(x, (str, int, float)) and x != "")
    if isinstance(v, list):
        return ", ".join(t for t in (_text(x) for x in v[:12]) if t)
    return "" if v is None else str(v)


def _score(row, key):
    v = _dig(row, key)
    if isinstance(v, (dict, list)) or v in (None, "", 0):
        return ""
    n = row.get("reviews") if isinstance(row, dict) else None
    return f"rated {v}" + (f" ({_s(n)} reviews)" if isinstance(n, (int, str)) and n else "")


def _field(row, f):
    label, eq, rest = f.partition("=")
    if not eq:
        label, rest = "", f
    if rest.startswith("@"):
        return _score(row, rest[1:] or "rating")
    full, long = rest.startswith("##"), rest.startswith("#")
    secs, mins = rest.startswith("~s."), rest.startswith("~")
    path = rest[3:] if secs else rest.lstrip("#~")
    v = next((x for x in (_dig(row, p) for p in path.split(",")) if x not in (None, "", [], {})), None)
    if v is None or v is False:
        return ""
    if v is True:
        return label or path.rsplit(".", 1)[-1].replace("_", " ")
    if mins:
        v = v[0] if isinstance(v, list) else v
        if secs:
            return f"{int(v) // 60}:{int(v) % 60:02d}" if isinstance(v, (int, float)) else _s(v)
        v = _mins(v) or v
    t = re.sub(r" ?\[Highlight (?:start|end)\]", "", _text(v))
    if full:
        t = t.strip()
    elif re.match(r"https?://\S+$", t):
        if len(t) > 400 and not re.match(r"https?://[^/]*google\.", t):
            t = t.split("?")[0]                 # drop tracking; Google links need their query
        t = t if len(t) <= 400 else ""          # half a link is useless
    else:
        t = _s(re.sub(r"<[^>]+>", " ", t) if long else t, 400 if long else 160)
    return f"{label} {t}" if label and t else t


def parse_spec(text):
    """Layout text -> [(path, limit, lines, nested)], where nested has the same shape."""
    def head(part):
        m = re.match(r"\s*([\w.]+)(?:\[(-?\d+)\])?: (.*)$", part.strip(), re.S)
        if not m:
            raise SerpError(f"bad layout: {part[:60]}")
        lines = [[f.strip() for f in ln.split("|")] for ln in m[3].split(" // ")]
        return m[1], int(m[2]) if m[2] else None, lines
    out = []
    for sec in text.split(" ;; "):
        first, *subs = sec.split(" > ")
        out.append(head(first) + ([head(s) + ([],) for s in subs],))
    return out


def _render_row(row, lines, nested, pad):
    out = []
    for ln in lines:
        vals = [v for v in (_field(row, f) for f in ln) if v]
        if vals:
            out.append(pad + ("  " if out else "- ") + " | ".join(vals))
    for path, limit, sub, _ in nested:
        rows = _dig(row, path)
        rows = rows if isinstance(rows, list) else [rows] if rows else []
        for x in rows[:limit or 5]:
            out += _render_row(x, sub, [], pad + "    ")
        if len(rows) > (limit or 5):
            out.append(f"{pad}      ... {len(rows) - (limit or 5)} more {path}")
    return out


def render(data, spec, n):
    """Lay out one reply. Unlimited list sections get n rows."""
    parts = []
    for path, limit, lines, nested in parse_spec(spec):
        v = _dig(data, path)
        if v in (None, "", [], {}):
            continue
        rows = v if isinstance(v, list) else [v]
        cap = limit or n
        shown = rows[cap:] if cap < 0 else rows[:cap]
        body = [ln for row in shown for ln in _render_row(row, lines, nested, "")]
        if body:
            more = f" ({len(shown)} of {len(rows)})" if len(rows) > len(shown) else ""
            parts.append(("" if path == "." else path + more, body))
    out = []
    for title, body in parts:
        if title and (len(parts) > 1 or title.endswith(")")):
            out.append(f"[{title}]")
        out += body
    return out


def _next_page(data, sent):
    p = _dict(data.get("serpapi_pagination"))
    q = dict(parse_qsl(urlsplit(str(p.get("next") or "")).query))
    diff = {k: v for k, v in q.items() if k not in RESERVED and sent.get(k) != v}
    if not diff and p.get("next_page_token"):
        diff = {"next_page_token": p["next_page_token"]}
    return "more results: add params " + json.dumps(diff) if diff and len(str(diff)) < 1500 else ""


def call_engine(args, n, fresh):
    name, e = engine_entry(args.get("engine"))
    params = call_params(name, e, args.get("params"))
    data, spent = fetch("call", dict(params, engine=name), fresh, whole=True)
    section = str(args.get("section") or "").strip()
    if section:
        v = _dig(data, section)
        if v in (None, "", [], {}):
            raise SerpError(f"no '{section}' in the reply. It has: {', '.join(data) or 'nothing'}")
        lines, tail = json.dumps(v, ensure_ascii=False, indent=1).splitlines(), []
    else:
        lines = render(data, e["f"], n)
        used = {s[0].split(".")[0] for s in parse_spec(e["f"])}
        rest = [k for k, v in data.items() if isinstance(v, (dict, list)) and k not in used | QUIET]
        tail = [f"also in the reply: {', '.join(rest)} (section=NAME to see one)"] if rest and "." not in used else []
        tail += [x for x in [_next_page(data, params)] if x]
    text = "\n".join(lines)
    pages = max(1, -(-len(text) // PAGE))
    try:
        page = max(1, min(int(args.get("page") or 1), pages))
    except (TypeError, ValueError):
        page = 1
    if pages > 1:
        text = text[(page - 1) * PAGE:page * PAGE]
        tail.insert(0, f"page {page} of {pages}, repeat the call with page=N for the rest (free while cached)")
    return ([text] if text else ["(no results)"]) + tail, spent


# ---- actions ---------------------------------------------------------------
def _need(args, *names):
    vals = [str(args.get(x) or "").strip() for x in names]
    missing = [x for x, v in zip(names, vals) if not v]
    if missing:
        raise SerpError(f"{args.get('action')} needs " + " and ".join(f"'{m}'" for m in missing))
    return vals


def _airport(v):
    v = v.upper()
    if not re.fullmatch(r"[A-Z]{3}(,[A-Z]{3})*", v):
        raise SerpError(f"flights need 3-letter airport codes, got '{v}'")
    return v


def _in(query, near, saved=False):
    """Add the area, unless the query already names it or (for the saved default) some other place."""
    if not near or near.lower() in query.lower() or (saved and re.search(r"\b(in|near|around|at)\s+\S", query, re.I)):
        return query
    return f"{query} in {near}"


def dispatch(args):
    """-> (lines, credits spent)."""
    action, conf = args.get("action"), settings()
    if action not in ACTIONS:
        raise SerpError("action must be one of " + ", ".join(ACTIONS))
    try:
        n = max(1, min(int(args.get("count") or 6), 20))
    except (TypeError, ValueError):
        n = 6
    fresh = args.get("fresh") is True
    sort = args.get("sort") or "relevance"
    asked = str(args.get("near") or "").strip()
    near, saved = asked or conf["location"], not asked
    base = {"hl": "en", "gl": conf["country"]}

    if action == "credits":
        return credit_lines(), None
    if action == "find":
        return find_engines(args.get("query"), max(n, 10)), None
    if action == "info":
        return engine_info(args.get("engine")), None
    if action == "call":
        return call_engine(args, n, fresh)

    if action == "places":
        q, = _need(args, "query")
        data, spent = fetch(action, dict(base, engine="google_maps", type="search", q=_in(q, near, saved)), fresh)
        return fmt_places(data, n), spent

    if action == "events":
        q, = _need(args, "query")
        when = args.get("when") if args.get("when") in [w for w, _ in WHEN_WORDS] else ""
        q, when = event_query(q, when)
        data, spent = fetch(action, {"engine": "google_events", "q": _in(q, near, saved), "hl": "en"}, fresh)
        return fmt_events(data, n, when), spent

    if action == "directions":
        a, b = _need(args, "origin", "destination")
        mode = {"driving": 0, "cycling": 1, "walking": 2, "transit": 3}.get(args.get("mode") or "driving")
        if mode is None:
            raise SerpError("mode must be driving, walking, transit or cycling")
        at = str(args.get("depart") or "").strip()
        if at:
            try:
                at = f"depart_at:{int(datetime.strptime(at, '%Y-%m-%d %H:%M').timestamp())}"
            except ValueError:
                raise SerpError(f"bad depart '{at}', use 'YYYY-MM-DD HH:MM'") from None
        data, spent = fetch(action, dict(base, engine="google_maps_directions", start_addr=a, end_addr=b,
                                         travel_mode=str(mode), distance_unit="0", time=at), fresh)
        return fmt_directions(data, n), spent

    if action == "shopping":
        q, = _need(args, "query")
        data, spent = fetch(action, dict(base, engine="google_shopping", q=q,
                                         sort_by="1" if sort == "price" else ""), fresh)
        return fmt_shopping(data, n, sort == "price"), spent

    if action == "flights":
        a, b = (_airport(v) for v in _need(args, "origin", "destination"))
        out = parse_day(args.get("date"), "date")
        back = parse_day(args["end_date"], "end_date") if args.get("end_date") else None
        if back and back < out:
            raise SerpError("end_date is before date")
        data, spent = fetch(action, dict(base, engine="google_flights", departure_id=a, arrival_id=b,
                                         outbound_date=out.isoformat(), return_date=back.isoformat() if back else "",
                                         type="1" if back else "2", currency=conf["currency"]), fresh)
        return fmt_flights(data, n, conf["currency"]), spent

    if action == "hotels":
        q, = _need(args, "query")
        start = parse_day(args.get("date"), "date")
        end = parse_day(args["end_date"], "end_date") if args.get("end_date") else start + timedelta(days=1)
        if end <= start:
            raise SerpError("end_date must be after date")
        data, spent = fetch(action, dict(base, engine="google_hotels", q=_in(q, asked), check_in_date=start.isoformat(),
                                         check_out_date=end.isoformat(), currency=conf["currency"],
                                         sort_by={"price": "3", "rating": "8"}.get(sort, "")), fresh)
        return fmt_hotels(data, n), spent

    q, = _need(args, "query")                       # reviews
    pid, spent = q, 0
    if not re.fullmatch(r"ChIJ[\w-]{10,}", q):      # a name: find its place id first
        found, spent = fetch("places", dict(base, engine="google_maps", type="search", q=_in(q, near, saved)))
        pid = next((p["place_id"] for p in place_list(found) if p.get("place_id")), "")
        if not pid:
            return [], spent
    order = {"rating": "ratingHigh", "newest": "newestFirst", "worst": "ratingLow"}.get(sort, "")
    data, more = fetch(action, {"engine": "google_maps_reviews", "place_id": pid, "hl": "en", "sort_by": order}, fresh)
    return fmt_reviews(data, n), spent + more


def credit_lines():
    if not api_key():
        raise SerpError(f"no SerpApi key - put it in {_paths()['key']} or set {KEY_ENV}")
    a, cap, used = account(), settings()["daily_cap"], used_today()
    left = credits_left(a.get("total_searches_left"))
    out = [f"left: {'?' if left is None else left} (plan: {a.get('searches_per_month', '?')} a month, "
           f"{a.get('this_month_usage', '?')} used, can lag a few minutes)"]
    if a.get("account_rate_limit_per_hour"):
        out.append(f"hourly limit: {a['account_rate_limit_per_hour']}, {a.get('this_hour_searches', '?')} used this hour")
    out.append(f"this device today: {used}" + (f", {max(0, cap - used)} left under the {cap} cap" if cap else ", no daily cap"))
    return out


def footer(spent):
    if spent is None:
        return "[serp] free, nothing searched"
    if not spent:
        return "[serp] cached, no credit used"
    cap = settings()["daily_cap"]
    left = credits_left()
    return (f"[serp] {spent} search{'es' * (spent > 1)} used, {used_today()} today"
            + (f" of {cap} cap" if cap else "")
            + (f", about {left} credits left" if left is not None else ""))


def run(args, cwd):
    args = args if isinstance(args, dict) else {}
    try:
        lines, spent = dispatch(args)
        return "\n".join(lines or ["(no results)"]) + "\n" + footer(spent)
    except SerpError as e:
        return f"error: {e}"


# ---- /serp command ---------------------------------------------------------
def command(arg):
    """Handle '/serp ...' and return the text to show."""
    word, _, rest = str(arg or "").strip().partition(" ")
    word, rest = word.lower(), rest.strip()
    if word == "cap":
        if rest.lower() in ("off", "0", "none"):
            save_setting("daily_cap", 0)
            return "daily cap: off"
        if rest.isdigit():
            save_setting("daily_cap", int(rest))
            return f"daily cap: {int(rest)} searches ({used_today()} used today)"
        return "usage: /serp cap N | off"
    if word in ("location", "country", "currency"):
        off = rest.lower() in ("off", "none")
        if word == "location" and not rest:
            return "usage: /serp location TEXT | off"
        if word == "country" and not (off or re.fullmatch(r"[A-Za-z]{2}", rest)):
            return "usage: /serp country XX | off   (two letters, e.g. au)"
        if word == "currency" and not (off or re.fullmatch(r"[A-Za-z]{3}", rest)):
            return "usage: /serp currency XXX | off   (three letters, e.g. AUD)"
        value = "" if off else {"country": rest.lower(), "currency": rest.upper()}.get(word, rest)
        save_setting(word, value)
        if word == "currency" and off:
            return f"default currency: {settings()['currency']} (follows the country)"
        return f"default {word}: {value or 'none'}"
    if word == "clear":
        return f"cleared {clear_cache()} cached results"
    if word:
        return "usage: /serp [cap N|off | location TEXT|off | country XX|off | currency XXX|off | clear]"
    s = settings()
    try:
        a = account() if api_key() else {}
        left = credits_left(a.get("total_searches_left")) if a else None
        credits = f"{'?' if left is None else left} of {a.get('searches_per_month', '?')} left this month"
    except SerpError as e:
        credits = f"unknown ({e})"
    return "\n".join([f"key:       {'set' if api_key() else 'missing'}",
                      f"credits:   {credits}",
                      f"today:     {used_today()} searches, cap {s['daily_cap'] or 'off'}",
                      f"location:  {s['location'] or 'none'}",
                      f"country:   {s['country'] or 'none'}",
                      f"currency:  {s['currency']}"])


def setup(lc, cfg):
    lc["register_command"]("/serp", lambda agent, c, arg: print(command(arg)),
                           "SerpApi credits, daily cap, default location",
                           lambda agent, c: ["cap", "location", "country", "currency", "clear"])
