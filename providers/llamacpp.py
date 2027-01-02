"""lean-coder provider plugin: llama.cpp (via llama-server).

llama.cpp's `llama-server` is the most widely-used self-hosted OpenAI-compatible
inference server (the engine Ollama itself wraps). Many people run raw llama-server
directly - for GGUF models, custom quants, or hardware Ollama doesn't package well.
This provider drives any llama-server exactly like the bundled ollama backend,
without going through Ollama.

BACKEND: `llama-server -m model.gguf --port 8080 --jinja`
  - OpenAI shape: POST {base}/v1/chat/completions  (messages, tools, stream)
  - Model list:  GET  {base}/v1/models  (returns the one loaded model)
  - Health:      GET  {base}/health
  - Local, NO AUTH by default (optional --api-key; honoured via LLAMACPP_API_KEY).
  - Tool calling: supported since PR #9639, but REQUIRES the server started with
    `--jinja` (uses the model's chat template to format tool calls). A server
    started WITHOUT --jinja silently ignores the tools array; small GGUF models
    may also text-encode calls, so we run core's parse_text_tool_calls fallback
    exactly like OllamaClient.chat does.

SERVER-SIDE TOOL-USE NOTES (stock llama-server):
  - Multi-turn tool use needs each replayed assistant tool_call to carry the strict
    OpenAI shape {"id","type":"function","function":{...}} or --jinja 500s with
    "Missing tool call type" on turn 2+. We emit that shape (see _consume), and
    _wire_messages adds it to calls saved by another provider (Claude, ollama).
  - Verify the loaded template actually supports tools: GET {base}/props ->
    chat_template_tool_use should be present.
  - Qwen models: if calls come back as literal `<function=...>` text instead of
    structured tool_calls, start the server with
    --chat-template-kwargs '{"tool_call_format":"json"}' (else our text fallback
    catches them, but structured is cleaner).
  - arguments type (llama.cpp #20198): recent llama-server returns
    tool_calls[].function.arguments as a JSON object, older/OpenAI/ollama as a
    string - _consume accepts either.
  - thinking control: stock llama-server IGNORES a top-level enable_thinking/think
    key; Qwen-class templates only honour it via chat_template_kwargs. chat() maps
    cfg.think (bool|None|level str) -> chat_template_kwargs.enable_thinking (+ reasoning_effort for a level) so --think off/on
    actually takes effect (None = leave the template default). Without it, a
    thinking model dumps everything into reasoning_content and a pure-text turn
    (e.g. auto_compact) returns EMPTY content. _consume streams the reasoning_content
    channel dimmed (like ollama) and keeps it out of the content body.

SEVERAL SERVERS: [providers.llamacpp] hosts = ["http://127.0.0.1:8091", "http://rig:8091"]
(or /llamacpp add <url>). /model lists every reachable server's models together as
'<id> @ host:port', and a chat is only ever sent to the server in its model's name. A
plain id (a session saved with one server) means the first server. LLAMACPP_API_KEY goes
to the first server only. A single `host = "..."` still works, with plain ids.

Free + local, like ollama - not gated behind EVAL_ALLOW_PAID.
"""
import base64
import http.client
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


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


_PROVIDER    = "llamacpp"
_DEFAULT_HOST = "http://127.0.0.1:8080"

_CTX_DEFAULT = 32_768        # fallback when the server gives no window
# cfg.think level -> chat_template_kwargs.reasoning_effort (qwen3.8: low/medium/xhigh).
_EFFORT    = {"low": "low", "medium": "medium", "med": "medium",
              "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}
_THINK_OFF = {"off", "false", "no", "0", "none", ""}


# Reply-length guard for LOCAL models. A paid API is never capped (a cut reply
# wastes the turn), but locally a runaway/looping model can grind the GPU for
# many minutes with nothing else able to run. Default 32k is far above any real
# reply; /set max_out <n> to change, /set max_out 0 for unlimited.
_MAX_OUT_DEFAULT = 32_768


def _max_out(cfg):
    """Configured local reply cap: None = unlimited, else a positive int."""
    try:
        v = cfg.setting("max_out") if cfg is not None else None
    except Exception:
        v = None
    if v in (None, ""):
        return _MAX_OUT_DEFAULT
    try:
        v = int(v)
    except (TypeError, ValueError):
        return _MAX_OUT_DEFAULT
    return v if v > 0 else None


def _note_cut(cfg, finish):
    """Tell the operator when OUR cap cut the reply (never silent truncation)."""
    cap = _max_out(cfg)
    if finish == "length" and cap:
        print(_lc["yellow"](f"[!] reply hit max_out ({cap:,} tokens) and was cut off - "
                            f"/set max_out <higher> or /set max_out 0 for unlimited"))

_lc = {}
_CFG = None      # the live cfg, kept from setup()
# Active base URL, resolved at setup() from (in precedence order) the provider-scoped
# 'host' setting (config.toml [providers.llamacpp].host, or a session override), then
# the LLAMACPP_HOST env, then the default. /llamacpp host updates this + persists.
_HOST = None
# Further servers (the 'hosts' setting minus _HOST). Empty = classic single server.
_EXTRA = []
_DOWN = {}               # base URL that just failed -> monotonic time to try again
_CHECK_TIMEOUT = 5.0     # the look at a server's model list before each chat
_MULTI_TIMEOUT = 3.0     # listing several servers: a switched-off box must not stall /model
_DOWN_RETRY = 5.0
_CTX_RETRY_DOWN = 30.0   # several servers: re-read a missing window sooner


def _entry_status(m):
    """A /v1/models entry's router status as a lowercase string, or None. Accepts
    both the object form {"status": {"value": "loaded", ...}} and a bare string."""
    st = m.get("status")
    if isinstance(st, dict):
        st = st.get("value")
    return st.lower() if isinstance(st, str) and st else None


def _entry_ctx(m):
    """A /v1/models entry's `context_length` (router mode: the per-request window, given
    from the preset while the model is unloaded), or None."""
    n = m.get("context_length")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


# Last model this process sent to the server: a different one means a possible
# router swap, so we probe its status once and warn about the load wait.
_LAST_SENT = None


# Context window per (host, model). A loaded model's /props value caches for good; an
# unloaded one's listed window, or the fallback on a miss, caches for
# _CTX_RETRY s so the per-render status bar never stalls on a down host. A reply
# from the model (it's loaded now) drops such an entry so the next read is real.
_CTX_CACHE = {}
_CTX_RETRY = 300.0


def _props_ctx(base, model, timeout=3):
    """Per-conversation window from GET /props?model=<id> (plain /props fallback):
    default_generation_settings.n_ctx. That is ALREADY per slot (llama-server reports
    n_ctx_slot() = llama_n_ctx_seq, capped by --kv-unified-per-slot), so it is NOT
    divided by total_slots. None when unreadable. Router: an UNLOADED model is
    never probed, so reading the window can't trigger a 30-65s swap."""
    q = f"?model={urllib.parse.quote(model)}" if model else ""
    for path in ((f"/props{q}", "/props") if q else ("/props",)):
        try:
            req = _request(base, path)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
        except (urllib.error.HTTPError, http.client.HTTPException, ValueError):
            continue
        except OSError:             # no answer at all: the plain URL would only wait again
            return None
        if not isinstance(d, dict):
            continue
        n = (d.get("default_generation_settings") or {}).get("n_ctx") or d.get("n_ctx")
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if n > 0:
            return n
    return None


def _ctx_window(model):
    """Cached window for `model` on its server: /props if it's loaded, else the one the
    model list gives, else _CTX_DEFAULT."""
    import time as _t
    base, model = _resolve(model)
    key = (base, model or "")
    hit = _CTX_CACHE.get(key)
    if hit and (hit[1] is None or _t.monotonic() < hit[1]):
        return hit[0]
    n = None
    known, st, listed = _probe(base, model)
    if known and st in (None, "loaded"):   # single-model server (no status) or loaded
        n = _props_ctx(base, model)
    if n:
        _CTX_CACHE[key] = (n, None)
        return n
    n = listed or _CTX_DEFAULT
    _CTX_CACHE[key] = (n, _t.monotonic() + (_CTX_RETRY if known else _CTX_RETRY_DOWN))
    return n


# Sampling card per (host, model): what llama-server applies when a request OMITS a
# field (router preset / CLI flags / GGUF general.sampling.*), read from
# /props default_generation_settings. Values equal to llama.cpp's compiled built-ins
# mean "nobody set it" and are not reported as a card. Cached like _CTX_CACHE.
_SAMP_CACHE = {}
_LLAMA_BUILTIN = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
                  "presence_penalty": 0.0, "repeat_penalty": 1.0}
_PROPS_KEYS = {"temperature": "temperature", "temp": "temperature", "top_k": "top_k",
               "top_p": "top_p", "min_p": "min_p", "presence_penalty": "presence_penalty",
               "repeat_penalty": "repeat_penalty"}


def _props_card(base, model, timeout=3):
    """dict of non-built-in sampling defaults the server applies, {} if it only has
    built-ins, None if /props is unreadable (unloaded router model / old server)."""
    q = f"?model={urllib.parse.quote(model)}" if model else ""
    for path in ((f"/props{q}", "/props") if q else ("/props",)):
        try:
            req = _request(base, path)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
        except (urllib.error.HTTPError, http.client.HTTPException, ValueError):
            continue
        except OSError:             # no answer at all: the plain URL would only wait again
            return None
        g = (d.get("default_generation_settings") or {}) if isinstance(d, dict) else {}
        g = g.get("params") if isinstance(g.get("params"), dict) else g
        card = {}
        for pk, k in _PROPS_KEYS.items():
            v = g.get(pk)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if abs(float(v) - _LLAMA_BUILTIN[k]) > 1e-6:
                    card[k] = v
        return card
    return None


def _server_card(model):
    import time as _t
    base, model = _resolve(model)
    key = (base, model or "")
    hit = _SAMP_CACHE.get(key)
    if hit and (hit[1] is None or _t.monotonic() < hit[1]):
        return hit[0]
    known, st, _ = _probe(base, model)
    card = _props_card(base, model) if known and st in (None, "loaded") else None
    # A router preset that isn't loaded yet can't be read without a swap: retry later.
    _SAMP_CACHE[key] = (card, None if card is not None else
                        _t.monotonic() + (_CTX_RETRY if known else _CTX_RETRY_DOWN))
    return card


def _base():
    """Active llama-server base URL. Precedence: the /llamacpp-set host (module state,
    seeded from cfg at setup) -> LLAMACPP_HOST env -> the compiled default. rstrip so
    '{base}/v1/...' never doubles a slash."""
    return (_HOST or os.environ.get("LLAMACPP_HOST") or _DEFAULT_HOST).rstrip("/")


def _hosts():
    """Every configured server, the primary first, no repeats."""
    return list(dict.fromkeys([_base()] + [h.rstrip("/") for h in _EXTRA]))


def _label(base):
    """Short name for a server in /model: its host:port (https keeps its scheme, so it
    can't be mistaken for http on the same port). Never shows user:pass@."""
    scheme, _, rest = base.partition("://")
    rest = rest.rpartition("@")[2]
    return rest if scheme == "http" else f"{scheme}://{rest}"


def _host_entries(base, timeout=10, why=None):
    """One server's raw /v1/models entries, or None if it can't be read. `why` (a list)
    gets the HTTP status when the server did answer, with an error."""
    try:
        req = _request(base, "/v1/models")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        return [m for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
    except urllib.error.HTTPError as e:
        if why is not None:
            why.append(e.code)
        return None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError,
            KeyError, AttributeError, TypeError):
        return None


def _host_status(base, timeout=10):
    """{id: status} for one server's router-mode entries; {} without a status field."""
    out = {}
    for m in _host_entries(base, timeout) or []:
        st = _entry_status(m)
        if st:
            out[m["id"]] = st
    return out


def _shown(base, raw, hosts):
    """The name /model uses for `raw` on `base`: plain if it's the only server."""
    return raw if hosts == [base] else f"{raw} @ {_label(base)}"


def _resolve(model):
    """(base URL, id on that server) for a listed model name. Read off the name alone, so
    it can't go stale: '<id> @ host:port' is that server, anything else the primary. A
    suffix no configured server matches stays part of the id, which _check refuses."""
    hosts = _hosts()
    raw, sep, label = (model or "").rpartition(" @ ")
    if sep:
        for b in hosts:
            if _label(b) == label:
                return b, raw
    return hosts[0], model


def _orphan(model):
    """True if the name's '@ host:port' matches no configured server."""
    return " @ " in (model or "") and _resolve(model)[1] == model


def _keep(model):
    """keep_model hook: the model's current name if core must not swap it for another
    server's, else ""."""
    if not _strict(model):
        return ""
    if _orphan(model):
        return model
    now = _shown(*_resolve(model), _hosts())
    _carry_override(_CFG, model, now)
    return now


def _carry_override(cfg, was, now, replace=False):
    """A renamed model keeps its compaction override. `replace`: also over an older one
    already stored under the new name."""
    ov = getattr(cfg, "compact_overrides", None)
    if was != now and isinstance(ov, dict) and was in ov and (replace or now not in ov):
        ov[now] = dict(ov[was])


def _strict(model):
    """Must the server be seen to list `model` before we use it? Yes with several servers
    or a suffixed name. A single plain server is left alone, as it always was."""
    return len(_hosts()) > 1 or " @ " in (model or "")


def _check(model):
    """Before a request: (base URL, id on that server), or raise unless that server lists
    it now. A single-model llama-server ignores the name and would answer as whatever it
    has loaded."""
    base, raw = _resolve(model)
    if not _strict(model):
        return base, raw
    why = []
    got = _host_entries(base, _CHECK_TIMEOUT, why)
    if why:
        hint = f" - {_key_hint(base)}" if why[0] in (401, 403) else ""
        raise RuntimeError(f"llama-server {_label(base)} answered HTTP {why[0]}{hint}")
    if got is None:
        _DOWN[base] = time.monotonic() + _DOWN_RETRY
        raise RuntimeError(f"llama-server {_label(base)} isn't answering, so {model} is unavailable"
                           " - start it, or /model to pick another")
    _DOWN.pop(base, None)
    if raw not in [m["id"] for m in got]:
        raise RuntimeError(f"llama-server {_label(base)} doesn't have {raw} - /model to pick another")
    return base, raw


def _fail_if_unreachable(base, cfg):
    """Single server, before a request: raise if its port gives no answer at all, so a
    switched-off box fails once instead of after every lookup has timed out in turn.
    Anything else (refused, bad name) is left to the request, which fails at once."""
    u = urllib.parse.urlsplit(base)
    try:
        host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
        if not host or (u.scheme in urllib.request.getproxies()
                        and not urllib.request.proxy_bypass(host)):
            return                          # a proxy makes the connection, not us
        wait = min(getattr(cfg, "gen_connect_timeout", None) or 10, _CHECK_TIMEOUT)
        socket.create_connection((host, port), timeout=wait).close()
    except (socket.timeout, TimeoutError):
        raise RuntimeError(f"llama-server {_label(base)} isn't answering"
                           " - start it, or /model to pick another") from None
    except (OSError, ValueError):
        return


def _probe(base, raw):
    """(known, status, listed window) of a model on its server; status None without router
    mode, window None if the list doesn't give one. known is False when the server is
    down or lists other models (never for a single server)."""
    if not (_CFG and raw):
        return True, None, None
    several = len(_hosts()) > 1
    if several and base in _DOWN:       # until /model or a send reaches it again: the
        return False, None, None        # status line must not wait on a dead box
    got = _host_entries(base, 3)
    m = next((m for m in got or [] if m["id"] == raw), None)
    st, ctx = (_entry_status(m), _entry_ctx(m)) if m else (None, None)
    if not several:
        return True, st, ctx
    if got is None:
        _DOWN[base] = time.monotonic() + _DOWN_RETRY
    return m is not None, st, ctx


def _all_entries():
    """Every server's entries as one list with /model names, asked in parallel under one
    deadline. A server that doesn't answer is left out and skipped for _DOWN_RETRY s."""
    hosts, got = _hosts(), {}
    now = time.monotonic()

    def ask(base):
        got[base] = _host_entries(base, _MULTI_TIMEOUT)

    todo = [b for b in hosts if now >= _DOWN.get(b, 0)]
    threads = [threading.Thread(target=ask, args=(b,), daemon=True) for b in todo]
    for t in threads:
        t.start()
    end = now + _MULTI_TIMEOUT + 1
    for t in threads:
        t.join(max(0, end - time.monotonic()))
    got = {b: got.get(b) for b in todo}     # a straggler must not change it under us
    for b in todo:
        if got[b] is None:
            _DOWN[b] = time.monotonic() + _DOWN_RETRY
        else:
            _DOWN.pop(b, None)
    return [{**m, "id": _shown(b, m["id"], hosts)} for b in hosts for m in got.get(b) or []]


def _where(model):
    """/model hint, only with several servers: its server is down or refused us (e.g.
    wants a key). No network."""
    base = _resolve(model)[0]
    return "not available" if len(_hosts()) > 1 and base in _DOWN else None


def _api_key():
    # llama-server is usually keyless; honour an optional --api-key deployment.
    return os.environ.get("LLAMACPP_API_KEY", "")


def _split_login(base):
    """(URL without user:pass@, "user:pass" or ""). urllib can't open a URL with a login."""
    scheme, _, rest = base.partition("://")
    login, _, host = rest.rpartition("@")
    return f"{scheme}://{host}", urllib.parse.unquote(login)


def _key_hint(base):
    if _split_login(base)[1]:
        return "check the login in its URL"
    return "set LLAMACPP_API_KEY" if base == _base() else \
        "it wants an API key, but LLAMACPP_API_KEY only goes to the first server"


def _headers(base):
    h = {"Content-Type": "application/json"}
    k = _api_key() if base == _base() else ""      # one key: not for every server
    if k:
        h["Authorization"] = f"Bearer {k}"
    return h


def _request(base, path, data=None, key_base=None):
    """A request to one server. A login in its own URL goes as Basic auth, in place of the
    API key (both use the same header)."""
    url, login = _split_login(base)
    h = _headers(key_base or base)
    if login:
        h["Authorization"] = "Basic " + base64.b64encode(login.encode()).decode()
    return urllib.request.Request(url + path, data=data, headers=h, method="POST" if data else "GET")


class LlamaCppClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.last_out_tokens = None
        # Decode telemetry (core reads last_out_tokens + last_eval_ns for tok/s), and
        # prompt tokens served from the slot cache (timings.cache_n), per call.
        self.last_eval_tokens = self.last_eval_ns = None
        self.last_cache_n = None
        self._models = None

    def _model_entries(self, timeout=10):
        """/v1/models entries; [] on failure. Single-model llama-server lists one id;
        router mode (--models-preset) lists every preset with a status. With several
        servers configured, all of theirs."""
        if len(_hosts()) > 1:
            return _all_entries()
        return _host_entries(_base(), timeout) or []

    def list_models(self):
        """GET /v1/models (cached) -> model ids. [] on failure so menu/availability
        checks degrade gracefully."""
        if self._models is None:
            self._models = [m["id"] for m in self._model_entries()]
        return self._models

    def model_status(self, timeout=10):
        """{id: 'loaded'|'loading'|'unloaded'|...} for router-mode entries that carry a
        status; {} for a single-model server (no status field) or on failure."""
        out = {}
        for m in self._model_entries(timeout):
            st = _entry_status(m)
            if st:
                out[m["id"]] = st
        return out

    def running_models(self):
        """Router mode: the model(s) currently loaded (green dot in /model). Live, not
        cached - loads change under us. [] on a single-model server."""
        return [mid for mid, st in self.model_status().items() if st == "loaded"]

    def detect_num_ctx(self):
        return _ctx_window(self.cfg.active_model() if self.cfg else None)

    def resolve_sampling(self, full=False):
        """Effective sampling for the active model ({'params','source','sent'});
        full=True returns the (send, effective, source) triple used to build a request.
        Also stored as self.last_sampling (read via lean_coder.effective_sampling)."""
        model = self.cfg.active_model() if self.cfg else ""
        sf = _lc.get("sampling_for")
        if sf is None:
            return ({}, {}, "server built-in") if full else None
        try:
            card = _server_card(model)
        except Exception:
            card = None
        # the server's own id: a host name must not pick the sampling family
        send, eff, src = sf(self.cfg, _resolve(model)[1], card, "llama-server /props")
        self.last_sampling = {"params": eff, "source": src, "sent": dict(send)}
        return (send, eff, src) if full else self.last_sampling

    def _consume(self, resp, should_abort, tools=None):
        """Read the streamed reply with core's shared OpenAI-style reader, plus
        llama-server's per-chunk `timings` (decode speed, cache hits, and a token count
        when the server omits `usage`). Returns (assistant_dict, prompt_tokens, aborted)."""
        self.last_eval_tokens = self.last_eval_ns = self.last_cache_n = None
        timings = {}

        def on_obj(obj, st):
            tm = obj.get("timings")
            if isinstance(tm, dict):
                timings.clear()
                timings.update(tm)               # last one wins

        def on_done(st):
            if not timings:
                return
            self.last_eval_tokens = timings.get("predicted_n") or None
            self.last_eval_ns = int((timings.get("predicted_ms") or 0) * 1e6) or None
            self.last_cache_n = timings.get("cache_n")
            if not st["out_tokens"]:
                st["out_tokens"] = self.last_eval_tokens
            if st["prompt_total"] is None and timings.get("prompt_n") is not None:
                st["prompt_total"] = (timings.get("prompt_n") or 0) + (timings.get("cache_n") or 0)

        out = _lc["consume_openai_stream"](self, resp, should_abort, tools,
                                           on_obj=on_obj, on_done=on_done)
        if not out[2]:
            _note_cut(self.cfg, self.last_finish)
        return out

    def _swap_hint(self, model):
        """Router mode: when the model changes and the server reports it isn't loaded
        yet, say so - a swap is a silent 30-65s wait otherwise. One quick status probe
        per model change; a single-model server (no status) prints nothing."""
        global _LAST_SENT
        if not model or model == _LAST_SENT:
            return
        _LAST_SENT = model
        base, raw = _resolve(model)
        st = _host_status(base, timeout=3).get(raw)
        if st and st != "loaded":
            print(_lc["dim"](f"  loading {model} on llama-server (router swap, can take ~1 min)..."))

    def chat(self, messages, tools, should_abort=None):
        """POST /v1/chat/completions (streamed). Returns
        (assistant_dict, prompt_tokens, aborted)."""
        if should_abort and should_abort():
            return {"role": "assistant", "content": ""}, None, True

        model = self.cfg.active_model()
        base, raw = _check(model)
        if not _strict(model):
            _fail_if_unreachable(base, self.cfg)
        body = {
            "model":       raw,        # router mode (--models-preset): selects/loads the model
            "messages":    _wire_messages(messages),
            "stream":      True,
            # Usage chunk (prompt/completion tokens) is opt-in, as on OpenAI; timings
            # carry decode time + slot-cache hits. Unknown keys are ignored server-side.
            "stream_options":    {"include_usage": True},
            "timings_per_token": True,
        }
        _cap = _max_out(self.cfg)
        if _cap:
            body["max_tokens"] = _cap
        if tools:
            body["tools"] = tools
        # Sampling: only what the user set, or the family table when the server has
        # no card of its own (unset fields fall through to preset / GGUF metadata).
        send, _eff, _src = self.resolve_sampling(full=True)
        body.update(send)
        self._swap_hint(model)
        # Thinking control. cfg.think is the same bool|None the ollama provider sends
        # (True/False = force on/off; None = don't touch, let the template default
        # decide). BUT stock llama-server IGNORES a top-level enable_thinking / think
        # key - Qwen-class templates only honour it via chat_template_kwargs. Without
        # this, a thinking model dumps everything into reasoning_content and a
        # pure-TEXT turn (e.g. auto_compact's no-tools summary) comes back with EMPTY
        # content. So map the toggle into chat_template_kwargs.enable_thinking; leave
        # it off entirely when think is None so we don't override the model default.
        # A level string (headless callers set cfg.think="low"|"medium"|"high", as
        # ollama takes it) ALSO goes in as reasoning_effort, mapped to the qwen3.8
        # vocabulary: its template defaults to xhigh and RAISES on unknown values, so
        # an unmapped level drops the key rather than forwarding it. Templates without
        # reasoning_effort ignore the extra kwarg. "off"-style strings mean False.
        t = self.cfg.think
        if t is not None:
            if isinstance(t, str) and t.strip().lower() in _THINK_OFF:
                t = False
            kw = {"enable_thinking": bool(t)}
            if isinstance(t, str):
                eff = _EFFORT.get(t.strip().lower())
                if eff:
                    kw["reasoning_effort"] = eff
            body["chat_template_kwargs"] = kw

        req = _request(base, "/v1/chat/completions", json.dumps(body).encode())
        try:
            # Quick on a dead host, patient with a live one: a router swap or a long
            # prompt can take minutes before the reply's headers.
            with _lc["open_tiered"](req, self.cfg) as resp:
                out = self._consume(resp, should_abort, tools)
                # It answered, so it's loaded: drop a window cached while it
                # was unloaded so the next read gets the real n_ctx.
                _ck = (base, raw or "")
                if _CTX_CACHE.get(_ck, (0, None))[1] is not None:
                    _CTX_CACHE.pop(_ck, None)
                return out
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                raise RuntimeError(f"llama-server {e.code}: key rejected - {_key_hint(base)}\n{detail}") from None
            raise RuntimeError(f"API {e.code}: {detail}") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            raise RuntimeError(
                f"request to {_label(base)} failed: {e}\n"
                f"start it with: llama-server -m model.gguf --port 8080 --jinja") from None


def _wire_messages(messages):
    """Copies with every tool call in the strict OpenAI shape. A session started on another
    provider has calls with no "type" and dict arguments, which llama-server rejects."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {})
                args = fn.get("arguments")
                if not isinstance(args, str):
                    fn["arguments"] = json.dumps(args or {})
                calls.append({**c, "type": "function", "function": fn})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def _make_client(cfg):
    return LlamaCppClient(cfg)


PROVIDER = {
    "name":           _PROVIDER,
    "description":    "llama.cpp (llama-server) - local GGUF, OpenAI-compatible",
    "make_client":    _make_client,
    "list_models":    lambda: LlamaCppClient(_CFG).list_models() if _CFG else [],
    "context_window": lambda model: _ctx_window(model),
    "available":      lambda: True,    # local + free
    "autostart":      lambda: False,   # explicit selection only
    "tag":            "gguf",
    "capabilities":   lambda model: {"thinking": ["off", "on"]},
    # Router mode: loaded model(s) get the green dot in /model; [] otherwise.
    "warm_models":    lambda: LlamaCppClient(_CFG).running_models() if _CFG else [],
    # Several servers: say which one each /model row is on.
    "model_status":   _where,
    # Several servers: never swap a model for another server's (down box, 404, resume).
    "keep_model":     _keep,
}


# ----------------------------------------------------------------------------
# /llamacpp host command
# ----------------------------------------------------------------------------

def _host_alive(base, timeout=2.0, key=True):
    """Quick reachability probe: HTTP 200 from {base}/v1/models (the endpoint the
    client itself uses to enumerate the loaded model). False on any error/timeout."""
    try:
        req = _request(base.rstrip("/"), "/v1/models", key_base=_base() if key else base)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return False


def _norm_url(s):
    """Normalize a user-typed host into a base URL: add http:// if no scheme, strip a
    trailing slash. A bare 'box:8080' or 'http://box:8080' both become a usable base.
    Returns '' for empty/whitespace."""
    s = (s or "").strip()
    if not s:
        return ""
    if any(c.isspace() for c in s):
        return ""
    if "://" not in s:
        s = "http://" + s
    try:
        p = urllib.parse.urlparse(s)
        p.port  # raises ValueError on a bad port
    except ValueError:
        return ""
    if p.scheme not in ("http", "https") or not p.hostname:
        return ""
    return s.rstrip("/")


def _set_hosts(agent, cfg, urls, persist=True):
    """Commit `urls` (the primary first) as the servers in use: update module state so
    the live client uses them immediately and persist to config.toml. 'host' always
    holds the primary, so an older lean-coder still works; 'hosts' is only written for
    more than one. Clears cached model lists so the next read asks again."""
    global _HOST, _LAST_SENT
    urls = list(dict.fromkeys(u.rstrip("/") for u in urls))
    several = len(_hosts()) > 1 or len(urls) > 1
    launch = getattr(cfg, "launch_model", {}).get("llamacpp") or {}

    def renamed(name):
        # Going to or from one server changes the names: rename the model so it still
        # means the same one. If that is gone, the suffix makes the next send refuse.
        if not name or not several or _orphan(name):
            return name
        now = _shown(*_resolve(name), urls)
        _carry_override(cfg, name, now, replace=True)
        return now
    model = None
    try:
        model = renamed(cfg.provider_settings.get("llamacpp", {}).get("model"))
        if launch.get("saved"):                 # the default behind a --model session
            launch["saved"] = renamed(launch["saved"])
    except Exception:
        _dbg_swallow()
    _HOST = urls[0]
    _EXTRA[:] = urls[1:]
    _LAST_SENT = None   # new server: the swap hint must fire again
    _DOWN.clear()
    try:
        st = cfg.provider_settings.setdefault("llamacpp", {})
        st["host"] = urls[0]
        if model and several:
            st["model"] = model
        if len(urls) > 1:
            st["hosts"] = urls
        else:
            st.pop("hosts", None)
    except Exception:
        _dbg_swallow()
    # Drop any cached model list on the live llama.cpp client so /model re-reads.
    client = getattr(agent, "client", None)
    if isinstance(client, LlamaCppClient) and client._models is not None:
        client._models = None
    if persist:
        save = _lc.get("save_config") or _lc.get("autosave_config")
        if not save:
            print(_lc["yellow"]("no config saver available; host set for this session only."))
        else:
            try:
                save(cfg)
            except Exception as e:
                print(_lc["yellow"](f"could not save config ({e}); host set for this session only."))


def _set_host(agent, cfg, url, persist=True):
    """Put a new server in place of the primary. Any other servers stay."""
    _set_hosts(agent, cfg, [url] + _hosts()[1:], persist)
    print(_lc["green"](f"llama-server host -> {_label(url)}"))


def _add_host(agent, cfg, arg):
    """/llamacpp add <url>: use another server alongside the current one(s)."""
    url = _norm_url(arg)
    if not url:
        print(_lc["dim"]("usage: /llamacpp add <url>"))
        return
    if url in _hosts():
        print(_lc["dim"](f"already using {_label(url)}."))
        return
    if not _host_alive(url, key=False):
        print(_lc["yellow"](f"{_label(url)} isn't responding (no /v1/models)."))
        ask = _lc.get("ask")
        if not (ask and ask("add it anyway (e.g. it's not up yet)?")):
            print(_lc["dim"]("hosts unchanged."))
            return
    _set_hosts(agent, cfg, _hosts() + [url])
    print(_lc["green"](f"added {_label(url)}") + _lc["dim"](" - its models are in /model"))


def _find_host(arg):
    """The configured server `arg` names, by full URL or by the short name Tab lists."""
    url = _norm_url(arg)
    return next((b for b in _hosts() if url and url in (b, _norm_url(_label(b)))), None)


def _remove_host(agent, cfg, arg):
    """/llamacpp remove <url>: stop using one of several servers."""
    url, hosts = _find_host(arg), _hosts()
    if not url:
        print(_lc["dim"](f"usage: /llamacpp remove <{' | '.join(map(_label, hosts))}>"))
        return
    if len(hosts) == 1:
        print(_lc["dim"]("that's the only host - /llamacpp host <url> to change it."))
        return
    try:
        model = cfg.provider_settings.get("llamacpp", {}).get("model")
    except Exception:
        model = None
    lost = bool(model) and _resolve(model)[0] == url
    _set_hosts(agent, cfg, [h for h in hosts if h != url])
    print(_lc["green"](f"removed {_label(url)}"))
    if lost:
        print(_lc["yellow"]("the selected llama.cpp model was on it - /model to pick another"))


def _current_server(cfg):
    """The server the chat is using now, or None if another provider is active."""
    if getattr(cfg, "provider", "") != "llamacpp":
        return None
    model = cfg.provider_settings.get("llamacpp", {}).get("model")
    return None if _orphan(model) else _resolve(model)[0]


def _pick_host(cfg):
    """Server picker (the same menu as /model), with an up/down dot. None = cancelled."""
    hosts, up, errs = _hosts(), {}, {b: [] for b in _hosts()}
    threads = [threading.Thread(target=lambda b=b: up.update({b: _host_entries(b, 2.0, errs[b]) is not None}),
                                daemon=True) for b in hosts]
    for t in threads:
        t.start()
    for t in threads:
        t.join(3)
    green, red, dim = _lc["green"], _lc["red"], _lc["dim"]
    return _lc["pick_one"](
        "llama.cpp servers" + dim("  (") + green("*") + dim(" up  ") + red("*")
        + dim(" down; /llamacpp add <url> for another"
              + (", host <url> to replace it)" if len(hosts) == 1 else ")")),
        hosts, current=_current_server(cfg),
        labels=[(green("*") if up.get(b) else _lc["yellow"]("*") if errs[b] else red("*"))
                + " " + _label(b) + (dim(f"  HTTP {errs[b][0]}") if errs[b] else "") for b in hosts])


def _use_server(agent, cfg, base):
    """Switch the chat to a model on a configured server: its only model, else ask."""
    err = []
    entries = _host_entries(base, _MULTI_TIMEOUT, err)
    if not entries:
        why = "lists no models" if entries is not None else "isn't responding"
        if err:
            why = f"answered HTTP {err[0]}" + (f" ({_key_hint(base)})" if err[0] in (401, 403) else "")
        print(_lc["yellow"](f"{_label(base)} {why} - nothing changed."))
        return
    _DOWN.pop(base, None)        # it just answered: /model must not skip it
    names = [_shown(base, m["id"], _hosts()) for m in entries]
    name = names[0]
    if len(names) > 1:
        now = cfg.provider_settings.get("llamacpp", {}).get("model")
        on = getattr(cfg, "provider", "") == "llamacpp" and now
        name = _lc["pick_one"](
            f"models on {_label(base)}" + _lc["dim"]("  (") + _lc["green"]("*") + _lc["dim"](" loaded)"),
            names, current=_shown(*_resolve(now), _hosts()) if on else None,
            labels=[(_lc["green"]("*") if _entry_status(m) == "loaded" else " ") + " " + m["id"]
                    for m in entries])
    if name:
        _lc["handle_model_command"](agent, cfg, f"llamacpp:{name}")


def _switch_host(agent, cfg, arg):
    """Switch server. No arg opens the picker. One already configured: pick a model on it
    (the server order stays). A new one replaces the primary: probed BEFORE committing so a
    typo or a dead box isn't silently adopted (an unreachable host asks 'use anyway?')."""
    ask = _lc.get("ask")
    if not arg:
        base = _pick_host(cfg)
        if base:
            _use_server(agent, cfg, base)
        return
    url = _norm_url(arg)
    if not url:
        print(_lc["red"](f"'{arg}' is not a usable host (need a name, host:port, or URL)."))
        return
    known = _find_host(arg)
    if known:
        _use_server(agent, cfg, known)
        return
    if not _host_alive(url):
        print(_lc["yellow"](f"{_label(url)} isn't responding (no /v1/models)."))
        if not (ask and ask("use it anyway (e.g. it's not up yet)?")):
            print(_lc["dim"]("host unchanged."))
            return
    _set_host(agent, cfg, url)


def _handle_llamacpp(agent, cfg, arg):
    """/llamacpp [host|add|remove [url]] - manage the llama-server connection(s).

    bare /llamacpp        -> server picker, then a model on that server
    /llamacpp host        -> same (explicit)
    /llamacpp host <url>  -> a configured server: pick a model on it. A new one: replaces
                             the primary base URL (probed, persisted)
    /llamacpp add <url>   -> use another server too; /model lists all their models
    /llamacpp remove <url>
    /llamacpp <url>       -> shorthand: treat a bare URL/name as a host set

    Host precedence: the host set here (saved as provider_settings.llamacpp.host)
    wins over the LLAMACPP_HOST env var, which wins over http://127.0.0.1:8080.
    """
    arg = (arg or "").strip()
    parts = arg.split(maxsplit=1)
    sub = parts[0].lower() if parts else ""
    rest = parts[1] if len(parts) > 1 else ""
    if sub == "host":
        _switch_host(agent, cfg, rest)
    elif sub == "add":
        _add_host(agent, cfg, rest)
    elif sub == "remove":
        _remove_host(agent, cfg, rest)
    elif not arg:
        _switch_host(agent, cfg, "")
    else:
        # no recognised subcommand -> treat the whole arg as a host (URL/name), so
        # `/llamacpp gpu-box:8080` and `/llamacpp http://...` Just Work.
        _switch_host(agent, cfg, arg)


def _llamacpp_completer(agent, cfg, sub=""):
    """Tab targets for /llamacpp: its verbs and servers, then servers after host/remove."""
    hosts = [_label(b) for b in _hosts()]
    if not sub:
        return ["host", "add", "remove"] + hosts
    return hosts if sub in ("host", "remove") else []


def setup(lc, cfg):
    """Helpers-only hook: stash the core namespace + cfg, seed the active host from the
    provider-scoped 'host' setting (falls back to LLAMACPP_HOST env / default via
    _base), and register the /llamacpp command. The manager registers PROVIDER."""
    global _lc, _HOST, _CFG
    _lc = dict(lc)
    _CFG = cfg
    try:
        # Read the llamacpp bucket BY NAME, not cfg.setting() (which reads the
        # active provider's bucket): setup() runs for every enabled provider, so if
        # llamacpp is enabled but not active at launch, cfg.setting would read the
        # wrong provider's 'host'.
        st = cfg.provider_settings.get("llamacpp", {})
        many = st.get("hosts") or []
        stored = [st.get("host")] + (many if isinstance(many, list) else [many])
        stored = [u for u in (_norm_url(h) for h in stored if isinstance(h, str)) if u]
    except Exception:
        stored = []
    if stored:
        stored = list(dict.fromkeys(stored))
        _HOST = stored[0]
        _EXTRA[:] = stored[1:]
        if stored[1:] and st.get("model") and isinstance(st["model"], str):
            st["model"] = _keep(st["model"])    # 'hosts' added by hand: use the full name
    reg = lc.get("register_command")
    if reg:
        reg("/llamacpp", _handle_llamacpp,
            "llama-server: host|add|remove [url] (no arg = pick server+model)",
            completer=_llamacpp_completer)
