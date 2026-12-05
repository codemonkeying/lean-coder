"""board - a driver-orchestrated TASK BOARD (a named dependency DAG of tasks).

The swarm coordination surface: the DRIVER lays out a graph of tasks (with
dependencies), assigns a worker to each, and marks progress; workers report their
own task done and read the board to see what's going on. This is the PUSH model -
the driver schedules; workers are hands, they do NOT self-select their next task
(a dumb worker picking its own work is how you get the UI built around the wrong
database). A board is a NAMED, on-disk, session-shaped JSON doc: it survives a
crash and can be handed to a different lean-coder session to keep driving.

Least privilege - separate capabilities, each capped at the grantor:
  - create / add / assign are DRIVER-ONLY (they direct the swarm); a worker cannot.
  - done / fail a worker may call for the task IT was assigned.
  - list / reconcile are read, open to anyone.
The board grants COORDINATION, not spawn (the recursion governor gates spawn) and
not act (the leash gates read/edit/run).

Safe (no edit/run of the user's tree; it only reads+writes board JSON under the
lean-coder config dir). The heavy lifting lives in the core _taskboard_* helpers;
this file is a thin action router over them.
"""

_H = {}   # core hooks captured in setup(): the _taskboard_* primitives + cfg + colours


TOOL = {
    "name": "board",
    "glyph": "\u25a4",   # a ruled square: the task board / map
    "description": (
        "A named task board: tasks with dependencies that you (the driver) hand to workers "
        "or peer sessions. Add tasks with deps, assign each ready one, record outcomes; "
        "the board works out what is ready next, and reconcile collects the results in "
        "dependency order. A task is ready once all its deps are done. Adding a task "
        "notifies no one; assigning it does. Lifecycle: open -> assigned -> done | failed "
        "| cancelled."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string",
                       "enum": ["create", "add", "assign", "done", "fail", "cancel",
                                "list", "reconcile", "participant", "myboards"],
                       "description": "create: new board. add: new task (deps=). assign: put "
                                      "a worker or peer on a ready task. done / fail: record "
                                      "an outcome. cancel: drop a task that is no longer "
                                      "wanted (not a failure; left out of reconcile; stops "
                                      "the assignee). list: tasks (status=, query= filter). "
                                      "reconcile: done results in dependency order. "
                                      "participant: with worker=, register a peer; without, "
                                      "list peers and whether each is live or dormant (check "
                                      "before assigning). myboards: boards this session is on "
                                      "(no board= needed). Only the driver can create, add, "
                                      "assign, cancel and register; workers can list, "
                                      "reconcile and list peers, and report through finish."},
            "board": {"type": "string",
                      "description": "Board name. Needed by every action except myboards."},
            "task": {"type": "string",
                     "description": "add: the new task's name. assign / done / fail / cancel: "
                                    "the task id (e.g. 't3', from add or list)."},
            "deps": {"type": "array", "items": {"type": "string"},
                     "description": "add: ids of tasks that must be done first. Omit for none."},
            "worker": {"type": "string",
                       "description": "assign: a worker pid, or a peer's name or role. A live "
                                      "peer is pinged, a dormant one is started from its "
                                      "session, one live on another machine gets a board "
                                      "note. A name that matches nothing is recorded but not notified."},
            "role": {"type": "string",
                     "description": "participant: the peer's role label (default: its name)."},
            "prompt": {"type": "string",
                       "description": "assign: optional role prompt added after the assignment line."},
            "note": {"type": "string",
                     "description": "assign: extra context for the assignee. fail: why it failed."},
            "result_ref": {"type": "string",
                           "description": "done: where the work product is (e.g. a result "
                                          "file). Collected by reconcile."},
            "status": {"type": "string",
                       "description": "list: one status (open, assigned, done, failed, "
                                      "cancelled), or 'ready' for tasks that can be assigned."},
            "query": {"type": "string",
                      "description": "list: only tasks whose id, name or note contains this."},
        },
        "required": ["action"],
    },
    "safe": True,
    # driver_only: the board is pure driver-orchestration state - a JSON doc under the
    # DRIVER's config dir (workers/taskboards/<name>.json) that reconcile + any peer
    # session read from THERE. It has no dependency on a connected workspace. Without
    # this flag a /connect routes the tool to the remote --tool-exec executor, which (a)
    # never runs setup() so the tool's core hooks (_H) are unset -> "board tool is not
    # initialised", and (b) would write the JSON to the REMOTE box, invisible to the
    # driver's reconcile. Pin it to the driver, like brave_search and dispatch_worker.
    "driver_only": True,
}


def setup(lc, cfg):
    """Capture the core task-board primitives + cfg (for the driver gate) + colours. A
    tool's run() gets no lc, so everything it needs is stashed on _H here."""
    for k in ("_taskboard_create", "_taskboard_load", "_taskboard_save", "_taskboard_add",
              "_taskboard_ready", "_taskboard_set_status", "_taskboard_reconcile",
              "_taskboard_mutate", "_taskboards_list", "_tb_task", "worker_inject",
              "_taskboard_participant_upsert", "_taskboard_participant",
              "_participant_resolve", "spawn_peer", "peer_inject", "_my_session_name",
              "_session_name_ok", "_session_live_worker",
              "with_worker_prompt", "worker_prompt_names",
              "dim", "bold", "green", "cyan", "red"):
        if k in lc:
            _H[k] = lc[k]
    _H["cfg"] = cfg
    names = (_H.get("worker_prompt_names") or (lambda: []))()
    TOOL["parameters"]["properties"]["prompt"]["description"] = (
        "assign: optional role prompt added after the assignment line"
        + (f": {', '.join(names)}." if names else "."))


def _is_driver():
    """True when this process is the DRIVER (tree depth 0), False for a spawned worker.
    Gates the assign/create/add/block actions (a worker directs no one)."""
    cfg = _H.get("cfg")
    try:
        return int(getattr(cfg, "worker_depth", 0) or 0) == 0
    except (TypeError, ValueError):
        return True


def _driver_only(action):
    return (f"error: action='{action}' is driver-only - a worker cannot direct the board "
            f"(it may only list/find, and done/fail its own task).")


def _my_handles():
    """Every handle a task's assignee may carry for THIS process: our pid, the session
    we were woken from / resumed lineage (worker), and our own session name. Mirrors
    core's _worker_board_tasks so done/fail ownership agrees with what finish posts."""
    import os
    cfg = _H.get("cfg")
    me = {str(os.getpid())}
    ws = getattr(cfg, "worker_session", "") or ""
    if ws:
        me.add(str(ws))
    me |= {str(p) for p in (getattr(cfg, "worker_resumed_pids", None) or ())}
    sn = (_H.get("_my_session_name") or (lambda: ""))()
    if sn:
        me.add(sn)
    return me


def _push(worker, text):
    """Best-effort ping to a live worker (assign/done auto-notify so it need not poll the
    board). No-op unless dispatch_worker registered its inject bridge and `worker` is a
    live pid. Returns True if delivered. Never raises."""
    fn = _H.get("worker_inject")
    if not fn or not worker:
        return False
    try:
        return bool(fn(str(worker), text))
    except Exception:
        return False


_PING_RESULT_MAX = 400


def _notify_assigner(board_name, tid, action, note, assigned_by, task_name, result_ref=""):
    """Wake whoever assigned `tid` that it is now done/failed - the completion return leg
    (mirrors assign's outbound wake). Returns a short tail describing what happened (for the
    tool's reply), "" if there was nobody/nothing to do. Never raises. A spawned assigner is
    a WORKER (worker_depth>0) and assign is driver-only, so waking a dormant assigner can
    never cascade into a fresh round of auto-assigns - the driver-gate bounds it."""
    handle = (assigned_by or "").strip()
    if not handle:
        return ""                              # no return address recorded (pre-0.10.31 task)
    me = (_H.get("_my_session_name") or (lambda: ""))()
    if handle == me:
        return ""                              # finisher IS the assigner - don't wake yourself
    verb = "done" if action == "done" else "failed"
    ping = (f"[board '{board_name}'] task {tid} ({task_name}) you assigned is now {verb}."
            + (f" Note: {note}" if note else "")
            # The finisher's result often carries a reply or a question: show it, trimmed.
            + ((f" Result: {result_ref[:_PING_RESULT_MAX]}"
                + (" ...[cut; action='list' for the rest]"
                   if len(result_ref) > _PING_RESULT_MAX else "")) if result_ref else "")
            + " Use it in your report or pick the next step (action='list' shows the board).")
    resolve = _H.get("_participant_resolve")
    res = resolve(handle) if resolve else {"state": "missing"}
    state = res.get("state")
    if state == "self":                # we assigned it to ourselves: nobody to wake
        return ""
    if state == "live-here":
        pinj = _H.get("peer_inject")
        ok = bool(pinj and pinj(handle, ping)) or _push(res.get("pid"), ping)
        return f" (assigner '{handle}' pinged)" if ok else f" (assigner '{handle}' live; push failed)"
    if state == "live-elsewhere":
        return f" (assigner '{handle}' live on {res.get('host')}; not woken, sees it on next list)"
    if state == "missing":
        return f" (assigner '{handle}' has no session file; not notified)"
    # dormant: spawn it to conduct (the AFK relay - the assigner wakes, fields the result,
    # drives the next step). Bounded by the driver-gate as noted above. DUPE GUARD: if a
    # worker is ALREADY driving this session (a prior spawn - it holds no lock so resolve
    # still reads 'dormant'), ping that one instead of launching a second copy.
    live_wk = _H.get("_session_live_worker")
    wpid = live_wk(handle) if live_wk else None
    if wpid:
        pushed = _push(wpid, ping)
        return (f" (assigner '{handle}' already driven by pid {wpid}"
                + ("; pinged" if pushed else "; push failed") + ", not re-spawned)")
    spawn = _H.get("spawn_peer")
    out = spawn(handle, ping, board_name) if spawn else ""
    return (f" (assigner '{handle}' dormant; spawned)"
            if out and "error" not in out.lower()
            else f" (assigner '{handle}' dormant; spawn failed: {out or 'dispatch_worker not enabled'})")


def _notify_dead_dependents(board_name, board, dead_dep_id, dead_status):
    """When a task goes cancelled/failed, its dependents can never run (DAG rule: a dep must
    be 'done'). Wake the ASSIGNER of each such dependent (its recorded assigned_by - the
    return address) so whoever owns that downstream task learns their branch just died and can
    fix it (re-add the dep, cancel the dependent, reassign). Returns a short tail summarising
    who was pinged, "" if nobody. Never raises. Same peer lifecycle as _notify_assigner, but
    keyed on the DEPENDENT's assigner, not the finished task's."""
    me = (_H.get("_my_session_name") or (lambda: ""))()
    resolve = _H.get("_participant_resolve")
    pinj = _H.get("peer_inject")
    pinged = []
    for t in board.get("tasks", []):
        if t.get("status") not in ("open", "blocked"):
            continue
        if dead_dep_id not in (t.get("deps") or []):
            continue
        who = (t.get("assigned_by") or "").strip()
        if not who or who == me:
            continue                           # no return address, or it's us - skip
        ping = (f"[board '{board_name}'] your task {t.get('id')} ({t.get('name','')}) is "
                f"blocked for good: its dependency {dead_dep_id} is {dead_status}. Re-add "
                f"{dead_dep_id}, cancel {t.get('id')}, or reassign (action='list' shows the board).")
        res = resolve(who) if resolve else {"state": "missing"}
        if res.get("state") == "live-here":
            if bool(pinj and pinj(who, ping)) or _push(res.get("pid"), ping):
                pinged.append(who)
        # dormant/elsewhere/missing: don't spawn a whole session just to warn; it's on the
        # board (the [!] DEAD line in list) for when they next look.
    if pinged:
        uniq = ", ".join(sorted(set(pinged)))
        return f" (warned dead-branch owners: {uniq})"
    return ""


# Status -> checkbox glyph, so a board reads like the pinned PLAN (GOAL + a '- [ ]' list):
#   [ ] not started (open)   [~] in flight (assigned)   [x] done   [!] failed
# A blocked task (open but deps unmet) keeps [ ] and is tagged '(blocked: ...)'.
_BOX = {"done": "[x]", "assigned": "[~]", "failed": "[!]", "open": "[ ]", "blocked": "[ ]",
        "cancelled": "[-]"}


def _fmt_task(t, ready_ids, blocked_ids=frozenset()):
    """One task as a plan-style checkbox line for list/find output:
        - [x] t1  <name>  @worker (by driver)  -> ref   - note
    """
    tid = t.get("id", "?")
    st = t.get("status", "?")
    box = _BOX.get(st, "[ ]")
    who = f"  @{t['assignee']}" if t.get("assignee") not in (None, "") else ""
    by = f" (by {t['assigned_by']})" if t.get("assigned_by") else ""
    deps = t.get("deps") or []
    if tid in blocked_ids and deps:
        state = f"  (blocked: deps {','.join(deps)})"
    elif deps:
        state = f"  (deps {','.join(deps)})"
    else:
        state = ""
    if tid in ready_ids:
        state += "  READY"
    rr = f"  -> {t['result_ref']}" if t.get("result_ref") else ""
    note = f"\n        - {t['note']}" if t.get("note") else ""
    return f"  - {box} {tid}  {t.get('name','')}{who}{by}{state}{rr}{note}"


def _dead_branch(board):
    """Tasks that can NEVER become ready because a dependency is cancelled or failed (not
    'done', and never will be) - a dead branch. Returns a list of (task, [dead_dep_ids]).
    The DAG rule (ready iff every dep is 'done') leaves these blocked forever with no active
    signal, so list/reconcile surface them and the driver decides (re-add the dep, cancel the
    dependents, or reassign). A task blocked only by an OPEN/ASSIGNED dep is NOT dead - that
    dep may still complete; only cancelled/failed deps are terminal."""
    by_id = {t.get("id"): t for t in board.get("tasks", [])}
    out = []
    for t in board.get("tasks", []):
        if t.get("status") not in ("open", "blocked"):
            continue
        dead = [d for d in t.get("deps", [])
                if (by_id.get(d) or {}).get("status") in ("cancelled", "failed")]
        if dead:
            out.append((t, dead))
    return out


def _render(name, board):
    """A board's full task list, plan-style (checkbox lines + GOAL/counts header)."""
    ready, blocked = _H["_taskboard_ready"](board)
    ready_ids = {t.get("id") for t in ready}
    blocked_ids = {t.get("id") for t in blocked}
    meta = board.get("meta", {})
    counts = meta.get("counts", {})
    head = _H["bold"](f"board '{name}'") + _H["dim"](
        f"  ({', '.join(f'{k}:{v}' for k, v in counts.items() if v)})" if counts else "  (empty)")
    lines = [head]
    if meta.get("title"):
        lines.append(_H["bold"](f"GOAL: {meta['title']}"))
    for t in board.get("tasks", []):
        lines.append(_fmt_task(t, ready_ids, blocked_ids))
    if ready:
        lines.append(_H["green"](f"ready to assign: {', '.join(sorted(ready_ids))}"))
    else:
        lines.append(_H["dim"]("ready to assign: (none)"))
    dead = _dead_branch(board)
    if dead:
        for t, deps in dead:
            lines.append(_H["red"](
                f"  [!] {t.get('id')} DEAD: dep "
                f"{', '.join(d + ' (' + _H['_tb_task'](board, d).get('status','?') + ')' for d in deps)}. "
                f"Re-add dep, cancel, or reassign."))
    return "\n".join(lines)


def run(args, cwd):
    if "_taskboard_load" not in _H:
        return "error: board tool is not initialised (its setup() did not run)."
    action = (args.get("action") or "").strip().lower()
    name = (args.get("board") or "").strip()
    if action == "myboards":
        # Privacy-scoped discovery: ONLY boards this session is a registered participant
        # on - never a general enumerator of every board on disk. Needs no board name.
        me = (_H.get("_my_session_name") or (lambda: ""))()
        if not me:
            return "error: this session has no name, so it can't be on any board."
        mine = []
        for bname, _meta in _H["_taskboards_list"]():
            bd = _H["_taskboard_load"](bname) or {}
            p = next((x for x in (bd.get("participants") or []) if isinstance(x, dict) and x.get("name") == me), None)
            if p:
                ready, _ = _H["_taskboard_ready"](bd)
                mine.append(f"  {bname} role={p.get('role')} ready={len(ready)}")
        if not mine:
            return f"'{me}' is not a participant on any board."
        return "\n".join([f"boards with '{me}':"] + mine)
    if not name:
        return "error: board tool needs a 'board' name."

    if action == "create":
        if not _is_driver():
            return _driver_only(action)
        board, err = _H["_taskboard_create"](name)
        if err:
            return f"error: {err}"
        return f"created board '{name}'."

    # Every other action operates on an existing board.
    board = _H["_taskboard_load"](name)
    if board is None:
        return f"error: no board named '{name}' (create it first with action='create')."

    if action == "list":
        ready, _ = _H["_taskboard_ready"](board)
        ready_ids = {t.get("id") for t in ready}
        q = (args.get("query") or "").strip().lower()
        if q:
            hits = [t for t in board.get("tasks", [])
                    if q in str(t.get("id", "")).lower()
                    or q in str(t.get("name", "")).lower()
                    or q in str(t.get("note", "")).lower()]
            if not hits:
                return f"board '{name}': no task matches '{q}'."
            return "\n".join([_H["bold"](f"board '{name}' matches for '{q}':")]
                             + [_fmt_task(t, ready_ids) for t in hits])
        flt = (args.get("status") or "").strip().lower()
        if flt == "ready":
            if not ready:
                return f"board '{name}': no tasks are ready to assign."
            return "\n".join([_H["bold"](f"board '{name}' ready:")]
                             + [_fmt_task(t, ready_ids) for t in ready])
        if flt:
            sel = [t for t in board.get("tasks", []) if t.get("status") == flt]
            if not sel:
                return f"board '{name}': no tasks with status '{flt}'."
            return "\n".join([_H["bold"](f"board '{name}' [{flt}]:")]
                             + [_fmt_task(t, ready_ids) for t in sel])
        return _render(name, board)

    if action == "reconcile":
        # Read action, open to anyone: the result_refs of every DONE task in dependency
        # (topological) order, dep-before-dependent - what the driver concatenates to
        # collect the swarm's finished work once the DAG has run.
        pairs = _H["_taskboard_reconcile"](board)
        tasks = board.get("tasks", [])
        done_no_ref = [t for t in tasks
                       if t.get("status") == "done" and not t.get("result_ref")]
        pending = [t for t in tasks if t.get("status") not in ("done", "failed", "cancelled")]
        failed = [t for t in tasks if t.get("status") == "failed"]
        dead = _dead_branch(board)
        dead_line = ""
        if dead:
            dead_line = _H["red"]("dead (dep cancelled/failed): "
                                  + ", ".join(t.get("id") for t, _ in dead))
        if not pairs:
            base = f"board '{name}': nothing to reconcile (no done task has a result_ref)."
            if pending:
                base += f" {len(pending)} unfinished."
            if dead_line:
                base += "\n" + dead_line
            return base
        lines = [_H["bold"](f"board '{name}' reconcile (dependency order):")]
        for i, (t, rr) in enumerate(pairs, 1):
            lines.append(f"  {i}. {t.get('id','?')} {t.get('name','')}"
                         + _H["cyan"](f"  -> {rr}"))
        tail = []
        if done_no_ref:
            tail.append(f"{len(done_no_ref)} done without result_ref (skipped)")
        if pending:
            tail.append(f"{len(pending)} unfinished")
        if failed:
            tail.append(f"{len(failed)} failed")
        if tail:
            lines.append(_H["dim"]("note: " + "; ".join(tail) + "."))
        if dead_line:
            lines.append(dead_line)
        return "\n".join(lines)

    if action == "participant":
        # Register/refresh a peer, or list who's registered. Driver-only to WRITE (a driver
        # pre-declares an expected role; a peer self-registers via the core hook). The LIST
        # form (no name given) is open, like list/reconcile.
        pname = (args.get("worker") or args.get("task") or "").strip()
        role = (args.get("role") or "").strip() or None
        if not pname:
            parts = board.get("participants", [])
            if not parts:
                return f"board '{name}': no participants registered."
            lines = [_H["bold"](f"board '{name}' participants:")]
            for p in parts:
                # Liveness is resolved on demand (never stored): live-here/elsewhere/dormant/missing.
                res = _H["_participant_resolve"](p.get("name", ""))
                note = f"  - {p['note']}" if p.get("note") else ""
                lines.append(f"  {p.get('name')} role={p.get('role')} "
                             f"({res.get('state', '?')}){note}")
            return "\n".join(lines)
        if not _is_driver():
            return _driver_only(action)

        def _do_reg(bd):
            return _H["_taskboard_participant_upsert"](bd, pname, role=role,
                                                       note=(args.get("note") or "").strip() or None)

        board2, rec, err = _H["_taskboard_mutate"](name, _do_reg)
        if err:
            return f"error: {err}"
        return f"registered '{rec['name']}' (role={rec['role']})."

    if action == "add":
        if not _is_driver():
            return _driver_only(action)
        task_name = (args.get("task") or "").strip()
        if not task_name:
            return "error: action='add' needs a 'task' (its name/description)."
        deps = [str(d).strip() for d in (args.get("deps") or []) if str(d).strip()]
        note = (args.get("note") or "").strip()

        def _do_add(bd):
            # Mutate the FRESHLY-reloaded board under lock so a concurrent add can't hand us a
            # stale id (the t1/t1 collision) or lose our task on save.
            return _H["_taskboard_add"](bd, task_name, deps=deps, note=note)

        board2, task, err = _H["_taskboard_mutate"](name, _do_add)
        if err:
            return f"error: {err}"
        ready, _ = _H["_taskboard_ready"](board2)
        is_ready = task["id"] in {t.get("id") for t in ready}
        rflag = "READY" if is_ready else "blocked"
        base = f"added {task['id']}{(' deps=' + ','.join(deps)) if deps else ''} -> {rflag}."
        # Soft nudge: a task only PINGS a peer when it's assigned. An add alone notifies
        # nobody - the likeliest reason "they don't talk". Hint (don't fail) when it's
        # ready-and-unassigned, since plenty of adds are deliberate (a note-to-board, or
        # a task to assign in a later step). Silent on a blocked task (not actionable yet).
        if is_ready:
            base += " Unassigned: no one pinged until you assign it."
        return base

    if action == "assign":
        if not _is_driver():
            return _driver_only(action)
        tid = (args.get("task") or "").strip()
        worker = (args.get("worker") or "").strip()
        if not tid or not worker:
            return "error: action='assign' needs a 'task' id and a 'worker'."
        note = (args.get("note") or "").strip()
        me = (_H.get("_my_session_name") or (lambda: ""))()
        # Validate the assignee BEFORE saving: a non-numeric handle must be a registered
        # participant or resolve to a real session; otherwise refuse without touching the
        # board (it used to mark the task assigned to a name nobody could ever answer for).
        _part0 = _H.get("_taskboard_participant")
        if (not worker.isdigit() and not (_part0 and _part0(board, worker))
                and _H["_participant_resolve"](worker).get("state")
                not in ("self", "live-here", "live-elsewhere", "dormant")):
            return (f"error: no worker pid or session named '{worker}'; {tid} not assigned. "
                    "Use a worker pid, or a registered participant / session name.")

        def _do_assign(bd):
            t = _H["_tb_task"](bd, tid)
            if not t:
                return None, f"unknown task id '{tid}'."
            st = t.get("status")
            if st not in ("open", "assigned"):
                # only an open task (or an assigned one, to reassign) can be assigned;
                # done/failed/cancelled are terminal - add a new task instead.
                return None, f"{tid} is {st}; only an open (or assigned, to reassign) task can be assigned."
            ready, _ = _H["_taskboard_ready"](bd)
            if tid not in {r.get("id") for r in ready} and t.get("status") == "open":
                # open but not ready = deps unmet; refuse (assigning it wastes a worker that
                # would sit on unmet deps - the whole point of the DAG).
                unmet = [d for d in t.get("deps", [])
                         if (_H["_tb_task"](bd, d) or {}).get("status") != "done"]
                return None, f"{tid} is not ready: needs {', '.join(unmet)} done first."
            # Stamp assigned_by = the session doing the assigning (our own lock name), the
            # return address a later done/fail wakes back. "" (incognito/unnamed) -> no stamp.
            _H["_taskboard_set_status"](bd, tid, "assigned", assignee=worker,
                                        note=note or None, assigned_by=me or None)
            return t.get("name", ""), ""
        board2, tname, err = _H["_taskboard_mutate"](name, _do_assign)
        if err:
            return f"error: {err}"
        prompt_note = ""
        role = ""
        if (args.get("prompt") or "").strip():
            role, prompt_note = (_H.get("with_worker_prompt") or (lambda n, t: (t, "")))(
                args.get("prompt"), "")
            role = role.strip()
        ping = (f"[board '{name}'] {tid} is assigned to you: {tname}."
                + (f"\n{role}\n" if role else " ")
                + (f"Note: {note} " if note else "")
                + "Do this task, then mark it done (action='done').")
        # A spawned headless worker reports through finish (which posts here), so its
        # wake text must not tell it to mark the board itself.
        ping_spawn = ping[:ping.rindex("Do this task, then")] + "Do this task."
        # If 'worker' names a registered PARTICIPANT (a peer session), resolve its live
        # address and act on the peer's lifecycle. A NON-NUMERIC handle that isn't yet a
        # registered participant is still treated as a peer session name: we resolve it,
        # and if a real session (live/dormant) backs it we auto-register + wake it rather
        # than silently degrading to a dead pid-push (the old bug: assign to a bare label
        # like 'peer1' fell through to _push('peer1', ...), which no-ops - the task got
        # marked assigned but NOTHING was ever notified). Only a genuinely numeric handle
        # takes the plain worker-pid path.
        part = _H.get("_taskboard_participant")
        prec = part(board2, worker) if part else None
        if not prec and not worker.isdigit():
            # A bare label, not a registered participant: try to resolve it as a peer
            # session by name. If it backs a real session, adopt it as a participant.
            res0 = _H["_participant_resolve"](worker)
            if res0.get("state") in ("self", "live-here", "live-elsewhere", "dormant"):
                up = _H.get("_taskboard_participant_upsert")
                if up:
                    def _do_reg(bd):
                        rec, e = up(bd, worker)
                        return (rec, "") if not e else (None, e)
                    _b, prec, _e = _H["_taskboard_mutate"](name, _do_reg)
                if not prec:
                    nok = _H.get("_session_name_ok")
                    prec = {"name": (nok(worker) if nok else worker) or worker}
            else:
                # Raced away between the pre-check and now (session file deleted): the
                # task is saved as assigned, so say plainly it can't be reached.
                return (f"assigned {tid} to '{worker}' but NOT notified: no such worker pid "
                        f"or session." + (f" Note: {prompt_note}." if prompt_note else ""))
        if prec:
            handle = prec.get("name")
            res = _H["_participant_resolve"](handle)
            state = res.get("state")
            if state == "self":
                tail = " (assigned to this session; no ping needed)"
            elif state == "live-here":
                # A live-here participant is an independent PEER session, not a worker we
                # dispatched - so reach it via its inbox (peer_inject -> its wake hook),
                # NOT worker_inject (which only knows THIS session's workers). Fall back to
                # a worker push in case the handle happens to name one of our own workers.
                pinj = _H.get("peer_inject")
                pushed = bool(pinj and pinj(handle, ping)) or _push(res.get("pid"), ping)
                tail = " (peer pinged)" if pushed else " (peer live; push failed)"
            elif state == "live-elsewhere":
                # Never spawn from a live session file (double-writer lobotomy) - leave a note.
                tail = f" (peer '{handle}' live on {res.get('host')}; not woken, sees it on next list)"
            elif state == "missing":
                # Session file is gone (user deleted it). Keep the roster entry (a silent prune
                # would confuse the model) but say plainly why the peer can't be reached.
                tail = f" (peer '{handle}' has no session file; not notified)"
            else:  # dormant -> wake it by spawning a worker from its session file
                # DUPE GUARD: a prior assign may have ALREADY spawned a worker off this
                # session file. A board-spawned worker holds no session .lock (it runs
                # headless with autosave off), so _participant_resolve still says 'dormant'
                # - spawning again would launch a SECOND concurrent copy of the same
                # session (the double-claim race: two copies ran the migration and one's
                # cleanup deleted the other's just-moved files). So first check for a live
                # worker already driving this session and ping IT instead of re-spawning.
                live_wk = _H.get("_session_live_worker")
                wpid = live_wk(handle) if live_wk else None
                if wpid:
                    pushed = _push(wpid, ping)
                    tail = (f" (peer '{handle}' already driven by pid {wpid}"
                            + ("; pinged" if pushed else "; push failed") + ", not re-spawned)")
                else:
                    spawn = _H.get("spawn_peer")
                    out = spawn(handle, ping_spawn, name) if spawn else ""
                    tail = (f" (peer '{handle}' dormant; spawned)"
                            if out and "error" not in out.lower()
                            else f" (peer '{handle}' dormant; spawn failed: {out or 'dispatch_worker not enabled'})")
            return f"assigned {tid} to {worker}.{tail}" + (f" Note: {prompt_note}." if prompt_note else "")
        # Numeric handle: plain worker pid push (1a).
        pushed = _push(worker, ping)
        tail = " (worker pinged)" if pushed else " (worker pid not live; not notified)"
        return f"assigned {tid} to worker {worker}.{tail}" + (f" Note: {prompt_note}." if prompt_note else "")

    if action in ("done", "fail"):
        tid = (args.get("task") or "").strip()
        if not tid:
            return f"error: action='{action}' needs a 'task' id."
        # done/fail: a headless worker reports through finish (which posts here itself,
        # via _via_finish); a direct call from one gets a one-line redirect.
        if not _is_driver() and not args.get("_via_finish"):
            return "Use finish instead: it posts your report to this task."
        note = (args.get("note") or "").strip()
        result_ref = (args.get("result_ref") or "").strip() or None
        is_drv = _is_driver()
        mine = set() if is_drv else _my_handles()

        def _do_finish(bd):
            t = _H["_tb_task"](bd, tid)
            if not t:
                return None, f"unknown task id '{tid}'."
            if t.get("status") == "cancelled":
                return None, f"{tid} was cancelled; not marking it {action}."
            # Only the task's assignee (or the driver) may close it.
            if not is_drv and str(t.get("assignee") or "") not in mine:
                return None, f"{tid} is not assigned to you (assignee: {t.get('assignee') or 'none'})."
            if action == "done":
                _H["_taskboard_set_status"](bd, tid, "done", note=note or None,
                                            result_ref=result_ref)
            else:  # fail
                _H["_taskboard_set_status"](bd, tid, "failed", note=note or None)
            # Hand back what the notify-back needs: who assigned it + the task name.
            return {"assigned_by": t.get("assigned_by") or "",
                    "name": t.get("name", "")}, ""

        board2, meta, err = _H["_taskboard_mutate"](name, _do_finish)
        if err:
            return f"error: {err}"
        msg = f"marked {tid} DONE." if action == "done" else f"marked {tid} FAILED."
        # On a done, surface what that unblocked so the driver knows what to assign next.
        if action == "done":
            ready, _ = _H["_taskboard_ready"](board2)
            newly = sorted(r.get("id") for r in ready)
            if newly:
                msg += f" ready now: {', '.join(newly)}."
        # Notify-back: a status change MUST reach whoever assigned the task - they're busy
        # doing other work and need it to assemble their report (a done that's one line of a
        # report, or a fail that leaves a hole, is worthless if it never wakes them). Wake the
        # assigner the same way an assign wakes an assignee: peer_inject if live-here, spawn if
        # dormant, passive board note if live-elsewhere/missing. Skip if the finisher IS the
        # assigner (don't wake yourself), or if nobody was recorded.
        msg += _notify_assigner(name, tid, action, note,
                                (meta or {}).get("assigned_by", ""),
                                (meta or {}).get("name", ""),
                                result_ref=result_ref or "")
        # A FAIL makes any dependent un-runnable (its dep will never be 'done'). Warn the
        # owners of those now-dead dependents so a dead branch never goes unnoticed.
        if action == "fail":
            msg += _notify_dead_dependents(name, board2, tid, "failed")
        return msg
    if action == "cancel":
        # Void a task that should not have existed / is no longer wanted. Distinct from
        # done (a real result) and fail (attempted, couldn't) - a cancelled task is
        # excluded from reconcile and never counts as work. Driver-only (it directs the
        # board). The interested party here is the CURRENT ASSIGNEE (a worker/peer may be
        # mid-task and should stop), not the assigner - so we ping them, not the return leg.
        if not _is_driver():
            return _driver_only(action)
        tid = (args.get("task") or "").strip()
        if not tid:
            return "error: action='cancel' needs a 'task' id."
        note = (args.get("note") or "").strip()

        def _do_cancel(bd):
            t = _H["_tb_task"](bd, tid)
            if not t:
                return None, f"unknown task id '{tid}'."
            prev = t.get("status")
            # Refuse to cancel a DONE task: other tasks may depend on it (cancelling flips
            # its status off 'done', silently un-readying every dependent - a diamond-dep
            # orphan), and reconcile would lose a real result. A finished task stays done;
            # if the work must be undone, that's a new task, not a cancel.
            if prev == "done":
                return None, f"{tid} is done; can't cancel (would orphan dependents + lose its result)."
            if prev == "cancelled":
                return None, f"{tid} is already cancelled."
            _H["_taskboard_set_status"](bd, tid, "cancelled", note=note or None)
            return {"assignee": t.get("assignee") or "", "name": t.get("name", ""),
                    "prev": prev}, ""

        board2, meta, err = _H["_taskboard_mutate"](name, _do_cancel)
        if err:
            return f"error: {err}"
        meta = meta or {}
        msg = f"cancelled {tid} (was {meta.get('prev','?')})."
        # Ping the current assignee to stop, if there was a live one working it. Same peer
        # lifecycle as assign/notify-back: peer_inject live-here, note elsewhere, skip if it
        # was never assigned or the assignee is ourselves.
        who = (meta.get("assignee") or "").strip()
        me = (_H.get("_my_session_name") or (lambda: ""))()
        if who and who != me:
            ping = (f"[board '{name}'] task {tid} ({meta.get('name','')}) assigned to you "
                    f"was cancelled; stop work on it." + (f" Note: {note}" if note else "")
                    + " (action='list' shows the board).")
            if who.isdigit():
                # Assignee was a plain worker pid (assigned by pid, not a named peer):
                # push straight to the live worker's inbox. Mirrors assign's pid path.
                ok = _push(who, ping)
                msg += " (assignee pinged to stop)" if ok else " (assignee not live; not told to stop)"
            else:
                resolve = _H.get("_participant_resolve")
                res = resolve(who) if resolve else {"state": "missing"}
                state = res.get("state")
                if state == "live-here":
                    pinj = _H.get("peer_inject")
                    ok = bool(pinj and pinj(who, ping)) or _push(res.get("pid"), ping)
                    msg += f" (assignee '{who}' pinged to stop)" if ok else \
                           f" (assignee '{who}' live; push failed)"
                elif state == "live-elsewhere":
                    msg += f" (assignee '{who}' live on {res.get('host')}; not woken, sees it on next list)"
                elif state == "self":
                    pass                       # cancelled our own task: nothing to tell
                else:
                    # dormant/missing: don't SPAWN a session just to tell it to stop - pointless.
                    msg += f" (assignee '{who}' not live; not told to stop)"
        # A CANCEL makes any dependent un-runnable (its dep will never be 'done'). Warn the
        # owners of those now-dead dependents so a dead branch never goes unnoticed.
        msg += _notify_dead_dependents(name, board2, tid, "cancelled")
        return msg

    return f"error: unknown action '{action}'."
