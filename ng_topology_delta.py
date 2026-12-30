"""
ng_topology_delta — the mind writes what it just did, on one conduit, for its own body.

The mind leaves one raw entry per step on ONE conduit: ``$ET_TRACTS_DIR/neurograph/proto_unibrain.tract`` (the tracts
root is the resolution the vendored ng_tract_bridge.py uses, LAW 5). The entry is the existing Rust entry type
(``ng_tract.deposit_topology``, ENTRY_TOPOLOGY, raw msgpack):

    timestep, fired_node_ids, fired_hyperedge_ids, synapses_pruned, synapses_sprouted,
    predictions_confirmed, predictions_surprised
    fired_node_embeddings   one item per fired node, in the mind's own firing order: the mind's own vector for it
                            (class SimpleVectorDB), raw little-endian float32 bytes; nil where the mind held none.

EVERY fired node is carried: no cap, nothing chosen, no label, no verdict (LAW 7).

THE STEP NEVER WAITS FOR THE CONDUIT (Charter I1). Two halves:
  - ON the step path (``MindLine``, the observer ``Graph.step()`` tells at its one exit): the step's result and
    REFERENCES to its fired nodes' vectors go into a bounded queue. No file, no packing, no log line. The vector
    store's leaf lock is only tried; if someone holds it the step does not wait (``steps_captured_late``: the vectors
    are then looked up at the drain, and may be newer than the firing or gone).
  - OFF the step path (``deposit_step_deltas``, the drain): packing, the file's lock, the write and the sync. It
    takes no lock of the mind. The host calls it from a clock of its own (the laptop daemon's own-clock tick): it
    hangs on no Tonic cycle, no loaded body and no conversation (LAW 8). It must never be called by a thread that is
    stepping the mind.
A node that the firing step itself removes (an orphan) is carried too: its vector is taken before its row goes (``going``). That is
the one place that does wait: one lookup under the vector store's lock per removed node, as the delete beside it does (measured
2026-12-30: 0.003 ms for one node, 0.16 ms for a hundred). What a sleep's own sweep removes is held until the next step.
A reference is enough because the vector store never overwrites a row in place: insert() and load() put a NEW array
under the id (its class contract; shown by a test here), so what was taken at the firing stays what it was.

``arm()`` installs the observer. openclaw_hook.py calls it when the mind is built, before its first step.
The switch is ``mind_conduit`` in the mind's config:
  absent  nothing is installed, this module is not imported, no file is touched (Syl's host; Tonic Charter I11).
          What such a host still has over the base: one dict lookup at step()'s exit and one at construction.
  False   the observer keeps only the newest step's result (the host's metrics read it); nothing is queued or written.
  True    the above.

THE BOUND (``mind_conduit_max_bytes``) protects the disk when nobody reads. It is not a rate limit: the mind writes
whether or not anyone reads (it deposits; it does not send to anyone) until the file is at the bound, then skips,
counts and says so at ERROR when that begins and when it ends. Its meaning is in one place, ``resolve_bound()``.

Nothing is silent: every loss is a count in ``conduit_stats()`` and an ERROR or WARNING, at once and then at most once
a minute per kind.

# ---- Changelog ----
# [2026-12-30 14:05] DudeMan CC (laptop; brief conduit1229 addendum 23 points 2 and 4; outside review 5 H2, M2) -- the wheel's frame cap; no count outlives its line
# What: (1) _cap_problem(): the wheel takes a frame over its cap (NG_TRACT_DRAIN_CHUNK_BYTES, 64 MiB when unset) for a torn tail and cuts it. While the
#       cap is below this conduit's bound (or there is no bound) such a frame can be written: the conduit does not arm, at ERROR with both numbers.
#       (2) _say(at=step): what is held back in the quiet minute is counted with its first and last step; the next line of the kind carries it, or
#       say_losses() once the minute is over.
# Why:  an acknowledged frame could be cut and replaced by one of its length; the last of several losses had a count and no line.
# How:  a look at one environment value; the counts wait in the dict that keeps the time of the last line's kin. No new limit on an entry: the
#       bound is one already (_fits: an entry larger than it is not written).
# [2026-12-30 10:15] DudeMan CC (laptop; brief conduit1229 addendum 22 point 4; outside review 4 M1) -- a loss is "said" only when its line was written
# What: _say() answers whether it wrote; say_losses() moves its mark only then. Why: a loss inside the quiet minute was marked as said and, if
#       no other followed, never appeared. How: one return value.
# [2026-12-30 05:22] DudeMan CC (laptop; brief conduit1229 addendum 21; outside review 3: H1, L1) -- the entry in flight is named
# What: entries_in_flight / in_flight_step: set before an entry leaves the queue for its append, cleared when the append answered. A
#       bound of 0 is said at WARNING. The words on what the step waits for are what is true.
# Why:  an append that blocked at the shutdown with an empty queue was neither queued nor written nor said.
# How:  two plain values in the counts, written by the one drain; no lock.
# [2026-12-30 02:09] DudeMan CC (laptop; brief conduit1229 addendum 20 points 3, 4, 8; outside review 2: W1, W2, W3, F1) -- smaller promises, kept
# What: (1) MindLine.going(node_ids): the vectors of nodes the running step removes are taken before their rows go (openclaw_hook's
#       nodes_collected handler calls it), so the entry carries them; it said nil, as though the mind had held none.
#       (2) A failed append is counted, said and NOT tried again: the wheel does not say whether the frame is on the file, and
#       telling the body the same step twice is worse than not telling it once. No comparing of file lengths any more.
#       (3) say_losses(graph) is its own function: the host calls it from a second clock, so that losses are said also while
#       an append hangs.
# Why:  nothing is lost silently; not: nothing is lost.
# [2026-12-30 01:21] DudeMan CC (laptop; brief conduit1229) -- sync_conduit(): the shutdown's sync lives here, not in the daemon (its origin
#       guard forbids it the wheel: test_cc_ng_root_trial_s4)
# [2026-12-29 22:04] DudeMan CC (laptop; brief conduit1229 addendum 15, outside review 1: H1, H2, M1, M4, M6) -- the step never waits
# What: (1) arm(graph, vectors) installs the line when the mind is built; the drain no longer installs it. (2) The line
#       takes references to the fired nodes' vectors at the step, never waiting for the vector store's lock.
#       (3) deposit_step_deltas(graph) is called from the host's own clock, not from the Tonic's cycle; an entry leaves
#       the queue only when it is written, skipped at the bound (counted) or cannot be packed (counted): a failed
#       write stays queued and is tried again. (4) The bound counts the entry about to be written against the file's
#       real length (no overshoot, no cached size); a failed look at the file is a failure, not a zero; an unusable
#       bound is refused at ERROR and the default stands. (5) Losses that were only counted are said.
# Why:  the Tonic called the append inside the daemon's _concurrent_lock (tonic_engine _graph_busy), so a slow disk could
#       hold a step; steps before the first after-cycle call were never told; without a body nothing drained the line.
# How:  no new thread: the laptop daemon's existing metrics tick calls the drain first, apart from its metrics.
# [2026-12-29 14:10] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 addendum 2 point 3) -- the entry carries every fired node's vector
# What: an eighth field, fired_node_embeddings: one item per fired node in firing order, the mind's own vector as raw float32 bytes, nil where
#       the mind holds none. No cap, nothing chosen. fired_embeddings(), pack_step(.., embeddings), deposit_step_deltas(.., embedding_of).
#       Counts: fired_nodes_written, embeddings_written, embeddings_missing (WARN), embedding_bytes_written, entries_without_embeddings
#       (WARN once), entry_bytes_max.
# Why:  the Executive's order after law review 33: on a conduit to one body a cap would drop fired nodes silently and choose among them
#       outside the mind. The vectors are raw (LAW 7); they are read after the cycle, outside the step lock (Charter I1).
# How:  the host hands over its vector store's get_embedding (openclaw_hook._tonic_post_cycle). The existing entry type and Rust writer.
#       Measured (tests/test_mind_conduit.py, the real wheel): an entry is 156 bytes + 3,081 a fired node; a tick's five entries append
#       in 6 ms at 10 fired nodes a step, 12 ms at 50, 19 ms at 100, 59 ms at 250, 264 ms at 1,000. The live mind's own counts
#       (12-28 15:32 to 12-29 14:22): 37.5 fired nodes a step on average, so about 116 kB an entry, 3.0 MB a minute, 4.3 GB a day
#       through the file (the body's reader empties it each minute). No bound on the vectors was added: the numbers go to the Executive.
# [2026-12-29 13:12] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 PART A) -- created
# What: MindLine (the bounded line a step's result waits in), ensure_line(), deposit_step_deltas(), conduit_path(),
#       conduit_stats(). The file name is the one the 2026-03-27 design gave (prd/river-based-tier3-implementation.md).
# Why:  Josh 2026-12-29: "Is it illegal if my amygdala is communicating with my cerebral cortex?"; a part of the mind
#       may be connected to the mind directly. The laptop mind told its own body nothing about what it did; the body
#       read re-embedded text out of the Commons instead. This restores the one conduit to the mind's own body, not
#       the addressed N-peer fan-out the 2026-06-07 throttle removed (one path, one reader, no peer list).
# How:  the pre-throttle hook's own entry (msgpack of the step's scalar fields and fired ids) and the same Rust
#       writer; measured on the laptop 12-29: 0.2 ms an unsynced append, 12 ms with the writer's once-a-second sync
#       (9 kB entry), against a tick of about 12 s.
# [2026-12-29 13:39] DudeMan CC (same brief, PART C 2) -- MindLine.last: the newest step's own result is kept on the line
# What: one attribute. Why: the host's substrate-metrics deposit (the laptop daemon, on its own clock) needs a step's
#       result and no step hands one to the host. How: set where the step is told; nothing else reads or changes it.
# -------------------
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("neurograph.mind_conduit")

SWITCH_KEY = "mind_conduit"                    # the mind's config; absent = nothing at all
MAX_BYTES_KEY = "mind_conduit_max_bytes"       # the mind's config; see resolve_bound()
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
MIN_MAX_BYTES = 1024 * 1024                    # a smaller bound could not hold one large step (340 fired nodes)
LINE_ATTR = "_mind_did"                        # on the graph: the observer Graph.step() tells
STATS_ATTR = "_mind_conduit_stats"             # on the graph: the counts below
LINE_MAX = 1024                                # steps waiting for the drain (four of the drain's 250-step idle batches)
SAY_EVERY_S = 60.0                             # after the first, one line a minute per kind (the counts are exact)
SOURCE = "neurograph"
MORE = "; %d more of this kind since the last line, the first at step %s, the last at step %s"
READER = "proto_unibrain"
EMBEDDINGS_FIELD = "fired_node_embeddings"
# What the wheel's writer adds around the payload: the 24-byte envelope and three length-prefixed parts
# (source, "msgpack", the payload). ng-tract-rs src/format.rs encode_raw_payload; checked against a real file in the tests.
FRAME_OVERHEAD = 24 + 4 + len(SOURCE) + 4 + len("msgpack") + 4

_LATE = object()                               # queued in place of the vectors: look them up at the drain

_STATS0 = {
    "steps_told": 0,                   # real steps Graph.step() told the line
    "steps_lost_line_full": 0,         # told while the queue was full: not written (ERROR)
    "steps_captured_late": 0,          # the vector store was busy at the step: its vectors were looked up at the drain (WARN)
    "steps_discarded_switched_off": 0, # still queued when the switch was turned off (WARN)
    "capture_errors": 0,               # taking the references failed at the step: looked up at the drain instead (WARN)
    "capture_ms_max": 0.0,             # the longest a step spent taking its references
    "capture_ms_sum": 0.0,
    "entries_written": 0,
    "bytes_written": 0,                # whole frames, as on the file
    "entries_skipped_at_the_bound": 0, # the file was at its bound: nobody has emptied it (ERROR at the start and the end)
    "entries_larger_than_the_bound": 0,# one step's entry alone is over the bound: not written (ERROR)
    "entries_unpackable": 0,           # a result that could not be packed: not written (ERROR)
    "at_the_bound": False,             # the state now: True = nothing is being written
    "at_the_bound_times": 0,
    "at_the_bound_length": 0,          # the file's length when that began: writing resumes only once it is shorter
    "bound_bytes": None,               # the bound in force; 0 = no bound (not armed)
    "appends_failed": 0,               # the wheel's append raised: the entry is not tried again; whether it is on the file is not known (ERROR)
    "entries_in_flight": 0,            # taken off the queue, its append has not answered yet: its outcome is not known
    "in_flight_step": None,
    "drains_failed": 0,                # a drain that raised: what was queued stays queued (ERROR)
    "stat_errors": 0,                  # the file could not be looked at: nothing written this time, entries stay queued (ERROR)
    "drains": 0,                       # calls that wrote at least one entry
    "write_ms_sum": 0.0,
    "write_ms_max": 0.0,               # the slowest single drain
    "last_timestep": None,             # of the newest entry written
    "fired_nodes_written": 0,
    "embeddings_written": 0,
    "embeddings_missing": 0,           # the mind held no vector for a fired node: nil on the entry (WARN)
    "embedding_bytes_written": 0,
    "entries_without_embeddings": 0,   # no vector store was handed over at arm(): the field is absent (WARN)
    "entry_bytes_max": 0,
}


def conduit_path() -> str:
    """The one conduit: <tracts root>/neurograph/proto_unibrain.tract (tracts root = $ET_TRACTS_DIR, LAW 5)."""
    root = os.path.expanduser(os.environ.get("ET_TRACTS_DIR") or "~/.et_modules/tracts")
    return os.path.join(root, SOURCE, READER + ".tract")


def resolve_bound(value: Any) -> Tuple[int, Optional[str]]:
    """What the configured bound means, in one place: (bytes, what is wrong with the value or None).

    None or ""      the default (64 MiB)
    0               no bound. The conduit does not arm with it: the wheel's frame cap is below it (_cap_problem)
    1 MiB or more   the bound
    anything else   (negative, under 1 MiB, not a number) refused: the default stands and the caller says so
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_MAX_BYTES, None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return DEFAULT_MAX_BYTES, "%r is not a whole number" % (value,)
    if n == 0:
        return 0, None
    if n < MIN_MAX_BYTES:
        return DEFAULT_MAX_BYTES, "%d is under the smallest usable bound (%d bytes)" % (n, MIN_MAX_BYTES)
    return n, None


def conduit_stats(graph: Any) -> Dict[str, Any]:
    """The conduit's counts for this mind (a live dict; made on first use)."""
    st = graph.__dict__.get(STATS_ATTR)
    if st is None:
        st = dict(_STATS0)
        graph.__dict__[STATS_ATTR] = st
    return st


class MindLine:
    """Where a step's result waits for the drain. Told by Graph.step(), under the step lock: it must stay cheap."""

    __slots__ = ("_q", "_stats", "_vectors", "_going", "last", "queueing", "draining")

    def __init__(self, stats: Dict[str, Any], vectors: Any = None, queueing: bool = True, maxlen: int = LINE_MAX):
        self._q: deque = deque()
        self._stats = stats
        self._vectors = vectors                # the mind's vector store (class SimpleVectorDB) or None
        self._going: Dict[str, Any] = {}       # vectors of nodes removed since the last step was told: that step may have fired them
        self._stats["line_max"] = int(maxlen)
        self.last: Any = None                  # the newest step's own result (the host's metrics read it)
        self.queueing = bool(queueing)
        self.draining = threading.Lock()       # one drain at a time; the step path never touches it

    def __call__(self, step_result: Any) -> None:
        st = self._stats
        st["steps_told"] += 1
        self.last = step_result
        if not self.queueing:
            return
        if len(self._q) >= st["line_max"]:
            st["steps_lost_line_full"] += 1    # said by say_losses(): no log line on the step path
        else:
            self._q.append((step_result, self._references(step_result)))
        if self._going:
            self._going = {}

    def going(self, node_ids: Any) -> None:
        """These nodes are being removed and their vectors are about to be deleted: keep references for the step that is running.
        Told under the step lock by whoever deletes the rows, before it does; costs nothing in a step that removes nothing."""
        if self.queueing and self._vectors is not None:
            for n in node_ids:
                v = self._vectors.get_embedding(str(n))
                if v is not None:
                    self._going[str(n)] = v

    def _references(self, step_result: Any) -> Any:
        """The fired nodes' own vectors, by reference, in firing order. Never waits."""
        db, st = self._vectors, self._stats
        if db is None:
            return None
        t0 = time.perf_counter()
        try:
            fired = getattr(step_result, "fired_node_ids", None) or ()
            if not fired:
                return []
            if not db._lock.acquire(blocking=False):
                st["steps_captured_late"] += 1
                return _LATE
            try:
                rows, going = db.embeddings, self._going
                return [rows.get(str(n), going.get(str(n))) for n in fired] if going else [rows.get(str(n)) for n in fired]
            finally:
                db._lock.release()
        except Exception:  # noqa: BLE001 -- counted; the drain looks the vectors up itself and says it
            st["capture_errors"] += 1
            return _LATE
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            st["capture_ms_sum"] += ms
            if ms > st["capture_ms_max"]:
                st["capture_ms_max"] = ms

    def look_up(self, step_result: Any) -> list:
        """The same vectors, looked up now (the drain's thread): newer ones, or none, if the store changed meanwhile."""
        return [self._vectors.get_embedding(str(n)) for n in (getattr(step_result, "fired_node_ids", None) or ())]

    def __len__(self) -> int:
        return len(self._q)

    def oldest(self) -> Optional[tuple]:
        """The entry the drain is about to write; it stays queued until done() (only the drain takes from the left)."""
        return self._q[0] if self._q else None

    def done(self) -> None:
        self._q.popleft()


def wheel_frame_cap() -> int:
    """The largest frame the wheel's tail repair leaves standing, by its own reading of the variable (ng-tract-rs e848af1 src/tract_write.rs, env_u64
    and cadence: not a whole number, or under one envelope = its default)."""
    v = os.environ.get("NG_TRACT_DRAIN_CHUNK_BYTES", "").strip()
    n = int(v) if re.fullmatch(r"\+?[0-9]+", v) else 0
    return n if 24 <= n < 2 ** 64 else 64 * 1024 * 1024


def _cap_problem(graph: Any) -> Optional[str]:
    """Why this conduit must not run under the wheel's frame cap, or None. No frame is larger than the bound (_fits)."""
    bound, cap = _bound(graph), wheel_frame_cap()
    if bound and bound <= cap:
        return None
    return "the wheel cuts a last frame over %d bytes (NG_TRACT_DRAIN_CHUNK_BYTES) as torn, and the conduit's bound (%s) allows larger ones: %s" % (
        cap, MAX_BYTES_KEY, "%d bytes" % bound if bound else "0, no bound")


def arm(graph: Any, vectors: Any = None) -> Optional[MindLine]:
    """Install the observer on the graph. Called when the mind is built, before its first step.

    Returns the line, or None when the switch is absent from the mind's config (nothing is installed) or the wheel's frame cap is
    below the conduit's bound (nothing is installed, said at ERROR).
    """
    cfg = getattr(graph, "config", None) or {}
    if SWITCH_KEY not in cfg:
        return None
    problem = _cap_problem(graph) if cfg.get(SWITCH_KEY) else None
    if problem is not None:
        logger.error("mind conduit: NOT ARMED: %s. Its steps are not written", problem)
        return None
    line = graph.__dict__.get(LINE_ATTR)
    if line is None:
        line = MindLine(conduit_stats(graph), vectors, queueing=bool(cfg.get(SWITCH_KEY)))
        graph.__dict__[LINE_ATTR] = line
    bound = _bound(graph)
    if line.queueing:
        logger.info("mind conduit: armed before the first step; %s; bound %d bytes", conduit_path(), bound)
    else:
        logger.info("mind conduit: switched off; only the newest step's result is kept for the host's metrics")
    return line


def _say(graph: Any, level: int, kind: str, msg: str, *args: Any, at: Any = None) -> bool:
    """At once the first time a kind happens, then at most one line a minute for it. True = the line was written. Never on the step path.
    With `at` (the step it happened to) what is held back waits, counted, for the next line of its kind or for say_losses()."""
    seen, held = graph.__dict__.setdefault("_mind_conduit_said", {}), graph.__dict__.setdefault("_mind_conduit_held", {})
    now = time.monotonic()
    if now - seen.get(kind, -1e18) >= SAY_EVERY_S:
        seen[kind] = now
        more = held.pop(kind, None)
        logger.log(level, msg + ("" if more is None else MORE % more[1:]), *args)
        return True
    if at is not None:
        h = held.get(kind) or (level, 0, at, at)
        held[kind] = (level, h[1] + 1, h[2], at)
    return False


def _bound(graph: Any) -> int:
    """The bound in force. A refused value is said once per value."""
    value = (getattr(graph, "config", None) or {}).get(MAX_BYTES_KEY)
    bound, problem = resolve_bound(value)
    st = conduit_stats(graph)
    st["bound_bytes"] = bound
    if problem is not None and graph.__dict__.get("_mind_conduit_bound_said") != repr(value):
        graph.__dict__["_mind_conduit_bound_said"] = repr(value)
        logger.error("mind conduit: the bound %s was REFUSED: %s. The default of %d bytes is in force",
                     MAX_BYTES_KEY, problem, bound)
    return bound


def pack_step(step_result: Any, vectors: Optional[list] = None) -> bytes:
    """One step's raw entry: its own fields and, when given, each fired node's own vector (None = nil). Nothing judged."""
    import msgpack
    d = {
        "timestep":              int(getattr(step_result, "timestep", 0) or 0),
        "fired_node_ids":        [str(n) for n in (getattr(step_result, "fired_node_ids", None) or [])],
        "fired_hyperedge_ids":   [str(h) for h in (getattr(step_result, "fired_hyperedge_ids", None) or [])],
        "synapses_pruned":       int(getattr(step_result, "synapses_pruned", 0) or 0),
        "synapses_sprouted":     int(getattr(step_result, "synapses_sprouted", 0) or 0),
        "predictions_confirmed": int(getattr(step_result, "predictions_confirmed", 0) or 0),
        "predictions_surprised": int(getattr(step_result, "predictions_surprised", 0) or 0),
    }
    if vectors is not None:
        import numpy as np
        d[EMBEDDINGS_FIELD] = [None if v is None else np.ascontiguousarray(v, dtype="<f4").tobytes() for v in vectors]
    return msgpack.packb(d, use_bin_type=True)


def deposit_step_deltas(graph: Any) -> int:
    """THE DRAIN: write every queued step to the conduit, oldest first. Returns how many entries were written.

    Called from the host's own clock, by a thread that is not stepping the mind and holds none of its locks. Never
    raises. An entry leaves the queue when its one append was made, was skipped at the bound (counted) or cannot be packed
    (counted). Only when the file cannot even be looked at does the queue wait for the next call.
    """
    cfg = getattr(graph, "config", None) or {}
    line = graph.__dict__.get(LINE_ATTR)
    on = bool(cfg.get(SWITCH_KEY, False))
    if line is None:
        if on:
            _say(graph, logging.ERROR, "unarmed", "mind conduit: switched on, but no line was armed when this mind was "
                 "built: its steps are not written")
        return 0
    if not line.draining.acquire(blocking=False):
        return 0                                       # another call is writing the same queue
    try:
        return _drain(graph, line, on)
    except Exception as exc:  # noqa: BLE001 -- the caller's clock goes on; what is queued stays queued
        conduit_stats(graph)["drains_failed"] += 1
        _say(graph, logging.ERROR, "drain", "mind conduit: the drain failed (%s: %s); %d entries stay queued",
             type(exc).__name__, exc, len(line))
        return 0
    finally:
        line.draining.release()


def sync_conduit() -> int:
    """Everything this process appended to its tracts is on the disk when this returns (the wheel syncs at most once a second
    on its own, and at the interpreter's exit). For a host that leaves by os._exit, where no exit hook runs. May raise."""
    import ng_tract
    return ng_tract.sync_tracts()


def _drain(graph: Any, line: MindLine, on: bool) -> int:
    st = conduit_stats(graph)
    problem = _cap_problem(graph) if on and not line.queueing else None
    if problem is not None:
        _say(graph, logging.ERROR, "cap", "mind conduit: NOT switched on: %s", problem)
        return 0
    if on != line.queueing:
        line.queueing = on
        logger.warning("mind conduit: switched %s while the mind runs", "ON: written from the next step" if on else "OFF")
    if not on:
        n = len(line)
        for _ in range(n):
            line.done()
        if n:
            st["steps_discarded_switched_off"] += n
            logger.warning("mind conduit: %d queued steps were not written: the switch was turned off", n)
        return 0
    say_losses(graph)
    if not len(line):
        return 0
    import ng_tract
    path, bound = conduit_path(), _bound(graph)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except OSError as exc:
        st["stat_errors"] += 1
        _say(graph, logging.ERROR, "stat", "mind conduit: the folder of %s cannot be made (%s); %d entries stay queued",
             path, exc, len(line))
        return 0
    written, t0 = 0, time.perf_counter()
    while True:
        item = line.oldest()
        if item is None:
            break
        sr, vectors = item
        try:
            if vectors is _LATE:
                vectors = line.look_up(sr)
            raw = pack_step(sr, vectors)
        except Exception as exc:  # noqa: BLE001
            line.done()
            st["entries_unpackable"] += 1
            _say(graph, logging.ERROR, "pack", "mind conduit: a step could not be packed (%s: %s) and is not written; "
                 "%d so far", type(exc).__name__, exc, st["entries_unpackable"], at=getattr(sr, "timestep", None) or 0)
            continue
        frame = len(raw) + FRAME_OVERHEAD
        size = _length(graph, st, path, len(line))
        if size is None:
            break
        if bound and not _fits(graph, st, path, bound, size, frame, getattr(sr, "timestep", None) or 0):
            line.done()
            continue
        st["in_flight_step"], st["entries_in_flight"] = getattr(sr, "timestep", None), 1     # before it leaves the queue: it is always in one of the two
        line.done()
        try:
            ng_tract.deposit_topology(raw, SOURCE, [path])
        except Exception as exc:  # noqa: BLE001
            st["appends_failed"] += 1
            _say(graph, logging.ERROR, "append", "mind conduit: the append of step %s to %s failed (%s: %s); it is not tried again; %d so "
                 "far", getattr(sr, "timestep", None), path, type(exc).__name__, exc, st["appends_failed"], at=getattr(sr, "timestep", None) or 0)
            continue
        finally:
            st["entries_in_flight"] = 0
        written += 1
        _count_written(graph, st, sr, vectors, frame)
    if written:
        ms = (time.perf_counter() - t0) * 1000.0
        st["drains"] += 1
        st["write_ms_sum"] += ms
        st["write_ms_max"] = max(st["write_ms_max"], ms)
    return written


def _length(graph: Any, st: Dict[str, Any], path: str, waiting: int) -> Optional[int]:
    """The file's real length (0 = there is none yet), or None when it cannot be looked at: said, never taken for zero."""
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return 0
    except OSError as exc:
        st["stat_errors"] += 1
        _say(graph, logging.ERROR, "stat", "mind conduit: %s cannot be looked at (%s); nothing is written, %d entries "
             "stay queued", path, exc, waiting)
        return None


def _fits(graph: Any, st: Dict[str, Any], path: str, bound: int, size: int, frame: int, step: int) -> bool:
    """False = this entry is not written (counted). Once at the bound, nothing is written until the file got shorter."""
    if frame > bound:
        st["entries_larger_than_the_bound"] += 1
        _say(graph, logging.ERROR, "large", "mind conduit: one step's entry (%d bytes) is larger than the bound (%d) and "
             "is not written; %d so far", frame, bound, st["entries_larger_than_the_bound"], at=step)
        return False
    if st["at_the_bound"]:
        if size >= st["at_the_bound_length"] or size + frame > bound:
            st["entries_skipped_at_the_bound"] += 1
            return False
        st["at_the_bound"] = False
        logger.error("mind conduit: %s was emptied and takes entries again; %d steps were NOT written while it was at "
                     "its bound (all told)", path, st["entries_skipped_at_the_bound"])
        return True
    if size + frame > bound:
        st["at_the_bound"] = True
        st["at_the_bound_times"] += 1
        st["at_the_bound_length"] = size
        st["entries_skipped_at_the_bound"] += 1
        logger.error("mind conduit: %s is at its bound (%d of %d bytes) and nobody has emptied it: the mind's steps are "
                     "NOT written from here on", path, size, bound)
        return False
    return True


def _count_written(graph: Any, st: Dict[str, Any], sr: Any, vectors: Optional[list], frame: int) -> None:
    st["entries_written"] += 1
    st["bytes_written"] += frame
    st["last_timestep"] = int(getattr(sr, "timestep", 0) or 0)
    st["entry_bytes_max"] = max(st["entry_bytes_max"], frame)
    if vectors is None:
        st["entries_without_embeddings"] += 1
        _say(graph, logging.WARNING, "no_store", "mind conduit: no vector store was handed over when the mind was built; "
             "entries go without their fired nodes' vectors; %d so far", st["entries_without_embeddings"])
        return
    had = [v for v in vectors if v is not None]
    st["fired_nodes_written"] += len(vectors)
    st["embeddings_written"] += len(had)
    st["embedding_bytes_written"] += sum(4 * len(v) for v in had)
    if len(had) < len(vectors):
        st["embeddings_missing"] += len(vectors) - len(had)
        _say(graph, logging.WARNING, "missing", "mind conduit: the mind held no vector for %d fired node(s) of step %s; nil "
             "on the entry; %d so far", len(vectors) - len(had), st["last_timestep"], st["embeddings_missing"])


def say_losses(graph: Any) -> None:
    """What the step path only counted (it writes no log line) is said here, each time it has grown. The drain calls it, and
    so does the host's other clock: a drain that hangs in an append does not keep it silent."""
    st = graph.__dict__.get(STATS_ATTR)
    if st is None:
        return
    was = graph.__dict__.setdefault("_mind_conduit_step_side_said", {})
    st["observer_errors"] = graph.__dict__.get("_mind_did_errors", 0)
    for key, level, text in (
            ("steps_lost_line_full", logging.ERROR, "steps were LOST: the queue was full (the drain did not run in time)"),
            ("observer_errors", logging.ERROR, "steps could not be told to the line (the observer raised)"),
            ("capture_errors", logging.WARNING, "steps' vectors could not be taken at the step; looked up at the drain"),
            ("steps_captured_late", logging.WARNING, "steps' vectors were looked up at the drain (the vector store was "
                                                     "busy at the step): they may be newer than the firing, or gone")):
        n = st[key]
        if n > was.get(key, 0) and _say(graph, level, key, "mind conduit: %d %s", n, text):
            was[key] = n                       # not said yet = said by a later call, or by the host's look at its exit
    held, seen = graph.__dict__.get("_mind_conduit_held") or {}, graph.__dict__.get("_mind_conduit_said") or {}
    for kind in list(held):                    # what _say() held back, once its quiet minute is over
        if time.monotonic() - seen.get(kind, -1e18) >= SAY_EVERY_S:
            more = held.pop(kind, None)        # the drain and the host's clocks may both be here: one of them has it
            if more is not None:
                seen[kind] = time.monotonic()
                logger.log(more[0], "mind conduit: losses of the kind \"%s\"" + MORE, kind, *more[1:])
