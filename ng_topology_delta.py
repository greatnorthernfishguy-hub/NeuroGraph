"""
ng_topology_delta — the mind writes what it just did, on one conduit, for its own body.

After its own steps the mind leaves one raw entry per step on ONE conduit:
``$ET_TRACTS_DIR/neurograph/proto_unibrain.tract`` (the path the body's reader reads; the tracts root is the same
resolution the vendored ng_tract_bridge.py uses, LAW 5). The entry is the existing Rust entry type
(``ng_tract.deposit_topology``, ENTRY_TOPOLOGY, raw msgpack) and holds only what the step's own result already
carries, so nothing walks the mind a second time:

    timestep, fired_node_ids, fired_hyperedge_ids, synapses_pruned, synapses_sprouted,
    predictions_confirmed, predictions_surprised

and, since 2026-12-29 14:10 (brief conduit1229 addendum 2 point 3), an eighth field:

    fired_node_embeddings   one item per fired node, in the mind's own firing order (the order of fired_node_ids):
                            the node's own vector as the mind holds it (class SimpleVectorDB), raw little-endian
                            float32 bytes; nil where the mind holds no vector for that node (counted and warned).

EVERY fired node is carried: there is no cap and nothing chooses among them. The vectors are read where the entry
is written (the Tonic's thread, after the cycle, no mind lock held), by the lookup the mind's host hands over; with
no lookup handed over the field is absent, which is counted (``entries_without_embeddings``) and said once.

Raw, no labels, no verdicts (LAW 7). One reader only: the mind's own body (Elmer core/proto_brain_socket.py).

How it is driven (LAW 8: the mind's own clock, never a conversation):
  - ``Graph.step()`` tells the line its own result at its one exit (``graph._mind_did``, an observer the host of the
    mind installs; absent = one dict lookup and nothing called, which is every host that has not switched this on).
    Every real step of the mind passes there, whoever drove it: the Tonic's cycle, the autostep, the idle steps
    after a drain, a turn. The observer only appends to a bounded line; it writes nothing under the step lock.
  - ``TonicThread._post_cycle_hook`` (set in openclaw_hook.py) calls ``deposit_step_deltas`` at the end of each
    ouroboros cycle, in the Tonic's own thread, outside the step lock. The waiting entries are appended back to
    back, so a tick pays at most one sync of the tract.

What can go wrong is counted and said, never dropped in silence (Charter I1: the Tonic never waits on the conduit):
  - the line between the step and the write is bounded (``LINE_MAX`` steps, four of the drain's 250-step idle
    batches); a step that finds it full is counted
    (``steps_lost_line_full``) and warned about;
  - a conduit file at or past its size bound (``mind_conduit_max_bytes`` in the mind's config, default 64 MiB) takes
    no more entries until its reader has emptied it: counted (``entries_skipped_conduit_full``), with one WARNING each time
    the conduit goes from taking entries to full and one line when it takes them again (the body is not hosted on
    some starts, so nobody reading is a state, not a fault);
  - a failed append is counted (``write_errors``) and warned about.

The switch is ``mind_conduit`` in the mind's config, read live. Absent = off, and off does nothing at all, so a
host that never sets it (Syl's) is unchanged (Tonic Charter I11). The laptop daemon sets it on by default.

# ---- Changelog ----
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
import time
from collections import deque
from typing import Any, Dict, Optional

logger = logging.getLogger("neurograph.mind_conduit")

SWITCH_KEY = "mind_conduit"                    # the mind's config; absent = off
MAX_BYTES_KEY = "mind_conduit_max_bytes"       # the mind's config; absent = DEFAULT_MAX_BYTES
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
LINE_ATTR = "_mind_did"                        # on the graph: the observer Graph.step() tells
STATS_ATTR = "_mind_conduit_stats"             # on the graph: the counts below
LINE_MAX = 1024                                # steps waiting for a cycle's end (a tick takes 5; a drain 250)
WARN_EVERY_S = 60.0                            # one warning a minute per kind, carrying the running count
SOURCE = "neurograph"
READER = "proto_unibrain"

_STATS0 = {
    "steps_told": 0,                   # real steps Graph.step() told the line
    "steps_lost_line_full": 0,         # told while the line was full (nothing drained it): not written
    "entries_written": 0,
    "bytes_written": 0,
    "entries_skipped_conduit_full": 0, # the file was at its bound: the reader has not emptied it
    "write_errors": 0,
    "conduit_full": False,             # the state now: True = at its bound, nothing is being written
    "conduit_full_times": 0,           # how many times it went from taking entries to full
    "cycles_written": 0,               # after-cycle calls that wrote at least one entry
    "write_ms_sum": 0.0,               # time spent in the appends of all cycles
    "write_ms_max": 0.0,               # the slowest single cycle's appends
    "last_timestep": None,
    "fired_nodes_written": 0,          # fired nodes on the entries written
    "embeddings_written": 0,           # of those, how many went with their vector
    "embeddings_missing": 0,           # a fired node the mind holds no vector for (or its lookup failed): nil on the entry
    "embedding_bytes_written": 0,
    "entries_without_embeddings": 0,   # entries written with no lookup handed over: the eighth field is absent
    "entry_bytes_max": 0,              # the largest single entry so far
}
EMBEDDINGS_FIELD = "fired_node_embeddings"


def conduit_path() -> str:
    """The one conduit: <tracts root>/neurograph/proto_unibrain.tract (tracts root = $ET_TRACTS_DIR, LAW 5)."""
    root = os.path.expanduser(os.environ.get("ET_TRACTS_DIR") or "~/.et_modules/tracts")
    return os.path.join(root, SOURCE, READER + ".tract")


def conduit_on(graph: Any) -> bool:
    """True when the mind's config switches the conduit on (read live; absent or no config = off)."""
    cfg = getattr(graph, "config", None)
    try:
        return bool(cfg.get(SWITCH_KEY, False)) if cfg is not None else False
    except Exception:
        return False


def conduit_stats(graph: Any) -> Dict[str, Any]:
    """The conduit's counts for this mind (a live dict; made on first use)."""
    st = graph.__dict__.get(STATS_ATTR)
    if st is None:
        st = dict(_STATS0)
        graph.__dict__[STATS_ATTR] = st
    return st


class MindLine:
    """Where a step's raw result waits until the cycle that took it ends. Bounded; a full line is counted."""

    __slots__ = ("_q", "_stats", "last")

    def __init__(self, stats: Dict[str, Any], maxlen: int = LINE_MAX):
        self._q: deque = deque()
        self._stats = stats
        self._stats["line_max"] = int(maxlen)
        self.last: Any = None      # the newest step's own result (read by the host's substrate-metrics deposit)

    def __call__(self, step_result: Any) -> None:
        st = self._stats
        st["steps_told"] += 1
        self.last = step_result
        if len(self._q) >= st["line_max"]:
            st["steps_lost_line_full"] += 1
            return
        self._q.append(step_result)

    def __len__(self) -> int:
        return len(self._q)

    def take(self) -> Optional[Any]:
        try:
            return self._q.popleft()
        except IndexError:
            return None


def ensure_line(graph: Any) -> Optional[MindLine]:
    """Install the line on the graph when the switch is on, take it away when it is off. Returns the line or None."""
    line = graph.__dict__.get(LINE_ATTR)
    if conduit_on(graph):
        if line is None:
            line = MindLine(conduit_stats(graph))
            graph.__dict__[LINE_ATTR] = line
        return line
    if line is not None:
        graph.__dict__.pop(LINE_ATTR, None)
    return None


def _warn(graph: Any, kind: str, msg: str, *args: Any) -> None:
    """At most one WARNING a minute per kind (the counts in conduit_stats() are exact either way)."""
    seen = graph.__dict__.setdefault("_mind_conduit_warned", {})
    now = time.monotonic()
    if now - seen.get(kind, -1e18) >= WARN_EVERY_S:
        seen[kind] = now
        logger.warning(msg, *args)


def fired_embeddings(step_result: Any, embedding_of: Any) -> list:
    """The vector of every fired node, in firing order: raw little-endian float32 bytes, or None where there is none."""
    import numpy as np
    out = []
    for n in (getattr(step_result, "fired_node_ids", None) or []):
        try:
            v = embedding_of(str(n))
            out.append(None if v is None else np.ascontiguousarray(v, dtype="<f4").tobytes())
        except Exception:  # noqa: BLE001 -- one node's lookup never costs the entry; the nil is counted by the caller
            out.append(None)
    return out


def pack_step(step_result: Any, embeddings: Optional[list] = None) -> bytes:
    """One step's raw entry: the fields its own result carries and, when given, each fired node's own vector. Nothing judged."""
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
    if embeddings is not None:
        d[EMBEDDINGS_FIELD] = embeddings
    return msgpack.packb(d, use_bin_type=True)


def deposit_step_deltas(graph: Any, embedding_of: Any = None) -> int:
    """Write every step waiting in the line to the conduit, oldest first. Returns how many entries were written.

    ``embedding_of(node_id)`` gives the mind's own vector for a node, or None (the host hands over its
    SimpleVectorDB.get_embedding). Every fired node of every entry is looked up: none is left out.

    Called at the end of a Tonic cycle, in the Tonic's thread, with no mind lock held. Never raises: a failure is
    counted and warned about, and the cycle goes on.
    """
    line = ensure_line(graph)
    if line is None or not len(line):
        if line is not None:
            _say_losses(graph)
        return 0
    st = conduit_stats(graph)
    path = conduit_path()
    try:
        max_bytes = int((getattr(graph, "config", None) or {}).get(MAX_BYTES_KEY, DEFAULT_MAX_BYTES))
    except (TypeError, ValueError):
        max_bytes = DEFAULT_MAX_BYTES
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        size = os.path.getsize(path) if os.path.exists(path) else 0
    except OSError as exc:
        size = 0
        _warn(graph, "stat", "mind conduit: cannot look at %s (%s)", path, exc)
    written = 0
    t0 = time.perf_counter()
    while True:
        sr = line.take()
        if sr is None:
            break
        if max_bytes > 0 and size >= max_bytes:
            st["entries_skipped_conduit_full"] += 1
            if not st["conduit_full"]:
                st["conduit_full"] = True
                st["conduit_full_times"] += 1
                logger.warning("mind conduit: %s is at its bound (%d bytes) and its reader has not emptied it; "
                               "entries are not written until it does (%d not written so far)",
                               path, max_bytes, st["entries_skipped_conduit_full"])
            continue
        if st["conduit_full"]:
            st["conduit_full"] = False
            logger.warning("mind conduit: %s is taking entries again (%d were not written while it was full)",
                           path, st["entries_skipped_conduit_full"])
        try:
            import ng_tract
            embs = fired_embeddings(sr, embedding_of) if embedding_of is not None else None
            raw = pack_step(sr, embs)
            ng_tract.deposit_topology(raw, SOURCE, [path])
        except Exception as exc:  # noqa: BLE001 -- the Tonic never stops for the conduit; counted and said below
            st["write_errors"] += 1
            _warn(graph, "write", "mind conduit: an entry could not be written to %s (%s: %s); %d so far",
                  path, type(exc).__name__, exc, st["write_errors"])
            continue
        written += 1
        size += len(raw) + 64
        st["entries_written"] += 1
        st["bytes_written"] += len(raw)
        st["last_timestep"] = int(getattr(sr, "timestep", 0) or 0)
        st["entry_bytes_max"] = max(st["entry_bytes_max"], len(raw))
        if embs is None:
            st["entries_without_embeddings"] += 1
            if st["entries_without_embeddings"] == 1:
                logger.warning("mind conduit: no lookup of the mind's vectors was handed over; entries go without "
                               "the fired nodes' embeddings (counted: entries_without_embeddings)")
        else:
            had = sum(1 for e in embs if e is not None)
            st["fired_nodes_written"] += len(embs)
            st["embeddings_written"] += had
            st["embedding_bytes_written"] += sum(len(e) for e in embs if e is not None)
            if had < len(embs):
                st["embeddings_missing"] += len(embs) - had
                _warn(graph, "missing", "mind conduit: %d fired node(s) of step %s have no vector in the mind's "
                      "vector store (SimpleVectorDB); written as nil; %d so far",
                      len(embs) - had, st["last_timestep"], st["embeddings_missing"])
    if written:
        ms = (time.perf_counter() - t0) * 1000.0
        st["cycles_written"] += 1
        st["write_ms_sum"] += ms
        st["write_ms_max"] = max(st["write_ms_max"], ms)
    _say_losses(graph)
    return written


def _say_losses(graph: Any) -> None:
    st = conduit_stats(graph)
    said = graph.__dict__.setdefault("_mind_conduit_said", {"lost": 0})
    if st["steps_lost_line_full"] > said["lost"]:
        said["lost"] = st["steps_lost_line_full"]
        logger.warning("mind conduit: the line of steps waiting for a cycle's end was full; %d steps not written "
                       "so far", st["steps_lost_line_full"])
