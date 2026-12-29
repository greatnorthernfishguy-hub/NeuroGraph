"""
CES Stream Parser — Real-time text processing with ng_embed embeddings.

Runs a background daemon thread that consumes text fed via ``feed()``,
chunks it into overlapping phrases, embeds each chunk via ng_embed
(Snowflake/snowflake-arctic-embed-m-v1.5, ONNX Runtime, 768-dim —
the ecosystem standard), finds similar nodes in the vector DB, nudges
their voltages, and triggers hyperedge pattern completion.

This creates a continuous "attention stream" that pre-activates relevant
parts of the SNN graph while new text is being processed, so related
concepts are already warm when the next full ``graph.step()`` runs.

Usage::

    from stream_parser import StreamParser
    parser = StreamParser(graph, vector_db, ces_config, fallback_embedder=embedder)
    parser.feed("The quick brown fox jumps over the lazy dog")
    # ... chunks are processed asynchronously in background thread
    parser.stop()

# ---- Changelog ----
# [2026-12-29 06:44] DudeMan CC (Claude Opus 5.6, laptop; law review 31, brief addendum 58) -- why a text was not taken is no longer read from the host's state.
# What: _why_not_taken reads the store's counts and what the hand-over itself put in the receipt ("refused"); graph._cc_arrive_state is not read.
# Why:  the parser is the engine's; what a host keeps on the graph is the host's (LAW 4: whoever refuses says so).
# How:  cc_ng_organism.cc_arrive writes "refused" where it refuses before the store is asked.
# [2026-12-29 05:12] DudeMan CC (Claude Opus 5.6, laptop; law review 30, brief addendum 56 A) -- the receipt says how a text ended.
# What: a text fed with a receipt gets receipt["ended"] when the thread is through with it, always, one of ENDINGS. "not embedded" is an
#       ending of its own: a text of which a chunk could not be embedded and nothing was recognised is not known to touch nothing (it counted
#       as "nothing recognised", so an embedder that was down looked like a mind that knew none of it). "not taken" is said by its cause.
# Why:  the host keeps a prompt until its nudge is accounted for; an empty receipt meant "still at work", "touched nothing", "refused" and
#       "failed" alike.
# How:  set on the worker thread, written last, outside the step lock; the cause from the store's own counters, read before and after the
#       hand-over under the step lock. What the parser does to the mind is unchanged. ENDINGS is what a host asks for at its start.
# [2026-12-29 05:11] DudeMan CC (Claude Opus 5.6, laptop; law review 30, brief addendum 56 B) -- a paused parser keeps what it is fed.
# What: while paused the thread takes nothing from the queue; an entry it had taken when the pause came goes back at the head. Until now the
#       loop took each entry off and dropped it, against pause()'s own words ("thread stays alive, queue accumulates").
# Why:  what arrived during a pause was lost without a word; a queue that is full refuses through feed()'s own False, which its caller sees.
# How:  _process_loop only. Test: tests/test_stream_parser_pause_and_endings.py.
# [2026-12-26 17:30] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 10, outside review 5 finding 3) -- feed(receipt=)
# What: the request's own empty receipt travels with its text to the hand-over (the line's answer is written there).
# Why:  the host looked the cue's number up by cause; two prompts of one text took each other's.
# How:  one more member of the queued entry; nothing here reads it.
# [2026-12-26 00:12] DudeMan CC (Claude Fable 5.2, laptop; SQ11; the re-form after the landing's third outside REJECT, part A)
#   What: feed(text, source=None, channel=None). `before` is DELETED (17:29 today): nobody says an arrival before a
#         text's first contact any more. `channel` (which door's hook gave this text; the host states it) travels
#         with the queued piece: to the arrival line with the hand-over, or, for a host without the line, onto the
#         graph as "_evoked_channel" beside door and hand while the cause observer is told of the nudge.
#   Why:  an arrival begins where a piece lands (law review 19; self-tuner outcome design section 32): the record
#         is the landing itself, and the parser, a bystander, says nothing about it.
#   How:  the entry is ("text", text, source, channel) only when a channel is given; feed(text) and
#         feed(text, source) queue, hand over and tell the observer exactly as before (Syl's line is unchanged).
# [2026-12-25 16:31] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25; outside review of the landing, round 1 REJECT) -- finding 8: the nudge's amount is handed over as a CURRENT
# What: _nudge_nodes hands its observer the current that gives the rise that happened (rise / the cell's
#       excitability): the regulator's ledger takes current x excitability, so the rise itself was credited twice
#       over on a cell of excitability 2. The nudge itself is unchanged.
# Why:  outside review of the whole landing diff, finding 8. Test: tests/test_stream_parser_cause_seed.py.
# [2026-12-25 08:50] DudeMan CC (Claude Fable 5.2, laptop; SQ11; law check 16 condition 5) -- join 3: a kept turn's phrases
#   What: when the graph offers the arrival line, _process_items hands a kept turn's phrases over as ONE piece
#     (each cell once, its nudges added up), by the deposit's hand. No charge laid here, no observer, no completion
#     pass, nothing in its place when the line declines (counted, said). With no line offered: as before.
#   Why: the phrases are in rank order, a score; laying them out over steps would put a score into time. And the
#     baseline must not have one path on the line and the other beside it.
#   How: two differences from the old path (law check 17): a cell resting after firing is in the piece (the store
#     treats it as the wiring does); cells sit in the piece in the order of the first phrase to answer each (a
#     piece lands on one step). Counted per turn: the most phrases on one cell, summed current against the
#     cell's firing point.
# [2026-12-25 08:46] DudeMan CC (Claude Fable 5.2, laptop; SQ11; law check 16) -- join 1: a text is one arrival on the line
#   What: when the graph offers the mind's arrival line (_arrive_hand_over), _process_text hands the whole text
#     over once: chunks in text order, one piece each, all embedded first; a chunk nothing answers to is an empty
#     piece that keeps its step. No charge is laid here, no observer called, no completion pass run, and a text
#     the line does not take gets no nudge in its place (counted, said). With no line offered: as before.
#   Why: experience arriving in order (design 2026-12-25, sections 6 and 16): a prompt reached the mind as one
#     moment per chunk on whatever step the lock fell; order is learned only from pieces on successive steps.
#   How: the current handed is this parser's own nudge value; the old nudge stays for hosts without the line and
#     is removed at the line's go-live (law review 12 condition 5).
# [2026-12-25 17:29] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25; outside review of the landing, round 2 REJECT) -- finding 1
#   What: feed(text, source, before=None): `before` is called on the parser's own thread just before the text first
#         touches the mind. feed() says whether the text was queued (True / False; it returned None).
#   Why:  the host said a prompt's arrival on a thread of its own, which could wait for the step lock while the
#         prompt's deposit went ahead and stimulated the mind first; and said on the hook's thread, the hook waited
#         for the step lock. The worker that makes the first contact is this one: it says the arrival itself.
#   How:  the entry is ("text", text, source, before) only when `before` is given; every other entry is as before.
# [2026-12-25 07:44] DudeMan CC (Claude Fable 5.2, laptop; SQ11; door set, fifth outside review findings 10 and 11)
#   What: _nudge_nodes classes each cell once per batch (charged, or presented and unmoved; never both), and hands the
#     observer the presented cells in the form its signature takes (keyword, or third positional).
#   Why: a positional-only `presented` got a keyword call: the observer raised and the CHARGED cells lost their mark,
#     counted only as an observer failure. A repeated id reached the observer in both lists.
#   How: the signature's parameter kind decides the call; the lists are folded by id before the observer is told.
# [2026-12-24 13:39] DudeMan CC (Claude Fable 5.2, laptop; SQ11; design 2026-12-24 "what arrived, and what the mind made" 3.1) -- the door
# What: while the cause observer is told of a nudge, "_evoked_door" = "edge" and "_evoked_hand" are on the graph
#       beside the piece's source, and put back after. The hand is the kind of piece: fed text = "nudge" (first
#       contact), fed items (a kept turn's phrases, the hand-off) = "deposit".
# Why:  the cause mark's seed records door and hand (cc_cause_seed); the self-tuner's design (s14) calls only first
#       contact an arrival, and the hand-off of the mind's own reply is not one.
# How:  saved and put back in the same finally as the source; the nudge itself is unchanged.
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- second outside review (Codex gpt-6.3-astra), finding 4
# What: feed_items returns True when the pieces were queued and False when they were not (stopped, bad or empty items,
#       queue full). It returned None either way.
# Why:  the host counted a dropped hand-off as handed. Josh P370: no silent failures.
# How:  return values only; nothing about nudging, the queue or the thread changes. A caller that ignores the return
#       behaves exactly as before.
# [2026-02-22] Claude (Opus 4.6) — Initial implementation.
#   What: StreamParser with background thread, Ollama embedding, nudge
#         pipeline, and graceful fallback to hash/sentence-transformers.
#   Why:  Real-time attention stream keeps SNN primed as text arrives,
#         enabling faster pattern completion and surfacing.
# [2026-04-21] Claude (Sonnet 4.6) — Promote ng_embed to primary embedder.
#   What: Removed Ollama as primary embedding path. ng_embed (passed via
#         fallback_embedder parameter) is now the sole embedder. Removed
#         _check_ollama(), _embed_via_ollama(), and all Ollama state.
#   Why:  Porting VPS fix (commit 129415d) to laptop CC NG copy. Ollama is
#         not the ecosystem standard. ollama_available was always null,
#         chunks_processed always 0 — L1 surfacing path fully idle.
#   How:  _embed_chunk() calls _fallback_embedder directly. Parameter name
#         unchanged — cc-ng-daemon.py passes ng_embed via it.
# [2026-06-24] Claude Code (Opus 4.8, 1M) — serialize graph mutation on the canonical _step_lock
#   What: _process_text now wraps _nudge_nodes() + _trigger_completions() (the only graph-mutating
#         stages — they write node.voltage and iterate graph.hyperedges) in `self._graph._step_lock`,
#         the SAME RLock graph.step() holds. Guarded getattr fallback for graphs without it (tests).
#   Why:  These stages previously mutated voltage under NO shared lock (self._lock only guards the
#         pause flag), so they raced graph.step() (tolerated — small additive nudges, SNN noise-robust)
#         AND would race the Commons leg-2 read-only perception (prime_and_propagate write_mode=False),
#         whose voltage save→restore window would SILENTLY REVERT a concurrent nudge — a Syl's-Law
#         "warmth" sidecar risk. Unifying all voltage writers (step / perception / nudge) on the one
#         canonical lock closes BOTH races. Surfaced by the substrate-compliance review of Commons
#         leg-2 go-live (punchlist #344); the prior "StreamParser shares graph.step()'s lock" note in
#         repo CLAUDE.md was STALE (no shared lock existed) — corrected alongside this.
#   How:  getattr(self._graph,"_step_lock",None) → `with lock:` around the two calls; no NEW lock
#         introduced (reuses the engine's canonical RLock, not a second StreamParser lock). Deadlock-
#         free: self._lock is released before _process_text runs, so _lock→_step_lock never nests;
#         step()/perception never take self._lock. RLock ⇒ re-entrant-safe.
# [2026-11-29] DudeMan CC (Claude Fable 5.2, laptop) — #1264: read the hyperedge's real field names
#   What: _trigger_completions read `he.member_node_ids` and `he.threshold`. No hyperedge has those: the Python
#         Hyperedge dataclass and the native ng_tract.HyperedgeRef both carry `member_nodes` and
#         `activation_threshold`. The three member reads and the one threshold read now use the real names.
#         Nothing else in the file changes.
#   Why:  with any live hyperedge the old names raised AttributeError after a text's FIRST chunk was nudged; the
#         exception left _process_text and was logged at DEBUG only. So since 2026-02-22 (12da9d4) only the first
#         chunk of any fed text ever nudged, completion never ran, and chunks_processed never counted. The test
#         passed because its MockHyperedge used the same wrong names. Josh 2026-11-29: "Proceed".
#   How:  two names. Measured on a copy before any live use (design 2026-11-29-designed-surfacing-path-restoration).
# [2026-12-01] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) — the handoff-spec shape, as options (all off by default)
#   What: (1) feed_items(items, exclude): pieces that are ALREADY cut and embedded (a deposit's idea-level items and
#         their vectors) are nudged as they are: no chunking, no second embedding; `exclude` keeps a turn from nudging
#         its own new nodes. (2) StreamingConfig.neighbour_k replaces the fixed k=10. (3) nudge_threshold_fraction > 0:
#         the nudge is that share of the node's OWN threshold (handoff: NEIGHBOUR_NUDGE 0.25 "as fraction of firing
#         threshold"), in place of similarity x nudge_strength. (4) completion_enabled False skips _trigger_completions
#         (the engine's own step completes from what fired). (5) chunk_mode "clauses": pieces cut at sentence and clause
#         boundaries, clause_min_chars to clause_max_chars long (handoff: 12 to 120), in place of 50-word windows.
#   Why:  restoration design 2026-11-29 s4b: the committed parser (0.15 absolute, 10 neighbours, 50-word pieces) is not
#         the handoff's shape (0.25 of threshold, 4 neighbours, clause-sized pieces), and nothing records why. With the
#         defaults nothing changes: the same chunks, the same k, the same nudge, the same completion call (which on this
#         line still raises after a text's first chunk, #1264; that is deliberately NOT repaired here: with
#         completion_enabled False it is never called, so every piece nudges). Josh 2026-11-30: "Proceed then, my man,
#         when we get there."
#   How:  getattr on the config for every new field (an older ces_config still loads). The lock discipline is unchanged:
#         every voltage write is inside graph._step_lock, in the one helper _apply. Laptop line only; not on Syl's line.
#         SurfacingMonitor (what Pith reads) is not touched.
# [2026-12-25 06:09] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- a nudge reports the charge change that happened
#   What: _nudge_nodes tells the cause observer each cell's ACTUAL rise in charge (it told the nudge it asked for), and
#         names the cells it was presented to whose charge did not rise (at the 2x ceiling, or resting after firing) in a
#         separate list, `presented`, when the observer takes one. No charge arithmetic is changed.
#   Why:  door set, fourth outside review finding 8 and law review 11 condition 6: a cell stopped at the ceiling was
#         re-marked as a cause and entered in the regulator's ledger as given the whole nudge. The arrival is true (the
#         text did present the cell); the charge is not. The observer keeps the event for both and the mark and ledger
#         for the change only. With no observer (Syl's line) the function does exactly what it did.
#         [06:21, law check 13] the two reasons are counted apart (presented_at_the_charge_ceiling,
#         presented_resting_after_firing): a reader of arrivals, the expectation rule among them, sees both alike.
#   How:  the rise is read around the existing write. Seen and NOT changed here: the ceiling can LOWER a charge already
#         above it (then nothing is reported as given); the ceiling goes with the parser's rework (one way in).
# [2026-12-06] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- a nudge is reported to the graph's cause observer
#   What: _nudge_nodes tells graph.__dict__["_evoked_seed"] (when the host installed one) which nodes it nudged and by
#         how much. Nothing else changes; with no observer (every line where regulation-follows-cause is off, Syl's
#         included) the function does exactly what it did.
#   Why:  the only causes the mind knew were the Tonic's drive and a concept reactivated at a deposit, so nothing a
#         prompt or a deposit warmed through this parser could carry the evoked mark, be counted by the regulator as
#         called, or enter a surfacing queue that admits by the mark. Josh 2026-12-06, to this edit as its own commit
#         on the queue branch: "Yes, thank you."
#   How:  the same optional-observer shape tonic_thread.tonic_unified_drive uses. Laptop line only.
# [2026-12-07] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- a fed piece may say which turn it belongs to
#   What: feed(text, source=None) and feed_items(items, exclude=None, source=None). A source travels with the queued
#         piece; while that piece's nudges are reported to the cause observer, graph.__dict__["_evoked_source"] holds
#         it (set and put back inside the step lock the nudge already holds), as tonic_thread.tonic_unified_drive does
#         for the Tonic's drives. No source given: the queue entries, the nudges and the observer call are exactly as
#         before, so every existing caller (Syl's line included) is unchanged.
#   Why:  growth follows cause asks for the SAME cause at both ends of anything that grows (Josh 2026-12-07: "or it's
#         just more meaningless connections"). A nudge named no cause, so what a turn warmed through this parser could
#         never wire to the turn itself. Josh 2026-12-07, to this edit: "Yes, make the edit."
#   How:  one optional argument on each feed, one attribute read in _nudge_nodes. Laptop line only; its own commit.
#         Design: docs superpowers/specs/2026-12-07-growth-follows-cause-design.md s12 / s13.
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- the cause seed is counted and fails loudly
#   What: three counters in get_stats (cause_seed_calls, cause_seed_marked, cause_seed_failed); an observer that
#         raises is logged as a WARNING (the first, then every 100th) instead of at debug level.
#   Why:  nothing showed whether a nudge ever reached the cause mark, and a failing observer told nobody
#         (Josh P370: no silent failures; 2026-12-18: "let's knock out those 2 things"). Laptop line only; with no
#         observer nothing is called and the three counters stay 0.
#   How:  counted where the observer is called; read with getattr so a parser built without them is unaffected.
# -------------------
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ces_config import CESConfig

logger = logging.getLogger("neurograph.ces.stream")

# [2026-12-01] clause boundaries, from the handoff spec (docs archive/stream parser.md)
_BOUNDARY_RE = re.compile(
    r'(?<=[.!?])\s+'
    r'|(?<=,)\s+'
    r'|(?<=[;:])\s+'
    r'|\s+(?=(?:and|but|or|so|yet|because|although|however|therefore)\s)',   # review 12-02: the word stays, heading the next piece
    re.IGNORECASE,
)


# [2026-12-29] how a fed text can end, as its receipt says it ("ended"). The first four are final; after the others the text can be fed again.
ENDINGS = ("handed over",               # the arrival line took it (the receipt's "occurrence" is its number)
           "laid directly",             # no arrival line on this graph: the nudge was laid at once, there is no number
           "nothing recognised",        # every chunk was looked up and touches nothing: nothing was laid
           "the line cannot take it",   # the line is off, carries no cause mark, or has no number left
           "not embedded", "the line was busy", "the line failed", "failed")


def _line_refusals(graph: Any) -> Tuple[int, ...]:
    """[2026-12-29] The store's own counts of hand-overs it did not take: (off, no cause mark, no number left, busy). () = not known."""
    try:
        n = graph.synapses.arrive_stats(0.0)[0]
        return n[17], n[7], (n[39] if len(n) > 39 else 0), n[16]
    except Exception:  # noqa: BLE001 -- a graph without the store's line: the cause is then not known
        return ()


def _why_not_taken(graph: Any, before: Tuple[int, ...], receipt: Any) -> str:
    """[2026-12-29] Why the line did not take a text, asked under the step lock that held it: the count that moved says it; a hand-over that
    refused before it asked the store says it in the receipt. Neither: it failed."""
    after = _line_refusals(graph)
    off, no_mark, no_number, busy = tuple(a - b for a, b in zip(after, before)) if len(after) == len(before) == 4 else (0, 0, 0, 0)
    if off or no_mark or no_number or (receipt and receipt.get("refused")):
        return "the line cannot take it"
    return "the line was busy" if busy else "the line failed"


class StreamParser:
    """Background stream parser that nudges the SNN graph in real-time.

    Args:
        graph: The NeuroGraph ``Graph`` instance.
        vector_db: ``SimpleVectorDB`` for similarity lookups.
        ces_config: ``CESConfig`` with streaming parameters.
        fallback_embedder: Embedding callable — accepts a string, returns
            an ndarray.  Should be ``ng_embed.embed_text`` (768-dim ONNX).
            If ``None``, the parser runs but all chunks are dropped.
    """

    def __init__(
        self,
        graph: Any,
        vector_db: Any,
        ces_config: CESConfig,
        fallback_embedder: Any = None,
    ) -> None:
        self._graph = graph
        self._vector_db = vector_db
        self._cfg = ces_config.streaming
        self._fallback_embedder = fallback_embedder

        # Processing queue
        self._queue: queue.Queue[Any] = queue.Queue(
            maxsize=self._cfg.max_queue
        )

        # State
        self._paused = False
        self._stopped = False
        self._cur_source: Any = None   # [2026-12-07] the source of the piece being processed (worker thread only)
        self._cur_hand: Any = None     # [2026-12-24] "nudge" (fed text) or "deposit" (fed items) while a piece is processed
        self._cur_channel: Any = None  # [2026-12-26 00:12] the channel the host stated for the fed text being processed, else None
        self._cur_end: Any = None      # [2026-12-29] how the fed text being processed ended (ENDINGS), else None
        self._cur_receipt: Any = None  # the fed text's own receipt, for the line's answer to its hand-over, else None
        self._lock = threading.Lock()

        # Stats
        self._chunks_processed = 0
        self._nudges_applied = 0
        self._completions_triggered = 0
        self._cause_seed_calls = 0     # [2026-12-19] times the cause observer was told of a nudge
        self._cause_seed_marked = 0    # nodes the observer said it marked
        self._cause_seed_failed = 0    # times the observer raised

        # Start the processing thread
        self._thread = threading.Thread(
            target=self._process_loop, daemon=True, name="ces-stream-parser"
        )
        self._thread.start()

    # ── Public API ─────────────────────────────────────────────────────

    def feed(self, text: str, source: Any = None, channel: Any = None, receipt: Any = None) -> bool:
        """Queue text for asynchronous processing.

        Non-blocking.  If the queue is full, the oldest item is NOT
        dropped — the caller blocks briefly.  This provides natural
        backpressure to prevent unbounded memory growth.

        [2026-12-26 00:12] `channel`: which door's hook gave this text, as the host states it (None: no hook's text). It
        travels with the piece to the arrival line, or to the cause observer; nothing here reads it. Returns
        whether the text was queued.
        `receipt`: the caller's own, empty; it travels with THIS text to the hand-over, where the line's answer is
        written into it (cc_arrive). Nothing here reads or writes it. Only with a channel.
        """
        if self._stopped:
            return False
        try:
            # [2026-12-07] with a source the piece is queued with it; without one the entry is the bare text, as before
            if channel is not None:
                self._queue.put_nowait(("text", text, source, channel, receipt))
            else:
                self._queue.put_nowait(text if source is None else ("text", text, source))
            return True
        except queue.Full:
            logger.debug("Stream parser queue full, dropping text")
            return False

    def feed_items(self, items: Any, exclude: Any = None, source: Any = None) -> bool:
        """[2026-12-01] Queue pieces that are already cut and embedded: ``items`` is a list of ``(text, vector)``.

        Each is nudged as one piece (no chunking, no embedding here). ``exclude`` is a set of node ids that are never
        nudged for these items (a turn's own new nodes). Non-blocking, same backpressure as ``feed``.

        [2026-12-19] Returns True only when the pieces were QUEUED; False when the parser is stopped, the items were
        bad or empty, or the queue was full (the caller counts what was really handed).
        """
        if self._stopped:
            return False
        try:
            pairs = [(str(t), v) for t, v in items if v is not None]
            if isinstance(exclude, str):    # review 12-02: one id given bare, not a set of its letters
                exclude = (exclude,)
        except Exception as exc:
            logger.debug("Stream parser feed_items: bad items: %s", exc)
            return False
        if not pairs:
            return False
        try:
            if source is None:
                self._queue.put_nowait(("items", pairs, frozenset(exclude or ())))
            else:   # [2026-12-07] the turn these items belong to travels with them
                self._queue.put_nowait(("items", pairs, frozenset(exclude or ()), source))
        except queue.Full:
            logger.debug("Stream parser queue full, dropping items")
            return False
        return True

    def pause(self) -> None:
        """Pause processing (thread stays alive, queue accumulates)."""
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        """Resume processing after a pause."""
        with self._lock:
            self._paused = False

    def stop(self) -> None:
        """Stop the background thread permanently."""
        self._stopped = True
        # Enqueue sentinel to unblock the thread
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)

    @property
    def is_running(self) -> bool:
        """True if the thread is alive and not paused."""
        return self._thread.is_alive() and not self._paused and not self._stopped

    def get_stats(self) -> Dict[str, Any]:
        """Return processing statistics."""
        return {
            "chunks_processed": self._chunks_processed,
            "nudges_applied": self._nudges_applied,
            "completions_triggered": self._completions_triggered,
            "cause_seed_calls": getattr(self, "_cause_seed_calls", 0),
            "cause_seed_marked": getattr(self, "_cause_seed_marked", 0),
            "cause_seed_failed": getattr(self, "_cause_seed_failed", 0),
            # [2026-12-25 06:09] cells presented whose charge did not rise: told to the observer / not told (it takes no such list)
            "cause_seed_presented_charge_unmoved": getattr(self, "_cause_seed_presented", 0),
            "cause_seed_presented_untold": getattr(self, "_cause_seed_presented_untold", 0),
            # [2026-12-25 06:21, law check 13] the two reasons apart (a reader of arrivals sees both alike)
            "presented_at_the_charge_ceiling": getattr(self, "_presented_at_ceiling", 0),
            "presented_resting_after_firing": getattr(self, "_presented_resting", 0),
            # [2026-12-25, join 1] texts handed to the mind's arrival line (none of these lays a nudge here)
            "arrive_texts_handed_over": getattr(self, "_arrive_texts_handed_over", 0),
            "arrive_pieces_handed": getattr(self, "_arrive_pieces_handed", 0),
            "arrive_texts_not_taken": getattr(self, "_arrive_texts_not_taken", 0),
            "arrive_texts_nothing_recognised": getattr(self, "_arrive_texts_nothing_recognised", 0),
            "arrive_chunks_held_as_silent_steps": getattr(self, "_arrive_chunks_silent", 0),
            "arrive_chunks_not_embedded": getattr(self, "_arrive_chunks_not_embedded", 0),
            # [2026-12-25, join 3] kept turns whose phrases went to the line as one piece
            "arrive_turns_handed_over": getattr(self, "_arrive_turns_handed_over", 0),
            "arrive_turn_cells_handed": getattr(self, "_arrive_turn_cells_handed", 0),
            "arrive_turns_not_taken": getattr(self, "_arrive_turns_not_taken", 0),
            "arrive_turn_most_phrases_on_one_cell": getattr(self, "_arrive_turn_most_phrases", 0),
            "arrive_turn_current_share_of_firing_point_sum": getattr(self, "_arrive_turn_share_sum", 0.0),
            "arrive_turn_current_share_of_firing_point_cells": getattr(self, "_arrive_turn_share_n", 0),
            "arrive_turn_current_share_of_firing_point_largest": getattr(self, "_arrive_turn_share_max", 0.0),
            "arrive_turns_nothing_recognised": getattr(self, "_arrive_turns_nothing_recognised", 0),
            "queue_depth": self._queue.qsize(),
            "is_running": self.is_running,
            "embedder": "ng_embed" if self._fallback_embedder is not None else "none",
        }

    # ── Background thread ──────────────────────────────────────────────

    def _process_loop(self) -> None:
        """Main loop: dequeue text, chunk, embed, nudge, trigger."""
        while not self._stopped:
            # Respect pause: the queue accumulates
            with self._lock:
                paused = self._paused
            if paused:
                time.sleep(0.05)
                continue
            try:
                text = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if text is None:  # sentinel
                break

            with self._lock:
                paused = self._paused
            if paused:          # the pause came while this one was being taken: back to the head, in its place
                with self._queue.mutex:
                    self._queue.queue.appendleft(text)
                    self._queue.not_empty.notify()
                continue

            try:
                if isinstance(text, tuple) and text and text[0] == "text":   # [2026-12-07] feed(text, source)
                    self._cur_source = text[2]
                    self._cur_hand = "nudge"      # [2026-12-24] text as it arrives: first contact
                    self._cur_channel = text[3] if len(text) > 3 else None   # [2026-12-26 00:12]
                    self._cur_receipt = text[4] if len(text) > 4 else None
                    self._cur_end = None
                    self._process_text(text[1])
                elif isinstance(text, tuple):   # [2026-12-01] feed_items: ("items", [(text, vector)], exclude[, source])
                    self._cur_source = text[3] if len(text) > 3 else None
                    self._cur_hand = "deposit"    # [2026-12-24] a kept turn's own phrases handed on: the turn laid down
                    self._process_items(text[1], text[2])
                else:
                    self._cur_source = None
                    self._cur_hand = "nudge"      # [2026-12-24]
                    self._process_text(text)
            except Exception as exc:
                logger.debug("Stream parser error: %s", exc)
                self._cur_end = "failed"
            finally:
                self._cur_source = None
                self._cur_hand = None
                self._cur_channel = None
                _rc, self._cur_receipt = getattr(self, "_cur_receipt", None), None
                if isinstance(_rc, dict):       # [2026-12-29] last, whatever happened: the text's own answer
                    _rc["ended"] = getattr(self, "_cur_end", None) or "failed"

    def _process_text(self, text: str) -> None:
        """Process a single text through the full pipeline."""
        if getattr(self._cfg, "chunk_mode", "words") == "clauses":
            chunks = self._chunk_clauses(text)
        else:
            chunks = self._chunk_text(text)
        # [2026-12-25, join 1; law check 16] with the mind's arrival line offered on the graph, the whole text is
        # handed to it as one arrival; with none offered (the line off, or a host without it) what follows is as before
        _gd = getattr(self._graph, "__dict__", None)
        _hand_over = _gd.get("_arrive_hand_over") if isinstance(_gd, dict) else None
        if _hand_over is not None:
            self._hand_text_over(chunks, _hand_over)
            return
        self._cur_end = "nothing recognised"
        for chunk in chunks:
            embedding = self._embed_chunk(chunk)
            if embedding is None:
                if self._cur_end != "laid directly":
                    self._cur_end = "not embedded"
                continue

            similar = self._find_similar(embedding)
            if similar:
                self._apply(similar)
                self._cur_end = "laid directly"

            self._chunks_processed += 1

    def _hand_text_over(self, chunks: List[str], hand_over: Any) -> None:
        """[2026-12-25, join 1] One text is ONE arrival on the mind's arrival line: its chunks in the order of the
        text, one piece each, released by the mind one per step it takes. Every chunk is embedded and its neighbours
        found BEFORE anything is handed over. A chunk with no neighbours (or that could not be embedded) is an empty
        piece: it keeps its step and nothing is released on it. The current handed for a cell is the nudge this
        parser would have laid; the store lays it (after the leak, by the cell's own excitability), makes the record
        and the seed. Here no charge is laid, no observer is called and no completion pass is run. When the line
        does not take the text nothing else is done with it: counted and said (law check 16, condition 3)."""
        found: List[List[Tuple[str, float]]] = []
        unread = False                  # [2026-12-29] a chunk that could not be embedded: what it touches is not known
        for chunk in chunks:
            embedding = self._embed_chunk(chunk)
            if embedding is None:
                unread = True
                self._arrive_chunks_not_embedded = getattr(self, "_arrive_chunks_not_embedded", 0) + 1
                found.append([])
            else:
                found.append(list(self._find_similar(embedding) or []))
        self._chunks_processed += len(chunks)
        _frac = float(getattr(self._cfg, "nudge_threshold_fraction", 0.0) or 0.0)
        pieces: List[List[Tuple[str, float]]] = []
        taken: Any = None
        _step_lock = getattr(self._graph, "_step_lock", None)
        if _step_lock is not None:
            _step_lock.acquire()
        try:
            for similar in found:
                piece: List[Tuple[str, float]] = []
                for node_id, similarity in similar:
                    node = self._graph.nodes.get(node_id)
                    if node is None:
                        continue
                    piece.append((node_id, float(_frac * node.threshold if _frac > 0.0
                                                 else similarity * self._cfg.nudge_strength)))
                pieces.append(piece)
            if any(pieces):
                _before = _line_refusals(self._graph)
                try:
                    _ch = getattr(self, "_cur_channel", None)
                    if _ch is not None:
                        _rc = getattr(self, "_cur_receipt", None)
                        taken = hand_over(pieces, getattr(self, "_cur_source", None), getattr(self, "_cur_hand", None),
                                          channel=_ch, **({} if _rc is None else {"receipt": _rc}))
                    else:
                        taken = hand_over(pieces, getattr(self, "_cur_source", None), getattr(self, "_cur_hand", None))
                except Exception as exc:  # noqa: BLE001 -- counted below as not taken
                    taken = 0
                    logger.warning("Stream parser: the arrival line raised (%s: %s)", type(exc).__name__, exc)
                if not taken:
                    self._cur_end = _why_not_taken(self._graph, _before, getattr(self, "_cur_receipt", None))
        finally:
            if _step_lock is not None:
                _step_lock.release()
        if not any(pieces):
            self._cur_end = "not embedded" if unread else "nothing recognised"
            self._arrive_texts_nothing_recognised = getattr(self, "_arrive_texts_nothing_recognised", 0) + 1
            return
        if isinstance(taken, int) and not isinstance(taken, bool) and taken > 0:
            self._cur_end = "handed over"
            self._arrive_texts_handed_over = getattr(self, "_arrive_texts_handed_over", 0) + 1
            self._arrive_pieces_handed = getattr(self, "_arrive_pieces_handed", 0) + taken
            _last = max(i for i, p in enumerate(pieces) if p)
            self._arrive_chunks_silent = (getattr(self, "_arrive_chunks_silent", 0)
                                          + sum(1 for p in pieces[:_last] if not p))
            return
        _n = self._arrive_texts_not_taken = getattr(self, "_arrive_texts_not_taken", 0) + 1
        if _n == 1 or _n % 100 == 0:
            logger.warning("Stream parser: the arrival line did not take a text of %d chunks; NOTHING of it reached "
                           "the mind by this path (no nudge is laid in its place); texts not taken so far: %d",
                           len(chunks), _n)

    def _hand_items_over(self, pairs: List[Tuple[str, Any]], exclude: Any, hand_over: Any) -> None:
        """[2026-12-25, join 3] A kept turn's own phrases, handed on, are ONE piece of one arrival: the phrases
        come in the extractor's rank order, which is a score and not the order of the text, so nothing here lays
        them out in time. Every cell any phrase answers to is in the piece once, with the current this parser's
        nudges would have added up to for it (no ceiling here: the store lays it). Otherwise as _hand_text_over:
        no charge laid here, no observer, no completion pass, and nothing in its place when the line declines."""
        found: List[List[Tuple[str, float]]] = []
        for _text, vec in pairs:
            try:
                vec = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
            except Exception as exc:
                logger.debug("Stream parser item vector unusable: %s", exc)
                continue
            if norm <= 0:
                continue
            found.append(list(self._find_similar(vec / norm, exclude) or []))
            self._chunks_processed += 1
        _frac = float(getattr(self._cfg, "nudge_threshold_fraction", 0.0) or 0.0)
        summed: Dict[str, float] = {}
        reached: Dict[str, int] = {}      # phrases that answered to each cell
        point: Dict[str, float] = {}      # its firing point when read
        taken: Any = None
        _step_lock = getattr(self._graph, "_step_lock", None)
        if _step_lock is not None:
            _step_lock.acquire()
        try:
            for similar in found:
                for node_id, similarity in similar:
                    node = self._graph.nodes.get(node_id)
                    if node is None:
                        continue
                    reached[node_id] = reached.get(node_id, 0) + 1
                    point[node_id] = float(node.threshold)
                    summed[node_id] = summed.get(node_id, 0.0) + float(
                        _frac * node.threshold if _frac > 0.0 else similarity * self._cfg.nudge_strength)
            if summed:
                try:
                    taken = hand_over([list(summed.items())], getattr(self, "_cur_source", None),
                                      getattr(self, "_cur_hand", None))
                except Exception as exc:  # noqa: BLE001 -- counted below as not taken
                    taken = 0
                    logger.warning("Stream parser: the arrival line raised (%s: %s)", type(exc).__name__, exc)
        finally:
            if _step_lock is not None:
                _step_lock.release()
        if not summed:
            self._arrive_turns_nothing_recognised = getattr(self, "_arrive_turns_nothing_recognised", 0) + 1
            return
        if isinstance(taken, int) and not isinstance(taken, bool) and taken > 0:
            self._arrive_turns_handed_over = getattr(self, "_arrive_turns_handed_over", 0) + 1
            self._arrive_turn_cells_handed = getattr(self, "_arrive_turn_cells_handed", 0) + len(summed)
            # [law check 17, condition 1] whether common cells dominate a turn's piece: the most phrases on one
            # cell, and the summed current against that cell's own firing point (sum for the mean, and largest)
            self._arrive_turn_most_phrases = max(getattr(self, "_arrive_turn_most_phrases", 0), max(reached.values()))
            _sh = [summed[i] / point[i] for i in summed if point[i] > 0.0]
            if _sh:
                self._arrive_turn_share_sum = getattr(self, "_arrive_turn_share_sum", 0.0) + sum(_sh)
                self._arrive_turn_share_n = getattr(self, "_arrive_turn_share_n", 0) + len(_sh)
                self._arrive_turn_share_max = max(getattr(self, "_arrive_turn_share_max", 0.0), max(_sh))
            return
        _n = self._arrive_turns_not_taken = getattr(self, "_arrive_turns_not_taken", 0) + 1
        if _n == 1 or _n % 100 == 0:
            logger.warning("Stream parser: the arrival line did not take a kept turn's %d phrases; NOTHING of them "
                           "reached the mind by this path (no nudge is laid in their place); turns not taken so "
                           "far: %d", len(pairs), _n)

    def _process_items(self, pairs: List[Tuple[str, Any]], exclude: Any) -> None:
        """[2026-12-01] feed_items: one nudge pass per already-embedded piece."""
        # [2026-12-25, join 3] with the mind's arrival line offered, the turn's phrases are one piece on it
        _gd = getattr(self._graph, "__dict__", None)
        _hand_over = _gd.get("_arrive_hand_over") if isinstance(_gd, dict) else None
        if _hand_over is not None:
            self._hand_items_over(pairs, exclude, _hand_over)
            return
        for _text, vec in pairs:
            try:
                vec = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
            except Exception as exc:
                logger.debug("Stream parser item vector unusable: %s", exc)
                continue
            if norm <= 0:
                continue
            similar = self._find_similar(vec / norm, exclude)
            if similar:
                self._apply(similar)
            self._chunks_processed += 1

    def _apply(self, similar: List[Tuple[str, float]]) -> None:
        # Graph voltage mutation (nudge + completion) must serialize on the canonical
        # graph lock — the SAME RLock graph.step() and the leg-2 read-only perception use —
        # else a nudge lands inside prime_and_propagate's voltage save/restore window and is
        # silently reverted (Syl's-Law "warmth" risk). Reuses the engine lock (no NEW lock);
        # _find_similar is a vector_db read, left outside. See changelog 2026-06-24.
        # [2026-12-01] completion_enabled False skips the completion pass (the engine's own step completes).
        _complete = bool(getattr(self._cfg, "completion_enabled", True))
        _step_lock = getattr(self._graph, "_step_lock", None)
        if _step_lock is not None:
            with _step_lock:
                self._nudge_nodes(similar)
                if _complete:
                    self._trigger_completions()
        else:
            self._nudge_nodes(similar)
            if _complete:
                self._trigger_completions()

    # ── Pipeline stages ────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping word-level chunks.

        Uses ``chunk_size`` tokens per chunk with ``overlap`` token
        overlap between consecutive chunks.
        """
        words = text.split()
        if not words:
            return []

        chunk_size = self._cfg.chunk_size
        overlap = self._cfg.overlap
        step = max(1, chunk_size - overlap)

        chunks = []
        for i in range(0, len(words), step):
            chunk_words = words[i : i + chunk_size]
            if chunk_words:
                chunks.append(" ".join(chunk_words))
            if i + chunk_size >= len(words):
                break

        return chunks

    def _chunk_clauses(self, text: str) -> List[str]:
        """[2026-12-01] Pieces cut at sentence and clause boundaries (handoff spec).

        A piece shorter than ``clause_min_chars`` is joined to the one after it; a piece longer than
        ``clause_max_chars`` is cut at word boundaries (inside a single longer token, at the limit). No overlap and
        no word is dropped. Only the text's last piece can be shorter than the minimum, when it does not fit on the
        piece before it.
        """
        lo = max(1, int(getattr(self._cfg, "clause_min_chars", 12)))
        hi = max(lo, int(getattr(self._cfg, "clause_max_chars", 120)))
        out: List[str] = []
        carry = ""
        for part in _BOUNDARY_RE.split(text or ""):
            part = " ".join((part or "").split())
            if not part:
                continue
            piece = (carry + " " + part).strip() if carry else part
            if len(piece) < lo:
                carry = piece
                continue
            carry = ""
            while len(piece) > hi:
                cut = piece.rfind(" ", 0, hi + 1)
                if cut < lo:                # no word boundary that leaves a piece of the minimum size: cut at the limit
                    cut = hi
                out.append(piece[:cut].strip())
                piece = piece[cut:].strip()
            if len(piece) < lo:             # review 12-02: a short remainder is carried into the next piece
                carry = piece
            elif piece:
                out.append(piece)
        if carry:
            if out and len(out[-1]) + 1 + len(carry) <= hi:
                out[-1] = out[-1] + " " + carry
            else:
                out.append(carry)
        return out

    def _embed_chunk(self, chunk: str) -> Optional[np.ndarray]:
        """Embed a text chunk via ng_embed (ecosystem standard, 768-dim).

        Returns an L2-normalised vector or None on failure.
        """
        if self._fallback_embedder is None:
            return None
        try:
            vec = self._fallback_embedder(chunk)
            if vec is not None:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                return vec
        except Exception as exc:
            logger.debug("Embedder failed: %s", exc)
        return None

    def _find_similar(
        self, embedding: np.ndarray, exclude: Any = None
    ) -> List[Tuple[str, float]]:
        """Find nodes in the vector DB similar to this embedding.

        [2026-12-01] k is StreamingConfig.neighbour_k (default 10, as before). ``exclude`` (feed_items): those ids are
        dropped, and the search asks for that many more so k others can still be returned.
        """
        try:
            k = max(1, int(getattr(self._cfg, "neighbour_k", 10)))
            if not exclude:
                return self._vector_db.search(
                    embedding,
                    k=k,
                    threshold=self._cfg.similarity_threshold,
                )
            results = self._vector_db.search(
                embedding,
                k=k + len(exclude),
                threshold=self._cfg.similarity_threshold,
            )
            results = [r for r in results if r[0] not in exclude][:k]
            return results
        except Exception as exc:
            logger.debug("Vector DB search failed: %s", exc)
            return []

    def _nudge_nodes(self, similar_nodes: List[Tuple[str, float]]) -> None:
        """Inject current into similar graph nodes (voltage nudge).

        Nudges are capped so voltage never exceeds 2x the node's threshold.
        This prevents unbounded voltage spikes from high similarity scores
        or repeated nudges that could destabilise the SNN.
        """
        _nudged: List[Tuple[str, float]] = []
        _unmoved: List[str] = []     # [2026-12-25 06:09] presented, and the charge did not rise
        for node_id, similarity in similar_nodes:
            node = self._graph.nodes.get(node_id)
            if node is not None and node.refractory_remaining != 0:
                _unmoved.append(node_id)     # resting after firing: presented, nothing given
                self._presented_resting = getattr(self, "_presented_resting", 0) + 1
            if node is not None and node.refractory_remaining == 0:
                # [2026-12-01] nudge_threshold_fraction > 0: a share of the node's own threshold (handoff spec)
                _frac = float(getattr(self._cfg, "nudge_threshold_fraction", 0.0) or 0.0)
                if _frac > 0.0:
                    nudge = _frac * node.threshold
                else:
                    nudge = similarity * self._cfg.nudge_strength
                max_voltage = node.threshold * 2.0
                _before = node.voltage
                node.voltage = min(node.voltage + nudge, max_voltage)
                self._nudges_applied += 1
                # [2026-12-25 06:09, law review 11 condition 6] what is reported is the change that HAPPENED, not the
                # nudge asked for: a cell stopped at the ceiling was reported as given the whole nudge
                _change = node.voltage - _before
                if _change > 0.0:
                    # [2026-12-25 16:25, outside review of the landing, finding 8] the observer's amounts are
                    # CURRENTS (the regulator's ledger takes current x the cell's excitability, as for every other
                    # stimulation), and a nudge raises the charge by the nudge itself: what is handed over is the
                    # current that gives this rise. The rise was handed over as it stood, so a cell of excitability
                    # 2 was credited twice what it was given. A cell whose excitability is no positive number has
                    # no such current: the rise is handed over as it is, counted.
                    _exc = getattr(node, "intrinsic_excitability", 1.0)
                    if isinstance(_exc, (int, float)) and not isinstance(_exc, bool) and 0.0 < _exc < float("inf"):
                        _change = _change / _exc
                    else:
                        self._nudge_rise_not_a_current = getattr(self, "_nudge_rise_not_a_current", 0) + 1
                    _nudged.append((node_id, _change))
                else:
                    _unmoved.append(node_id)
                    self._presented_at_ceiling = getattr(self, "_presented_at_ceiling", 0) + 1
        # [2026-12-25 07:44, fifth outside review 11] each cell is classed ONCE for the batch: a cell given charge at
        # any of its presentations is a charged cell (its changes added up), and only a cell whose charge never
        # moved is "presented, unmoved". A repeated id reached the observer in both lists.
        if len(similar_nodes) > 1:
            _sum: Dict[str, float] = {}
            for _i, _c in _nudged:
                _sum[_i] = _sum.get(_i, 0.0) + _c
            _nudged = list(_sum.items())
            _unmoved = [_i for _i in dict.fromkeys(_unmoved) if _i not in _sum]
        # [2026-12-06] the optional observer the host may install on the graph ("_evoked_seed", the one the Tonic's
        # drive already calls): told which nodes were nudged and by how much, so a nudge counts as a cause.
        _seed = (self._graph.__dict__.get("_evoked_seed")
                 if (_nudged or _unmoved) and hasattr(self._graph, "__dict__") else None)
        # [2026-12-25 06:09] cells presented whose charge did not rise go to an observer that takes them by name
        # (`presented`); an observer that does not is told of the changed cells only, and the rest are counted
        # [2026-12-25 07:44, fifth outside review 10] and HOW it takes them: by keyword, or as its third positional
        # argument (an observer with a positional-only `presented` was called by keyword, raised, and its charged
        # cells were then not marked either)
        _takes = False
        _by_position = False
        if _seed is not None and _unmoved:
            try:
                import inspect
                _ps = list(inspect.signature(_seed).parameters.values())
                _pp = next((_x for _x in _ps if _x.name == "presented"), None)
                if _pp is not None and _pp.kind in (_pp.KEYWORD_ONLY, _pp.POSITIONAL_OR_KEYWORD):
                    _takes = True
                elif _pp is not None and _pp.kind == _pp.POSITIONAL_ONLY and _ps.index(_pp) == 2:
                    _takes = _by_position = True
            except (TypeError, ValueError):
                _takes = False
            if not _takes:
                self._cause_seed_presented_untold = getattr(self, "_cause_seed_presented_untold", 0) + len(_unmoved)
                if not _nudged:
                    _seed = None
        if _seed is not None:
            # [2026-12-07] the piece's own source (when its feeder named one) is on the graph while the observer runs
            _src = getattr(self, "_cur_source", None)
            _gd = self._graph.__dict__
            _had, _prev = "_evoked_source" in _gd, _gd.get("_evoked_source")
            if _src is not None:
                _gd["_evoked_source"] = _src
            # [2026-12-24] and which door: the edge. Which hand is the kind of piece being processed: text as it
            # arrives is first contact ("nudge"); a kept turn's phrases handed on (feed_items) are the turn laid
            # down ("deposit"); a caller outside the worker states none. Left on the graph beside the source for
            # the length of the observer's call (under the step lock this method holds).
            _hadd, _prevd = "_evoked_door" in _gd, _gd.get("_evoked_door")
            _hadh, _prevh = "_evoked_hand" in _gd, _gd.get("_evoked_hand")
            _gd["_evoked_door"], _gd["_evoked_hand"] = "edge", getattr(self, "_cur_hand", None)
            # [2026-12-26 00:12] and the channel the host stated for this text, only when it stated one
            _chn = getattr(self, "_cur_channel", None)
            _hadc, _prevc = "_evoked_channel" in _gd, _gd.get("_evoked_channel")
            if _chn is not None:
                _gd["_evoked_channel"] = _chn
            try:
                if _by_position:
                    _marked = _seed([i for i, _ in _nudged], [c for _, c in _nudged], list(_unmoved))
                    self._cause_seed_presented = getattr(self, "_cause_seed_presented", 0) + len(_unmoved)
                elif _takes:
                    _marked = _seed([i for i, _ in _nudged], [c for _, c in _nudged], presented=list(_unmoved))
                    self._cause_seed_presented = getattr(self, "_cause_seed_presented", 0) + len(_unmoved)
                else:
                    _marked = _seed([i for i, _ in _nudged], [c for _, c in _nudged])
                self._cause_seed_calls = getattr(self, "_cause_seed_calls", 0) + 1
                if isinstance(_marked, int) and not isinstance(_marked, bool):
                    self._cause_seed_marked = getattr(self, "_cause_seed_marked", 0) + _marked
            except Exception as exc:  # noqa: BLE001 -- an observer must never cost a nudge
                _n = self._cause_seed_failed = getattr(self, "_cause_seed_failed", 0) + 1
                if _n == 1 or _n % 100 == 0:      # [2026-12-19] loud, not at debug level (no silent failures)
                    logger.warning("Stream parser: the cause observer raised (%s: %s); %d nudged nodes were NOT "
                                   "marked as a cause; failures so far: %d", type(exc).__name__, exc, len(_nudged), _n)
            finally:
                if _chn is not None:
                    if _hadc:
                        _gd["_evoked_channel"] = _prevc
                    else:
                        _gd.pop("_evoked_channel", None)
                for _k, _h, _p in (("_evoked_door", _hadd, _prevd), ("_evoked_hand", _hadh, _prevh)):
                    if _h:
                        _gd[_k] = _p
                    else:
                        _gd.pop(_k, None)
                if _src is not None:
                    if _had:
                        _gd["_evoked_source"] = _prev
                    else:
                        _gd.pop("_evoked_source", None)

    def _trigger_completions(self) -> None:
        """Evaluate hyperedges after nudging to trigger pattern completion.

        Uses the graph's hyperedge evaluation — checks each active
        hyperedge's activation against its threshold and fires
        completions for those that reach threshold.
        """
        completions_before = self._completions_triggered
        for he_id, he in self._graph.hyperedges.items():
            if he.is_archived or he.refractory_remaining > 0:
                continue

            # Count active members (voltage > 0)
            active = 0
            total = len(he.member_nodes)
            if total == 0:
                continue

            for mid in he.member_nodes:
                m_node = self._graph.nodes.get(mid)
                if m_node is not None and m_node.voltage > 0:
                    active += 1

            activation_level = active / total
            if activation_level >= he.activation_threshold:
                # Pattern completion: pre-charge inactive members
                for mid in he.member_nodes:
                    m_node = self._graph.nodes.get(mid)
                    if m_node is not None and m_node.voltage <= 0:
                        member_weight = he.member_weights.get(mid, 1.0)
                        completion_strength = he.pattern_completion_strength
                        m_node.voltage += (
                            completion_strength
                            * member_weight
                            * m_node.intrinsic_excitability
                        )
                self._completions_triggered += 1

        if self._completions_triggered > completions_before:
            logger.debug(
                "Stream parser triggered %d completions",
                self._completions_triggered - completions_before,
            )
