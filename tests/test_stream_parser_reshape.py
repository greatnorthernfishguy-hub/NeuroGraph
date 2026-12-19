"""
StreamParser handoff-spec options (2026-12-01): defaults unchanged; each option does what it says.

# ---- Changelog ----
# [2026-12-01] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: tests for feed_items / neighbour_k / nudge_threshold_fraction / completion_enabled / chunk_mode "clauses".
# Why:  restoration design 2026-11-29 s4b; Josh 2026-11-30 "Proceed then, my man, when we get there."
# How:  a fake graph, vector store and embedder; the parser's pipeline functions are called directly (synchronous).
# -------------------
"""

import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ces_config import load_ces_config
from stream_parser import StreamParser


class _Node:
    def __init__(self, threshold=0.8):
        self.voltage = 0.0
        self.threshold = threshold
        self.refractory_remaining = 0
        self.intrinsic_excitability = 1.0


class _Graph:
    def __init__(self, ids, hyperedges=None):
        self.nodes = {i: _Node() for i in ids}
        self.hyperedges = hyperedges or {}
        self._step_lock = threading.RLock()


class _BrokenHE:
    """A hyperedge as the live line has it: no member_node_ids / threshold, so the old completion pass raises."""
    is_archived = False
    refractory_remaining = 0
    member_nodes = {"n0"}
    activation_threshold = 0.5


class _VDB:
    def __init__(self, ids):
        self.ids = list(ids)
        self.calls = []

    def search(self, embedding, k=5, threshold=0.7):
        self.calls.append((k, threshold))
        return [(i, 0.9 - 0.01 * n) for n, i in enumerate(self.ids)][:k]


def _parser(ids, hyperedges=None, **streaming):
    cfg = load_ces_config({"streaming": streaming})
    g = _Graph(ids, hyperedges)
    v = _VDB(ids)
    embeds = []

    def emb(text):
        embeds.append(text)
        return np.ones(4, dtype=np.float32)
    p = StreamParser(g, v, cfg, fallback_embedder=emb)
    p.stop()            # the background thread is not used: the pipeline is driven directly
    return p, g, v, embeds


IDS = ["n%d" % i for i in range(20)]


def test_defaults_are_todays_behaviour():
    p, g, v, embeds = _parser(IDS)
    p._process_text("one two three")
    assert v.calls == [(10, 0.6)]
    nudged = [i for i in IDS if g.nodes[i].voltage > 0]
    assert nudged == IDS[:10]
    assert abs(g.nodes["n0"].voltage - 0.9 * 0.15) < 1e-9          # similarity x nudge_strength
    assert embeds == ["one two three"]
    assert p._chunks_processed == 1


def test_neighbour_k():
    p, g, v, _ = _parser(IDS, neighbour_k=4)
    p._process_text("one two three")
    assert v.calls == [(4, 0.6)]
    assert [i for i in IDS if g.nodes[i].voltage > 0] == IDS[:4]


def test_nudge_is_a_share_of_the_nodes_own_threshold():
    p, g, v, _ = _parser(IDS, nudge_threshold_fraction=0.25, neighbour_k=2)
    g.nodes["n0"].threshold = 0.6
    g.nodes["n1"].threshold = 1.2
    p._process_text("one two three")
    assert abs(g.nodes["n0"].voltage - 0.15) < 1e-9
    assert abs(g.nodes["n1"].voltage - 0.30) < 1e-9
    for _ in range(20):                     # repeated nudges reach, and stop at, the existing 2 x threshold cap
        p._process_text("x")
    assert abs(g.nodes["n0"].voltage - 1.2) < 1e-9
    assert abs(g.nodes["n1"].voltage - 2.4) < 1e-9


def test_completion_switch():
    words = " ".join("w%d" % i for i in range(120))               # three 50-word chunks
    p, g, v, _ = _parser(IDS, hyperedges={"h": _BrokenHE()})
    # [2026-12-06] all-on scratch branch: this half pinned the #1264 fault (the completion pass raising after chunk one).
    # With the #1264 repair merged in, a real hyperedge no longer raises and every chunk is nudged.
    p._process_text(words)
    assert len(v.calls) == 3 and p._chunks_processed == 3
    p, g, v, _ = _parser(IDS, hyperedges={"h": _BrokenHE()}, completion_enabled=False)
    p._process_text(words)
    assert len(v.calls) == 3 and p._chunks_processed == 3
    assert p._completions_triggered == 0


def test_clause_pieces():
    p, g, v, embeds = _parser(IDS, chunk_mode="clauses", completion_enabled=False)
    text = ("The save now takes four seconds, which is a third of what it was. Ok. "
            "The watch held for two cycles and nothing failed; the next step is the typed columns "
            "because the capture is still the slowest part of every save on the laptop and it holds the lock.")
    pieces = p._chunk_clauses(text)
    assert all(12 <= len(x) <= 120 for x in pieces)
    assert " ".join(pieces).split() == text.split()               # no word lost, conjunctions included
    assert pieces[0] == "The save now takes four seconds,"
    assert any(x.startswith("because ") for x in pieces) and any(x.startswith("and ") for x in pieces)
    assert p._chunk_clauses("") == [] and p._chunk_clauses("hi") == ["hi"]
    assert " ".join(p._chunk_clauses("cats and dogs and birds")).split() == "cats and dogs and birds".split()
    p._process_text(text)
    assert embeds == pieces


def test_clause_pieces_bounds_on_hard_inputs():
    p, g, v, _ = _parser(IDS, chunk_mode="clauses", clause_min_chars=12, clause_max_chars=20)
    for text in ("abcdefghij klmnopqrstuvwxyz", "x" * 250, "a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p",
                 "!!! ... ???", "word " * 60):
        pieces = p._chunk_clauses(text)
        assert all(len(x) <= 20 for x in pieces), (text[:20], pieces)
        assert all(len(x) >= 12 for x in pieces[:-1]), (text[:20], pieces)
        assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_feed_items_nudges_without_embedding_and_skips_the_turns_own_nodes():
    p, g, v, embeds = _parser(IDS, neighbour_k=4, nudge_threshold_fraction=0.25, completion_enabled=False)
    vec = np.array([3.0, 0.0, 0.0, 4.0])
    p._process_items([("an idea", vec), ("another", vec), ("zero", np.zeros(4))], frozenset({"n0", "n2"}))
    assert embeds == []
    assert v.calls == [(6, 0.6), (6, 0.6)]
    nudged = [i for i in IDS if g.nodes[i].voltage > 0]
    assert nudged == ["n1", "n3", "n4", "n5"]
    assert abs(g.nodes["n1"].voltage - 2 * 0.25 * 0.8) < 1e-9
    assert p._chunks_processed == 2


def test_feed_items_takes_one_bare_id_as_exclude():
    cfg = load_ces_config({"streaming": dict(neighbour_k=3, completion_enabled=False)})
    g = _Graph(IDS)
    p = StreamParser(g, _VDB(IDS), cfg, fallback_embedder=None)
    try:
        p.feed_items([("idea", np.ones(4))], exclude="n0")
        import time
        t0 = time.time()
        while p._chunks_processed < 1 and time.time() - t0 < 5:
            time.sleep(0.02)
    finally:
        p.stop()
    assert [i for i in IDS if g.nodes[i].voltage > 0] == ["n1", "n2", "n3"]


def test_feed_items_writes_voltage_only_under_the_step_lock():
    p, g, v, _ = _parser(IDS, neighbour_k=2, completion_enabled=False)
    held = []
    orig = p._nudge_nodes
    def spy(similar):
        held.append(g._step_lock._is_owned())
        return orig(similar)
    p._nudge_nodes = spy
    p._process_items([("idea", np.ones(4))], frozenset())
    assert held == [True]


def test_feed_items_goes_through_the_queue():
    cfg = load_ces_config({"streaming": dict(neighbour_k=3, completion_enabled=False)})
    g = _Graph(IDS)
    v = _VDB(IDS)
    p = StreamParser(g, v, cfg, fallback_embedder=None)
    try:
        p.feed_items([("idea", np.ones(4)), ("no vector", None)], exclude={"n1"})
        p.feed_items([])                                           # nothing queued
        import time
        t0 = time.time()
        while p._chunks_processed < 1 and time.time() - t0 < 5:
            time.sleep(0.02)
    finally:
        p.stop()
    assert p._chunks_processed == 1
    assert [i for i in IDS if g.nodes[i].voltage > 0] == ["n0", "n2", "n3"]


def test_feed_items_says_whether_the_pieces_were_queued():
    """[2026-12-19 second review] True only when queued; False when stopped, the items are empty or bad, or the queue
    is full (the host counted a dropped hand-off as handed)."""
    import queue
    import types
    from stream_parser import StreamParser
    p = types.SimpleNamespace(_stopped=False, _queue=queue.Queue(maxsize=1))
    assert StreamParser.feed_items(p, [("idea", [1.0])], source="t1") is True
    assert StreamParser.feed_items(p, [("idea", [1.0])]) is False            # the queue is full
    p._queue = queue.Queue(maxsize=5)
    assert StreamParser.feed_items(p, [("idea", None)]) is False             # nothing usable
    assert StreamParser.feed_items(p, [("only one value",)]) is False        # bad items
    assert StreamParser.feed_items(p, [("idea", [1.0])]) is True and p._queue.qsize() == 1
    p._stopped = True
    assert StreamParser.feed_items(p, [("idea", [1.0])]) is False
