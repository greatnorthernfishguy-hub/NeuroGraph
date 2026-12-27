# ---- Changelog ----
# [2026-12-26 17:40] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5 finding 3; the parent 12-26 17:31) -- a plain
#   feed(text) (Syl's call: no source, channel or receipt) queues and nudges exactly as before the receipt.
# [2026-12-25 08:39] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: join 1, the stream parser on the arrival line
# What: a text fed to the parser is ONE arrival on the mind's line when the graph offers it: chunks in text order,
#       one piece each, a chunk nothing answers to an empty piece in its place; the parser lays no charge, tells no
#       observer and runs no completion pass; a text the line does not take gets no nudge in its place; with no line
#       offered everything is as before. And on a real mind: the cells a text's chunks answer to are released one
#       step apart in the order of the text, under the text's cause, at the edge, by the nudge's hand.
# Why:  law check 16 (the form of join 1); docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md
#       section 16.
# How:  the unit cases use a stand-in graph and a recording hand-over; the last two use the real stores and step.
# -------------------
import logging
import os
import sys
import threading
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stream_parser import StreamParser  # noqa: E402


class _N:
    def __init__(self, thr=1.0, refr=0):
        self.voltage, self.threshold, self.refractory_remaining = 0.0, thr, refr


def _parser(nodes, by_chunk, hand_over=None, observer=None, frac=0.25, complete=False, words=None):
    """A parser object without its thread. A text is cut one chunk per word; word i embeds to a vector naming i."""
    g = types.SimpleNamespace(nodes=nodes)
    if hand_over is not None:
        g.__dict__["_arrive_hand_over"] = hand_over
    if observer is not None:
        g.__dict__["_evoked_seed"] = observer
    words = words if words is not None else {}
    cfg = types.SimpleNamespace(nudge_strength=0.5, nudge_threshold_fraction=frac, chunk_mode="words", chunk_size=1,
                                overlap=0, neighbour_k=10, similarity_threshold=0.0, completion_enabled=complete)

    def embed(chunk):
        if chunk == "UNEMBEDDABLE":
            return None
        i = words.setdefault(chunk, len(words) + 1)
        v = np.zeros(4, dtype=np.float32)
        v[0], v[1] = i / 100.0, 1.0            # not normalised away: _embed_chunk divides by the norm, so name it after
        return v
    p = types.SimpleNamespace(_graph=g, _cfg=cfg, _nudges_applied=0, _chunks_processed=0, _completions_triggered=0,
                              _cur_source="turn-1", _cur_hand="nudge", _fallback_embedder=embed,
                              _vector_db=None)
    # the stand-in search reads the chunk's number back from the normalised vector
    class _V:
        def search(self, e, k=10, threshold=0.0):
            i = int(round(float(e[0]) / float(e[1]) * 100))
            return list(by_chunk.get(i, []))[:k]
    p._vector_db = _V()
    for name in ("_chunk_text", "_chunk_clauses", "_embed_chunk", "_find_similar", "_apply", "_nudge_nodes",
                 "_hand_text_over", "_process_text"):
        if hasattr(StreamParser, name):
            setattr(p, name, types.MethodType(getattr(StreamParser, name), p))
    done = []
    p._trigger_completions = lambda: done.append(1)
    return p, g, done


def test_a_text_is_handed_over_once_as_pieces_in_the_order_of_the_text():
    got, seen = [], []
    nodes = {"a": _N(1.0), "b": _N(2.0), "c": _N(1.0)}
    p, g, done = _parser(nodes, {1: [("a", 0.9)], 2: [("b", 0.8), ("c", 0.7)], 3: [("c", 0.9), ("gone", 0.9)]},
                         hand_over=lambda pieces, source=None, hand=None: (got.append((pieces, source, hand)), 3)[1],
                         observer=lambda ids, currents=None, presented=None: seen.append(ids), complete=True)
    p._process_text("one two three")
    assert got == [([[("a", 0.25)], [("b", 0.5), ("c", 0.25)], [("c", 0.25)]], "turn-1", "nudge")]
    assert [n.voltage for n in nodes.values()] == [0.0, 0.0, 0.0]          # the parser laid no charge
    assert seen == [] and done == [] and p._nudges_applied == 0            # no observer, no completion pass
    assert (p._arrive_texts_handed_over, p._arrive_pieces_handed, p._chunks_processed) == (1, 3, 3)


def test_a_chunk_nothing_answers_to_keeps_its_place_as_an_empty_piece():
    got = []
    nodes = {"a": _N(), "c": _N()}
    # the chunk that cannot be embedded takes no word number: "four" is word 3, "five" word 4
    p, g, done = _parser(nodes, {1: [("a", 0.9)], 3: [("c", 0.9)]},
                         hand_over=lambda pieces, source=None, hand=None: (got.append(pieces), 2)[1])
    p._process_text("one two UNEMBEDDABLE four five")
    assert got == [[[("a", 0.25)], [], [], [("c", 0.25)], []]]
    assert (p._arrive_chunks_silent, p._arrive_chunks_not_embedded, p._arrive_pieces_handed) == (2, 1, 2)


def test_a_text_the_line_does_not_take_gets_no_nudge_in_its_place_and_it_is_said(caplog):
    nodes = {"a": _N()}
    seen = []
    p, g, done = _parser(nodes, {1: [("a", 0.9)]}, hand_over=lambda pieces, source=None, hand=None: 0,
                         observer=lambda ids, currents=None, presented=None: seen.append(ids))
    with caplog.at_level(logging.WARNING, logger="neurograph.ces.stream"):
        p._process_text("one")
        p._process_text("one")
    assert nodes["a"].voltage == 0.0 and seen == [] and p._nudges_applied == 0
    assert p._arrive_texts_not_taken == 2 and getattr(p, "_arrive_texts_handed_over", 0) == 0
    assert len([r for r in caplog.records if "did not take a text" in r.getMessage()]) == 1


def test_a_line_that_raises_costs_nothing_else_and_is_counted():
    def boom(pieces, source=None, hand=None):
        raise RuntimeError("x")
    nodes = {"a": _N()}
    p, g, done = _parser(nodes, {1: [("a", 0.9)]}, hand_over=boom)
    p._process_text("one")
    assert nodes["a"].voltage == 0.0 and p._arrive_texts_not_taken == 1


def test_a_text_in_which_nothing_is_recognised_is_not_handed_over():
    got = []
    p, g, done = _parser({"a": _N()}, {}, hand_over=lambda pieces, source=None, hand=None: got.append(pieces) or 1)
    p._process_text("one two")
    assert got == [] and p._arrive_texts_nothing_recognised == 1 and getattr(p, "_arrive_texts_not_taken", 0) == 0


def test_with_no_line_offered_the_text_is_nudged_as_before():
    """The control: this one passes on the parent too."""
    seen = []
    nodes = {"a": _N(1.0), "b": _N(2.0)}
    p, g, done = _parser(nodes, {1: [("a", 0.9)], 2: [("b", 0.8)]},
                         observer=lambda ids, currents=None, presented=None: seen.append(list(ids)), complete=True)
    p._process_text("one two")
    assert (nodes["a"].voltage, nodes["b"].voltage) == (0.25, 0.5)
    assert seen == [["a"], ["b"]] and done == [1, 1] and p._nudges_applied == 2
    assert getattr(p, "_arrive_texts_handed_over", 0) == 0


# ---- on a real mind ----
import cc_ng_organism as org  # noqa: E402
from neuro_foundation import Graph  # noqa: E402

CELLS = ("a", "b", "c", "d")


def _mind(monkeypatch, on="1"):
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HE_EXPECT_ARRIVED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", on)
    monkeypatch.setattr(org, "_CC_ARRIVE_WARNED", [None, False])
    monkeypatch.setattr(org, "_CC_ARRIVE_COUNTS", {k: 0 for k in org._CC_ARRIVE_COUNTS})
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in CELLS:
        g.create_node(node_id=nid)
    g.create_node(node_id="anchor")
    for nid in CELLS:
        g.create_synapse("anchor", nid, weight=0.05, delay=1)
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    return g


def _on(g, by_chunk, frac):
    p, _g, done = _parser(g.nodes, by_chunk, frac=frac)
    p._graph = g
    return p


def test_the_line_in_force_offers_itself_on_the_graph_and_off_it_does_not(monkeypatch):
    g = _mind(monkeypatch)
    assert callable(g.__dict__.get("_arrive_hand_over"))
    monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", "0")
    org.cc_cause_mark(g)
    assert "_arrive_hand_over" not in g.__dict__


def test_on_a_real_mind_a_text_s_cells_fire_one_step_apart_in_the_order_of_the_text(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    p = _on(g, {1: [("a", 0.9)], 3: [("c", 0.9)], 4: [("b", 0.9)]}, frac=1.6)   # word 2 answers to nothing
    p._process_text("one two three four")
    assert [float(g.nodes[n].voltage) for n in "abc"] == [0.0, 0.0, 0.0]        # nothing laid before a step
    fired = {}
    for _ in range(6):
        r = g.step()
        for nid in (r.fired_node_ids or []):
            if nid in CELLS:
                fired.setdefault(nid, []).append(int(g.timestep))
    assert fired == {"a": [t0 + 1], "c": [t0 + 3], "b": [t0 + 4]}
    s = {k[7:]: v for k, v in org.cc_cause_stats(g).items() if k.startswith("arrive_")}
    assert (s["arrivals_handed_over"], s["pieces_released"], s["silent_steps_released"]) == (1, 3, 1)
    assert (s["pieces_from_the_edge"], s["pieces_by_nudge"]) == (3, 3)
    mark = g.__dict__["_cc_cause_state"][1]
    src = org._cc_source_id("turn-1")
    ev = mark.arrivals(g.nodes, list("acb"), int(g.timestep), 40)
    assert [e[-1] for e in ev] == [(t0, src, 1, 1), (t0 + 2, src, 1, 1), (t0 + 3, src, 1, 1)]


def test_on_a_real_mind_a_nudge_sized_text_is_ordered_charge_and_fires_nothing(monkeypatch):
    g = _mind(monkeypatch)
    p = _on(g, {1: [("a", 0.9)], 2: [("b", 0.9)]}, frac=0.25)
    p._process_text("one two")
    rose = []
    for _ in range(3):
        r = g.step()
        assert not [n for n in (r.fired_node_ids or []) if n in CELLS]
        rose.append((float(g.nodes["a"].voltage) > 0.0, float(g.nodes["b"].voltage) > 0.0))
    assert rose[0] == (True, False) and rose[1] == (True, True)                 # a's charge a step before b's


# ---- [2026-12-25 08:51] join 3: a kept turn's phrases handed on are ONE piece (law check 17) ----
def _items(*numbers):
    out = []
    for i in numbers:
        v = np.zeros(4, dtype=np.float32)
        v[0], v[1] = i / 100.0, 1.0
        out.append(("phrase %d" % i, v))
    return out


def _items_parser(nodes, by_chunk, **kw):
    p, g, done = _parser(nodes, by_chunk, **kw)
    p._cur_hand = "deposit"
    for name in ("_hand_items_over", "_process_items"):
        if hasattr(StreamParser, name):
            setattr(p, name, types.MethodType(getattr(StreamParser, name), p))
    return p, g, done


def test_a_kept_turn_s_phrases_are_one_piece_each_cell_once_with_its_nudges_added_up():
    got, seen = [], []
    nodes = {"a": _N(1.0), "b": _N(2.0), "own": _N(1.0), "r": _N(1.0, refr=2)}
    by = {1: [("a", 0.9), ("own", 0.9)], 2: [("b", 0.8), ("a", 0.7)], 3: [("a", 0.6), ("r", 0.6), ("gone", 0.9)]}
    p, g, done = _items_parser(nodes, by, complete=True,
                               hand_over=lambda pieces, source=None, hand=None: (got.append((pieces, source, hand)), 1)[1],
                               observer=lambda ids, currents=None, presented=None: seen.append(ids))
    p._process_items(_items(1, 2, 3), frozenset({"own"}))
    assert got == [([[("a", 0.75), ("b", 0.5), ("r", 0.25)]], "turn-1", "deposit")]   # the turn's own node left out
    assert all(n.voltage == 0.0 for n in nodes.values()) and seen == [] and done == [] and p._nudges_applied == 0
    assert (p._arrive_turns_handed_over, p._arrive_turn_cells_handed, p._arrive_turn_most_phrases) == (1, 3, 3)
    assert p._arrive_turn_share_max == 0.75 and p._arrive_turn_share_n == 3
    assert abs(p._arrive_turn_share_sum - 1.25) < 1e-9


def test_a_kept_turn_the_line_does_not_take_gets_no_nudge_in_its_place(caplog):
    nodes = {"a": _N()}
    p, g, done = _items_parser(nodes, {1: [("a", 0.9)]}, hand_over=lambda pieces, source=None, hand=None: 0)
    with caplog.at_level(logging.WARNING, logger="neurograph.ces.stream"):
        p._process_items(_items(1), frozenset())
    assert nodes["a"].voltage == 0.0 and p._arrive_turns_not_taken == 1
    assert len([r for r in caplog.records if "did not take a kept turn" in r.getMessage()]) == 1
    p2, g2, d2 = _items_parser(nodes, {}, hand_over=lambda pieces, source=None, hand=None: 1)
    p2._process_items(_items(1), frozenset())
    assert p2._arrive_turns_nothing_recognised == 1


def test_with_no_line_offered_a_kept_turn_s_phrases_are_nudged_as_before():
    """The control: passes on the parent too."""
    nodes = {"a": _N(1.0), "b": _N(2.0)}
    p, g, done = _items_parser(nodes, {1: [("a", 0.9)], 2: [("b", 0.8), ("a", 0.7)]})
    p._process_items(_items(1, 2), frozenset())
    assert (nodes["a"].voltage, nodes["b"].voltage) == (0.5, 0.5) and p._nudges_applied == 3


def test_on_a_real_mind_a_kept_turn_s_cells_land_together_on_one_step_by_the_deposit_s_hand(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    p, _g, done = _items_parser(g.nodes, {1: [("a", 0.9)], 2: [("b", 0.9), ("a", 0.9)], 3: [("c", 0.9)]}, frac=0.9)
    p._graph = g
    p._process_items(_items(1, 2, 3), frozenset())
    fired = {}
    for _ in range(3):
        r = g.step()
        for nid in (r.fired_node_ids or []):
            if nid in CELLS:
                fired.setdefault(nid, []).append(int(g.timestep))
    assert fired == {"a": [t0 + 1]}                    # two phrases met on a: 1.8 of its firing point; b and c 0.9
    s = {k[7:]: v for k, v in org.cc_cause_stats(g).items() if k.startswith("arrive_")}
    assert (s["arrivals_handed_over"], s["pieces_released"], s["items_landed"], s["pieces_by_deposit"]) == (1, 1, 3, 1)


def test_a_plain_feed_is_queued_and_nudges_as_it_always_did():
    """feed(text) with nothing else is how Syl's host calls the parser. The entry is the bare text, the worker lays the
    nudge itself (no line offered), and with a line offered the hand-over is called without a channel or a receipt."""
    import queue
    for offered in (False, True):
        calls = []

        def hand_over(*a, **k):
            calls.append((a, k))
            return 1
        nodes = {"a": _N(1.0)}
        p, g, done = _parser(nodes, {1: [("a", 0.9)]}, hand_over=hand_over if offered else None)
        p._queue, p._stopped, p._paused, p._lock = queue.Queue(), False, False, threading.Lock()
        assert StreamParser.feed(p, "one") is True
        assert list(p._queue.queue) == ["one"]                             # the bare text, no entry of ours round it
        p._queue.put(None)                                                 # the worker's own way to stop
        StreamParser._process_loop(p)
        if offered:
            assert calls == [(([[("a", 0.25)]], None, "nudge"), {})] and nodes["a"].voltage == 0.0
        else:
            assert calls == [] and nodes["a"].voltage == 0.25 and p._nudges_applied == 1
        assert p._cur_receipt is None and p._cur_channel is None
