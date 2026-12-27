# ---- Changelog ----
# [2026-12-26 21:23] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5) -- an entry with a channel ends with the request's receipt (finding 3).
# [2026-12-06] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE
# What: StreamParser._nudge_nodes reports what it nudged to the graph's optional cause observer.
# Why:  a parser nudge is a cause (Josh 2026-12-06 "Yes, thank you."). How: the method on a stand-in parser.
# [2026-12-19] DudeMan CC -- the seed's three counters, and a raising observer is a WARNING, not a debug line.
# [2026-12-25 06:10] DudeMan CC -- law review 11 condition 6: the rise that happened is reported; cells presented with none.
# -------------------
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stream_parser import StreamParser  # noqa: E402


class _N:
    def __init__(self, thr=1.0, refr=0):
        self.voltage, self.threshold, self.refractory_remaining = 0.0, thr, refr


def _parser(nodes, observer=None):
    g = types.SimpleNamespace(nodes=nodes)
    if observer is not None:
        g.__dict__["_evoked_seed"] = observer
    return types.SimpleNamespace(_graph=g, _cfg=types.SimpleNamespace(nudge_strength=0.5), _nudges_applied=0), g


def test_without_an_observer_the_nudge_is_as_before():
    nodes = {"a": _N(), "b": _N(refr=2)}
    p, g = _parser(nodes)
    StreamParser._nudge_nodes(p, [("a", 0.8), ("b", 0.9), ("missing", 1.0)])
    assert nodes["a"].voltage == 0.4 and nodes["b"].voltage == 0.0 and p._nudges_applied == 1


def test_the_observer_is_told_what_was_nudged_and_by_how_much():
    got = []
    nodes = {"a": _N(), "b": _N(refr=2), "c": _N()}
    p, g = _parser(nodes, lambda ids, currents=None: got.append((list(ids), list(currents))))
    StreamParser._nudge_nodes(p, [("a", 0.8), ("b", 0.9), ("c", 0.2), ("missing", 1.0)])
    assert got == [(["a", "c"], [0.4, 0.1])]                 # the refractory and the missing node are not reported
    assert nodes["a"].voltage == 0.4 and p._nudges_applied == 2


def test_nothing_nudged_means_no_call_and_a_raising_observer_costs_nothing():
    calls = []
    p, g = _parser({"b": _N(refr=1)}, lambda ids, currents=None: calls.append(1))
    StreamParser._nudge_nodes(p, [("b", 0.9)])
    assert calls == []

    def boom(ids, currents=None):
        raise RuntimeError("x")
    nodes = {"a": _N()}
    p, g = _parser(nodes, boom)
    StreamParser._nudge_nodes(p, [("a", 1.0)])
    assert nodes["a"].voltage == 0.5 and p._nudges_applied == 1


def test_the_seed_is_counted_and_a_raising_observer_is_logged_loudly(caplog):
    import logging
    nodes = {"a": _N(), "c": _N()}
    p, g = _parser(nodes, lambda ids, currents=None: len(ids))
    StreamParser._nudge_nodes(p, [("a", 0.8), ("c", 0.2)])
    StreamParser._nudge_nodes(p, [("a", 0.1)])
    assert (p._cause_seed_calls, p._cause_seed_marked) == (2, 3) and getattr(p, "_cause_seed_failed", 0) == 0

    def boom(ids, currents=None):
        raise RuntimeError("x")
    p, g = _parser({"a": _N()}, boom)
    with caplog.at_level(logging.WARNING, logger="neurograph.ces.stream"):
        StreamParser._nudge_nodes(p, [("a", 1.0)])
        StreamParser._nudge_nodes(p, [("a", 1.0)])
    assert p._cause_seed_failed == 2 and getattr(p, "_cause_seed_calls", 0) == 0
    warned = [r for r in caplog.records if "cause observer raised" in r.getMessage()]
    assert len(warned) == 1 and warned[0].levelno == logging.WARNING      # the first, then every 100th


# ---- [2026-12-07] a fed piece may say which turn it belongs to (feed / feed_items source=) ----
# What: the source travels with the queued piece and is on the graph ("_evoked_source") while that piece's nudges are
#       reported to the observer; with no source the queue entries and the observer call are as before.
# Why:  growth follows cause asks for the same cause at both ends (Josh 2026-12-07: "Yes, make the edit.").
import queue  # noqa: E402


def _q_parser():
    return types.SimpleNamespace(_stopped=False, _queue=queue.Queue())


def test_without_a_source_the_queue_entries_are_as_before():
    p = _q_parser()
    StreamParser.feed(p, "hello")
    StreamParser.feed_items(p, [("x", [1.0])], exclude={"n1"})
    assert p._queue.get_nowait() == "hello"
    assert p._queue.get_nowait() == ("items", [("x", [1.0])], frozenset({"n1"}))


def test_with_a_source_it_travels_with_the_piece():
    p = _q_parser()
    StreamParser.feed(p, "hello", source="cc:conv::t1")
    StreamParser.feed_items(p, [("x", [1.0])], source="cc:conv::t1")
    assert p._queue.get_nowait() == ("text", "hello", "cc:conv::t1")
    assert p._queue.get_nowait() == ("items", [("x", [1.0])], frozenset(), "cc:conv::t1")


def test_the_source_is_on_the_graph_only_while_the_observer_runs():
    seen = []
    nodes = {"a": _N()}
    p, g = _parser(nodes, None)
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append(g.__dict__.get("_evoked_source"))
    StreamParser._nudge_nodes(p, [("a", 0.8)])                    # no source on the parser: nothing is set
    p._cur_source = "cc:conv::t1"
    nodes["a"].voltage = 0.0
    StreamParser._nudge_nodes(p, [("a", 0.8)])
    assert seen == [None, "cc:conv::t1"] and "_evoked_source" not in g.__dict__
    g.__dict__["_evoked_source"] = "tonic"                        # someone else's is put back
    nodes["a"].voltage = 0.0
    StreamParser._nudge_nodes(p, [("a", 0.8)])
    assert seen[-1] == "cc:conv::t1" and g.__dict__["_evoked_source"] == "tonic"


def test_a_raising_observer_still_puts_the_source_back():
    def boom(ids, currents=None):
        raise RuntimeError("x")
    nodes = {"a": _N()}
    p, g = _parser(nodes, boom)
    p._cur_source = "cc:conv::t1"
    StreamParser._nudge_nodes(p, [("a", 1.0)])
    assert "_evoked_source" not in g.__dict__ and nodes["a"].voltage == 0.5


def test_the_loop_gives_each_piece_its_own_source_and_clears_it():
    order = []
    p = types.SimpleNamespace(_stopped=False, _queue=queue.Queue(), _lock=__import__("threading").Lock(), _paused=False,
                              _cur_source=None)
    p._process_text = lambda t: order.append(("text", t, p._cur_source))
    p._process_items = lambda pairs, ex: order.append(("items", len(pairs), p._cur_source))
    for item in ("plain", ("text", "with", "S1"), ("items", [("x", [1.0])], frozenset()),
                 ("items", [("y", [1.0])], frozenset(), "S2"), None):
        p._queue.put_nowait(item)
    StreamParser._process_loop(p)
    assert order == [("text", "plain", None), ("text", "with", "S1"), ("items", 1, None), ("items", 1, "S2")]
    assert p._cur_source is None


# ---- [2026-12-24] a nudge says which door and which hand (design "what arrived, and what the mind made" 3.1) ----
def test_a_nudge_is_first_contact_at_the_edge_while_the_observer_runs_and_not_after():
    seen = []
    p, g = _parser({"a": _N()}, None)
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append(
        (g.__dict__.get("_evoked_door"), g.__dict__.get("_evoked_hand")))
    g.__dict__["_evoked_door"] = "relived"                        # something an outer caller left
    p._cur_hand = "nudge"                                         # the worker is processing fed text
    StreamParser._nudge_nodes(p, [("a", 0.8)])
    p._cur_hand = "deposit"                                       # ... a kept turn's phrases (feed_items)
    StreamParser._nudge_nodes(p, [("a", 0.1)])
    del p._cur_hand                                               # a caller outside the worker states no hand
    StreamParser._nudge_nodes(p, [("a", 0.1)])
    assert seen == [("edge", "nudge"), ("edge", "deposit"), ("edge", None)]
    assert g.__dict__.get("_evoked_door") == "relived" and "_evoked_hand" not in g.__dict__


def test_the_worker_names_the_hand_by_the_kind_of_piece_it_is_processing():
    import inspect
    src = inspect.getsource(StreamParser)
    i, j = src.index('text[0] == "text"'), src.index("self._process_items(text[1], text[2])")
    assert 'self._cur_hand = "nudge"' in src[i:j] and 'self._cur_hand = "deposit"' in src[i:j]
    assert "self._cur_hand = None" in src[j:j + 600]


# ---- [2026-12-25] law review 11 condition 6: the change that happened, and the cells presented with no change ----
def test_the_observer_is_told_the_rise_that_happened_and_the_cells_presented_with_none():
    """[door set, fourth outside review 8] A cell stopped at the 2x ceiling was reported as given the whole nudge."""
    got = []
    nodes = {"a": _N(), "top": _N(), "part": _N(), "rest": _N(refr=2)}
    nodes["top"].voltage, nodes["part"].voltage = 2.0, 1.75
    p, g = _parser(nodes, lambda ids, currents=None, presented=None: got.append((list(ids), list(currents), presented)) or len(ids))
    StreamParser._nudge_nodes(p, [("a", 0.8), ("top", 1.0), ("part", 1.0), ("rest", 0.9), ("missing", 1.0)])
    assert got == [(["a", "part"], [0.4, 0.25], ["top", "rest"])]      # asked 0.5 of each; "part" could take 0.25
    assert nodes["top"].voltage == 2.0 and nodes["part"].voltage == 2.0 and nodes["rest"].voltage == 0.0
    assert (p._cause_seed_presented, p._cause_seed_marked, getattr(p, "_cause_seed_presented_untold", 0)) == (2, 2, 0)
    assert (p._presented_at_ceiling, p._presented_resting) == (1, 1)                 # [law check 13] the reasons apart
    # only cells with no rise: the observer is still told (the arrival is true), with nothing given
    got.clear()
    StreamParser._nudge_nodes(p, [("top", 1.0), ("rest", 0.9)])
    assert got == [([], [], ["top", "rest"])]


def test_an_observer_that_takes_no_presented_list_is_told_of_the_changed_cells_only_and_the_rest_are_counted():
    got = []
    nodes = {"a": _N(), "top": _N()}
    nodes["top"].voltage = 2.0
    p, g = _parser(nodes, lambda ids, currents=None: got.append((list(ids), list(currents))))
    StreamParser._nudge_nodes(p, [("a", 0.8), ("top", 1.0)])
    assert got == [(["a"], [0.4])] and p._cause_seed_presented_untold == 1
    StreamParser._nudge_nodes(p, [("top", 1.0)])                          # nothing changed: this observer is not called
    assert len(got) == 1 and p._cause_seed_presented_untold == 2


# ---- [2026-12-25 07:44] door set, fifth outside review findings 10 and 11 ----
def test_an_observer_with_a_positional_only_presented_is_called_in_the_form_it_takes():
    """Finding 10: it was called by keyword, raised, and the charged cell lost its mark with only a failure counted."""
    got = []

    def observer(ids, currents=None, presented=None, /):
        got.append((list(ids), list(currents), presented))
        return len(ids)
    nodes = {"a": _N(), "top": _N()}
    nodes["top"].voltage = 2.0
    p, g = _parser(nodes, observer)
    StreamParser._nudge_nodes(p, [("a", 0.8), ("top", 1.0)])
    assert got == [(["a"], [0.4], ["top"])]
    assert (getattr(p, "_cause_seed_failed", 0), p._cause_seed_marked, p._cause_seed_presented) == (0, 1, 1)


def test_a_cell_named_twice_in_one_batch_is_classed_once():
    """Finding 11: charged at its first presentation and stopped at the ceiling at its second, it reached the observer
    as charged AND as presented with no change."""
    got = []
    nodes = {"a": _N(), "top": _N()}
    nodes["a"].voltage, nodes["top"].voltage = 1.75, 2.0
    p, g = _parser(nodes, lambda ids, currents=None, presented=None: got.append((list(ids), list(currents), presented)) or len(ids))
    StreamParser._nudge_nodes(p, [("a", 1.0), ("top", 1.0), ("a", 1.0), ("top", 1.0)])
    assert got == [(["a"], [0.25], ["top"])]
    got.clear()
    nodes["a"].voltage = 0.0
    StreamParser._nudge_nodes(p, [("a", 0.8), ("a", 0.8)])            # charged twice: one cell, the changes added up
    assert got == [(["a"], [0.8], None)]


def test_the_ledger_is_credited_with_the_rise_itself_whatever_the_cells_excitability():
    """[2026-12-25, outside review of the landing, finding 8] A nudge raises the charge by the nudge itself (it is
    not multiplied by the cell's excitability), and the observer's amounts are CURRENTS: the regulator's ledger
    takes current x excitability. The rise was handed over as if it were a current, so a rise of 0.1 on a cell of
    excitability 2 was credited as 0.2. What is handed over is the current that gives that rise."""
    got = []
    nodes = {"a": _N(), "hot": _N(), "dull": _N()}
    nodes["hot"].intrinsic_excitability, nodes["dull"].intrinsic_excitability = 2.0, 0.5
    p, g = _parser(nodes, lambda ids, currents=None, presented=None: got.append(dict(zip(ids, currents))) or len(ids))
    StreamParser._nudge_nodes(p, [("a", 0.2), ("hot", 0.2), ("dull", 0.2)])
    assert [nodes[k].voltage for k in ("a", "hot", "dull")] == [0.1, 0.1, 0.1]       # the nudge itself is as before
    credited = {k: got[0][k] * getattr(nodes[k], "intrinsic_excitability", 1.0) for k in got[0]}
    assert credited == pytest.approx({"a": 0.1, "hot": 0.1, "dull": 0.1})


# ---- [2026-12-26, the re-form] the way a text came in travels with it; nothing is said before its first contact ----
# (the 12-25 `before` call is deleted: nobody says an arrival; the mind opens it where the text lands)
def test_the_channel_a_host_states_for_a_text_is_the_fed_texts_own_while_it_is_processed_and_no_others():
    order = []
    p = types.SimpleNamespace(_stopped=False, _queue=queue.Queue(), _lock=__import__("threading").Lock(), _paused=False,
                              _cur_source=None, _cur_channel=None)
    p._process_text = lambda t: order.append((t, p._cur_source, p._cur_channel))
    assert StreamParser.feed(p, "first", "S1", channel="prompt") is True
    assert StreamParser.feed(p, "second", "S2") is True
    assert p._queue.queue[0] == ("text", "first", "S1", "prompt", None)   # (last: the request's receipt, here none)
    assert p._queue.queue[1] == ("text", "second", "S2")  # an entry without one is as before
    p._queue.put_nowait(None)
    StreamParser._process_loop(p)
    assert order == [("first", "S1", "prompt"), ("second", "S2", None)]
    assert p._cur_channel is None                       # nothing of it is left for whatever is processed next
    with pytest.raises(TypeError):
        StreamParser.feed(p, "third", before=lambda: None)


def test_feed_says_whether_the_text_was_queued():
    p = types.SimpleNamespace(_stopped=False, _queue=queue.Queue(maxsize=1))
    assert StreamParser.feed(p, "a") is True
    assert StreamParser.feed(p, "b", channel="prompt") is False        # full: dropped
    p._stopped = True
    assert StreamParser.feed(p, "c") is False
