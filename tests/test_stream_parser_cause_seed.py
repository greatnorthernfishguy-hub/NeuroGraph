# ---- Changelog ----
# [2026-12-06] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE
# What: StreamParser._nudge_nodes reports what it nudged to the graph's optional cause observer.
# Why:  a parser nudge is a cause (Josh 2026-12-06 "Yes, thank you."). How: the method on a stand-in parser.
# [2026-12-19] DudeMan CC -- the seed's three counters, and a raising observer is a WARNING, not a debug line.
# -------------------
import os
import sys
import types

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

