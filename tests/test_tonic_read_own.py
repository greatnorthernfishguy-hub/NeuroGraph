# ---- Changelog ----
# [2026-12-13] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE
# What: TonicThread._read_active_nodes with graph.config['tonic_read_own'] and the host observer '_evoked_carries'.
# Why:  Josh 2026-12-13: the head turn every tick is "next to useless"; the read scored every node of the mind.
#       Draft docs/superpowers/specs/2026-12-13-quiet-mind-and-taking-in-redesign-draft.md s3.4.
# How:  the method is called on a bare object carrying only what it reads; the node scan is replaced by fixed rows.
# -------------------
import math
import types

import tonic_thread as TT

ROWS = [("bg%d" % i, 2.0 - i * 0.01, 0.0, -math.inf) for i in range(20)] + \
       [("own1", 0.9, 0.0, -math.inf), ("own2", 0.8, 0.0, -math.inf), ("thr", 0.7, 0.0, -math.inf)]


def _thread(monkeypatch, config, carries="absent", own=("own1", "own2")):
    monkeypatch.setattr(TT, "_node_scan_rows", lambda graph, cols: list(ROWS))
    g = types.SimpleNamespace(config=dict(config), timestep=10)
    if carries == "ok":
        g._evoked_carries = lambda ids, source: [source == "tonic" and i in own for i in ids]
    elif carries == "raises":
        def _boom(ids, source):
            raise RuntimeError("no")
        g._evoked_carries = _boom
    t = types.SimpleNamespace(
        _graph=g, _cycle_count=0, _focus_fatigue={}, _thread=[types.SimpleNamespace(node_id="thr")],
        _config=types.SimpleNamespace(exploration_bias=0.0, activity_floor=0.1, read_top_k=7))
    return t, lambda: [n for n, _ in TT.TonicThread._read_active_nodes(t, {})]


def test_absent_key_reads_the_whole_mind_and_asks_nothing(monkeypatch):
    t, read = _thread(monkeypatch, {}, carries="raises")
    assert read() == ["bg%d" % i for i in range(7)]
    assert "_read_own_stats" not in t.__dict__


def test_on_keeps_the_threads_own_cause_and_its_members(monkeypatch):
    t, read = _thread(monkeypatch, {"tonic_read_own": True}, carries="ok")
    assert read() == ["own1", "own2", "thr"]
    assert t._read_own_stats == {"calls": 1, "scored": 23, "own": 3, "fallback": 0, "no_observer": 0, "errors": 0}


def test_on_with_nothing_of_its_own_falls_back_to_the_whole_read_and_counts_it(monkeypatch):
    t, read = _thread(monkeypatch, {"tonic_read_own": True}, carries="ok", own=())
    t._thread = []
    assert read() == ["bg%d" % i for i in range(7)]
    assert t._read_own_stats["fallback"] == 1 and t._read_own_stats["own"] == 0


def test_on_without_the_observer_is_counted_not_hidden(monkeypatch):
    t, read = _thread(monkeypatch, {"tonic_read_own": True})
    assert read() == ["bg%d" % i for i in range(7)]
    assert t._read_own_stats["no_observer"] == 1


def test_on_a_failing_observer_is_counted_and_the_read_goes_on(monkeypatch, caplog):
    t, read = _thread(monkeypatch, {"tonic_read_own": True}, carries="raises")
    with caplog.at_level("ERROR", logger="neurograph.tonic"):
        assert read() == ["bg%d" % i for i in range(7)]
    assert t._read_own_stats["errors"] == 1 and "tonic_read_own" in caplog.text


def test_the_hosts_answer_is_one_bool_per_id_for_the_named_cause():
    import cc_ng_organism as O
    mark = types.SimpleNamespace(sources=lambda nodes, ids, ts: [O._CC_SRC_TONIC, -1, O._cc_source_id("turn-a")])
    g = types.SimpleNamespace(nodes=None, timestep=5)
    assert O.cc_cause_carries(g, mark, ["a", "b", "c"], "tonic") == [True, False, False]
    assert O.cc_cause_carries(g, mark, ["a", "b", "c"], "turn-a") == [False, False, True]
