# ---- Changelog ----
# [2026-12-13 16:26] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE (replaces test_cc_speaker_mark.py)
# What: input lines: a turn that lands by a line stimulates that line's own node; nothing is written on the turn's
#       nodes; any short token is a line; the gateway ids name the lines out / in; the counters.
# Why:  Josh 2026-12-13: "Yes, rework it so self is learned". The stamped self / other label is removed.
# How:  the real NeuroGraphMemory in a temp workspace (the test_cc_dual_pass fixture), TID extraction stubbed to none.
# -------------------
import os
import shutil
import sys
import tempfile
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def cc_ng(monkeypatch):
    from openclaw_hook import NeuroGraphMemory
    from ng_embed import NGEmbed
    import cc_ng_organism as O
    monkeypatch.delenv("NG_EMBED_REMOTE", raising=False)
    monkeypatch.setattr(NGEmbed, "_extract_concepts", lambda self, text: [])
    NGEmbed.reset_instance()
    monkeypatch.setattr(O, "_CC_LINE_STATS", {k: 0 for k in O._CC_LINE_STATS})
    monkeypatch.setattr(O, "_CC_LINE_BY_LINE", {})
    monkeypatch.setattr(O, "_CC_LINE_FAIL_SAID", [False])
    workspace = tempfile.mkdtemp(prefix="cc_line_test_")
    ng = NeuroGraphMemory(workspace_dir=workspace,
                          config={"tonic": {"enabled": False}, "peer_bridge": {"enabled": False}})
    yield ng
    NGEmbed.reset_instance()
    shutil.rmtree(workspace, ignore_errors=True)


def _say(ng, text, **kw):
    import hashlib
    from cc_ng_organism import run_conversational_dual_pass
    from ng_embed import embed
    assert run_conversational_dual_pass(ng.graph, ng.vector_db, text, embed(text), {"last_forest_id": None}, **kw) is True
    return ng.graph.nodes.get("cc:conv::" + hashlib.sha1(text.encode()).hexdigest())


def test_no_line_named_makes_no_line_node(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "the wifi dropped again this morning")
    assert not [n for n in cc_ng.graph.nodes if str(n).startswith("cc:line::")]
    st = O.cc_line_stats()
    assert (st["turns_without_line"], st["turns_with_line"], st["stimulated"]) == (1, 0, 0)


def test_a_turn_by_a_line_brings_that_lines_node_over_threshold_and_labels_nothing(cc_ng):
    import cc_ng_organism as O
    turn = _say(cc_ng, "I will check the tract drain next", line="out")
    assert "speaker" not in turn.metadata and "line" not in turn.metadata and "_cc_line" not in turn.metadata
    node = cc_ng.graph.nodes["cc:line::out"]
    assert node.metadata["_cc_line"] == "out"
    assert node.voltage >= node.threshold - 1e-6
    st = O.cc_line_stats()
    assert (st["turns_with_line"], st["stimulated"], st["line_nodes_made"], st["by_line"]) == (1, 1, 1, {"out": 1})


def test_the_line_node_fires_on_the_next_step(cc_ng):
    _say(cc_ng, "please look at the tract drain", line="in")
    res = cc_ng.graph.step()
    assert "cc:line::in" in set(res.fired_node_ids)


def test_one_node_per_line_however_many_turns(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "first thing said to the mind", line="in")
    _say(cc_ng, "second thing said to the mind", line="in")
    _say(cc_ng, "the mind's own reply", line="out")
    assert sorted(n for n in cc_ng.graph.nodes if str(n).startswith("cc:line::")) == ["cc:line::in", "cc:line::out"]
    st = O.cc_line_stats()
    # no step ran between the turns: the second "in" turn finds the node charged, adds nothing, and is counted as such
    assert st["line_nodes_made"] == 2 and st["by_line"] == {"in": 1, "in:already_up": 1, "out": 1}
    assert (st["stimulated"], st["already_up"]) == (2, 1)


def test_the_set_of_lines_is_not_fixed_in_code(cc_ng):
    _say(cc_ng, "a brief from another seat", line="seat.reviewer-2")
    assert "cc:line::seat.reviewer-2" in cc_ng.graph.nodes


@pytest.mark.parametrize("bad", ["Not A Token", "", 5, "x" * 60, "UPPER", "out\n"])
def test_a_line_that_is_not_a_short_token_is_refused_loudly(cc_ng, caplog, bad):
    import cc_ng_organism as O
    with caplog.at_level("ERROR"):
        _say(cc_ng, "a caller passed something else", line=bad)
    assert not [n for n in cc_ng.graph.nodes if str(n).startswith("cc:line::")]
    st = O.cc_line_stats()
    assert st["bad_value"] == 1 and st["turns_without_line"] == 1 and "not a short lower-case token" in caplog.text


def test_the_three_gateway_ids_and_no_other():
    import cc_ng_organism as O
    assert [O.cc_gateway_source_ok(s) for s in ("cc_gateway", "cc_gateway.self", "cc_gateway.user")] == [True] * 3
    assert [O.cc_gateway_source_ok(s) for s in ("cc_gateway.other", "cc_gateway.", "cc_gatewayx", "tid", None)] == [False] * 5
    assert O.cc_gateway_source_line("cc_gateway") is None
    assert O.cc_gateway_source_line("cc_gateway.self") == "out"
    assert O.cc_gateway_source_line("cc_gateway.user") == "in"
    assert O.cc_gateway_source_line("cc_gateway.other") is None


def test_a_drained_entry_carries_the_line_its_id_names(cc_ng, monkeypatch):
    import cc_ng_organism as O
    seen = []
    monkeypatch.setattr(O, "run_conversational_dual_pass",
                        lambda g, v, text, emb, state, prepared=None, **kw: seen.append(kw) or True)
    for src in ("cc_gateway.self", "cc_gateway.user", "cc_gateway"):
        O._apply_gateway_experience(cc_ng.graph, cc_ng.vector_db, {}, types.SimpleNamespace(source=src, content="x"),
                                    prepared={"embedding": [0.0]})
    assert seen == [{"line": "out"}, {"line": "in"}, {}]   # a bare id: the call exactly as before


def test_a_deposit_that_fails_does_not_feel_its_line(cc_ng, monkeypatch):
    import cc_ng_organism as O
    def _boom(*a, **k):
        raise RuntimeError("bind failed")
    monkeypatch.setattr(O, "_cc_bind_conversational_topology", _boom)
    from ng_embed import embed
    text = "these words never landed"
    assert O.run_conversational_dual_pass(cc_ng.graph, cc_ng.vector_db, text, embed(text), {"last_forest_id": None},
                                          line="out") is False
    assert "cc:line::out" not in cc_ng.graph.nodes and O.cc_line_stats()["stimulated"] == 0


def test_a_line_that_cannot_be_stimulated_is_said_and_counted_and_the_turn_stands(cc_ng, monkeypatch, caplog):
    import cc_ng_organism as O
    def _boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(cc_ng.graph, "stimulate", _boom)
    with caplog.at_level("ERROR"):
        assert _say(cc_ng, "the turn is written all the same", line="out") is not None
    assert O.cc_line_stats()["stimulus_failed"] == 1 and "NOT felt" in caplog.text


def test_an_unknown_gateway_id_is_refused_counted_and_said(caplog):
    import logging
    import cc_ng_organism as o
    before = o.cc_line_stats()["unknown_gateway_id_seen"]
    with caplog.at_level(logging.ERROR, logger="cc_ng_organism"):
        assert o.cc_gateway_source_ok("cc_gateway.someone_new") is False
        assert o.cc_gateway_source_ok("cc_gateway.someone_new") is False
        assert o.cc_gateway_source_ok("another_module") is False
    assert o.cc_line_stats()["unknown_gateway_id_seen"] == before + 2
    assert sum("someone_new" in r.getMessage() for r in caplog.records) == 1


def test_a_turn_after_a_step_is_stimulated_again(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "first thing said to the mind", line="in")
    for _ in range(4):
        cc_ng.graph.step()
    _say(cc_ng, "second thing said to the mind", line="in")
    assert O.cc_line_stats()["by_line"] == {"in": 2}


def test_a_stimulus_that_fails_leaves_no_cause_noted(cc_ng, monkeypatch):
    import cc_ng_organism as O
    seeded = []
    monkeypatch.setattr(O, "cc_cause_seed", lambda *a, **k: seeded.append(a) or 0)
    def _boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(cc_ng.graph, "stimulate", _boom)
    _say(cc_ng, "the turn is written all the same", line="out")
    assert seeded == [] and O.cc_line_stats()["stimulus_failed"] == 1
