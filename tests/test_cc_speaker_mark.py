# ---- Changelog ----
# [2026-12-13 14:59] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE
# What: the speaker mark: written at creation from the caller's stated path; the rule for a node that already exists;
#       the three gateway source ids; the counters.
# Why:  Josh 2026-12-13: "the mind should be able to identify 'self' from 'not self'". 09-16 design tests 6, 8 (ids),
#       10, 10b; draft 2026-12-13 s3.12.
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
    monkeypatch.setattr(O, "_CC_SPEAKER_STATS", {k: 0 for k in O._CC_SPEAKER_STATS})
    workspace = tempfile.mkdtemp(prefix="cc_speaker_test_")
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


def test_no_speaker_stated_writes_no_mark(cc_ng):
    import cc_ng_organism as O
    node = _say(cc_ng, "the wifi dropped again this morning")
    assert "speaker" not in node.metadata
    assert O.cc_speaker_stats()["turns_unmarked"] == 1


def test_self_and_other_are_written_when_the_node_is_made(cc_ng):
    import cc_ng_organism as O
    assert _say(cc_ng, "I will check the tract drain next", speaker="self").metadata["speaker"] == "self"
    assert _say(cc_ng, "please look at the tract drain", speaker="other").metadata["speaker"] == "other"
    st = O.cc_speaker_stats()
    assert (st["turns_self"], st["turns_other"], st["turns_unmarked"]) == (1, 1, 0)
    assert (st["nodes_made_self"], st["nodes_made_other"]) == (1, 1)   # marks actually written


def test_the_same_words_from_both_speakers_end_unmarked_either_order(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "restart is sleep, not harm", speaker="other")
    assert "speaker" not in _say(cc_ng, "restart is sleep, not harm", speaker="self").metadata
    _say(cc_ng, "the clock rides the Tonic", speaker="self")
    assert "speaker" not in _say(cc_ng, "the clock rides the Tonic", speaker="other").metadata
    assert O.cc_speaker_stats()["cleared_two_speakers"] == 2


def test_an_unmarked_node_is_never_upgraded_to_self(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "a legacy turn with no mark")
    assert "speaker" not in _say(cc_ng, "a legacy turn with no mark", speaker="self").metadata
    assert O.cc_speaker_stats()["not_added_to_unmarked"] == 1
    assert O.cc_speaker_stats()["nodes_made_self"] == 0 and O.cc_speaker_stats()["turns_self"] == 1   # stated, not written


def test_an_unmarked_repeat_leaves_the_stored_mark(cc_ng):
    import cc_ng_organism as O
    _say(cc_ng, "the same turn arrives by the tract too", speaker="self")
    assert _say(cc_ng, "the same turn arrives by the tract too").metadata["speaker"] == "self"
    assert O.cc_speaker_stats()["kept_on_unmarked_repeat"] == 1


def test_the_same_speaker_again_keeps_the_mark(cc_ng):
    _say(cc_ng, "said twice by the same voice", speaker="other")
    assert _say(cc_ng, "said twice by the same voice", speaker="other").metadata["speaker"] == "other"


def test_a_value_that_is_not_self_or_other_is_refused_loudly(cc_ng, caplog):
    import cc_ng_organism as O
    with caplog.at_level("ERROR"):
        node = _say(cc_ng, "a caller passed something else", speaker="user")
    assert "speaker" not in node.metadata
    assert O.cc_speaker_stats()["bad_value"] == 1 and "not self/other" in caplog.text


def test_the_three_gateway_ids_and_no_other():
    import cc_ng_organism as O
    assert [O.cc_gateway_source_ok(s) for s in ("cc_gateway", "cc_gateway.self", "cc_gateway.user")] == [True] * 3
    assert [O.cc_gateway_source_ok(s) for s in ("cc_gateway.other", "cc_gateway.", "cc_gatewayx", "tid", None)] == [False] * 5
    assert O.cc_gateway_source_speaker("cc_gateway") is None
    assert O.cc_gateway_source_speaker("cc_gateway.self") == "self"
    assert O.cc_gateway_source_speaker("cc_gateway.user") == "other"
    assert O.cc_gateway_source_speaker("cc_gateway.other") is None


def test_a_drained_entry_carries_the_speaker_its_id_states(cc_ng, monkeypatch):
    import cc_ng_organism as O
    seen = []
    monkeypatch.setattr(O, "run_conversational_dual_pass",
                        lambda g, v, text, emb, state, prepared=None, **kw: seen.append(kw) or True)
    for src in ("cc_gateway.self", "cc_gateway.user", "cc_gateway"):
        O._apply_gateway_experience(cc_ng.graph, cc_ng.vector_db, {}, types.SimpleNamespace(source=src, content="x"),
                                    prepared={"embedding": [0.0]})
    assert seen == [{"speaker": "self"}, {"speaker": "other"}, {}]   # a bare id: the call exactly as before


def test_a_deposit_that_fails_and_rolls_back_puts_the_mark_back(cc_ng, monkeypatch):
    import cc_ng_organism as O
    node = _say(cc_ng, "these words are the other speaker's", speaker="other")
    def _boom(*a, **k):
        raise RuntimeError("bind failed")
    monkeypatch.setattr(O, "_cc_bind_conversational_topology", _boom)
    from ng_embed import embed
    text = "these words are the other speaker's"
    assert O.run_conversational_dual_pass(cc_ng.graph, cc_ng.vector_db, text, embed(text), {"last_forest_id": None},
                                          speaker="self") is False
    assert node.metadata.get("speaker") == "other"   # the failed second deposit cleared it; the rollback restored it


def test_an_unknown_gateway_id_is_refused_counted_and_said(caplog):
    import logging
    import cc_ng_organism as o
    before = o.cc_speaker_stats()["unknown_gateway_id_seen"]
    with caplog.at_level(logging.ERROR, logger="cc_ng_organism"):
        assert o.cc_gateway_source_ok("cc_gateway.someone_new") is False
        assert o.cc_gateway_source_ok("cc_gateway.someone_new") is False
        assert o.cc_gateway_source_ok("another_module") is False
    assert o.cc_speaker_stats()["unknown_gateway_id_seen"] == before + 2
    assert sum("someone_new" in r.getMessage() for r in caplog.records) == 1
