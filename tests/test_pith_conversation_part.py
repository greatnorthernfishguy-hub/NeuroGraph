# ---- Changelog ----
# [2026-12-22 13:40] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: Pith's conversation part.
# What: on a small real mind (native node store): a turn the mind holds is found BY ITS TEXT ALONE and rendered as
#       the phrases stored for it; one changed character is "not held" and its text is not carried forward; a text
#       that arrives with outer whitespace or as several blocks is still found; over the bound the NEWEST turns are
#       kept and a block is never cut; nothing is stimulated or stepped by the read; without the native read the
#       part says "unavailable" and never raises.
# Why:  KISS and Pith rework, step 5 (design 2026-12-21-kiss-and-pith-on-todays-mind-design s4.2, s12; Josh 12-22:
#       "this is a rework, not a new build"). The gateway sends texts; the mind names them.
# How:  nodes are made with the ids a deposit gives them (`cc:conv::<sha1>`, `<turn>::tree::<phrase>`); needs an
#       ng_tract wheel carrying NodeStore.turn_phrases (ng-tract-rs f09a05f or later), else the module is skipped
#       with the reason said.
# -------------------
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import neuro_foundation as NF  # noqa: E402
import cc_ng_organism as ORG  # noqa: E402

if not hasattr(getattr(NF.ng_tract, "NodeStore", None), "turn_phrases"):
    pytest.skip("this ng_tract wheel has no NodeStore.turn_phrases (needs ng-tract-rs f09a05f or later)",
                allow_module_level=True)

HEAD = ("Earlier turns of this conversation, oldest first, each reduced to its key phrases (not the wording):\n\n")


def _mind():
    g = NF.Graph({"orphan_node_grace_period": 10 ** 9, "grace_period": 10 ** 9}, native_node_store=True,
                 native_hyperedge_store=True)
    return types.SimpleNamespace(graph=g), g


def _deposit(g, text, phrases):
    turn = ORG.cc_turn_id_of_text(text)
    g.create_node(turn)
    for ph in phrases:
        g.create_node("%s::tree::%s" % (turn, ph))
    return turn


def test_a_held_turn_is_found_by_its_text_alone_and_rendered_as_its_phrases():
    ng, g = _mind()
    _deposit(g, "Why did the copy run stop half way?", ["copy run", "stopped half way"])
    _deposit(g, "The disk guard stopped it at 10 GB free.", ["disk guard", "10 GB free"])
    window = [{"who": "human", "text": "Why did the copy run stop half way?"},
              {"who": "assistant", "text": "The disk guard stopped it at 10 GB free."},
              {"who": "human", "text": "Why did the copy run stop half way!"}]      # one character changed
    out = ORG.pith_conversation_part(ng, window)
    assert out["state"] == "ok"
    assert out["text"] == (HEAD + "USER turn, as phrases:\n- copy run\n- stopped half way\n\n"
                           "ASSISTANT turn, as phrases:\n- disk guard\n- 10 GB free")
    assert out["text"].startswith(HEAD + "USER turn, as phrases:\n")
    assert out["text"].index("USER turn") < out["text"].index("ASSISTANT turn"), "oldest first"
    assert (out["held"], out["not_held"], out["kept"]) == (2, 1, 2)
    assert out["turns"] == [[0, "U", 1, "whole", 2, 1], [1, "A", 1, "whole", 2, 1], [2, "U", 0, None, 0, 0]]
    assert "stop half way!" not in out["text"], "a turn the mind does not hold is not carried forward as text"
    assert out["chars"] == len(out["text"])


def test_outer_whitespace_and_several_blocks_are_still_found():
    ng, g = _mind()
    _deposit(g, "trimmed text", ["trimmed"])
    _deposit(g, "block a", ["first block"])
    _deposit(g, "block b", ["second block"])
    out = ORG.pith_conversation_part(ng, [
        {"who": "assistant", "text": "  trimmed text\n"},
        {"who": "human", "text": "block a\nblock b", "parts": ["block a", "block b"]}])
    assert [row[2:4] for row in out["turns"]] == [[1, "stripped"], [1, "part"]]
    assert "- trimmed" in out["text"]
    assert "- first block\n- second block" in out["text"], "every held block's phrases, in the blocks' order"


def test_over_the_bound_the_newest_turns_are_kept_and_no_block_is_cut():
    ng, g = _mind()
    window = []
    for i in range(6):
        text = "turn number %d" % i
        _deposit(g, text, ["phrase-%d-%s" % (i, "x" * 40)])
        window.append({"who": "human" if i % 2 == 0 else "assistant", "text": text})
    whole = ORG.pith_conversation_part(ng, window, bound_chars=100000)
    assert whole["kept"] == 6
    one_block = len("ASSISTANT turn, as phrases:\n- phrase-5-" + "x" * 40)
    out = ORG.pith_conversation_part(ng, window, bound_chars=2 * one_block + 10)
    assert out["kept"] == 2 and out["held"] == 6
    assert [row[5] for row in out["turns"]] == [0, 0, 0, 0, 1, 1], "the newest are the ones kept"
    assert "phrase-4-" in out["text"] and "phrase-5-" in out["text"] and "phrase-3-" not in out["text"]
    assert out["text"].index("phrase-4-") < out["text"].index("phrase-5-"), "still oldest first"
    for line in out["text"][len(HEAD):].split("\n"):
        assert line == "" or line.endswith("turn, as phrases:") or line.endswith("x" * 40), "a block is never cut"
    none = ORG.pith_conversation_part(ng, window, bound_chars=10)
    assert (none["state"], none["text"], none["kept"], none["held"]) == ("over_bound", "", 0, 6), \
        "held turns that do not fit are said as over the bound, never as an empty mind"


def test_a_held_turn_with_no_phrases_is_counted_and_not_rendered():
    ng, g = _mind()
    _deposit(g, "yes", [])
    out = ORG.pith_conversation_part(ng, [{"who": "human", "text": "yes"}])
    assert out["turns"] == [[0, "U", 1, "whole", 0, 0]]
    assert (out["state"], out["text"], out["held"]) == ("empty", "", 1)


def test_phrases_whose_turn_node_is_gone_are_counted_apart_and_still_rendered():
    ng, g = _mind()
    turn = ORG.cc_turn_id_of_text("the turn node was pruned")
    g.create_node(turn + "::tree::left behind")          # the phrase remains, the turn's own node does not
    out = ORG.pith_conversation_part(ng, [{"who": "assistant", "text": "the turn node was pruned"}])
    assert out["turns"] == [[0, "A", 2, "whole", 1, 1]]
    assert (out["held"], out["phrases_only"], out["not_held"]) == (0, 1, 0)
    assert "- left behind" in out["text"]


def test_a_bound_that_is_not_a_number_is_said_once(monkeypatch, caplog):
    ng, g = _mind()
    _deposit(g, "t", ["p"])
    ORG._CC_PITH_CONVERSATION_WARNED[1] = False
    monkeypatch.setenv("CC_PITH_CONVERSATION_CHARS", "lots")
    with caplog.at_level("ERROR"):
        a = ORG.pith_conversation_part(ng, [{"who": "human", "text": "t"}])
        ORG.pith_conversation_part(ng, [{"who": "human", "text": "t"}])
    assert a["bound"] == 4600
    assert sum("CC_PITH_CONVERSATION_CHARS" in r.getMessage() for r in caplog.records) == 1


def test_the_read_stirs_nothing():
    ng, g = _mind()
    turn = _deposit(g, "a quiet turn", ["quiet"])
    ids = [turn, turn + "::tree::quiet"]
    before = (g.timestep, [float(g.nodes[i].voltage) for i in ids], len(g.nodes))
    for _ in range(3):
        ORG.pith_conversation_part(ng, [{"who": "human", "text": "a quiet turn"}, {"who": "human", "text": "new text"}])
    assert (g.timestep, [float(g.nodes[i].voltage) for i in ids], len(g.nodes)) == before
    assert ORG.cc_turn_id_of_text("new text") not in g.nodes, "asking about a text deposits nothing"


def test_bad_input_and_a_missing_native_read_say_unavailable_and_never_raise(caplog):
    ng, g = _mind()
    assert ORG.pith_conversation_part(ng, None)["why"] == "no_window"
    assert ORG.pith_conversation_part(ng, "text")["why"] == "no_window"
    assert ORG.pith_conversation_part(ng, [])["state"] == "empty"
    assert ORG.pith_conversation_part(ng, [{"who": "human"}, 7, {"who": "human", "text": ""}])["state"] == "empty"
    ORG._CC_PITH_CONVERSATION_WARNED[0] = False
    old = types.SimpleNamespace(graph=types.SimpleNamespace(nodes={}))
    with caplog.at_level("ERROR"):
        out = ORG.pith_conversation_part(old, [{"who": "human", "text": "x"}])
    assert (out["state"], out["why"]) == ("unavailable", "no_native_read")
    assert any("no turn_phrases read" in r.getMessage() for r in caplog.records), "said, not silent"

    class _Boom:
        def turn_phrases(self, ids):
            raise RuntimeError("boom")
    out = ORG.pith_conversation_part(types.SimpleNamespace(graph=types.SimpleNamespace(nodes=_Boom())),
                                     [{"who": "human", "text": "x"}])
    assert (out["state"], out["why"]) == ("unavailable", "native_read_failed")
