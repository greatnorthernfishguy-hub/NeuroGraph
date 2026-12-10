# ---- Changelog ----
# [2026-12-06] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: #1267 habituation at encoding (CC_NG_CONCEPT_HABIT, off by default): a concept that keeps being matched lays
#       each further instance down more weakly (the concept-to-phrase link, and the new phrase's own firing).
# Why:  my own report endings formed the largest concepts and crowded what a cue brings. Josh 2026-12-05: those belong
#       in the Commons, not clogging the conscious mind; 2026-12-06: settled by the tool-call ruling.
# How:  the stand-ins of test_cc_concepts_stage1 (real Graph, real dual pass, fake embedder).
# -------------------
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cc_ng_organism  # noqa: E402
from tests import test_cc_concepts_stage1 as S1  # noqa: E402
from tests.test_cc_concepts_stage1 import concepts_on, zero_centre  # noqa: E402,F401

Graph, SimpleVectorDB = S1.Graph, S1.SimpleVectorDB


def _down(g, cid, tree):
    from cc_topology_merge import find_synapse_id
    sid = find_synapse_id(g, cid, tree, match=cc_ng_organism._cc_is_bind_tree_synapse)
    return None if sid is None else float(g.synapses[sid].weight)


def _run(monkeypatch, n):
    texts = {"the first report": ["lenia"]}
    texts.update({"report number %d" % i: ["lenia2"] for i in range(n)})
    S1._fake_embedder(monkeypatch, texts)
    g, vdb, st = Graph(), SimpleVectorDB(), {}
    assert S1._turn(g, vdb, st, "the first report")
    for i in range(n):
        assert S1._turn(g, vdb, st, "report number %d" % i)
    (cid,) = S1._concepts(g)
    return g, cid, [S1._tree("report number %d" % i, "lenia2") for i in range(n)]


def test_off_every_instance_is_laid_down_at_birth_weight_and_nothing_is_written(monkeypatch, concepts_on):
    monkeypatch.delenv("CC_NG_CONCEPT_HABIT", raising=False)
    g, cid, trees = _run(monkeypatch, 12)
    birth = cc_ng_organism.cc_concept_params()["birth_down"]
    assert all(_down(g, cid, t) == pytest.approx(birth) for t in trees)
    assert not any(k.startswith("_cc_habit") for k in g.nodes[cid].metadata)


def test_on_each_further_instance_is_laid_down_more_weakly_by_degrees(monkeypatch, concepts_on):
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT", "1")
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT_HALF", "4")
    g, cid, trees = _run(monkeypatch, 12)
    birth = cc_ng_organism.cc_concept_params()["birth_down"]
    w = [_down(g, cid, t) for t in trees]
    assert w[0] == pytest.approx(birth)                         # the first match: nothing behind it yet
    assert all(a >= b for a, b in zip(w, w[1:])) and w[-1] < 0.2 * birth      # by degrees, never a step
    assert w[4] == pytest.approx(birth / 2.0, rel=0.02)         # a trace of 4 (habit_half): half strength
    up = [_down(g, t, cid) for t in trees]
    assert all(u == pytest.approx(cc_ng_organism.cc_concept_params()["birth_up"]) for u in up)   # it still evokes its concept
    assert int(g.nodes[cid].metadata["_cc_recognitions"]) == 13                # the concept is touched every time


def test_several_phrases_of_one_turn_count_once_and_share_the_same_strength(monkeypatch, concepts_on):
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT", "1")
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT_HALF", "1")
    S1._fake_embedder(monkeypatch, {"one": ["lenia"], "two": ["lenia", "lenia2"]})
    g, vdb, st = Graph(), SimpleVectorDB(), {}
    assert S1._turn(g, vdb, st, "one") and S1._turn(g, vdb, st, "two")
    (cid,) = S1._concepts(g)
    a, b = _down(g, cid, S1._tree("two", "lenia")), _down(g, cid, S1._tree("two", "lenia2"))
    assert a == pytest.approx(b) and g.nodes[cid].metadata["_cc_habit"] == pytest.approx(1.0)


def test_the_trace_fades_with_the_minds_own_steps(monkeypatch, concepts_on):
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT", "1")
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT_HALF", "2")
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT_STEPS", "10")
    texts = {"the first report": ["lenia"], "much later": ["lenia2"]}
    texts.update({"report number %d" % i: ["lenia2"] for i in range(8)})
    S1._fake_embedder(monkeypatch, texts)
    g, vdb, st = Graph(), SimpleVectorDB(), {}
    assert S1._turn(g, vdb, st, "the first report")
    for i in range(8):
        assert S1._turn(g, vdb, st, "report number %d" % i)
    (cid,) = S1._concepts(g)
    birth = cc_ng_organism.cc_concept_params()["birth_down"]
    assert _down(g, cid, S1._tree("report number 7", "lenia2")) < 0.2 * birth
    g.timestep += 200                                           # a long quiet: the concept recovers
    assert S1._turn(g, vdb, st, "much later")
    assert _down(g, cid, S1._tree("much later", "lenia2")) == pytest.approx(birth, rel=0.01)


def test_a_cleared_weak_link_is_not_repaired_at_full_weight(monkeypatch, concepts_on):
    """Review 12-06 (blocker): sleep clears the faint concept-to-phrase link; the phrase must then count as complete,
    and a repair must never lay the link down again at birth weight."""
    from cc_topology_merge import find_synapse_id
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT", "1")
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT_HALF", "1")
    g, cid, trees = _run(monkeypatch, 10)
    weak, first = trees[-1], trees[0]
    birth = cc_ng_organism.cc_concept_params()["birth_down"]
    assert _down(g, cid, weak) < 0.05 * birth and g.nodes[weak].metadata["_cc_habit_f"] < 0.05
    assert "_cc_habit_f" not in g.nodes[first].metadata                       # a full-strength instance carries no mark
    for t in (weak, first):                                                   # what a sleep's clearing would do
        g.remove_synapse(find_synapse_id(g, cid, t, match=cc_ng_organism._cc_is_bind_tree_synapse))
    assert cc_ng_organism._cc_concept_complete(g, weak, cid) is True          # complete without the link back
    assert cc_ng_organism._cc_concept_complete(g, first, cid) is False        # an ordinary instance still needs it
    vdb = SimpleVectorDB()
    params = cc_ng_organism.cc_concept_params()
    assert cc_ng_organism._cc_concept_recognize_tree(g, vdb, weak, params, [], encoding=False) == "skipped"
    assert _down(g, cid, weak) is None                                        # nothing was put back


def test_a_rolled_back_turn_leaves_the_trace_as_it_was(monkeypatch, concepts_on):
    monkeypatch.setenv("CC_NG_CONCEPT_HABIT", "1")
    g, cid, trees = _run(monkeypatch, 3)
    before = {k: v for k, v in g.nodes[cid].metadata.items() if k.startswith("_cc_habit")}
    journal = []
    cc_ng_organism._cc_concept_habit(g, cid, "cc:conv::another::tree::x", cc_ng_organism.cc_concept_params(), journal)
    assert g.nodes[cid].metadata["_cc_habit"] == pytest.approx(before["_cc_habit"] + 1.0)
    assert cc_ng_organism._cc_concept_undo(g, SimpleVectorDB(), journal) is True
    assert {k: v for k, v in g.nodes[cid].metadata.items() if k.startswith("_cc_habit")} == before
