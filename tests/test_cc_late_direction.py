# ---- Changelog ----
# [2027-01-01] DudeMan CC (Claude Opus 5.6, laptop; rework stage 5, "the late direction, at its source") -- CREATE
# What: with the native node store owning the directions, every place in cc_ng_organism.py that stamps a direction (the
#       deposit, the concept's row, the migration of an old list, the stamp from a node's own content) puts it into the
#       STORE at that moment; each of the two undos (a turn's rollback, a concept's journal) puts the store's copy back;
#       and after a run that stamps at all four, with steps between, a whole-store adopt finds nothing left to move.
#       Store not adopted: the direction is in the dict, as before.
# Why:  the store heard of a new direction only at the next autosave's sweep, so a node that fired before it had none.
# How:  a real Graph on the native stores, made vectors, the dual pass's own adapter.
# -------------------
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import cc_ng_organism as org
import neuro_foundation as nf
from universal_ingestor import SimpleVectorDB

KEY = "poincare_dir"


def _unit(*xs):
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


A, A2, B, C = _unit(1, 0, 0, 0), _unit(1, 0.3, 0, 0), _unit(0, 1, 0, 0), _unit(0, 0, 1, 0)


def _packed(v):
    return nf.pack_poincare_dir(org._cc_embed_to_poincare_dir(v))


def _graph(adopted=True):
    old = (nf._NATIVE_NODE_STORE_DEFAULT, nf._NATIVE_HYPEREDGE_STORE_DEFAULT)
    nf.set_native_node_store_default(True)
    nf.set_native_hyperedge_store_default(True)
    try:
        g = nf.Graph()
    finally:
        nf.set_native_node_store_default(old[0])
        nf.set_native_hyperedge_store_default(old[1])
    if adopted:
        g.nodes.pdir_adopt()
        assert g.nodes.pdir_on is True
    return g


@pytest.fixture(autouse=True)
def _concepts_on(monkeypatch):
    monkeypatch.setenv("CC_NG_CONCEPTS", "1")
    monkeypatch.setattr(org, "_cc_concept_centre", lambda dim: np.zeros(dim, dtype=np.float32))
    fake = types.ModuleType("ng_embed")
    fake.embed = lambda text: C
    monkeypatch.setitem(sys.modules, "ng_embed", fake)


def _in_store(g, nid, vec):
    """The store holds exactly this direction, and the dict holds only the key's place."""
    assert g.nodes.pdir_has(nid) and g.nodes.pdir_bytes(nid) == _packed(vec)
    assert g.nodes[nid].metadata[KEY] is None
    assert nf.node_poincare_dir(g.nodes[nid]).tobytes() == _packed(vec)


def _tree(eco, nid, vec, name):
    eco.deposit(nid, vec, name, {"cc": True, "_tree_concept": True, "_concept": name}, kind="tree")


def _recognise(g, vdb, nid, journal):
    with g._step_lock:
        return org._cc_concept_recognize_tree(g, vdb, nid, org.cc_concept_params(), journal, encoding=True)


def _concept(g):
    return next(n for n, node in g.nodes.items() if node.metadata.get("_cc_concept"))


# ---- each site, at once ----

@pytest.mark.parametrize("slim", [False, True])
def test_a_deposit_puts_the_direction_into_the_store(monkeypatch, slim):
    monkeypatch.setattr(org, "VDB_META_SLIM", slim)
    g, vdb = _graph(), SimpleVectorDB()
    org._cc_deposit_memory_node(g, vdb, "n", A, "text", {"cc": True})
    _in_store(g, "n", A)
    org._cc_deposit_memory_node(g, vdb, "n", B, "text", {"cc": True})          # a repeat re-stamps
    _in_store(g, "n", B)


def test_a_founded_and_a_moved_concept_have_it_in_the_store():
    g, vdb = _graph(), SimpleVectorDB()
    eco = org._CCConversationalDualPassEco(g, vdb)
    _tree(eco, "f::tree::a", A, "a")
    assert _recognise(g, vdb, "f::tree::a", []) == "created"
    cid = _concept(g)
    _in_store(g, cid, A)
    _tree(eco, "f::tree::a2", A2, "a2")
    assert _recognise(g, vdb, "f::tree::a2", []) == "matched"
    moved = np.asarray(vdb.get(cid)["embedding"])
    assert not np.array_equal(moved, A)
    assert np.allclose(nf.node_poincare_dir(g.nodes[cid]), moved, atol=1e-5)
    assert g.nodes.pdir_has(cid) and g.nodes[cid].metadata[KEY] is None


def test_an_old_list_is_migrated_into_the_store():
    g = _graph()
    g.create_node(node_id="old", metadata={KEY: [float(x) for x in B], "later": 1})
    assert not g.nodes.pdir_has("old")
    assert org.cc_stamp_missing_geometry(g) == 1
    _in_store(g, "old", B)
    assert list(g.nodes["old"].metadata) == [KEY, "later"]                     # the key kept its place


def test_a_stamp_from_content_goes_into_the_store():
    g = _graph()
    g.create_node(node_id="w", metadata={"want_text": "a want"})
    assert org.cc_stamp_missing_geometry(g) == 1
    _in_store(g, "w", C)
    assert org.cc_stamp_missing_geometry(g) == 0                               # and it is found there the next time


# ---- the two undos ----

@pytest.mark.parametrize("before", ["in_store", "absent", "old_list"])
def test_a_rolled_back_repeat_puts_the_stores_copy_back(before):
    g, vdb = _graph(), SimpleVectorDB()
    org._cc_deposit_memory_node(g, vdb, "n", A, "text", {"cc": True})
    if before != "in_store":
        g.nodes.pdir_del("n")
        g.nodes["n"].metadata.pop(KEY)
        if before == "old_list":
            g.nodes["n"].metadata[KEY] = [0.0, 1.0, 0.0, 0.0]
    was = dict(g.nodes["n"].metadata)
    eco = org._CCConversationalDualPassEco(g, vdb)
    eco.deposit("n", B, "text", {"cc": True})
    _in_store(g, "n", B)
    eco.deposit("n", C, "text", {"cc": True})                                  # twice in one turn: back to the FIRST state
    assert eco.rollback() is True
    assert dict(g.nodes["n"].metadata) == was
    if before == "in_store":
        _in_store(g, "n", A)
    else:
        assert not g.nodes.pdir_has("n") and g.nodes.pdir_count() == 0


def test_a_rollback_leaves_a_direction_another_writer_set_since():
    g, vdb = _graph(), SimpleVectorDB()
    org._cc_deposit_memory_node(g, vdb, "n", A, "text", {"cc": True})
    eco = org._CCConversationalDualPassEco(g, vdb)
    eco.deposit("n", B, "text", {"cc": True})
    g.nodes.pdir_set("n", _packed(C))
    assert eco.rollback() is True
    _in_store(g, "n", C)


def test_an_undone_concept_move_puts_the_stores_copy_back():
    g, vdb = _graph(), SimpleVectorDB()
    eco = org._CCConversationalDualPassEco(g, vdb)
    _tree(eco, "f::tree::a", A, "a")
    _recognise(g, vdb, "f::tree::a", [])
    cid = _concept(g)
    was, journal = dict(g.nodes[cid].metadata), []
    _tree(eco, "f::tree::a2", A2, "a2")
    assert _recognise(g, vdb, "f::tree::a2", journal) == "matched"
    assert g.nodes.pdir_bytes(cid) != _packed(A)
    assert org._cc_concept_undo(g, vdb, journal) is True
    _in_store(g, cid, A)
    assert dict(g.nodes[cid].metadata) == was


def test_an_undone_concept_move_restores_an_old_list():
    g, vdb = _graph(), SimpleVectorDB()
    eco = org._CCConversationalDualPassEco(g, vdb)
    _tree(eco, "f::tree::a", A, "a")
    _recognise(g, vdb, "f::tree::a", [])
    cid = _concept(g)
    g.nodes.pdir_del(cid)
    g.nodes[cid].metadata[KEY] = [1.0, 0.0, 0.0, 0.0]
    journal = []
    _tree(eco, "f::tree::a2", A2, "a2")
    _recognise(g, vdb, "f::tree::a2", journal)
    assert g.nodes.pdir_has(cid)
    assert org._cc_concept_undo(g, vdb, journal) is True
    assert g.nodes[cid].metadata[KEY] == [1.0, 0.0, 0.0, 0.0] and not g.nodes.pdir_has(cid)


# ---- a run over every site leaves a whole-store adopt nothing to move ----

def _run_every_site(g, vdb):
    g.create_node(node_id="old", metadata={KEY: [float(x) for x in B]})
    g.create_node(node_id="w", metadata={"want_text": "a want"})
    eco = org._CCConversationalDualPassEco(g, vdb)
    for i, (vec, name) in enumerate([(A, "a"), (A2, "a2"), (B, "b"), (A, "a")]):
        nid = "f%d::tree::%s" % (i, name)
        _tree(eco, nid, vec, name)
        _recognise(g, vdb, nid, [])
        g.step()
    _tree(eco, "f0::tree::a", A, "a")                                          # an exact repeat
    assert org.cc_stamp_missing_geometry(g) == 2
    g.step()
    back = org._CCConversationalDualPassEco(g, vdb)
    _tree(back, "f0::tree::a", C, "a")
    assert back.rollback() is True
    return [n for n in g.nodes.keys()]


def test_after_a_run_over_every_site_there_is_nothing_left_to_move():
    g, vdb = _graph(), SimpleVectorDB()
    ids = _run_every_site(g, vdb)
    assert len(ids) == 8 and all(g.nodes.pdir_has(n) for n in ids)             # 4 phrases, 2 concepts, the list, the want
    assert g.nodes.pdir_adopt() == 0                                           # the whole-store adopt: what the sweep called


def test_store_not_adopted_the_direction_is_in_the_dict_and_the_same():
    g, h = _graph(), _graph(adopted=False)
    ids = _run_every_site(g, SimpleVectorDB())
    assert _run_every_site(h, SimpleVectorDB()) == ids
    assert h.nodes.pdir_on is False and h.nodes.pdir_count() == 0
    for n in ids:
        assert type(h.nodes[n].metadata[KEY]) is bytes
        assert h.nodes[n].metadata[KEY] == g.nodes.pdir_bytes(n)
        assert list(h.nodes[n].metadata) == list(g.nodes[n].metadata)          # the same keys in the same places
