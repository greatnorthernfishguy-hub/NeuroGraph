# ---- Changelog ----
# [2026-12-25 12:58] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: the cause record is saved with the mind
# What: on the real native stores and the normal step: an act said before a save is still in the record after a
#       restore (the mark in force before the restore, and the mark made after it); a current in flight at a save
#       lands after the restore still carrying its cause, a named one and one of the mark's own; the firing ring
#       answers by name after a restore; a waiting piece of the arrival line and the mark already laid by its
#       earlier piece are ONE cause after a restore (the one map); a save with nothing held writes no key.
# Why:  go-live conditions of the door and act record: Josh 12-25 answer 4 (the act record saved with the mind);
#       what-arrived design section 25 (the causes of currents in flight saved and counted); law review 12
#       condition 6 (the ring and the live marks saved by name, re-numbered through one map with the line).
# How:  every case is compared with the same mind run on WITHOUT a save. No skip on a wheel without lived_export:
#       there nothing of the mark is saved and these tests FAIL, as they must.
# -------------------
import pytest

import cc_ng_organism as org
from neuro_foundation import Graph, CheckpointMode

CFG = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
       "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
OWN = 1 << 31


def _env(monkeypatch, line=False):
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "link_stats"):
        pytest.skip("ng_tract without the cause travelling with the spike")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HE_EXPECT_ARRIVED",
              "CC_NG_HOMEO_CAUSE_LOOKBACK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    if line:
        monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", "1")
        monkeypatch.setattr(org, "_CC_ARRIVE_WARNED", [None, False])
    else:
        monkeypatch.delenv("CC_NG_ARRIVE_IN_ORDER", raising=False)


def _bare():
    """a sends to b over a link that takes five steps and is strong enough to fire it; c stands alone."""
    g = Graph(config=dict(CFG), native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "b", "c", "anchor"):
        g.create_node(node_id=nid)
    g.create_synapse("a", "b", weight=3.0 * float(g.nodes["b"].threshold), delay=5)
    g.create_synapse("anchor", "c", weight=0.05, delay=1)
    return g


def _mind(monkeypatch, line=False):
    _env(monkeypatch, line)
    g = _bare()
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    return g


def _fire_a(g, source):
    cur = 2.0 * float(g.nodes["a"].threshold)
    assert org.cc_cause_seed(g, ["a"], [cur], source=source, door="edge", hand="nudge") == 1
    g.stimulate("a", cur)
    g.step()


def _reads(g):
    m = org.cc_cause_mark(g)
    t = int(g.timestep)
    return (t, tuple(m.sources(g.nodes, ["a", "b", "c"], t)), tuple(m.depths(g.nodes, ["a", "b", "c"], t)),
            tuple(m.doors(g.nodes, ["a", "b", "c"], t)), float(g.nodes["b"].last_spike_time))


def _run_on(g, n):
    out = []
    for _ in range(n):
        g.step()
        out.append(_reads(g))
    return out


def _saved_and_back(g, tmp_path, monkeypatch, mark_first, mode=CheckpointMode.FULL):
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, mode)
    h = _bare()
    if mark_first:
        assert org.cc_enable_cause(h) is True
    h.restore(path)
    assert org.cc_enable_cause(h) is True
    return h


@pytest.mark.parametrize("mark_first", [True, False])
def test_a_current_in_flight_at_a_save_lands_with_its_cause_after_the_restore(monkeypatch, tmp_path, mark_first):
    src = org._cc_source_id("turn-1")
    ctl = _mind(monkeypatch)
    _fire_a(ctl, "turn-1")
    _run_on(ctl, 2)
    want = _run_on(ctl, 6)
    assert any(r[1][1] == src and r[2][1] == 1 for r in want), "the rig: b must be marked by a's cause when it lands"

    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    _run_on(g, 2)                                   # a's current is on its way: it lands three steps from here
    h = _saved_and_back(g, tmp_path, monkeypatch, mark_first)
    assert _run_on(h, 6) == want
    st = h.synapses.lived_stats()
    assert st[12] >= 1 and st[13] >= 1 and st[15] == 0      # in flight put back, carrying a cause; nothing waits
    assert g.synapses.lived_stats()[1] >= 1                 # and the save counted what was in flight


def test_an_unnamed_cause_is_one_cause_across_the_mark_and_the_current_in_flight_after_a_restore(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    _fire_a(g, None)                                # a cause of the mark's own
    _run_on(g, 2)
    m = org.cc_cause_mark(g)
    before = m.sources(g.nodes, ["a"], int(g.timestep))[0]
    assert before >= OWN
    h = _saved_and_back(g, tmp_path, monkeypatch, False)
    got = _run_on(h, 4)[-1]
    assert got[1][0] >= OWN and got[1][0] == got[1][1]      # a's mark and what landed on b: the same cause
    # a new unnamed cause laid after the restore is never the restored one's number
    cur = 2.0 * float(h.nodes["c"].threshold)
    assert org.cc_cause_seed(h, ["c"], [cur], door="edge", hand="nudge") == 1
    m2 = org.cc_cause_mark(h)
    assert m2.sources(h.nodes, ["c"], int(h.timestep))[0] not in (got[1][0], -1)


@pytest.mark.parametrize("mark_first", [True, False])
def test_an_act_said_before_a_save_is_in_the_record_after_the_restore(monkeypatch, tmp_path, mark_first):
    g = _mind(monkeypatch)
    at = int(g.timestep)
    assert org.cc_act_said(g, ["a", "c"], cue_cause=4, written_back=True, present_cause=None) == 2
    assert org.cc_act_said(g, ["c"], cue_cause=5, written_back=False, present_cause=None) == 1
    m = org.cc_cause_mark(g)
    want = m.acts(g.nodes, ["a", "c"], at, 50)
    assert want == [[(at, 4, -1, 1)], [(at, 4, -1, 1), (at, 5, -1, 0)]]
    h = _saved_and_back(g, tmp_path, monkeypatch, mark_first)
    m2 = org.cc_cause_mark(h)
    assert m2.acts(h.nodes, ["a", "c"], at, 50) == want
    assert org.cc_cause_stats(h)["act_events_held"] == 2
    assert h.synapses.lived_stats()[10] == 2


def test_the_firing_ring_answers_by_name_after_a_restore(monkeypatch, tmp_path):
    src = org._cc_source_id("turn-1")
    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    t = int(g.timestep)
    m = org.cc_cause_mark(g)
    assert m.fired_source("a", t, 7, g.nodes) == src
    h = _saved_and_back(g, tmp_path, monkeypatch, False)
    m2 = org.cc_cause_mark(h)
    assert m2.fired_source("a", t, 7, h.nodes) == src
    assert m2.fired_source("b", t, 7, h.nodes) == -1


def test_a_waiting_piece_and_the_mark_its_earlier_piece_laid_are_one_cause_after_a_restore(monkeypatch, tmp_path):
    """Law review 12 condition 6: 'through ONE map shared by the restored ring and the restored line'."""
    g = _mind(monkeypatch, line=True)
    pieces = [[(n, 1.6 * float(g.nodes[n].threshold))] for n in ("a", "c")]
    assert org.cc_arrive(g, pieces, source=None, door="edge", hand="nudge") == 2
    g.step()                                        # a's piece is released: a carries the arrival's own number
    m = org.cc_cause_mark(g)
    own = m.sources(g.nodes, ["a"], int(g.timestep))[0]
    assert own >= OWN
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, CheckpointMode.FULL)
    h = _bare()
    h.restore(path)
    assert org.cc_enable_cause(h) is True
    h.step()
    h.step()
    m2 = org.cc_cause_mark(h)
    a, c = m2.sources(h.nodes, ["a", "c"], int(h.timestep))
    assert a >= OWN and a == c


def test_a_save_with_nothing_held_writes_no_key_and_an_incremental_always_says(monkeypatch):
    g = _mind(monkeypatch)
    assert "cause_record" not in g._serialize_full()
    inc = g._serialize_incremental()["cause_record"]
    assert inc["flight"] == [] and inc["mark"][2:] == [[], [], [], [], [], []]
    assert org.cc_act_said(g, ["a"], cue_cause=4, written_back=True, present_cause=None) == 1
    full = g._serialize_full()["cause_record"]
    assert [a[4] for a in full["mark"][7]] == [["a"]]


def test_a_full_checkpoint_without_the_key_leaves_no_earlier_record_behind(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, CheckpointMode.FULL)         # nothing held
    at = int(g.timestep)
    assert org.cc_act_said(g, ["a"], cue_cause=4, written_back=True, present_cause=None) == 1
    g.restore(path)                                 # in place: the act was said after the save
    assert org.cc_enable_cause(g) is True
    assert org.cc_cause_mark(g).acts(g.nodes, ["a"], at, 50) == [[]]
    assert org.cc_cause_stats(g)["act_events_held"] == 0


def test_the_ids_of_who_i_am_are_the_nodes_its_text_is_rendered_from_in_its_order():
    """A session start's act names these (what-arrived design section 12, a go-live condition)."""
    from types import SimpleNamespace as NS
    nodes = {"n1": NS(metadata={"constitutional": True, "core_text": "second", "spine_order": 2}),
             "n2": NS(metadata={"constitutional": True, "selfcap": True, "core_text": "a capability"}),
             "n3": NS(metadata={"constitutional": True, "_forest_content": "first", "spine_order": 1}),
             "n4": NS(metadata={"constitutional": True, "core_text": "  "}),
             "n5": NS(metadata={"core_text": "not constitutional"})}
    g = NS(nodes=nodes)
    assert org.render_constitutional_core(g) == "## Who I Am\n- first\n- second"
    assert org.constitutional_core_ids(g) == ["n3", "n1"]
    assert org.constitutional_core_ids(NS(nodes=None)) == []


def test_a_step_the_native_delivery_declines_keeps_the_causes_of_currents_still_on_their_way(monkeypatch):
    """[2026-12-25, outside review of the landing, finding 1] One step whose delivery the native pass declines (a
    value held aside on a node that has nothing to do with it) took the cause from EVERY current still in flight:
    a's current landed three steps later and fired b with no cause."""
    src = org._cc_source_id("turn-1")
    ctl = _mind(monkeypatch)
    _fire_a(ctl, "turn-1")
    want = _run_on(ctl, 8)
    assert any(r[1][1] == src and r[2][1] == 1 for r in want), "the rig: b must be marked by a's cause when it lands"

    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    got = _run_on(g, 1)
    before = int(g.__dict__.get("_prop_is_native", False))
    g.nodes["c"].intrinsic_excitability = 1         # an int: held aside, and this step's delivery is declined
    got += _run_on(g, 1)
    assert before == 1 and not g.__dict__.get("_prop_is_native"), "the rig: this step's delivery must be declined"
    g.nodes["c"].intrinsic_excitability = 1.0
    got += _run_on(g, 6)
    assert [(r[1][1], r[2][1], r[4]) for r in got] == [(r[1][1], r[2][1], r[4]) for r in want]


@pytest.mark.parametrize("what", ["short mark row", "current not a number", "not a table"])
def test_a_cause_record_that_cannot_be_read_does_not_fail_the_restore(monkeypatch, tmp_path, what):
    """[2026-12-25, outside review of the landing, finding 5] The rows were turned back outside the restore's own
    guard: one bad row raised out of the restore after the graph was rebuilt. The record is dropped, said and
    counted, and the restore goes on (the arrival line by itself)."""
    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    _run_on(g, 2)
    import msgpack
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, CheckpointMode.FULL)
    with open(path, "rb") as f:
        data = msgpack.unpackb(f.read(), raw=False, strict_map_key=False)
    rec = data["cause_record"]
    assert rec["flight"], "the rig: a current must be in flight"
    if what == "short mark row":
        rec["mark"][6] = [[1.0, 2]]
    elif what == "current not a number":
        rec["flight"][0][1][0][1] = "much"
    else:
        data["cause_record"] = {"mark": 7, "flight": 3}
    with open(path, "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    h = _bare()
    assert org.cc_enable_cause(h) is True
    h.restore(path)
    assert h.__dict__.get("_cause_record_dropped_at_restore") == 1
    assert int(h.timestep) == int(g.timestep)
    assert h.synapses.lived_stats()[12] == 0        # nothing of the bad record was put back
    for _ in range(4):
        h.step()                                    # and the mind steps on


def test_a_waiting_piece_and_its_mark_are_still_one_cause_after_a_second_save_and_restore(monkeypatch, tmp_path):
    """[2026-12-25, outside review of the landing, finding 6] After a restore the mark's records carry the cause's new
    number and the waiting arrival still its set-aside one. A save taken then wrote them as two groups: two causes
    after the next restore."""
    g = _mind(monkeypatch, line=True)
    pieces = [[(n, 1.6 * float(g.nodes[n].threshold))] for n in ("a", "c")]
    assert org.cc_arrive(g, pieces, source=None, door="edge", hand="nudge") == 2
    g.step()                                        # a's piece is released; c's waits
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, CheckpointMode.FULL)
    h = _bare()
    h.restore(path)
    assert org.cc_enable_cause(h) is True           # the mark's records are back under a fresh number; c's piece waits
    path2 = str(tmp_path / "m2.msgpack")
    h.checkpoint(path2, CheckpointMode.FULL)        # saved again before anything is released
    k = _bare()
    k.restore(path2)
    assert org.cc_enable_cause(k) is True
    k.step()
    k.step()
    a, c = org.cc_cause_mark(k).sources(k.nodes, ["a", "c"], int(k.timestep))
    assert a >= OWN and a == c


def test_a_save_taken_while_a_restored_record_waits_for_its_mark_still_holds_the_record(monkeypatch, tmp_path):
    """[2026-12-25, outside review of the landing, finding 9] A restore with no mark in force keeps the record
    waiting for one. A save taken then wrote an empty record, and a restore from THAT save replaced it by nothing."""
    ctl = _mind(monkeypatch)
    _fire_a(ctl, "turn-1")
    _run_on(ctl, 2)
    want = _run_on(ctl, 6)

    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    _run_on(g, 2)
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path, CheckpointMode.FULL)
    h = _bare()
    h.restore(path)                                 # no mark in force: the record waits
    assert h.synapses.lived_stats()[15] >= 1
    path2 = str(tmp_path / "m2.msgpack")
    h.checkpoint(path2, CheckpointMode.FULL)        # a save while it waits
    k = _bare()
    assert org.cc_enable_cause(k) is True
    k.restore(path2)
    assert org.cc_enable_cause(k) is True
    assert _run_on(k, 6) == want


def test_what_drove_a_firing_before_the_save_is_still_answered_after_the_restore(monkeypatch, tmp_path):
    """[2026-12-25, outside review of the landing, finding 10] driven() asked the node's firing record of THIS
    process, which starts empty at a restore: a restored, still living driving cause answered -1."""
    src = org._cc_source_id("turn-1")
    g = _mind(monkeypatch)
    _fire_a(g, "turn-1")
    _run_on(g, 7)                                   # a's current has landed and fired b
    assert org.cc_cause_mark(g).driven(g.nodes, ["a", "b"]) == [src, src], "the rig: b must be driven by a's cause"
    h = _saved_and_back(g, tmp_path, monkeypatch, True)
    assert org.cc_cause_mark(h).driven(h.nodes, ["a", "b", "c"]) == [src, src, -1]
