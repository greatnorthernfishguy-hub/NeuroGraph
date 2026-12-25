# ---- Changelog ----
# [2026-12-25 03:22] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: the section 5 rig of the arrival line
# What: on the real native stores and the normal step, a handful of cells with no links between them: an arrival's
#       pieces handed to cc_arrive land one step apart in the order given, under one cause, door and hand; a released
#       piece leaves the record a seed laid by hand leaves; a declined step, a gone node, a re-made node, a save and
#       restore, two arrivals at once, a stopped clock and a sleeping mind, case by case; the switch off and refused.
# Why:  Josh 2026-12-24 "I want to emulate what a real brain does, fundamentally, here. Using the tools the SNN has."
#       Design: docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md section 5 (cases 1, 3 to 8,
#       10). Case 2 and the controlled exchange (5.1) read LEARNING and are their own file.
# How:  no skip on a wheel without the line: there the engine refuses and these tests FAIL, as they must.
# -------------------
import pytest

import cc_ng_organism as org
from neuro_foundation import Graph

CELLS = ("a", "b", "c", "d", "e", "f")


def _mind(monkeypatch, on="1", native=True):
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "door_stats"):
        pytest.skip("ng_tract without the door record")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HE_EXPECT_ARRIVED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    if on is None:
        monkeypatch.delenv("CC_NG_ARRIVE_IN_ORDER", raising=False)
    else:
        monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", on)
    monkeypatch.setattr(org, "_CC_ARRIVE_WARNED", [None, False])
    monkeypatch.setattr(org, "_CC_ARRIVE_COUNTS", {k: 0 for k in org._CC_ARRIVE_COUNTS})
    cfg = {"native_propagation_enabled": native, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in CELLS:
        g.create_node(node_id=nid)
    g.create_node(node_id="anchor")                 # never fires: it only keeps the unlinked cells from being collected
    for nid in CELLS:
        g.create_synapse("anchor", nid, weight=0.05, delay=1)
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    return g


def _cur(g, nid, k=1.6):
    return k * float(g.nodes[nid].threshold)


def _pieces(g, *names):
    """One piece per name; a name of several letters is one piece of several cells stimulated together."""
    return [[(ch, _cur(g, ch)) for ch in name] for name in names]


def _run(g, steps):
    """Step `steps` times; returns {cell: [the steps it fired on]}."""
    fired = {}
    for _ in range(steps):
        r = g.step()
        for nid in (r.fired_node_ids or []):
            if nid in CELLS:
                fired.setdefault(nid, []).append(int(g.timestep))
    return fired


def _st(g):
    return {k[7:]: v for k, v in org.cc_cause_stats(g).items() if k.startswith("arrive_")}


def _events(g, ids, back=40):
    mark = g.__dict__["_cc_cause_state"][1]
    return mark.arrivals(g.nodes, list(ids), int(g.timestep), back)


def test_the_line_is_in_force_and_says_so(monkeypatch):
    g = _mind(monkeypatch)
    s = _st(g)
    assert s["asked"] == 1 and s["in_force"] is True and s["refused"] is None
    assert s["pieces_waiting"] == 0 and s["held"] is False


def test_three_pieces_land_one_step_apart_in_the_order_given_under_one_cause(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    assert _st(g)["pieces_waiting"] == 3
    fired = _run(g, 6)
    assert fired == {"a": [t0 + 1], "b": [t0 + 2], "c": [t0 + 3]}
    ev = _events(g, "abc")
    src = org._cc_source_id("turn-1")
    assert [e[-1] for e in ev] == [(t0, src, 1, 1), (t0 + 1, src, 1, 1), (t0 + 2, src, 1, 1)]
    s = _st(g)
    assert (s["arrivals_handed_over"], s["pieces_handed_over"], s["items_handed_over"]) == (1, 3, 3)
    assert (s["pieces_released"], s["items_landed"], s["pieces_waiting"], s["arrivals_waiting"]) == (3, 3, 0, 0)
    assert s["pieces_from_the_edge"] == 3 and s["pieces_by_nudge"] == 3
    assert s["steps_with_two_causes_released"] == 0 and s["oldest_waiting_seconds"] == -1.0


def test_the_same_three_laid_by_hand_in_one_hold_are_one_moment(monkeypatch):
    """Today's shape, for contrast: the three are stimulated and seeded together and fire on one step."""
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    for nid in "abc":
        cur = _cur(g, nid, 2.0)
        assert org.cc_cause_seed(g, [nid], [cur], source="turn-1", door="edge", hand="nudge") == 1
        g.stimulate(nid, cur)
    fired = _run(g, 4)
    assert fired == {"a": [t0 + 1], "b": [t0 + 1], "c": [t0 + 1]}


def test_a_released_piece_leaves_the_record_a_seed_laid_by_hand_leaves(monkeypatch):
    g = _mind(monkeypatch)
    h = _mind(monkeypatch)
    assert int(g.timestep) == int(h.timestep)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a"), source="turn-1", door="edge", hand="deposit") == 1
    cur = _cur(h, "a")
    assert org.cc_cause_seed(h, ["a"], [cur], source="turn-1", door="edge", hand="deposit") == 1
    _run(g, 1)
    _run(h, 1)
    assert _events(g, "a") == _events(h, "a") == [[(t0, org._cc_source_id("turn-1"), 1, 2)]]
    mg, mh = g.__dict__["_cc_cause_state"][1], h.__dict__["_cc_cause_state"][1]
    assert mg.depths(g.nodes, ["a"], int(g.timestep)) == mh.depths(h.nodes, ["a"], int(h.timestep)) == [0]
    assert mg.sources(g.nodes, ["a"], int(g.timestep)) == mh.sources(h.nodes, ["a"], int(h.timestep))
    assert mg.door_stats()[:2] == mh.door_stats()[:2]


def test_nothing_lands_while_the_clock_does_not_step(monkeypatch):
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 2
    for _ in range(3):
        s = _st(g)
        assert (s["pieces_waiting"], s["pieces_released"]) == (2, 0)
    assert _events(g, "ab") == [[], []]
    assert float(g.nodes["a"].voltage) < 0.5 * float(g.nodes["a"].threshold)
    assert _st(g)["oldest_waiting_seconds"] >= 0.0


def test_a_declined_step_releases_nothing_and_every_later_piece_moves_one_step(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    fired = _run(g, 1)                              # a
    was = float(g.nodes["f"].intrinsic_excitability)
    g.nodes["f"].intrinsic_excitability = 1         # an int: kept exactly, outside the column, so the native pass declines
    before = _st(g)["steps_held_by_a_declined_step"]
    for k, v in _run(g, 2).items():
        fired.setdefault(k, []).extend(v)
    held = _st(g)["steps_held_by_a_declined_step"] - before
    assert held == 2, "the rig did not make the delivery pass decline (held %d)" % held
    g.nodes["f"].intrinsic_excitability = was
    for k, v in _run(g, 4).items():
        fired.setdefault(k, []).extend(v)
    assert fired == {"a": [t0 + 1], "b": [t0 + 4], "c": [t0 + 5]}      # never two pieces on one step
    s = _st(g)
    assert (s["pieces_released"], s["items_landed"], s["pieces_waiting"]) == (3, 3, 0)


def test_a_gone_node_receives_nothing_and_a_node_made_again_under_its_name_receives(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c", "d"), source="turn-1", door="edge", hand="nudge") == 4
    g.remove_node("b")
    fired = _run(g, 2)                              # a lands; b's piece is released onto nothing
    assert fired == {"a": [t0 + 1]}
    assert _st(g)["items_whose_node_was_gone"] == 1
    g.remove_node("d")
    g.create_node(node_id="d")
    g.create_synapse("anchor", "d", weight=0.05, delay=1)
    for k, v in _run(g, 3).items():
        fired.setdefault(k, []).extend(v)
    assert fired == {"a": [t0 + 1], "c": [t0 + 3], "d": [t0 + 4]}
    s = _st(g)
    assert (s["pieces_released"], s["items_landed"], s["items_whose_node_was_gone"]) == (4, 3, 1)


def test_two_arrivals_at_once_keep_each_their_own_order_and_the_overlap_is_counted(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    assert org.cc_arrive(g, _pieces(g, "d", "e"), source="turn-2", door="edge", hand="deposit") == 2
    fired = _run(g, 5)
    assert fired == {"a": [t0 + 1], "d": [t0 + 1], "b": [t0 + 2], "e": [t0 + 2], "c": [t0 + 3]}
    ev = _events(g, "ad")
    assert ev[0][-1][1] == org._cc_source_id("turn-1") and ev[1][-1][1] == org._cc_source_id("turn-2")
    s = _st(g)
    assert s["steps_with_two_causes_released"] == 2
    assert s["arrivals_handed_over_while_pieces_waited"] == 1 and s["pieces_waiting_at_those_moments"] == 3
    assert s["longest_line_in_pieces"] == 5


def test_pieces_handed_over_while_the_mind_sleeps_are_held_and_land_in_order_on_waking(monkeypatch):
    g = _mind(monkeypatch)
    assert org.cc_arrive_hold(g, True) is False
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 2
    assert _run(g, 3) == {}
    s = _st(g)
    assert (s["steps_held_asleep"], s["pieces_waiting"], s["pieces_released"], s["held"]) == (3, 2, 0, True)
    assert org.cc_arrive_hold(g, False) is True
    t1 = int(g.timestep)
    assert _run(g, 3) == {"a": [t1 + 1], "b": [t1 + 2]}


def test_the_replay_half_of_a_sleep_puts_the_hold_back_as_it_found_it(monkeypatch):
    g = _mind(monkeypatch)
    org.cc_sleep_replay(g, 0)
    assert _st(g)["held"] is False
    org.cc_arrive_hold(g, True)
    org.cc_sleep_replay(g, 0)
    assert _st(g)["held"] is True


def test_waiting_pieces_are_saved_with_the_mind_and_come_back_in_order(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    assert _run(g, 1) == {"a": [t0 + 1]}
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    assert _st(g)["pieces_saved"] == 2
    assert _run(g, 3) == {"b": [t0 + 2], "c": [t0 + 3]}          # the save left the line as it was
    assert org.cc_arrive(g, _pieces(g, "e"), source="turn-9", door="edge", hand="nudge") == 1
    g.restore(path)                                              # back to: a landed, b and c waiting, e never came
    assert int(g.timestep) == t0 + 1
    org.cc_enable_cause(g)
    s = _st(g)
    assert (s["pieces_waiting"], s["arrivals_waiting"], s["pieces_restored"]) == (2, 1, 2)
    fired = _run(g, 4)
    assert fired == {"b": [t0 + 2], "c": [t0 + 3]}
    src = org._cc_source_id("turn-1")
    assert [e[-1] for e in _events(g, "bc")] == [(t0 + 1, src, 1, 1), (t0 + 2, src, 1, 1)]


def test_a_mind_with_nothing_waiting_writes_no_key_and_a_restore_of_it_empties_the_line(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    assert "arrival_line" not in g._serialize_full()
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 2
    assert "arrival_line" in g._serialize_full()
    g.restore(path)
    org.cc_enable_cause(g)
    assert _st(g)["pieces_waiting"] == 0
    assert _run(g, 3) == {}


def test_items_with_no_current_and_empty_pieces_are_left_out_and_counted(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    pieces = [[("a", _cur(g, "a")), ("b", 0.0)], [("c", -1.0)], [], [("d", _cur(g, "d"))]]
    assert org.cc_arrive(g, pieces, source="turn-1", door="edge", hand="nudge") == 2
    assert _run(g, 4) == {"a": [t0 + 1], "d": [t0 + 2]}
    s = _st(g)
    assert (s["items_without_current_left_out"], s["pieces_empty_left_out"]) == (2, 2)


def test_a_hand_stated_at_another_door_is_not_recorded_as_with_a_seed(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a"), source="turn-1", door="relived", hand="nudge") == 1
    _run(g, 1)
    assert _events(g, "a") == [[(t0, org._cc_source_id("turn-1"), 3, 0)]]
    s = _st(g)
    assert s["pieces_relived"] == 1 and s["pieces_hand_none"] == 1


def test_off_nothing_is_queued_and_the_caller_is_told(monkeypatch):
    g = _mind(monkeypatch, on=None)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 0
    s = _st(g)
    assert (s["asked"], s["in_force"], s["refused"], s["asked_while_off"], s["pieces_waiting"]) == (0, False, None, 1, 0)
    assert _run(g, 3) == {}


def test_without_the_native_delivery_pass_it_is_refused_and_said(monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.ERROR):
        g = _mind(monkeypatch, native=False)
        assert org.cc_arrive(g, _pieces(g, "a"), source="turn-1", door="edge", hand="nudge") == 0
    s = _st(g)
    assert s["in_force"] is False and "native delivery pass" in s["refused"] and s["asked_while_refused"] == 1
    assert sum("CC_NG_ARRIVE_IN_ORDER=1 is REFUSED" in r.getMessage() for r in caplog.records) == 1


def test_a_value_that_is_not_0_or_1_is_refused_and_said(monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.ERROR):
        g = _mind(monkeypatch, on="2")
    s = _st(g)
    assert s["asked"] == -1 and s["in_force"] is False and "not 0 or 1" in s["refused"]


def test_the_store_refuses_an_arrival_when_it_holds_no_cause_mark(monkeypatch):
    import ng_tract
    st = ng_tract.SynapseStore()
    assert st.arrive_hand([[("a", 1.0)]], None, 1, 1, 0.0) == 0
    assert st.arrive_hand([[("a", 1.0)]], 7, 1, 1, 0.0) == 0
    n = st.arrive_stats(0.0)
    assert n[0][7] == 2 and n[3] == 0
    with pytest.raises(ValueError):
        st.arrive_hand([[("a", 1.0)]], 7, 9, 1, 0.0)
