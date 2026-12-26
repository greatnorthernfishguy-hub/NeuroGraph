# ---- Changelog ----
# [2026-12-26 13:04] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addenda 6 to 8: the new form of the arrival part)
# What: the store's arrive_hand answers (pieces, the occurrence): the five raw calls read the pieces.
# Why:  design s32 Part A: the line hands the number of the hand-over back to the host.
# How:  nothing else changed.
# [2026-12-25 08:37] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the silent step (law check 16, condition 1)
# What: a piece with nothing in it keeps its step: five cases (between two pieces; first; after the last; an arrival
#       with no usable piece; saved and restored; beside another arrival). The two cases that pinned empty pieces as
#       left out now pin them as silent steps.
# Why:  design section 16 (docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md).
# [2026-12-25 05:31] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- after the line's SECOND outside review (REJECT, eleven)
# What: one case per finding repaired that a test can reach: a replaced mark never gives a waiting unnamed arrival's
#       number to a new one (1); two arrivals of one unnamed cause are one cause after a restore (2); a line the host
#       cannot switch takes no restored pieces (3); a refused feed leaves nothing in the count, and a feed's steps
#       are one per candidate (4); the draw's seed follows the mind's seed (6); a restore counts the items it leaves
#       out (8). Count names as renamed (9). Finding 5 is a unit test in ng-tract-rs; 10 and 11 are read in the code.
# Why:  design section 15 (docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md).
# [2026-12-25 04:14] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- after the line's outside review and law review 12
# What: one case per finding repaired: an anonymous arrival restored beside a new anonymous one (two causes, no shared
#       number); the switch going off with pieces queued; the replay's hold seen DURING a replay that runs, and two
#       sleepers overlapping; an in-place restore before the cause ledger is back; an incremental save; a current
#       that is not finite; the two-cause count; a second save; a store without the line. Count names as renamed.
# Why:  design section 13 (docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md).
# How:  the earlier replay case passed with the hold code removed (replay was off in it): replaced.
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
    assert s["pieces_waiting"] == 0 and s["held"] is False and s["store_in_force"] is True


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


def test_a_value_kept_outside_the_column_holds_no_step_of_the_line(monkeypatch):
    """[2026-12-26, the re-form] The native delivery cannot decline any more (a value kept exactly, outside the
    column, is held aside for that node alone). Before, such a step released nothing and every later piece moved
    one step; now the pieces keep their steps, and the line shows no count of declined steps."""
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    fired = _run(g, 1)                              # a
    was = float(g.nodes["f"].intrinsic_excitability)
    g.nodes["f"].intrinsic_excitability = 1         # an int: kept exactly, outside the column
    for k, v in _run(g, 2).items():
        fired.setdefault(k, []).extend(v)
    g.nodes["f"].intrinsic_excitability = was
    for k, v in _run(g, 4).items():
        fired.setdefault(k, []).extend(v)
    assert fired == {"a": [t0 + 1], "b": [t0 + 2], "c": [t0 + 3]}      # never two pieces on one step, none held
    s = _st(g)
    assert (s["pieces_released"], s["items_landed"], s["pieces_waiting"]) == (3, 3, 0)
    assert "steps_held_by_a_declined_step" not in s and "steps_held_mark_busy" not in s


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


def _replay_seeing(monkeypatch, g, during):
    """Run the replay half of a sleep with replay ON (nothing to replay is enough: the hold is taken before the
    night's turns are chosen). `during(g)` is called inside it; returns what it returned."""
    seen = []
    monkeypatch.setattr(org, "cc_replay_tag_settle", lambda graph: seen.append(during(graph)))
    res = org.cc_sleep_replay(g, 0, params=dict(org.cc_replay_params(), on=True, episodes=1, tag=True))
    assert res["stopped"] != "off" and len(seen) == 1, res
    return seen[0]


def test_a_replay_that_runs_holds_the_line_for_its_length_and_lets_its_own_hold_go(monkeypatch):
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 2
    assert _replay_seeing(monkeypatch, g, lambda gr: (bool(gr.synapses.arrive_holding()), _run(gr, 2))) == (True, {})
    s = _st(g)
    assert s["held"] is False and s["steps_held_asleep"] == 2 and s["holds_let_go_never_taken"] == 0
    t1 = int(g.timestep)
    assert _run(g, 3) == {"a": [t1 + 1], "b": [t1 + 2]}


def test_a_sleeper_already_holding_keeps_the_line_held_after_a_replay_ends(monkeypatch):
    g = _mind(monkeypatch)
    assert org.cc_arrive_hold(g, True) is False
    assert _replay_seeing(monkeypatch, g, lambda gr: bool(gr.synapses.arrive_holding())) is True
    assert _st(g)["held"] is True
    assert org.cc_arrive_hold(g, False) is True and _st(g)["held"] is False


def test_two_sleepers_overlapping_do_not_release_each_other(monkeypatch):
    """Outside review, finding 4: the first replay put the hold back to what it had found (not held) while a second
    sleeper was still stepping the mind, and pieces landed inside that sleep."""
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), source="turn-1", door="edge", hand="nudge") == 2
    _replay_seeing(monkeypatch, g, lambda gr: org.cc_arrive_hold(gr, True))     # a second sleeper begins inside it
    assert _st(g)["held"] is True                   # the first has ended; the second still holds
    assert _run(g, 3) == {} and _st(g)["pieces_waiting"] == 2
    assert org.cc_arrive_hold(g, False) is True     # the second ends
    t1 = int(g.timestep)
    assert _run(g, 3) == {"a": [t1 + 1], "b": [t1 + 2]}
    assert org.cc_arrive_hold(g, False) is False    # a hold never taken: counted, the line stays running
    s = _st(g)
    assert s["held"] is False and s["holds_let_go_never_taken"] == 1


def test_waiting_pieces_are_saved_with_the_mind_and_come_back_in_order(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    assert _run(g, 1) == {"a": [t0 + 1]}
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    assert _st(g)["pieces_captured_for_the_last_save"] == 2
    g.checkpoint(path)                                           # law review 12, 2: a second save does not add
    assert _st(g)["pieces_captured_for_the_last_save"] == 2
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
    assert _st(g)["causes_given_a_fresh_number"] == 0     # a named cause keeps its name


def test_an_anonymous_arrival_restored_never_shares_its_cause_with_a_new_anonymous_one(monkeypatch, tmp_path):
    """Outside review, finding 1: an arrival with no stated cause carries a number of the saving process's own range;
    the restoring mind gave the same number to its next anonymous arrival, and the two were tied as one experience."""
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), door="edge", hand="nudge") == 2
    _run(g, 1)
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    h = _mind(monkeypatch)                          # another mind object: its own-range numbers start over
    h.restore(path)
    org.cc_enable_cause(h)
    assert org.cc_arrive(h, _pieces(h, "e"), door="edge", hand="nudge") == 1
    assert sorted(_run(h, 3)) == ["b", "e"]
    (eb,), (ee,) = _events(h, "be")
    assert eb[1] >= 2 ** 31 and ee[1] >= 2 ** 31 and eb[1] != ee[1]
    s = _st(h)
    assert s["causes_given_a_fresh_number"] == 1 and s["longest_line_in_pieces"] >= 1


def test_restored_in_place_nothing_is_released_until_the_cause_ledger_is_back(monkeypatch, tmp_path):
    """Outside review, finding 5."""
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    _run(g, 1)
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    g.restore(path)
    was = g.synapses.arrive_stats(0.0)[0]
    assert _run(g, 3) == {}                         # no cc_enable_cause yet
    n = g.synapses.arrive_stats(0.0)
    held = sum(n[0][i] - was[i] for i in (13, 18, 19, 20))      # no mark / not in force / mark busy / ledger off
    assert n[3] == 2 and n[0][3] == was[3] and held == 3
    org.cc_enable_cause(g)
    t1 = int(g.timestep)
    assert _run(g, 3) == {"b": [t1 + 1], "c": [t1 + 2]}
    src = org._cc_source_id("turn-1")
    assert [e[-1] for e in _events(g, "bc")] == [(t1, src, 1, 1), (t1 + 1, src, 1, 1)]


def test_an_incremental_save_carries_the_waiting_pieces_and_says_when_none_wait(monkeypatch, tmp_path):
    """Outside review, finding 6."""
    from neuro_foundation import CheckpointMode
    g = _mind(monkeypatch)
    assert g._serialize_incremental()["arrival_line"] == []
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    _run(g, 1)
    rows = g._serialize_incremental()["arrival_line"]
    assert [[n for n, _c in piece] for piece in rows[0][4]] == [["b"], ["c"]]
    path = str(tmp_path / "inc.msgpack")
    g.checkpoint(path, CheckpointMode.INCREMENTAL)
    h = _mind(monkeypatch)
    h.restore(path)
    org.cc_enable_cause(h)
    s = _st(h)
    assert (s["pieces_waiting"], s["pieces_restored"]) == (2, 2)


def test_a_checkpoint_with_waiting_pieces_restored_on_a_store_without_the_line_says_so(monkeypatch, caplog):
    """Law review 12, condition 4: before, the pieces went in silence."""
    import logging
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    data = g._serialize_full()
    real = g.synapses

    class NoLine:
        def __getattr__(self, name):
            if name.startswith("arrive_"):
                raise AttributeError(name)
            return getattr(real, name)
    g.synapses = NoLine()
    try:
        with caplog.at_level(logging.ERROR):
            g._deserialize(data)
    finally:
        g.synapses = real
    assert g.__dict__["_arrival_line_dropped_at_restore"] == 3
    assert sum("no arrival line: they are LOST" in r.getMessage() for r in caplog.records) == 1
    assert org.cc_cause_stats(g)["arrive_restored_on_a_wheel_without_the_line"] == 3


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


def test_a_piece_with_nothing_in_it_keeps_its_step(monkeypatch):
    """Law check 16, condition 1: what came after a stretch the mind did not recognise stays as far behind what came
    before it as it arrived. (Left out, the two neighbours landed on adjacent steps.)"""
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    pieces = [[("a", _cur(g, "a"))], [], [], [("d", _cur(g, "d"))]]
    assert org.cc_arrive(g, pieces, source="turn-1", door="edge", hand="nudge") == 2     # pieces with content
    s = _st(g)
    assert (s["silent_steps_handed_over"], s["silent_steps_released"], s["pieces_waiting"]) == (2, 0, 4)
    assert _run(g, 2) == {"a": [t0 + 1]}
    assert _st(g)["silent_steps_released"] == 1
    assert _run(g, 3) == {"d": [t0 + 4]}
    s = _st(g)
    assert (s["silent_steps_released"], s["pieces_waiting"], s["items_landed"]) == (2, 0, 2)


def test_a_silent_step_first_is_kept_and_silent_steps_after_the_last_piece_are_none(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, [[], [("a", _cur(g, "a"))], [], []], source="turn-1", door="edge", hand="nudge") == 1
    s = _st(g)
    assert (s["silent_steps_handed_over"], s["pieces_waiting"]) == (1, 2)
    assert _run(g, 4) == {"a": [t0 + 2]}
    assert _st(g)["pieces_waiting"] == 0


def test_an_arrival_with_no_usable_piece_queues_nothing_and_is_counted(monkeypatch):
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, [[], [("a", 0.0)], []], source="turn-1", door="edge", hand="nudge") == 0
    s = _st(g)
    assert (s["arrivals_with_no_usable_piece"], s["pieces_waiting"], s["silent_steps_handed_over"]) == (1, 0, 0)
    assert _run(g, 3) == {}


def test_a_silent_step_waiting_is_saved_and_comes_back_in_its_place(monkeypatch, tmp_path):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    pieces = [[("a", _cur(g, "a"))], [], [("c", _cur(g, "c"))]]
    assert org.cc_arrive(g, pieces, source="turn-1", door="edge", hand="nudge") == 2
    assert _run(g, 1) == {"a": [t0 + 1]}
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    assert _run(g, 3) == {"c": [t0 + 3]}
    g.restore(path)
    assert int(g.timestep) == t0 + 1
    org.cc_enable_cause(g)
    assert _st(g)["pieces_waiting"] == 2
    assert _run(g, 4) == {"c": [t0 + 3]}


def test_two_arrivals_at_once_one_with_a_silent_step_keep_each_their_own_order(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, [[("a", _cur(g, "a"))], [], [("c", _cur(g, "c"))]], source="turn-1", door="edge",
                         hand="nudge") == 2
    assert org.cc_arrive(g, _pieces(g, "d", "e", "f"), source="turn-2", door="edge", hand="nudge") == 3
    assert _run(g, 4) == {"a": [t0 + 1], "d": [t0 + 1], "e": [t0 + 2], "c": [t0 + 3], "f": [t0 + 3]}


def test_items_with_no_current_are_left_out_and_a_piece_left_empty_is_a_silent_step(monkeypatch):
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    pieces = [[("a", _cur(g, "a")), ("b", 0.0)], [("c", -1.0)], [], [("d", _cur(g, "d"))]]
    assert org.cc_arrive(g, pieces, source="turn-1", door="edge", hand="nudge") == 2
    assert _run(g, 5) == {"a": [t0 + 1], "d": [t0 + 4]}
    s = _st(g)
    assert (s["items_without_current_left_out"], s["silent_steps_released"]) == (2, 2)


def test_a_current_that_is_not_a_finite_amount_is_left_out_and_counted(monkeypatch):
    """Outside review, finding 7: an infinite current was seeded and counted as landed, and never delivered."""
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    pieces = [[("a", float("inf"))], [("b", float("nan"))], [("c", _cur(g, "c"))]]
    assert org.cc_arrive(g, pieces, source="turn-1", door="edge", hand="nudge") == 1
    assert _run(g, 4) == {"c": [t0 + 3]}
    s = _st(g)
    assert (s["items_without_current_left_out"], s["silent_steps_released"], s["items_landed"]) == (2, 2, 1)
    # past the engine's own check, at the store itself
    assert g.synapses.arrive_hand([[("a", float("inf")), ("b", float("nan")), ("d", -2.0)]], 7, 1, 1, 0.0)[0] == 0
    assert _st(g)["items_refused_no_usable_current"] == 3


def test_two_causes_on_one_step_are_counted_only_when_each_landed_something(monkeypatch):
    """Outside review, finding 8."""
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a"), source="turn-1", door="edge", hand="nudge") == 1
    assert org.cc_arrive(g, _pieces(g, "d"), source="turn-2", door="edge", hand="nudge") == 1
    g.remove_node("a")
    t0 = int(g.timestep)
    assert _run(g, 2) == {"d": [t0 + 1]}
    s = _st(g)
    assert s["steps_with_two_causes_released"] == 0 and s["items_whose_node_was_gone"] == 1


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


def test_switched_off_with_pieces_queued_nothing_more_lands_until_it_is_on_again(monkeypatch):
    """Outside review, finding 3: the status said off while queued pieces went on landing."""
    g = _mind(monkeypatch)
    t0 = int(g.timestep)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    assert _run(g, 1) == {"a": [t0 + 1]}
    monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", "0")
    org.cc_cause_mark(g)                            # the settings are put on the stores (a single thread here)
    assert _run(g, 3) == {}
    assert org.cc_arrive(g, _pieces(g, "e"), source="turn-2", door="edge", hand="nudge") == 0
    s = _st(g)
    assert (s["in_force"], s["store_in_force"], s["pieces_waiting"], s["steps_held_line_not_in_force"]) == \
        (False, False, 2, 3)
    monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", "1")
    org.cc_cause_mark(g)
    t1 = int(g.timestep)
    assert _run(g, 3) == {"b": [t1 + 1], "c": [t1 + 2]}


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


def test_the_store_says_apart_why_it_refused_an_arrival(monkeypatch):
    import ng_tract
    st = ng_tract.SynapseStore()
    assert st.arrive_is_on() is False
    assert st.arrive_hand([[("a", 1.0)]], 7, 1, 1, 0.0)[0] == 0            # not in force
    st.arrive_set_on(True)
    assert st.arrive_hand([[("a", 1.0)]], None, 1, 1, 0.0)[0] == 0         # no cause mark held
    assert st.arrive_hand([[("a", 1.0)]], 7, 1, 1, 0.0)[0] == 0
    n = st.arrive_stats(0.0)
    assert (n[0][17], n[0][7], n[0][16], n[3]) == (1, 2, 0, 0)
    with pytest.raises(ValueError):
        st.arrive_hand([[("a", 1.0)]], 7, 9, 1, 0.0)


def test_a_replaced_mark_never_gives_a_waiting_unnamed_arrival_s_number_to_a_new_one(monkeypatch):
    """Second outside review, finding 1: a mark counts its own cause numbers from 2^31. With two unnamed arrivals
    waiting, the cause mark switched off and on again (a NEW mark), two more unnamed arrivals took the same two
    numbers: four experiences read as two."""
    g = _mind(monkeypatch)
    org.cc_arrive_hold(g, True)
    for name in "ab":
        assert org.cc_arrive(g, _pieces(g, name), door="edge", hand="nudge") == 1
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "0")
    assert org.cc_cause_mark(g) is None
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    assert org.cc_enable_cause(g) is True
    for name in "cd":
        assert org.cc_arrive(g, _pieces(g, name), door="edge", hand="nudge") == 1
    org.cc_arrive_hold(g, False)
    assert sorted(_run(g, 3)) == ["a", "b", "c", "d"]
    causes = [ev[-1][1] for ev in _events(g, "abcd")]
    assert all(c >= 2 ** 31 for c in causes) and len(set(causes)) == 4, causes
    s = _st(g)
    assert s["arrivals_whose_cause_was_set_aside_mark_replaced"] == 2 and s["causes_given_a_fresh_number"] == 2


def test_two_arrivals_of_one_unnamed_cause_are_one_cause_after_a_restore(monkeypatch, tmp_path):
    """Second outside review, finding 2: each restored arrival took a fresh number of its own, so two arrivals that
    had carried ONE unnamed cause came back as two experiences."""
    import time
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b"), door="edge", hand="nudge") == 2
    _run(g, 1)
    ((ea,),) = _events(g, "a")
    assert ea[1] >= 2 ** 31
    assert g.synapses.arrive_hand(_pieces(g, "c", "d"), int(ea[1]), 1, 1, time.monotonic())[0] == 2   # the same cause
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    h = _mind(monkeypatch)
    h.restore(path)
    org.cc_enable_cause(h)
    assert org.cc_arrive(h, _pieces(h, "e"), door="edge", hand="nudge") == 1                         # another one
    assert sorted(_run(h, 3)) == ["b", "c", "d", "e"]
    (eb,), (ec,), (ed,), (ee,) = _events(h, "bcde")
    assert eb[1] >= 2 ** 31 and eb[1] == ec[1] == ed[1] and ee[1] >= 2 ** 31 and ee[1] != eb[1]
    assert _st(h)["causes_given_a_fresh_number"] == 1


def test_a_line_the_host_cannot_switch_takes_no_restored_pieces(monkeypatch, caplog):
    """Second outside review, finding 3: a wheel with the line and without its switch (arrive_set_on) took the saved
    pieces back and RELEASED them while the host reported the line off."""
    import logging
    g = _mind(monkeypatch)
    assert org.cc_arrive(g, _pieces(g, "a", "b", "c"), source="turn-1", door="edge", hand="nudge") == 3
    data = g._serialize_full()
    real = g.synapses
    taken = []

    class NoSwitch:
        def __getattr__(self, name):
            if name == "arrive_set_on":
                raise AttributeError(name)
            if name == "arrive_import":
                return lambda *a, **k: taken.append(a)
            return getattr(real, name)
    g.synapses = NoSwitch()
    try:
        with caplog.at_level(logging.ERROR):
            g._deserialize(data)
    finally:
        g.synapses = real
    assert taken == [] and g.__dict__["_arrival_line_dropped_at_restore"] == 3
    assert sum("they are LOST" in r.getMessage() for r in caplog.records) == 1


def test_a_refused_feed_leaves_nothing_behind_in_the_count():
    """Second outside review, findings 4 and 7: the steps were offered in a call BEFORE the feed and kept on the
    count; a feed that was refused left them there for the next feed. They go with the feed now."""
    import ng_tract
    st = ng_tract.SynapseStore()
    with pytest.raises(ValueError):
        st.cofire_tally_update(["a"], ["b", "c", "d"], 5, 2, 100.0, 0.98, 0.37, 5, steps=[1, 1])    # one too few
    assert st.cofire_tally_update(["a"], ["b", "c", "d"], 5, 2, 100.0, 0.98, 0.37, 5) == []         # no steps stated
    s = st.provisional_stats()
    assert s["feeds_without_steps"] == 1 and s["same_step_draws"] == 0
    assert [x[0] for x in dict(st.cofire_tally_state())["a"]] == ["b", "c"]                         # the given order
    assert not hasattr(st, "cofire_tally_offer")


def test_the_count_s_draw_seed_follows_the_mind_s_seed():
    """Second outside review, finding 6: told once per store, so a restore in place with another seed kept the old."""
    told = []

    class Store:
        def cofire_tally_draw_seed(self, v):
            told.append(v)

    class Mind:
        pass
    m = Mind()
    m.synapses, m.config = Store(), {"spont_seed": 3}
    org._cc_tally_seed_sync(m)
    org._cc_tally_seed_sync(m)
    assert len(told) == 1
    m.config["spont_seed"] = 4
    org._cc_tally_seed_sync(m)
    m.synapses = Store()
    org._cc_tally_seed_sync(m)
    assert len(told) == 3 and told[0] != told[1] == told[2]


def test_a_restore_counts_the_items_it_leaves_out(monkeypatch):
    """Second outside review, finding 8: items with no usable current were left out of a restore uncounted."""
    import ng_tract
    st = ng_tract.SynapseStore()
    st.arrive_set_on(True)
    before = st.arrive_stats(0.0)[0][21]
    assert st.arrive_import([(7, 1, 1, 0.0, [[("a", 1.0), ("b", float("nan"))], [("c", -1.0)]], 0, 0, False)], 0.0) == 1
    assert st.arrive_stats(0.0)[0][21] == before + 2
