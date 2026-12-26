# ---- Changelog ----
# [2026-12-26 00:04] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the OCCURRENCE, not contiguity (brief addendum 2,
#   law review 19c). Rewritten before any of the first form was built in.
# What: an arrival is one hand-over to the arrival line: the line's own number for it (its occurrence) travels with
#       each released piece into the stimulation's event, and the queue opens the arrival at that occurrence's first
#       marked landing. Cases: it begins where it lands and its own first step counts; no channel, none; a landing
#       with the channel that the line did not release (the line off) begins none and is counted; presented only,
#       counted apart; TWO hand-overs of the same text that overlap are two arrivals (and the steps they share a
#       cause are counted); ONE long prompt with a pause longer than a response between its pieces is one; a RETRY
#       is another; an untold event that leaves the record is lost, counted; a record saved after it began comes
#       back interrupted under a number never given before, and begins nothing; nobody can pass an occurrence in.
# Why:  the outside look's nineteenth read (occurrence, content and duration are three things; "explicitly test
#       two identical overlapping prompts, one interrupted long prompt and a retry"); Josh 12-25: trials test the
#       code wanted live, so the line is on.
# [2026-12-25 23:21] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: an arrival begins where it lands (the
#   re-form after the landing's third outside REJECT, part A)
# What: on the real native stores and the normal step: nobody says an arrival. The saying code is gone.
# Why:  Josh 12-25 on the third REJECT: "Reform. Brain-like and not database shaped."; law review 19, 19b, 19c
#       (~/.cache/he-store/land1225/reform_brief.md); self-tuner outcome design section 32; round 3 finding 1.
# How:  the shown-mind rig of test_surfacing_selftune with the arrival line in force. On the round-3 heads every
#       case here fails at the line's new argument (no channel there): they pin the form.
# -------------------
import inspect

import pytest

import cc_ng_organism as org
import neuro_foundation as NF
import test_surfacing_selftune as T

PROMPT = 1          # the channel field: the prompt hook gave this text
LIFE = 69           # a response by the default mark: (depth 2 + 1) x (window 20 + look-back 3) engine steps


def _line_mind():
    """The shown-mind rig with the arrival line in force (the regulator's cause ledger on: the line releases
    nothing without it)."""
    g, mark, mon = T._shown_mind()
    g.nodes.set_cause_ledger(True)
    g.synapses.arrive_set_on(True)
    return g, mark, mon


def _hand(g, pieces, cause, channel=PROMPT):
    """ONE hand-over to the line: `pieces` in order, each a list of cells stimulated together (an empty one is a
    silent step). Each cell is given enough to fire on the step its piece is released."""
    ps = [[(nid, 1.6 * float(g.nodes[nid].threshold)) for nid in piece] for piece in pieces]
    return g.synapses.arrive_hand(ps, cause, 1, 1, 0.0, channel)


def _arr(mon):
    return mon.tuning_stats()["outcome"]["arrivals"]


def test_an_occurrence_begins_where_its_first_piece_lands_and_its_first_step_is_counted():
    """Law review 19, part A, condition 1: the arrival is opened from the landing BEFORE the parts of the same
    report are taken, so the shown node the landing itself fires took part."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05", "n06"], learn=False) == 2
    g.step()
    assert _hand(g, [["n05"]], 700) == 1
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8 and by["n06"]["excess"] == 0.0
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["lost"], a["presented_only"], a["no_occurrence"]) == (1, 0, 1, 0, 0, 0)
    assert mon.tuning_stats()["outcome"]["counted_later"] == 1


def test_a_hand_over_without_the_channel_begins_no_arrival():
    """The mind's own reply, a tool's cue, the Tonic's thread: text no hook gave."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n05"]], 701, channel=0) == 1
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    assert (out["arrivals"]["begun"], out["counted_later"], out["watches_met_no_arrival"]) == (0, 0, 1)


def test_a_landing_with_the_channel_that_the_line_did_not_release_begins_no_arrival_and_is_counted():
    """Law review 19c condition 7: line off means no arrivals, counted. A seed laid by hand has no occurrence:
    nothing says which pieces it belongs with, and no second approximation is built for it."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert mark.seed(g.nodes, ["n05"], g.timestep, 702, 1, 1, None, PROMPT) == 1
    T._warm(g, "n05", 1.60)
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["no_occurrence"]) == (0, 1)
    assert mon.tuning_stats()["outcome"]["watches_met_no_arrival"] == 1


def test_nothing_upstream_can_state_an_occurrence():
    """Law review 19c condition 1: made ONCE, by the line, at the hand-over."""
    g, mark, mon = _line_mind()
    with pytest.raises(TypeError):
        mark.seed(g.nodes, ["n05"], g.timestep, 702, 1, 1, None, PROMPT, 7)
    with pytest.raises(TypeError):
        g.synapses.arrive_hand([[("n05", 1.0)]], 702, 1, 1, 0.0, PROMPT, 7)
    assert "occurrence" not in inspect.signature(org.cc_cause_seed).parameters
    assert "occurrence" not in inspect.signature(org.cc_arrive).parameters


def test_a_landing_that_only_presented_cells_begins_no_arrival_and_is_counted_apart():
    """Condition 4: "landed" means at least one cell MARKED."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert mark.seed(g.nodes, [], g.timestep, 702, 1, 1, ["n05"], PROMPT) == 0
    T._steps(g, 3)
    a = _arr(mon)
    assert (a["begun"], a["presented_only"], a["no_occurrence"]) == (0, 1, 0)


def test_two_hand_overs_of_the_same_text_that_overlap_are_two_arrivals():
    """The outside look's first case. The same text handed over twice shares a cause; each hand-over is its own
    happening. Their parts cannot be told apart, so the steps they share the cause are counted."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"], [], [], ["n07"]], 703) == 2
    g.step()
    assert _hand(g, [["n06"], [], [], ["n05"]], 703) == 2        # again, while the first is still landing
    T._steps(g, 6)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["open"]) == (2, 2, 2)
    assert a["steps_two_occurrences_shared_a_cause"] >= 4
    T._steps(g, LIFE + 20)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["open"]) == (2, 2, 0)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["arrivals"] == 2


def test_one_long_prompt_with_a_pause_longer_than_a_response_is_one_arrival():
    """The outside look's second case. How long a response lasts has no say in how many experiences arrived: the
    second piece lands a whole response and more after the first, and it is the same happening. The response is
    measured from the LAST landing (a duration), so the shown node the last piece fires took part."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"]] + [[] for _ in range(LIFE + 11)] + [["n05"]], 704) == 2
    fired = set()
    for _ in range(LIFE + 13):
        fired.update(g.step().fired_node_ids or [])
    assert {"n05", "n06"} <= fired
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["open"]) == (1, 1, 0, 1)
    T._steps(g, LIFE - 10)
    assert _arr(mon)["settled"] == 0                     # not settled one response after its FIRST landing
    T._steps(g, 30)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["open"]) == (1, 1, 1, 0)
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 1 and out["arrivals"]["parts_after_the_response"] == 0
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8
    # law review 19b condition 3: the score says which of its arrivals were long ones, to be read apart
    assert (by["n05"]["arrivals"], by["n05"]["arrivals_long"], by["n05"]["taken_part"], by["n05"]["taken_part_long"]) == (1, 1, 1, 1)
    # condition 4: the watch was held open past one response from the arrival's first landing
    assert out["arrivals"]["watches_held_longer"] == 1


def test_a_retry_is_another_occurrence():
    """The outside look's third case: the same text handed over again after the first is over."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"]], 705) == 1
    T._steps(g, LIFE + 11)
    assert mon.note_shown(["n05"], learn=False) == 1     # the first showing's watch is over: shown again for the retry
    g.step()
    assert _hand(g, [["n07"]], 705) == 1
    T._steps(g, LIFE + 11)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["steps_two_occurrences_shared_a_cause"]) == (2, 0, 2, 0)
    rows = [s for s in mon.engagement_scores() if s["node_id"] == "n05"]      # one row for each showing
    assert [(s["arrivals"], s["arrivals_long"]) for s in rows] == [(1, 0), (1, 0)]


def test_a_landing_that_leaves_the_marks_record_before_the_queue_is_told_is_a_lost_arrival():
    """Condition 2. The mark's record holds so many events; more than that released on one step: the oldest
    leave it untold."""
    g, mark, mon = _line_mind()
    g.step()
    cap = 1 << 16
    cur = 1.6 * float(g.nodes["n06"].threshold)
    for i in range(cap + 3):
        assert g.synapses.arrive_hand([[("n06", cur)]], 800 + i, 1, 1, 0.0, PROMPT) == 1
    T._steps(g, 2)
    a = _arr(mon)
    # two bounds, both counted as lost: the mark's record let 3 go untold, and of the 65536 it told on that one step
    # the queue's inbox keeps 4096 landings (SF_LANDINGS_MAX)
    assert a["lost"] == 3 + cap - 4096, (a, mark.ring_stats())
    assert a["begun"] + a["dropped_at_cap"] == 4096


def test_a_record_saved_after_it_began_comes_back_interrupted_under_a_number_never_given_before():
    """Law review 19c condition 5. The line's record carries the occurrence and whether it had begun. Put back, it
    has a fresh number (a later hand-over can never be given a saved one), and its remaining pieces land as pieces
    of an INTERRUPTED occurrence: counted, and no arrival begins at a landing that is not its first."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"], ["n07"], ["n05"]], 706) == 3
    g.step()                                              # its first piece has landed
    rows = g.synapses.arrive_export()
    assert len(rows) == 1 and rows[0][5] == PROMPT and rows[0][6] > 0 and rows[0][7] is True
    assert g.synapses.arrive_import(rows) == 2
    again = g.synapses.arrive_export()
    assert again[0][6] > rows[0][6] and again[0][7] is True
    assert _hand(g, [["n08"]], 707) == 1                  # a new hand-over after the restore
    assert g.synapses.arrive_export()[1][6] > again[0][6]
    T._steps(g, 4)
    a = _arr(mon)
    assert (a["begun"], a["interrupted"]) == (2, 2)       # 706 before the save, 707 after; 706's two later pieces


def test_nothing_is_left_that_says_an_arrival():
    """LAW 3: the saying code is deleted, not kept beside the landing."""
    import stream_parser
    import surfacing
    assert not hasattr(NF.ng_tract.NodeStore, "sf_arrival")
    for name in ("cc_surfacing_arrived", "_cc_say_arrival", "_CC_ARRIVALS"):
        assert not hasattr(org, name), name
    assert "before" not in inspect.signature(stream_parser.StreamParser.feed).parameters
    assert "sf_arrival\"" not in inspect.getsource(surfacing) and "sf_arrival'" not in inspect.getsource(surfacing)
    assert not [k for k in org.cc_cause_stats(T._graph()) if k.startswith("arrivals_")]


def test_the_score_still_names_the_usual_rate_per_arrival():
    """surfacing.py chose this key by asking the wheel for sf_arrival; with that gone it must not silently flip."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n05"]], 708) == 1
    T._steps(g, LIFE + 40)
    s = mon.engagement_scores()
    assert s and "usual_rate_per_arrival" in s[0] and "rate_when_surfaced" not in s[0]


def test_the_engines_seed_carries_the_channel_to_the_mark(monkeypatch):
    """One field, stated by the caller, in the seed's own signature: cc_cause_seed(..., channel="prompt")."""
    import test_cause_record_saved as R
    g = R._mind(monkeypatch)
    assert "channel" in inspect.signature(org.cc_cause_seed).parameters
    seen = []
    m = org.cc_cause_mark(g)
    assert org.cc_cause_seed(g, ["a"], [1.0], source="turn-1", door="edge", hand="nudge", channel="prompt") == 1
    assert org.cc_cause_seed(g, ["c"], [1.0], source="turn-2", door="edge", hand="nudge") == 1
    seen = org.cc_cause_mark(g).channel_stats()
    assert (seen["prompt"], seen["none"]) == (1, 1) and m is org.cc_cause_mark(g)
    with pytest.raises(ValueError):
        org.cc_cause_seed(g, ["a"], [1.0], source="turn-1", door="edge", hand="nudge", channel="self")


def test_events_put_back_by_a_restore_are_not_told_to_the_queue_as_new_landings(tmp_path):
    """Law review 19b: a restored event is a record of what happened before the save. The mark does not tell the
    queue of it again: no arrival begins from it, and it is not counted lost or as a landing with no occurrence."""
    import cc_ng_organism as org
    g, mark, mon = _line_mind()
    g.step()
    assert _hand(g, [["n06"]], 990) == 1
    T._steps(g, 3)
    assert _arr(mon)["begun"] == 1
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path)
    import msgpack
    with open(path, "rb") as f:
        rec = msgpack.unpackb(f.read(), raw=False, strict_map_key=False).get("cause_record")
    if not rec or not rec["mark"][6]:
        import pytest
        pytest.skip("this rig's save holds no stimulation event (the cause record is saved by the organism's switch)")
    h, mark2, mon2 = _line_mind()
    h.restore(path)
    h.nodes.set_cause_ledger(True)
    h.synapses.arrive_set_on(True)
    mon2 = T._mon(h)                                     # the queue is switched on again on the restored mind
    again = str(tmp_path / "n.msgpack")
    h.checkpoint(again)
    with open(again, "rb") as f:
        back = msgpack.unpackb(f.read(), raw=False, strict_map_key=False)["cause_record"]["mark"][6]
    assert len(back) == len(rec["mark"][6]) and back[0][5] > 0, "the rig: the restored mind must hold the saved event"
    before = _arr(mon2)
    T._steps(h, 5)
    after = _arr(mon2)
    assert (after["begun"], after["lost"], after["no_occurrence"]) == (before["begun"], before["lost"], before["no_occurrence"])
