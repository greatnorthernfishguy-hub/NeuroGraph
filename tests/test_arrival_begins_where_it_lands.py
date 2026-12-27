# ---- Changelog ----
# [2026-12-26 21:23] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5) -- the rows are put back WITH the line's counter (finding 5 a).
# [2026-12-26 13:04] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addenda 6 to 8: the new form of the arrival part)
# What: the cases follow the record form. GONE with what they counted: "continued", "lost", "presented_only",
#       "no_occurrence", the ends told to the queue, the mark's end_stats, the remainder and the fresh number of a
#       restored record. NEW: a record put back keeps its number and the hold it had is void (the line replaced);
#       held records stay on the line with no piece left until their response is read, then are dropped; more
#       hand-overs on one step than the queue holds are counted at the cap; a re-lived firing carries no
#       occurrence and is no part (was: matched by cause, turned away by door); the mark holds no end.
# Why:  self-tuner outcome design s32 Part A: the line owns the record; the tuner keeps only its hold.
# How:  the shown-mind rig as before; arrive_hand answers (pieces, the occurrence).
# [2026-12-26 01:23] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- WHEN AN OCCURRENCE ENDS (brief addendum 4, law review 19d)
# What: the arrival line states the end of an occurrence, once, as an event of its own ("complete" or
#       "interrupted"), held apart from the stimulation record; the response is measured from that end. Cases: the
#       long prompt with a pause longer than a response is one arrival and its last piece is scored; each exit
#       writes exactly one end (the last piece, also a silent one; the line replaced; the store is never replaced
#       inside a mind and its clear() leaves the line; the broken release is a Rust unit test); a hold or the line
#       switched off is no exit and is counted; the readers of the stimulation record answer the same with ends
#       present as without; a restored copy's remainder begins nothing and is counted at the line; a re-lived
#       firing of an open prompt's cause is not scored as its response; parts are counted by hand.
# Why:  my stop of 12-26 00:20: an arrival settled in the pause between two pieces of one hand-over. Law review 19d
#       refused a memory of settled numbers and a "more" bit: the line knows when a hand-over has no piece left.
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
    return g.synapses.arrive_hand(ps, cause, 1, 1, 0.0, channel)[0]     # (pieces, the occurrence): the pieces


def _arr(mon):
    return mon.tuning_stats()["outcome"]["arrivals"]


def _line(g, i):
    """One of the arrival line's own counts (ng_tract SynapseStore.arrive_stats; the places are named in
    cc_ng_organism._CC_ARRIVE_KEYS: 27 ends stated complete, 28 interrupted by a replaced line, 30 not stated, 31
    pieces released as a remainder, 32 remainders ended, 33 begun records that sat through a hold or off step, 34
    the steps they sat)."""
    return g.synapses.arrive_stats(0.0)[0][i]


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
    assert (a["begun"], a["settled"], a["begun_unwatched"], a["begun_no_channel"]) == (1, 1, 0, 0)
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
    # [the new form] the firing carries its cause and NO occurrence (the mark counts it); the queue holds nothing
    assert a["begun"] == 0 and mark.provenance_stats()["cause_only"] >= 1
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
    assert a["begun"] == 0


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
    assert (a["begun"], a["open"]) == (2, 2)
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
    g.step()                                             # the queue hears of a landing one step after it
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["open"]) == (1, 0, 1)
    T._steps(g, LIFE - 10)
    assert _arr(mon)["settled"] == 0                     # not settled one response after its FIRST landing
    T._steps(g, 30)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["open"]) == (1, 1, 0)
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 1 and out["arrivals"]["parts_after_the_response"] == 0
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8
    # law review 19b condition 3: the score says which of its arrivals were long ones, to be read apart
    assert (by["n05"]["arrivals"], by["n05"]["arrivals_long"], by["n05"]["taken_part"], by["n05"]["taken_part_long"]) == (1, 1, 1, 1)
    # condition 4: the watch was held open past one response from the arrival's first landing
    assert out["arrivals"]["watches_held_longer"] == 1
    # [addendum 4; the new form] ONE end, written by the line on the record when the last piece went and read
    # from there at settlement; the arrival stood open from its first landing to that end. The record is dropped
    # once nothing holds it: the line is empty.
    a = out["arrivals"]
    assert (a["ended_complete"], a["ended_interrupted"]) == (1, 0)
    assert a["open_steps_longest"] == LIFE + 12
    assert (_line(g, 27), _line(g, 30), _line(g, 35), g.synapses.arrive_export()) == (1, 0, 1, [])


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
    assert (a["begun"], a["settled"], a["steps_two_occurrences_shared_a_cause"]) == (2, 2, 0)
    rows = [s for s in mon.engagement_scores() if s["node_id"] == "n05"]      # one row for each showing
    assert [(s["arrivals"], s["arrivals_long"]) for s in rows] == [(1, 0), (1, 0)]


def test_more_occurrences_beginning_on_one_step_than_the_queue_holds_are_counted_and_none_is_lost_unsaid():
    """[the new form] The mark's record holds so many events and the queue so many holds; more hand-overs than
    either land on one step. The queue hears of every record that began from the LINE (no list of landings that
    could overflow sits between them): each is held or counted at the cap. The stimulation record lets its oldest
    events go, as before, and that takes nothing from the line's records."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1     # no watch, no hold
    g.step()
    cap = 1 << 16
    cur = 1.6 * float(g.nodes["n06"].threshold)
    for i in range(cap + 3):
        assert g.synapses.arrive_hand([[("n06", cur)]], 800 + i, 1, 1, 0.0, PROMPT)[0] == 1
    T._steps(g, 2)
    a = _arr(mon)
    assert a["begun"] + a["dropped_at_cap"] == cap + 3 and a["dropped_at_cap"] > 0, a
    assert (mark.door_stats()[2], mark.ring_stats()[1]) == (cap, 3)
    assert _line(g, 27) == cap + 3                        # every one of them ended, once, on its own record
    # the records nothing holds are gone; the held ones stay on the line until their response is read
    assert len(g.synapses.arrive_export()) == a["open"] == a["begun"]


def test_a_record_put_back_by_a_restore_keeps_its_number_and_the_hold_it_had_is_void():
    """[the new form; design s32 A1, A3] The line's record carries the occurrence and what happened to it. The line
    REPLACED (a restore): every record on the old line ends "interrupted", written once on the record, and leaves
    with that line; the pass is told and every hold is void before anything is read. The record put back KEEPS ITS
    NUMBER (nothing is renumbered: its waiting pieces, the marks and the currents of that occurrence all say the
    same number) and goes on; it came back already begun, so no reader takes a hold for it (a hold is taken only in
    the pass that sees a record begin): counted. A later hand-over is never given a saved number."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"], ["n07"], ["n05"]], 706) == 3
    g.step()                                              # its first piece has landed
    rows = g.synapses.arrive_export()
    assert len(rows) == 1 and rows[0][5] == PROMPT and rows[0][6] > 0 and rows[0][7] is True
    assert rows[0][8] is not None and rows[0][9] is None  # the step it began at; no end
    # with the line's counter, as every restore of the engine gives it: rows without it are refused their numbers
    assert g.synapses.arrive_import(rows, None, g.synapses.arrive_occurrences()) == 2
    assert (_line(g, 28), _line(g, 30), _line(g, 36), _line(g, 38)) == (1, 0, 1, 0)
    again = g.synapses.arrive_export()
    assert again[0][6] == rows[0][6] and again[0][7] is True and again[0][9] is None
    assert _hand(g, [["n08"]], 707) == 1                  # a new hand-over after the restore
    assert g.synapses.arrive_export()[1][6] > again[0][6]
    T._steps(g, 4)
    a = _arr(mon)
    # 706 was held before the line was replaced (void); 707 began after; the restored 706 began nothing
    assert (a["begun"], a["void_line_replaced"], a["void"], a["refused"]) == (2, 1, 1, 0)
    T._steps(g, LIFE + 20)
    a = _arr(mon)
    assert (a["settled"], a["open"], a["void"], a["ended_complete"], a["ended_interrupted"]) == (1, 0, 1, 1, 0)
    # the shown n05 fired under the restored record's last piece: a part of an occurrence nobody holds, counted
    assert sum(a["parts_unheld"].values()) >= 1
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert (by["n05"]["arrivals"], by["n05"]["taken_part"]) == (1, 0)
    assert g.synapses.arrive_export() == []


def test_a_line_replaced_under_a_hold_voids_it_and_nothing_is_read_of_it():
    """[the new form] One arrival, held, with two pieces landed; the line is replaced under it. The hold is void:
    it is on no node's count and in no watch's outcome (an occurrence whose record ended "interrupted" by a release
    that broke off is settled as interrupted and reads no absence: ng_tract's own tests, surfacing_tune and
    store::line_end_tests)."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n04", "n05"], learn=False) == 2
    g.step()
    assert _hand(g, [["n06"], ["n04"], ["n07"], ["n07"]], 721) == 4
    T._steps(g, 3)                                        # two pieces have landed; the shown n04 fired for it
    assert g.synapses.arrive_import(g.synapses.arrive_export()) == 1     # the line is replaced
    T._steps(g, LIFE + 40)
    out = mon.tuning_stats()["outcome"]
    a = out["arrivals"]
    assert (a["begun"], a["void_line_replaced"], a["settled"], a["void"], a["open"]) == (1, 1, 0, 1, 0)
    assert mon.engagement_scores() == [] and out["watches_met_no_arrival"] == 2
    usual = g.nodes.sf_usual(["n04", "n05", "n09"])
    assert [u[:2] for u in usual] == [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]


def test_the_last_piece_ends_the_occurrence_once_and_no_channel_no_end():
    """Addendum 4, exit path 1: the line states the end when a record has no piece left. (A hand-over never has a
    silent LAST piece: the line drops empty pieces after the last one with content when it takes them.)"""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1               # [the new form] no watch, no hold
    g.step()
    assert _hand(g, [["n06"], ["n07"]], 710) == 2
    assert _hand(g, [["n08"], [], [], ["n10"]], 711) == 2          # silent steps inside it end nothing
    assert g.synapses.arrive_export()[1][4][-1] != []
    assert _hand(g, [["n09"]], 712, channel=0) == 1                # no channel: the queue reads nothing of it
    g.step()
    # 712 is over: its end is written on its record like any other, and the record, which nothing holds, is gone
    assert _line(g, 27) == 0 and len(g.synapses.arrive_export()) == 2
    g.step()
    assert _line(g, 27) == 1                                       # 710's last piece went; 711 is in its silence
    T._steps(g, 3)
    assert (_line(g, 27), _line(g, 30)) == (2, 0)
    a = _arr(mon)
    assert (a["begun"], a["begun_no_channel"], a["open"]) == (2, 1, 2)
    # both have ended and are HELD: their records stay on the line, with no piece left, until their response is read
    rows = g.synapses.arrive_export()
    assert [(r[4], r[9] is not None) for r in rows] == [([], True), ([], True)]
    T._steps(g, LIFE + 20)
    a = _arr(mon)
    assert (a["settled"], a["open"], a["ended_complete"]) == (2, 0, 2)
    assert g.synapses.arrive_export() == []                        # released, and dropped by the line


def test_an_occurrence_that_ends_having_begun_nothing_is_counted():
    """Every piece only presented, or the cells gone: the line still writes the end on the record; it began
    nothing, the queue never held it, and the line drops it."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert g.synapses.arrive_hand([[("no_such_cell", 1.0)]], 713, 1, 1, 0.0, PROMPT)[0] == 1
    T._steps(g, 3)
    a = _arr(mon)
    assert (_line(g, 27), a["begun"], a["open"], g.synapses.arrive_export()) == (1, 0, 0, [])


def test_the_store_is_not_replaced_inside_a_mind_and_emptying_it_leaves_the_line():
    """Addendum 4, exit path 4, shown not to exist: a restore empties the SAME store and then replaces the line
    (path 2); clear() does not touch the line; the sleep copy is a new store with nothing on its line."""
    g, mark, mon = _line_mind()
    store = g.synapses
    g.step()
    assert _hand(g, [["n06"], ["n07"]], 714) == 2
    g.step()
    g.synapses.clear()
    assert g.synapses is store and len(g.synapses.arrive_export()) == 1 and _line(g, 28) == 0
    assert type(g.synapses)().arrive_export() == []
    src = inspect.getsource(NF.Graph)
    assert src.count("self.synapses = ") == 1 and "self.synapses.clear()" in inspect.getsource(NF.Graph._deserialize)


def test_a_restore_ends_what_was_waiting_on_the_line_it_replaces(tmp_path):
    """Exit path 2 through the mind's own restore (lived_import holds the mark and replaces the line)."""
    g, mark, mon = _line_mind()
    g.step()
    assert _hand(g, [["n06"], ["n07"], ["n08"]], 715) == 3
    g.step()
    path = str(tmp_path / "m.msgpack")
    g.checkpoint(path)
    g.restore(path)
    assert (_line(g, 28), _line(g, 30), _line(g, 29)) == (1, 0, 0)   # ended once, on its own record


def test_a_hold_or_the_line_switched_off_is_no_exit_and_is_counted():
    """Addendum 4: pieces wait, the arrival stays open however long, and no end is stated. Counted at the line:
    the begun records that sat through such a step, and the steps they sat."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert _hand(g, [["n06"], ["n05"]], 716) == 2
    g.step()
    g.synapses.arrive_set_on(False)
    T._steps(g, LIFE + 9)
    a = _arr(mon)
    assert (a["begun"], a["open"], a["settled"], a["ended_complete"], a["ended_interrupted"]) == (1, 1, 0, 0, 0)
    assert (_line(g, 33), _line(g, 34), _line(g, 27), _line(g, 28)) == (1, LIFE + 9, 0, 0)
    g.synapses.arrive_set_on(True)
    T._steps(g, LIFE + 30)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["ended_complete"], a["open_steps_longest"]) == (1, 1, 1, LIFE + 10)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["taken_part"] == 1                           # its last piece, after the off span, is scored


def test_the_stimulation_record_holds_no_end_of_an_occurrence(tmp_path):
    """[the new form] An end is written in ONE place, the line's record. The mark keeps none: it has no reader of
    ends, its saved record has no list of them, and two minds given the same hand-overs, one with the channel and
    one without, read the same from the stimulation record."""
    import msgpack
    got = []
    for channel in (PROMPT, 0):
        g, mark, mon = _line_mind()
        g.step()
        assert _hand(g, [["n06"], ["n07"]], 717, channel=channel) == 2
        assert _hand(g, [["n08"]], 718, channel=channel) == 1
        T._steps(g, 5)
        assert not hasattr(mark, "end_stats")
        path = str(tmp_path / ("m%d.msgpack" % channel))
        g.checkpoint(path)
        with open(path, "rb") as f:
            rec = msgpack.unpackb(f.read(), raw=False, strict_map_key=False).get("cause_record")
        events = [list(r[:5]) for r in rec["mark"][6]] if rec else None
        assert rec is None or len(rec["mark"]) == 8
        got.append((mark.arrivals(g.nodes, ["n06", "n07", "n08", "n09"], g.timestep, 10), mark.door_stats(),
                    mark.ring_stats(), events, _line(g, 27)))
    with_channel, without = got
    assert with_channel[:4] == without[:4]
    assert (with_channel[4], without[4]) == (2, 0)       # the line counts the ends of occurrences with a channel


def test_a_relived_firing_of_an_open_prompts_cause_is_not_scored_as_its_response():
    """Addendum 4, replay: a prompt held open across a sleep meets replay, which seeds the same turn cause under the
    re-lived door. [the new form] A part belongs to the occurrence its firing CARRIES: replay's seed is no piece
    of the prompt's hand-over, so the firing it drives carries the cause and no occurrence, and is no part of the
    open arrival (before: it was matched to the arrival by its cause and then turned away by its door)."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05", "n04"], learn=False) == 2
    g.step()
    assert _hand(g, [["n06"]] + [[] for _ in range(12)] + [["n04"]], 719) == 2
    T._steps(g, 3)                                                 # the prompt is open, its first piece landed
    assert mark.seed(g.nodes, ["n05"], g.timestep, 719, 3, 0) == 1 # replay re-lives the turn: the same cause, door 3
    T._warm(g, "n05", 1.60)
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["parts_other_door"]["relived"]) == (1, 1, 0)
    assert mark.provenance_stats()["cause_only"] >= 1 and mon.tuning_stats()["outcome"]["no_such_arrival"] >= 1
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert (by["n05"]["arrivals"], by["n05"]["taken_part"]) == (1, 0)
    assert (by["n04"]["arrivals"], by["n04"]["taken_part"]) == (1, 1)   # the prompt's own last piece is its response


def test_parts_are_counted_by_hand_first_contact_and_after_the_deposit_landed():
    """Addendum 4, D2: the channel is on the prompt's nudge only; the kept turn's phrases (hand = deposit) still land
    under the same cause while the arrival is open. Counted, visible in the score, until the second presentation is
    removed."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n04", "n05"], learn=False) == 2
    g.step()
    # the nudge: three pieces, the shown n04 early, the shown n05 late
    assert _hand(g, [["n06"], ["n04"], [], [], [], ["n05"]], 720) == 3
    T._steps(g, 3)
    # the deposit of the same turn (hand 2, no channel) lands while the arrival is open
    cur = 1.6 * float(g.nodes["n08"].threshold)
    assert g.synapses.arrive_hand([[("n08", cur)]], 720, 1, 2, 0.0, 0)[0] == 1
    T._steps(g, LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["deposit_landings"]) == (1, 1, 1)
    assert a["parts_first_contact"] >= 1 and a["parts_after_deposit"] >= 1
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert (by["n04"]["taken_part_first_contact"], by["n04"]["taken_part_after_deposit"]) == (1, 0)
    assert (by["n05"]["taken_part_first_contact"], by["n05"]["taken_part_after_deposit"]) == (0, 1)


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
    assert mon.note_shown(["n05"], learn=False) == 1     # [the new form] no watch, no hold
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
    assert (after["begun"], after["refused"], after["open"]) == (before["begun"], before["refused"], before["open"])
