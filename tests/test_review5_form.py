# ---- Changelog ----
# [2026-12-26 17:27] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 10) -- CREATE
# What: the outside review 5's own cases (review5_form_findings.md beside the brief), written BEFORE any repair: finding 1
#       (three), 2 (the tie of one sender's two landings), 5 (b), 6, 7 (b), 8 (a and b); and, for the question of form
#       the parent takes to the law review, one case each for finding 4 and finding 7 (a): NOTHING is built for those
#       two until the form is sent. 5 (a) too; 3 is in the daemon tests (test_cc_ng_daemon_cue_receipt.py). Still to be
#       written: 2's group bit (a question to the parent stands).
# Why:  addendum 10: "REPAIR, each test-first, seen failing on 59f92e4 / 0f8761b / e6ee655ff for its own reason".
# How:  the line rig of test_occurrence_record_form.
# -------------------
import neuro_foundation as NF
import test_occurrence_record_form as F
import test_surfacing_selftune as T
from test_occurrence_record_form import EDGE, LIFE, PROMPT, RELIVED

QUIET = 1e-6                    # a current that marks a cell and moves its charge by next to nothing


def _fires(g, nid, steps=1):
    for _ in range(steps):
        if nid in g.step().fired_node_ids:
            return True
    return False


# ---- finding 1: what drove a firing is worked out once, at the firing

def test_a_prompts_seed_after_a_relived_mark_of_its_cause_is_the_prompts():
    """1 (a). Replay marked the cell under the turn's cause; the prompt then lands on it and fires it. The door of THAT
    firing is the prompt's (it said "mixed", which is the held mark's door, and the watch lost its part)."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert mark.seed(g.nodes, ["n05"], g.timestep, 900, RELIVED, 0) == 1
    g.step()
    occ = F._hand(g, [["n05"]], 900)
    assert _fires(g, "n05")
    g.step()
    assert F._provenance(mark, g, "n05") == (900, EDGE, occ, False)
    T._steps(g, LIFE + 20)
    s = F._scores(mon)["n05"]
    assert (s["arrivals"], s["taken_part"]) == (1, 1)


def test_a_seed_laid_after_a_firing_changes_nothing_of_what_that_firing_carried():
    """1 (b). The cell fired under one occurrence; the next pass lays another occurrence's quiet piece on it and it does
    not fire again. What its latest firing carried is still what it carried."""
    g, mark, mon = F._line_mind()
    g.step()
    one = F._hand(g, [["n05"]], 901)
    assert _fires(g, "n05")
    said = F._provenance(mark, g, "n05")
    assert said == (901, EDGE, one, False)
    F._hand(g, [["n05"]], 902, strength=QUIET)
    assert not _fires(g, "n05")
    assert F._provenance(mark, g, "n05") == said


def test_two_quiet_seeds_then_a_firing_say_the_same_after_a_restore(tmp_path):
    """1 (c). Two occurrences stimulated the cell and then it fires: the bit is set, whether or not the mind was saved
    and restored between the seeds and the firing."""
    g, mark, mon = F._line_mind()
    g.step()
    F._hand(g, [["n05"]], 903, strength=QUIET)
    assert not _fires(g, "n05")
    two = F._hand(g, [["n05"]], 904, strength=QUIET)
    assert not _fires(g, "n05")
    path = str(tmp_path / "between.msgpack")
    g.checkpoint(path)
    g2, mark2, _ = F._cold(path)
    said = []
    for h, m in ((g, mark), (g2, mark2)):
        T._warm(h, "n05", 1.6)
        assert _fires(h, "n05")
        said.append(F._provenance(m, h, "n05"))
    assert said[0] == (904, EDGE, two, True)
    assert said[1] == said[0], "uninterrupted %r, restored %r" % tuple(said)


# ---- finding 2: the tuple and the strength are one input's

def test_the_tuple_is_the_strongest_landings_own_when_one_sender_lands_twice_on_one_tick():
    """2. One relay's two currents land on one tick: the weak one of its firing under the first occurrence (a slow
    link), the strong one of its firing under the second (a quick link). The receiver carries the strong one's
    occurrence, and the bit: two occurrences contributed."""
    g, mark, mon = F._line_mind()
    g.create_synapse("n01", "n05", weight=0.35, delay=5)
    g.create_synapse("n01", "n05", weight=0.85, delay=1)
    g.step()
    g.nodes["n01"].refractory_period = 1
    F._hand(g, [["n01"]], 910)
    assert _fires(g, "n01")
    T._steps(g, 3)
    two = F._hand(g, [["n01"]], 911)
    assert _fires(g, "n01"), "the relay did not fire a second time"
    assert _fires(g, "n05", 3), "the receiver did not fire"
    assert F._provenance(mark, g, "n05") == (911, EDGE, two, True)


# ---- finding 5 (b): the counter

def test_the_lines_counter_at_the_top_refuses_and_never_gives_0_or_a_used_number():
    g, mark, mon = F._line_mind()
    g.step()
    top = 2 ** 32 - 1
    g.synapses.arrive_import([], None, top)
    thr = float(g.nodes["n06"].threshold)
    for _ in range(2):
        got = g.synapses.arrive_hand([[("n06", 1.6 * thr)]], 920, 1, 1, 0.0, PROMPT)
        assert tuple(got) == (0, 0), "a hand-over past the last number was taken: %r" % (got,)
    assert g.synapses.arrive_occurrences() == top and g.synapses.arrive_export() == []


# ---- finding 6: an incremental save and its own currents in flight

def test_a_current_in_flight_to_a_clean_receiver_survives_an_incremental_save(tmp_path):
    """6. The receiver has not changed since the last save, so the incremental does not hold it; the current on its way
    to it was let go at the restore ("a receiver that is gone receives nothing")."""
    g, mark, mon = F._line_mind()
    g.create_synapse("n01", "n05", weight=0.85, delay=6)
    g.step()
    g.checkpoint(str(tmp_path / "full.msgpack"))
    F._hand(g, [["n01"]], 930)
    assert _fires(g, "n01")
    g._dirty_nodes.discard("n05")                               # the receiver is clean: nothing has reached it yet
    path = str(tmp_path / "inc.msgpack")
    g.checkpoint(path, NF.CheckpointMode.INCREMENTAL)
    before = [(t, [e[0] for e in row]) for t, row in g.synapses.delay_export()]
    assert before and before[0][1] == ["n05"]
    g2 = T._graph()
    g2.restore(path)
    after = [(t, [e[0] for e in row]) for t, row in g2.synapses.delay_export()]
    assert after == before


# ---- finding 7 (b): a void hold does not stand in a new one's way

def test_a_replaced_lines_void_holds_do_not_refuse_the_new_lines_first_record():
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    tail = [[] for _ in range(40)] + [["n07"]]
    for i in range(64):
        F._hand(g, [["n06"]] + tail, 1000 + i, strength=QUIET)
    g.step()
    assert F._arr(mon)["open"] == 64
    row = [2000, 1, 1, 0.0, [[["n08", 1.0]]], PROMPT, 5000, False, None, None]
    assert g.synapses.arrive_import([row], None, 5000) == 1
    T._steps(g, 2)
    a = F._arr(mon)
    assert (a["dropped_at_cap"], a["begun"], a["open"]) == (0, 65, 1)


# ---- finding 8: two discards with no count

def test_a_firing_note_waiting_when_the_queue_goes_off_is_counted():
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [["n05"]], 940)
    assert _fires(g, "n05")                                     # the mark's report of it waits for the next pass
    was = dict(g.nodes.sf_arrival_status()[0])["notes_dropped"]
    g.nodes.sf_configure(False)
    assert dict(g.nodes.sf_arrival_status()[0])["notes_dropped"] == was + 1


def test_the_tag_of_a_current_in_flight_when_the_mark_goes_off_is_counted():
    g, mark, mon = F._line_mind()
    g.create_synapse("n01", "n05", weight=0.85, delay=6)
    g.step()
    F._hand(g, [["n01"]], 941)
    assert _fires(g, "n01")
    count = lambda: dict(g.synapses.delivery_stats())["causes_emptied"]      # noqa: E731
    was = count()
    g.synapses.set_cause_mark(None)
    assert count() == was + 1


# ---- the two questions of FORM (addendum 10: a failing test each, nothing built until the form is sent)

def test_form_question_4_a_deposit_that_ended_before_the_prompts_first_marked_piece_is_seen():
    """4. The nudge is handed over first, its leading pieces silent; the kept turn's deposit (the same cause, the deposit
    hand) begins and ends before the nudge's first piece lands. The firing that follows is after the deposit."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [[] for _ in range(4)] + [["n05"]], 950)
    F._hand(g, [["n06"]], 950, channel=0, hand=2)
    assert _fires(g, "n05", 6)
    T._steps(g, LIFE + 20)
    a = F._arr(mon)
    assert a["settled"] == 1
    assert a["deposit_landings"] >= 1, "the deposit was dropped before anything read it"


def test_form_question_7a_what_took_part_is_bounded_while_the_line_is_paused():
    """7 (a). The line is held; one occurrence stays open while cells are made, fire carrying it and are removed. What
    the hold keeps does not grow with cells that are gone."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [["n06"], [], ["n07"]], 951)
    assert _fires(g, "n06")
    g.synapses.arrive_hold(True)
    occ = F._provenance(mark, g, "n06")[2]
    for i in range(26):
        nid = "gone%02d" % i
        g.create_node(nid)
        g.nodes["n06"].refractory_remaining = 0
        g.create_synapse("n06", nid, weight=2.0, delay=1)
        T._warm(g, "n06", 1.6)
        T._steps(g, 3)
        g.remove_node(nid)
    g.synapses.arrive_hold(False)
    T._steps(g, LIFE + 40)
    a = F._arr(mon)
    assert occ and a["settled"] == 1
    assert a["parts_for_a_gone_node"] == 0, "%d removed cells were kept as parts" % a["parts_for_a_gone_node"]


# ---- finding 5 (a): a save that names occurrences and does not say the line's counter

def test_a_save_that_names_occurrences_and_no_counter_has_them_refused_and_said(tmp_path, caplog):
    """5 (a). A save of the rejected form (never a live format) names occurrences and keeps no high-water mark, so a number
    in it could be given again. The restore refuses the occurrences, says so once as an error, and no holder in the
    restored mind names one."""
    import logging
    import msgpack
    g, mark, mon = F._line_mind()
    g.create_synapse("n01", "n05", weight=0.85, delay=6)
    g.step()
    F._hand(g, [["n01"]], 960)
    assert _fires(g, "n01")
    path = str(tmp_path / "no_counter.msgpack")
    g.checkpoint(path)
    data = F._saved(path)
    assert data.pop("arrival_occurrences") == 1
    with open(path, "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    with caplog.at_level(logging.ERROR):
        g2, mark2, _ = F._cold(path)
    again = str(tmp_path / "again.msgpack")
    g2.checkpoint(again)
    back = F._saved(again)
    named = [e[5] for e in back["cause_record"]["mark"][6]] + [s[8] for s in back["cause_record"]["mark"][2]]
    named += [e[3][7] for _, row in back["in_flight"] for e in row if e[3] is not None]
    assert named and not any(named), "occurrences of a save with no counter came back: %r" % (named,)
    assert any("occurrence" in r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
