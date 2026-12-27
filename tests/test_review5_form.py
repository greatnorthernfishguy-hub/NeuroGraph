# ---- Changelog ----
# [2026-12-26 23:54] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 19a) -- a meeting inside a group is counted, and one outside the chosen cause is not.
# [2026-12-26 23:51] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 19) -- no bit is sent: the cases of addendum 12 that said one was are
#   replaced by one that says neither a group nor a cell passes it on.
# [2026-12-26 19:22] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 16) -- which node is shown for which
#   occurrence has one place, the hold: four cases (the move itself is a Rust unit test, surfacing_tune).
# [2026-12-26 19:18] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 15) -- the tie of two occurrences is
#   counted (needs the wheel after fb682ba); a record first seen on the pass it begins still becomes ready.
# [2026-12-26 18:55] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5 finding 1) -- a saved mark's ninth member is
#   the stimulations a firing can still answer, each [step, cause, door, occurrence]: read so here.
# [2026-12-26 18:46] DudeMan CC (Claude Opus 5.6, laptop; the re-form) -- after the first run on the reviewed heads: the group rig
#   gives the mark to the group store too (its cases failed for lack of it); the observes case seeds the engine's own
#   draws and first shows that the rig repeats itself (it did not: it had failed on the reviewed head for that alone).
# [2026-12-26 17:55] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 13) -- finding 2's case: the landing is the one the mark's own
#   rule picks (the driving cause is the mind's, not this work's to change); what fails on the reviewed head is the bit.
# [2026-12-26 17:45] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addenda 11 and 12: the form for findings 4, 7 (a) and
#   the group) -- the two form questions become tests of the form sent; the group's and the bit's cases; the observes case
# What: finding 4 (a deposit before first contact is counted as that; a hand-over that marks nothing releases its hold);
#       finding 7 (a) (what took part is one entry a node id; a paused line's span is kept apart); a group's tuple by the
#       largest member weight whatever the order, the tie-break, the contributing set; the bit from ANY contributing
#       input, never from one outside; and: nothing in the step reads the occurrence or the bit.
# Why:  addendum 12: "TESTS, first, each seen failing on 59f92e4 / 0f8761b / e6ee655ff".
# How:  WRITTEN, NOT RUN before the machine's suspend of 12-26 18:00. Guards that may pass before the repair say so.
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


# ---- finding 2: cause, door and occurrence are one landing's, and the bit says others contributed

def test_one_senders_two_landings_on_one_tick_give_the_tuple_of_the_landing_the_rule_picks_and_the_bit():
    """2, as addendum 13 corrects it. One relay's two currents land on one tick: the weak one of its firing under the first
    occurrence (a slow link), the strong one of its firing under the second (a quick link). WHICH landing gives the
    driving cause is the mark's own rule and is not changed (of two on one tick, the first delivered: the slow one);
    the door and the occurrence are that same landing's; and the bit is set: two occurrences contributed."""
    g, mark, mon = F._line_mind()
    g.create_synapse("n01", "n05", weight=0.35, delay=5)
    g.create_synapse("n01", "n05", weight=0.85, delay=1)
    g.step()
    g.nodes["n01"].refractory_period = 1
    one = F._hand(g, [["n01"]], 910)
    assert _fires(g, "n01")
    T._steps(g, 3)
    F._hand(g, [["n01"]], 911)
    assert _fires(g, "n01"), "the relay did not fire a second time"
    assert _fires(g, "n05", 3), "the receiver did not fire"
    assert F._provenance(mark, g, "n05") == (910, EDGE, one, True)
    assert mark.provenance_stats()["tick_ties_of_two_occurrences"] == 1         # addendum 15: the tie is counted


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
    row = [2000, 1, 1, 0.0, [[["n08", 1.0]]], PROMPT, 5000, False, None, None, float(g.timestep)]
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


# ---- finding 4: observation readiness runs from the making of the occurrence; the response still from `begun`

def test_a_deposit_before_first_contact_is_counted_as_that_and_makes_no_part_an_after_deposit_one():
    """4. The nudge is handed over first, its leading pieces silent; the kept turn's deposit (the same cause, the deposit
    hand) begins and ends before the nudge's first piece lands. The reader is ready from the hand-over, so it sees it:
    counted "deposit before first contact". The firing that follows is still a first-contact part."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [[] for _ in range(4)] + [["n05"]], 950)
    F._hand(g, [["n06"]], 950, channel=0, hand=2)
    assert _fires(g, "n05", 6)
    T._steps(g, LIFE + 20)
    a = F._arr(mon)
    assert (a["begun"], a["settled"], a["open"]) == (1, 1, 0)
    assert a["deposits_before_first_contact"] == 1, "the deposit was dropped before anything read it"
    assert (a["deposit_landings"], a["parts_after_deposit"], a["parts_first_contact"]) == (0, 0, 1)


def test_an_occurrence_that_ends_without_ever_beginning_releases_its_hold_at_its_end():
    """4. Every piece names a cell that is not there: the record ends, never begun. The reader was ready for it from the
    hand-over; its hold goes at the record's end, counted, and the record with it."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    g.synapses.arrive_hand([[("no_such_cell", 1.0)], [("no_such_cell", 1.0)]], 952, 1, 1, 0.0, PROMPT)
    T._steps(g, 1)
    assert F._arr(mon)["held_not_begun"] == 1
    T._steps(g, 3)
    a = F._arr(mon)
    assert (a["held_not_begun"], a["ended_never_begun"], a["begun"], a["open"]) == (0, 1, 0, 0)
    assert g.synapses.arrive_export() == []


def test_a_record_first_seen_on_the_pass_it_begins_still_becomes_ready():
    """(A guard, addendum 15.) Handed over and begun with no pass between: readiness is taken first, then it begins, in
    that one pass. And the order holds for a deposit of its cause that lands two passes before a second hand-over's
    first marked piece: that one is ready from its first pass, so the deposit is seen as before first contact."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [["n05"]], 953)
    fired = _fires(g, "n05")                                    # ONE pass: seen, made ready, begun
    a = F._arr(mon)
    assert fired and (a["begun"], a["open"], a["held_not_begun"], a["begun_unwatched"]) == (1, 1, 0, 0)
    F._hand(g, [[], [], ["n07"]], 954)
    F._hand(g, [["n06"]], 954, channel=0, hand=2)
    g.step()
    a = F._arr(mon)
    assert (a["held_not_begun"], a["deposits_before_first_contact"]) == (1, 1)
    T._steps(g, 3)
    assert (F._arr(mon)["begun"], F._arr(mon)["held_not_begun"]) == (2, 0)


# ---- finding 7 (a): what took part is one entry a node IDENTITY; the paused span is kept apart

def test_a_cell_removed_and_made_again_under_its_id_is_one_part_of_one_occurrence():
    """7 (a). The line is held and one occurrence stays open while one cell is removed and made again, firing in it each
    time. It is the same memory (the architect, 12-23): one part, on the cell that bears the id now. The steps the
    line was held are kept apart from the steps it worked."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.create_node("again")
    for delay in (1, 4, 7):                                     # one firing of n06 reaches the cell three times
        g.create_synapse("n06", "again", weight=2.0, delay=delay)
    g.step()
    occ = F._hand(g, [["n06"], [], ["n07"]], 951)
    assert _fires(g, "n06")
    g.synapses.arrive_hold(True)
    was = int(g.timestep)
    for i in range(3):
        assert _fires(g, "again", 4), "round %d" % i
        assert F._provenance(mark, g, "again")[2] == occ, "round %d" % i
        g.remove_node("again")
        g.create_node("again")                                  # another making of the same cell
    paused = int(g.timestep) - was
    g.synapses.arrive_hold(False)
    T._steps(g, LIFE + 40)
    a = F._arr(mon)
    assert a["settled"] == 1
    assert (a["parts_counted"], a["parts_for_a_gone_node"]) == (3, 0)     # n06, n07 and "again", each ONCE
    assert g.nodes.sf_usual(["again"])[0][:2] == (1.0, 1.0)
    assert a["open_steps_line_paused"] == paused


# ---- which node is shown for which occurrence: ONE place, the hold (addendum 16)

def _out(mon):
    return mon.tuning_stats()["outcome"]


def test_a_cues_firing_is_known_as_the_cues_after_the_watch_that_was_told_of_it_has_closed():
    """The watch and the hold each kept it, and parted here: the cell is shown for a long occurrence that has begun
    (so its watch did not meet it and does not wait for it), that watch closes while the occurrence goes on, the cell is shown again for nothing, and then the occurrence itself fires it. It is
    the cue's own firing (the hold says so), for whichever watch is open."""
    g, mark, mon = F._line_mind()
    g.step()
    assert mon.note_shown(["n09"], learn=False) == 1            # something is shown when it is handed over
    occ = F._hand(g, [["n06"]] + [[] for _ in range(44)] + [["n05"]], 961)
    T._steps(g, 2)                                              # it has begun: this showing's watch does not meet it
    assert mon.note_shown(["n05"], learn=False, cue_source=961, cue_occurrence=occ) == 1
    T._steps(g, 38)                                             # past a watch's 30 steps
    assert mon.note_shown(["n05"], learn=False) == 1
    was = _out(mon)["cues_own_cause"]
    assert _fires(g, "n05", 10)
    T._steps(g, 2)
    assert _out(mon)["cues_own_cause"] == was + 1


def test_a_cues_firing_after_its_arrival_settled_is_no_such_arrivals():
    """The occurrence is read out and let go. The cell is then shown for it (too late: counted), and a current it sent long
    ago fires the cell. Nobody holds that occurrence: the firing is "no such arrival", not the cue's own."""
    g, mark, mon = F._line_mind()
    g.create_synapse("n06", "n05", weight=2.0, delay=LIFE + 12)
    assert mon.note_shown(["n09"], learn=False) == 1
    g.step()
    occ = F._hand(g, [["n06"]], 962)
    T._steps(g, LIFE + 6)
    assert F._arr(mon)["settled"] == 1
    assert mon.note_shown(["n05"], learn=False, cue_source=962, cue_occurrence=occ) == 1
    was = _out(mon)
    assert _fires(g, "n05", 12) and F._provenance(mark, g, "n05")[2] == occ
    T._steps(g, 2)
    now = _out(mon)
    assert now["arrivals"]["cues_for_no_held_arrival"] == 1
    assert (now["cues_own_cause"] - was["cues_own_cause"], now["no_such_arrival"] - was["no_such_arrival"]) == (0, 1)


def test_a_showing_told_before_the_hold_is_there_leaves_its_cell_out_at_settlement():
    """(A guard.) Told between the hand-over and the next pass: the number waits on the watch and the pass moves it."""
    g, mark, mon = F._line_mind()
    g.step()
    occ = F._hand(g, [["n05", "n07"]], 963)
    assert mon.note_shown(["n05"], learn=False, cue_source=963, cue_occurrence=occ) == 1
    assert mon.note_shown(["n07"], learn=False) == 1
    T._steps(g, LIFE + 6)
    a = F._arr(mon)
    assert (a["settled"], a["cues_told"], a["parts_own_cue"], a["parts_counted"]) == (1, 1, 1, 1)
    assert [u[:2] for u in g.nodes.sf_usual(["n05", "n07"])] == [(0.0, 0.0), (1.0, 1.0)]


def test_a_showing_whose_watch_closes_before_a_hold_exists_is_counted():
    """The cell is shown for a hand-over; before any pass it is removed and made again and shown again: the first watch
    closes, and the number it kept goes with it, told to nobody."""
    g, mark, mon = F._line_mind()
    g.step()
    occ = F._hand(g, [["n07"]], 964)
    assert mon.note_shown(["n05"], learn=False, cue_source=964, cue_occurrence=occ) == 1
    g.remove_node("n05")
    g.create_node("n05")
    assert mon.note_shown(["n05"], learn=False) == 1
    assert F._arr(mon)["cues_let_go_untold"] == 1
    g.step()
    assert F._arr(mon)["cues_told"] == 0


# ---- a group's tuple, and the bit (addendum 12)

def _group_mind():
    g, _, mon = F._line_mind()
    mark = NF.ng_tract.EvokedMark(through_groups=True)
    g.synapses.set_cause_mark(mark)
    g.hyperedges.set_cause_mark(mark)        # as the host does: the group pass asks the mark what its members carry
    g.step()
    return g, mark, mon


def _group(g, weights):
    return g.create_hyperedge(set(weights), member_weights=dict(weights), output_targets=["n08"], output_weight=3.0,
                              hyperedge_id="the_group")


def _through_the_group(g, mark):
    assert _fires(g, "n08", 4), "the group did not fire its target"
    return F._provenance(mark, g, "n08")


def test_a_group_carries_its_largest_weight_members_tuple_whatever_the_order_they_are_met():
    """Two members of ONE cause and two occurrences fire together: the target's firing carries
    the heavier member's tuple. (One landing reached it, so no bit: that two met inside the group is a hop away, addendum 19.) Every pairing of weight, cell and hand-over order is asked."""
    for heavy, light in (("n01", "n02"), ("n02", "n01")):
        for first in (heavy, light):
            g, mark, _ = _group_mind()
            _group(g, {heavy: 0.9, light: 0.2})
            second = light if first == heavy else heavy
            occ = {first: F._hand(g, [[first]], 970)}
            occ[second] = F._hand(g, [[second]], 970)
            was = g.hyperedges.cause_meetings()
            assert _through_the_group(g, mark) == (970, EDGE, occ[heavy], False), (heavy, first)
            assert g.hyperedges.cause_meetings() == was + 1      # addendum 19a: the meeting inside the group is counted


def test_members_of_one_weight_give_the_lowest_occurrence_number():
    for first, second in (("n01", "n02"), ("n02", "n01")):
        g, mark, _ = _group_mind()
        _group(g, {"n01": 0.5, "n02": 0.5})
        low = F._hand(g, [[first]], 971)
        assert F._hand(g, [[second]], 971) > low
        assert _through_the_group(g, mark) == (971, EDGE, low, False), first


def test_a_member_of_another_cause_than_the_chosen_one_neither_gives_the_tuple_nor_sets_the_bit():
    """The contributing members are those carrying the chosen cause: here two of three. The third, the heaviest, is
    outside that set: another cause, another occurrence."""
    g, mark, _ = _group_mind()
    _group(g, {"n01": 0.3, "n02": 0.2, "n03": 0.9})
    occ = F._hand(g, [["n01", "n02"]], 972)
    F._hand(g, [["n03"]], 973)
    assert _through_the_group(g, mark) == (972, EDGE, occ, False)
    assert g.hyperedges.cause_meetings() == 0                   # one occurrence among the chosen cause's members


def _one_with_the_bit(g):
    """n03 (strong, occurrence one) and n04 (weak, another occurrence) fire n02 together: n02 carries one's number with the
    bit. n01 is fired by n03 alone on the same step: the same number, no bit. Returns that number."""
    g.create_synapse("n03", "n02", weight=1.5, delay=1)
    g.create_synapse("n04", "n02", weight=0.5, delay=1)
    g.create_synapse("n03", "n01", weight=1.5, delay=1)
    one = F._hand(g, [["n03"]], 980)
    F._hand(g, [["n04"]], 981)
    return one


def test_neither_a_group_nor_a_cell_passes_on_a_bit_that_an_input_carries():
    """[addendum 19, in place of two cases of addendum 12] n02's own firing is of two occurrences and says so. The group it
    is a member of, and the cell it helps to fire, are reached by ONE occurrence: their firings carry no bit."""
    g, mark, _ = _group_mind()
    _group(g, {"n01": 0.9, "n02": 0.2})
    one = _one_with_the_bit(g)
    assert _through_the_group(g, mark) == (980, EDGE, one, False)
    assert F._provenance(mark, g, "n01")[3] is False and F._provenance(mark, g, "n02")[3] is True
    g, mark, _ = F._line_mind()
    g.step()
    g.create_synapse("n01", "n05", weight=1.2, delay=1)
    g.create_synapse("n02", "n05", weight=0.3, delay=1)
    one = _one_with_the_bit(g)
    assert _fires(g, "n05", 4)
    assert F._provenance(mark, g, "n02")[3] is True
    assert F._provenance(mark, g, "n05") == (980, EDGE, one, False)


def test_an_occurrence_a_cells_earlier_firing_used_up_is_none_of_the_next_ones():
    """(A guard.) The first landing fired the cell and is used up by that firing; the next one is another occurrence's
    alone: one occurrence each, no bit on either."""
    g, mark, _ = F._line_mind()
    g.step()
    g.nodes["n05"].refractory_period = 1
    g.create_synapse("n02", "n05", weight=2.0, delay=1)
    first = F._hand(g, [["n02"]], 980)
    assert _fires(g, "n05", 4) and F._provenance(mark, g, "n05") == (980, EDGE, first, False)
    T._steps(g, 2)
    g.create_synapse("n09", "n05", weight=2.0, delay=1)
    alone = F._hand(g, [["n09"]], 982)
    assert _fires(g, "n05", 3)
    assert F._provenance(mark, g, "n05") == (982, EDGE, alone, False)


# ---- the condition on all of it: the occurrence machinery observes

def test_nothing_in_the_step_reads_the_occurrence_or_the_bit():
    """(A guard, owed by addendum 12.) Two minds take the same stimulation on the same steps under the same cause, door,
    hand and channel. In one it is two hand-overs, so two occurrences meet and firings carry the bit; in the other it
    is ONE hand-over, so there is one number and no bit, and its numbers start elsewhere. They fire the same cells on
    the same steps and learn the same."""
    links = [("n01", "n05", 0.7), ("n02", "n05", 0.7), ("n05", "n07", 1.4), ("n07", "n08", 1.4), ("n01", "n09", 0.4)]
    import random

    def life(split):
        """One mind's 120 steps, from the same seed of the engine's own draws."""
        random.seed(7)
        g, mark, mon = F._line_mind()
        for a, b, w in links:
            g.create_synapse(a, b, weight=w, delay=1)
        assert mon.note_shown(["n05", "n09"], learn=False) == 2
        g.step()
        if not split:
            g.synapses.arrive_import([], None, 5000)
        fired, bit = [], False
        for t in range(120):
            if t % 24 == 0:
                if split:
                    F._hand(g, [["n01"], ["n03"]], 990 + t)
                    F._hand(g, [["n02"]], 990 + t)
                else:
                    F._hand(g, [["n01", "n02"], ["n03"]], 990 + t)
            fired.append(sorted(g.step().fired_node_ids))
            bit |= any(p is not None and p[3] for p in mark.provenance(g.nodes, ["n05", "n07", "n08"]))
        return (fired, {n: (float(g.nodes[n].voltage), float(g.nodes[n].threshold)) for n in sorted(g.nodes.keys())},
                sorted((g.synapses[s].pre_node_id, g.synapses[s].post_node_id, float(g.synapses[s].weight))
                       for s in list(g.synapses.keys()))), bit
    again, _ = life(True)
    two, bit_two = life(True)
    one, bit_one = life(False)
    assert again == two, "the rig itself does not repeat: nothing can be read from it"
    assert (bit_two, bit_one) == (True, False), "the two runs do not differ in what they carry"
    assert sum(map(len, two[0])) > 20 and one == two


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
    named = [e[5] for e in back["cause_record"]["mark"][6]] + [x for s in back["cause_record"]["mark"][2]
                                                             for x in [s[9]]]
    named += [e[3][7] for _, row in back["in_flight"] for e in row if e[3] is not None]
    assert named and not any(named), "occurrences of a save with no counter came back: %r" % (named,)
    assert any("occurrence" in r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
