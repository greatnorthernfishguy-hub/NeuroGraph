# ---- Changelog ----
# [2026-12-26 21:54] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 17) -- CREATE
# What: the outside review 6's own cases (review6_findings.md beside the brief), written BEFORE any repair: findings 3, 4, 5, 7
#       and 8. (2 and 6 are DECLARED LIMITS, addendum 18: the counter's top refuses; a save of a rejected build is not known.)
#       Finding 1 is no fault of the code (addendum 17: the tuner's sanctioned output is the entry ratio, the three weights
#       and the two ceilings).
# Why:  addendum 17: "Tests first, seen failing on the reviewed heads" (Rust eee2e92, engine fc01e27).
# How:  WRITTEN while the copy arms run; not run yet. The rig is test_occurrence_record_form's.
# -------------------
import neuro_foundation as NF
import test_occurrence_record_form as F
import test_surfacing_selftune as T
from test_occurrence_record_form import EDGE, LIFE, PROMPT
from test_review5_form import QUIET, _fires, _one_with_the_bit


def _told(mon):
    return mon.tuning_stats()["outcome"]


# ---- finding 3: ONE history of a stimulation, the ring

def test_a_cells_stimulations_are_kept_in_the_ring_alone():
    """65,537 stimulations of one cell with the clock standing: the ring keeps its 65,536 and counts one let go; nothing else
    keeps any."""
    g, mark, mon = F._line_mind()
    g.step()
    t = g.timestep
    for _ in range((1 << 16) + 1):
        mark.seed(g.nodes, ["n05"], t, 930, EDGE, 1)
    _, saved, _ = g.synapses.lived_export(g.nodes, t)
    assert len(saved[6]) == 1 << 16 and mark.ring_stats()[1] == 1
    rows = [r for r in saved[2] if r[0] == "n05"]
    assert len(rows) == 1
    assert not any(isinstance(x, (list, tuple)) for x in rows[0]), "the cell keeps a history of its own"


# ---- finding 4: a hold's cues have no cap; a record made before the tuner came on is not taken

def test_a_waiting_hold_told_of_any_number_of_cue_cells_stays_one_hold():
    g = T._graph(1100)
    mark, mon = T._marked(g), T._mon(g)
    g.nodes.set_cause_ledger(True)
    g.synapses.arrive_set_on(True)
    g.step()
    assert mon.note_shown(["n00"], learn=False) == 1
    occ = F._hand(g, [[] for _ in range(4)] + [["n01"]], 940)
    g.step()                                                    # the reader is ready; nothing has begun
    assert F._arr(mon)["held_not_begun"] == 1
    cells = ["n%02d" % i for i in range(20, 20 + 1025)]
    for c in cells:
        mon.note_shown([c], learn=False, cue_source=940, cue_occurrence=occ)
    assert (F._arr(mon)["held_not_begun"], F._arr(mon)["cues_told"], F._arr(mon)["let_go_not_begun"]) == (1, 1025, 0)
    T._steps(g, 6)
    assert (F._arr(mon)["begun"], F._arr(mon)["void"]) == (1, 0)


def test_a_record_made_before_the_tuner_came_on_is_never_held():
    """The queue goes off and on between the hand-over and its first marked piece: the hold it had is gone, and no fresh one
    is opened for the same occurrence. One made after it came on is held as ever."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    F._hand(g, [[] for _ in range(4)] + [["n06"]], 941)
    g.step()
    assert F._arr(mon)["held_not_begun"] == 1
    g.nodes.sf_configure(False)
    g.nodes.sf_configure(True)
    assert mon.note_shown(["n05"], learn=False) == 1
    T._steps(g, 6)
    a = F._arr(mon)
    assert (a["begun"], a["held_not_begun"], a["made_before_the_queue_came_on"]) == (0, 0, 1)
    F._hand(g, [["n07"]], 942)
    T._steps(g, 2)
    assert F._arr(mon)["begun"] == 1


# ---- finding 5: a late cue touches no watch, however late

def test_cues_for_arrivals_long_settled_and_lately_settled_leave_the_watch_alike():
    """128 occurrences settle. A cell is then shown for seventeen of the first and another for seventeen of the last: both are
    for arrivals nobody holds. Neither watch is spoiled; each is scored over the arrival that comes next."""
    g, mark, mon = F._line_mind()
    occs = []
    for batch in range(2):
        assert mon.note_shown(["n09"], learn=False) >= 0
        g.step()
        occs += [F._hand(g, [["n06"]], 2000 + 64 * batch + i, strength=QUIET) for i in range(64)]
        T._steps(g, LIFE + 6)
    assert F._arr(mon)["settled"] == 128
    was = F._arr(mon)["cues_for_no_held_arrival"]
    for i in range(17):
        mon.note_shown(["n05"], learn=False, cue_source=2000 + i, cue_occurrence=occs[i])
        mon.note_shown(["n04"], learn=False, cue_source=2111 + i, cue_occurrence=occs[111 + i])
    g.step()
    assert F._arr(mon)["cues_for_no_held_arrival"] == was + 34
    F._hand(g, [["n05", "n04"]], 2500)
    T._steps(g, LIFE + 40)
    s = F._scores(mon)
    assert [(s[n]["arrivals"], s[n]["taken_part"]) for n in ("n05", "n04")] == [(1, 1), (1, 1)]


def test_a_cell_shown_for_more_hand_overs_than_were_ever_kept_is_left_out_of_every_one_held():
    """Seventy hand-overs before any pass, the cell shown for each. The queue holds sixty-four of them; the cell is the cue of
    every one of those, and the numbers of the six nobody holds are counted. None is dropped unsaid."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n09"], learn=False) == 1
    g.step()
    for i in range(70):
        occ = F._hand(g, [["n05"]], 2600 + i, strength=QUIET)
        mon.note_shown(["n05"], learn=False, cue_source=2600 + i, cue_occurrence=occ)
    T._steps(g, 2)
    a = F._arr(mon)
    assert (a["begun"], a["cues_told"], a["cues_for_no_held_arrival"]) == (64, 64, 6)


# ---- finding 7: the bit is never discarded on the way

def test_the_bit_goes_on_through_a_firing_whose_chosen_landing_has_no_cause():
    """n01 holds an old mark and fires for no reason the mark can account for: what it sends names no driving cause. It is the
    strongest input of n05. n02, a weaker one landing with it, carries the bit. n05's firing names no cause and carries
    the bit, and so does the next cell's."""
    g, mark, _ = F._line_mind()
    g.create_synapse("n01", "n05", weight=1.2, delay=1)
    g.create_synapse("n05", "n07", weight=2.0, delay=1)
    g.create_synapse("n03", "n02", weight=1.5, delay=1)
    g.create_synapse("n04", "n02", weight=0.5, delay=1)
    g.create_synapse("n02", "n05", weight=0.3, delay=1)
    g.step()
    assert mark.seed(g.nodes, ["n01"], g.timestep, 960, EDGE, 1) == 1
    T._steps(g, 6)                                              # past the look-back: that stimulation answers nothing now
    F._hand(g, [["n03"]], 961)
    F._hand(g, [["n04"]], 962)
    assert _fires(g, "n03")
    T._warm(g, "n01", 1.6)
    fired = set(g.step().fired_node_ids)
    assert {"n01", "n02"} <= fired and F._provenance(mark, g, "n02")[3] is True
    assert _fires(g, "n05", 2)
    assert F._provenance(mark, g, "n05") == (-1, 0, 0, True)
    assert _fires(g, "n07", 2)
    assert F._provenance(mark, g, "n07") == (-1, 0, 0, True)


# ---- finding 8: the ties of a tick, over all its landings

def test_a_tie_of_two_occurrences_is_counted_though_the_first_landing_of_the_tick_carries_none():
    g, mark, _ = F._line_mind()
    for delay in (5, 3, 1):
        g.create_synapse("n01", "n05", weight=0.5, delay=delay)
    g.nodes["n01"].refractory_period = 1
    g.step()
    strong = 1.6 * float(g.nodes["n01"].threshold)
    assert mark.seed(g.nodes, ["n01"], g.timestep, 970, EDGE, 1) == 1      # no line behind it: no occurrence
    g.nodes["n01"].voltage = strong
    assert _fires(g, "n01")
    g.step()
    for cause in (971, 972):
        F._hand(g, [["n01"]], cause)
        assert _fires(g, "n01"), cause
        if cause == 971:
            g.step()
    was = mark.provenance_stats()["tick_ties_of_two_occurrences"]
    fired = _fires(g, "n05", 3)
    assert fired and F._provenance(mark, g, "n05")[3] is True
    assert mark.provenance_stats()["tick_ties_of_two_occurrences"] == was + 1
