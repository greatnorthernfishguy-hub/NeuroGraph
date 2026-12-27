# ---- Changelog ----
# [2026-12-27 00:22] DudeMan CC (Claude Opus 5.6, laptop; the re-form; the parent 12-26 23:56) -- the cases of findings 4 (b) and 5 show the
#   FAULT by what the mind does (a part counted, a watch not scored) and read no count that the reviewed heads lack.
# [2026-12-27 00:09] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addenda 17 to 19) -- the tie's firing carries no occurrence and so no bit.
# [2026-12-26 23:51] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 19) -- finding 7 and its case are gone with the bit's carry.
# [2026-12-26 21:54] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 17) -- CREATE
# What: the outside review 6's own cases (review6_findings.md beside the brief), written BEFORE any repair: findings 3, 4, 5
#       and 8. (7 no longer exists: no bit is sent, addendum 19. 2 and 6 are DECLARED LIMITS, addendum 18: the counter's top refuses; a save of a rejected build is not known.)
#       Finding 1 is no fault of the code (addendum 17: the tuner's sanctioned output is the entry ratio, the three weights
#       and the two ceilings).
# Why:  addendum 17: "Tests first, seen failing on the reviewed heads" (Rust eee2e92, engine fc01e27).
# How:  WRITTEN while the copy arms run; not run yet. The rig is test_occurrence_record_form's.
# -------------------
import neuro_foundation as NF
import test_occurrence_record_form as F
import test_surfacing_selftune as T
from test_occurrence_record_form import EDGE, LIFE, PROMPT
from test_review5_form import QUIET, _fires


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


def test_what_a_cell_is_shown_for_is_not_forgotten_by_the_queue_going_off_and_on():
    """A hand-over waits, its first pieces silent, and a cell is shown FOR it: whatever it does to that cell is its cue's
    doing. The queue goes off and on before its first marked piece, which then fires the cell. The occurrence is not taken
    up again without what was known of it: the cell is not counted as having taken part in what it was shown for."""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n09"], learn=False) == 1
    g.step()
    occ = F._hand(g, [[] for _ in range(4)] + [["n05"]], 941)
    g.step()                                                    # the reader is ready for it
    assert mon.note_shown(["n05"], learn=False, cue_source=941, cue_occurrence=occ) == 1
    g.nodes.sf_configure(False)
    g.nodes.sf_configure(True)
    assert mon.note_shown(["n09"], learn=False) == 1            # something is shown again when it begins
    assert _fires(g, "n05", 6)
    T._steps(g, LIFE + 20)
    assert g.nodes.sf_usual(["n05"])[0][:2] == (0.0, 0.0), "its cue's own firing was counted as its part in an arrival"
    assert mon.note_shown(["n09"], learn=False) == 1
    F._hand(g, [["n07"]], 942)                                  # one handed over since is read as ever
    T._steps(g, 2)
    assert F._arr(mon)["begun"] - F._arr(mon)["settled"] == 1


# ---- finding 5: a late cue touches no watch, however late

def test_showings_for_arrivals_long_settled_and_lately_settled_leave_the_watches_alike():
    """128 occurrences settle. One cell is then shown for seventeen of the first of them, another for seventeen of the last.
    Both are too late in the same way, and both cells take part in the arrival that comes next: both watches are scored,
    alike. (The one whose numbers the queue had forgotten was closed without a score.)"""
    g, mark, mon = F._line_mind()
    occs = []
    for batch in range(2):
        assert mon.note_shown(["n09"], learn=False) >= 0
        g.step()
        occs += [F._hand(g, [["n06"]], 2000 + 64 * batch + i, strength=QUIET) for i in range(64)]
        T._steps(g, LIFE + 6)
    assert F._arr(mon)["settled"] == 128
    for i in range(17):
        mon.note_shown(["n05"], learn=False, cue_source=2000 + i, cue_occurrence=occs[i])
        mon.note_shown(["n04"], learn=False, cue_source=2111 + i, cue_occurrence=occs[111 + i])
    g.step()
    F._hand(g, [["n05", "n04"]], 2500)
    T._steps(g, LIFE + 40)
    s = F._scores(mon)
    got = {n: (s[n]["arrivals"], s[n]["taken_part"]) if n in s else "closed without a score" for n in ("n05", "n04")}
    assert got == {"n05": (1, 1), "n04": (1, 1)}


def test_a_cell_shown_for_many_hand_overs_before_a_pass_is_the_cue_of_every_one_of_them():
    """Before any pass one cell is shown for sixty-three hand-overs nobody reads (no channel), then for A, then for B. A and
    B are both read, and B fires the cell. It was shown for B: that firing is its cue's own and counts as no part. (The
    sixty-fifth number was dropped, and once the pass had moved A's away nothing said one had been.)"""
    g, mark, mon = F._line_mind()
    assert mon.note_shown(["n09"], learn=False) == 1
    g.step()
    hand_overs = [([["n06"]], 2600 + i, 0, QUIET) for i in range(63)] + [([["n06"]], 2700, PROMPT, QUIET), ([["n05"]], 2701, PROMPT, 1.6)]
    for pieces, cause, channel, strength in hand_overs:
        occ = F._hand(g, pieces, cause, channel=channel, strength=strength)
        mon.note_shown(["n05"], learn=False, cue_source=cause, cue_occurrence=occ)
    assert _fires(g, "n05", 2)
    T._steps(g, LIFE + 20)
    assert F._arr(mon)["settled"] == 2
    assert g.nodes.sf_usual(["n05"])[0][:2] == (0.0, 0.0), "a firing of what it was shown for was counted as its part"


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
    assert fired
    assert mark.provenance_stats()["tick_ties_of_two_occurrences"] == was + 1
    # (the rule picks the first delivered of the tick, which carries no occurrence: no bit, addendum 19 point 4)
    assert F._provenance(mark, g, "n05") == (970, EDGE, 0, False)
