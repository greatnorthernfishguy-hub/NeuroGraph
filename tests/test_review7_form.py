# ---- Changelog ----
# [2026-12-27 04:24] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 20) -- CREATE
# What: outside review 7's own cases (review7_findings.md beside the brief): M2 (the ring chose the cause), M1 (a hand-over made on
#       the very stamp the queue came on at), L1 (one node, one occurrence, two numbers waiting). M3 is a DECLARED LIMIT.
# Why:  addendum 20: "each repair with the reviewer's own case as a behaviour test seen failing on 7e9b0ed / 1cb09e9".
# How:  the rigs are test_occurrence_record_form's (cells, line, queue) and test_small_circuit_expect_arrived's (a group).
# -------------------
import threading

import pytest

import cc_ng_organism as org
import test_occurrence_record_form as F
import test_small_circuit_expect_arrived as X
import test_surfacing_selftune as T
from test_occurrence_record_form import EDGE, LIFE
from test_review5_form import QUIET, _fires

RING = 1 << 16


def _flood(g, mark, nid):
    """Fills the ring of stimulations with events that stimulate nothing: they only name a cell they were presented to."""
    for _ in range(RING):
        mark.seed(g.nodes, [], int(g.timestep), 7777, EDGE, 1, [nid])


# ---- M2: the cause a firing reports is its mark's, whatever the ring holds and in what order

def test_a_cell_stimulated_out_of_step_order_reports_its_marks_cause():
    """B is laid at step t, then A at t - 1; the cell fires at t + 1 with nothing marked landing on it."""
    g, mark, mon = F._line_mind()
    T._steps(g, 3)
    t = int(g.timestep)
    a, b = 931, 932
    mark.seed(g.nodes, ["n05"], t, b, EDGE, 1)
    mark.seed(g.nodes, ["n05"], t - 1, a, EDGE, 1)
    g.stimulate("n05", 3.0 * float(g.nodes["n05"].threshold))
    assert _fires(g, "n05")
    assert mark.driven(g.nodes, ["n05"]) == [a]


def _group_life(monkeypatch, flood):
    """A group's members are each stimulated under B at t and then under A at t - 1, and fire it at t + 1. A goes on arriving
    and the target does not come: the group's expectation is lowered once."""
    g = X._mind(monkeypatch, 1)
    mark = org.cc_cause_mark(g)
    t, a, b = int(g.timestep), org._cc_source_id("turn-a"), org._cc_source_id("turn-b")
    for m in ("m1", "m2"):
        mark.seed(g.nodes, [m], t, b, EDGE, 2)
        mark.seed(g.nodes, [m], t - 1, a, EDGE, 2)
        cur = 2.0 * float(g.nodes[m].threshold)
        g.nodes.cause_note([m], [cur])
        g.stimulate(m, cur)
    if flood:
        _flood(g, mark, "anchor")
    r = g.step()
    assert "h0" in list(r.fired_hyperedge_ids or []), "the rig's group did not fire"
    drove = mark.driven(g.nodes, ["m1", "m2"])
    X._arrive(g, "other", "turn-a")
    for _ in range(10):
        g.step()
    st = X._st(g)
    return drove == [a, a], st["fired_from_the_edge"], st["fired_driven_by_a_later_cause"], X._w(g)


@pytest.mark.parametrize("flood", [False, True], ids=["as laid", "the ring has let the stimulations go"])
def test_a_group_whose_members_were_stimulated_out_of_step_order_opens_its_occasion_and_learns(monkeypatch, flood):
    assert _group_life(monkeypatch, flood) == (True, 1, 0, round(1.0 - X.D, 4))


def test_a_stimulation_the_ring_has_let_go_leaves_its_firing_the_cause_and_no_occurrence():
    g, mark, mon = F._line_mind()
    g.step()
    occ = F._hand(g, [["n05"]], 933, strength=QUIET)
    assert occ and not _fires(g, "n05")                         # it landed, too weak to fire the cell
    _flood(g, mark, "n11")
    g.stimulate("n05", 3.0 * float(g.nodes["n05"].threshold))
    assert _fires(g, "n05")
    assert mark.driven(g.nodes, ["n05"]) == [933]
    cause, door, got, bit = mark.provenance(g.nodes, ["n05"])[0]
    assert (cause, door, got, bit) == (933, 0, 0, False)
    assert mark.provenance_stats()["own_stimulation_not_kept"] == 1


def test_nothing_the_ring_holds_or_lets_go_changes_what_fires_what_drove_it_or_what_is_learned():
    """(The guard of addendum 12, for the ring.) Two minds live the same steps. In one the ring is filled, after every
    hand-over has landed, with events that stimulate nothing, so it lets the real ones go."""
    links = [("n01", "n05", 0.7), ("n02", "n05", 0.7), ("n05", "n07", 1.4), ("n07", "n08", 1.4), ("n01", "n09", 0.4)]
    import random

    def life(flood):
        random.seed(7)
        g, mark, mon = F._line_mind()
        for x, y, w in links:
            g.create_synapse(x, y, weight=w, delay=1)
        g.step()
        fired, drove = [], []
        for t in range(72):
            if t % 24 == 0:
                F._hand(g, [["n01", "n02"], ["n03"]], 990 + t)
            if t % 24 == 12:                                    # n05 is quiet by now: only its own stimulation is on it
                F._hand(g, [["n05"]], 991 + t, strength=QUIET)
            fired.append(sorted(g.step().fired_node_ids))
            drove.append(mark.driven(g.nodes, ["n01", "n02", "n03", "n05", "n07", "n08"]))
            if t % 24 == 12:                                    # and it has landed
                if flood:
                    _flood(g, mark, "n11")
                g.stimulate("n05", 3.0 * float(g.nodes["n05"].threshold))
        return (fired, drove, {n: (float(g.nodes[n].voltage), float(g.nodes[n].threshold)) for n in sorted(g.nodes.keys())},
                sorted((g.synapses[s].pre_node_id, g.synapses[s].post_node_id, float(g.synapses[s].weight))
                       for s in list(g.synapses.keys()))), mark.ring_stats()[1]
    plain, let_go = life(False)
    again, _ = life(False)
    full, let_go_full = life(True)
    assert plain == again, "the rig itself does not repeat: nothing can be read from it"
    assert let_go == 0 and let_go_full > 0, "the ring let nothing go: nothing was tried"
    assert [d[3] for d in plain[1]].count(1003) > 0, "n05 never fired of its own stimulation"
    assert sum(map(len, plain[0])) > 10 and plain == full


# ---- M2, the condition on it: a seed laid after a firing's reading (the parent, 04:25 12-27)

def _late_seed_life(monkeypatch, when):
    """The group's members are stimulated under A and fire it. A seed under B is laid on both members `when`; then A goes
    on arriving and the target does not come."""
    g = X._mind(monkeypatch, 1)
    mark = org.cc_cause_mark(g)
    a = org._cc_source_id("turn-a")
    for m in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[m].threshold)
        assert org.cc_cause_seed(g, [m], [cur], source="turn-a", door="edge", hand="deposit") == 1
        g.stimulate(m, cur)
    said = []

    def seed():
        said.append(org.cc_cause_seed(g, ["m1", "m2"], [0.01, 0.01], source="turn-b", door="edge", hand="deposit"))
    met, other = [], threading.Thread(target=seed, daemon=True)
    asked = g._he_ps_to_native                                  # the step asks this after the reading, before the group pass

    def between():
        if when in ("another thread", "no lock") and not met:
            met.append(mark.driven(g.nodes, ["m1", "m2"]))      # the reading has been made
            if when == "no lock":
                mark.seed(g.nodes, ["m1", "m2"], int(g.timestep), org._cc_source_id("turn-b"), 1, 2)
            else:
                other.start()
                other.join(0.3)
                assert other.is_alive() and not said, "a seed was laid inside a step"
        return asked()
    monkeypatch.setattr(g, "_he_ps_to_native", between)
    r = g.step()
    assert "h0" in list(r.fired_hyperedge_ids or []), "the rig's group did not fire"
    if when == "another thread":
        other.join(10)
        assert met == [[a, a]] and said == [2]                  # it was held back until the step was over
    elif when == "after the step":
        seed()
        assert said == [2]
    st = X._st(g)
    step = (mark.driven(g.nodes, ["m1", "m2"]) == [a, a], st["fired_from_the_edge"], st["fired_driven_by_a_later_cause"])
    X._arrive(g, "other", "turn-a")
    for _ in range(10):
        g.step()
    return step, X._st(g)["targets_lowered_by_an_observed_absence"], X._w(g)


@pytest.mark.parametrize("when", ["never", "another thread", "after the step"])
def test_a_seed_laid_after_a_firings_reading_changes_neither_its_cause_nor_what_its_group_learns(monkeypatch, when):
    assert _late_seed_life(monkeypatch, when) == ((True, 1, 0), 1, round(1.0 - X.D, 4))


def test_the_step_lock_is_what_keeps_a_late_seed_out(monkeypatch):
    """(The rig's own control.) Laid between the reading and the group pass WITHOUT the lock, the same seed leaves the firing its
    cause and takes the group's occasion away: so the case above would see it."""
    assert _late_seed_life(monkeypatch, "no lock") == ((True, 0, 1), 0, 1.0)


# ---- M1: made on the very stamp the queue came on at

def test_a_hand_over_made_before_the_queue_went_off_and_on_between_two_passes_is_not_taken():
    """A piece is handed over after a pass; the queue goes off and on; something is shown; then the next pass. The hand-over
    came before the queue did, so the cell it fires has taken part in nothing the queue watched. One handed over after a
    pass the queue was on for is read as ever."""
    g, mark, mon = F._line_mind()
    T._steps(g, 3)
    assert F._hand(g, [["n05"]], 941)
    g.nodes.sf_configure(False)
    g.nodes.sf_configure(True)
    assert mon.note_shown(["n05"], learn=False) == 1
    assert _fires(g, "n05", 3)
    T._steps(g, LIFE + 20)
    assert g.nodes.sf_usual(["n05"])[0][:2] == (0.0, 0.0), "an arrival from before the queue came on was counted"
    assert F._arr(mon)["made_on_the_stamp_the_queue_came_on_at"] == 1
    assert mon.note_shown(["n09"], learn=False) == 1
    F._hand(g, [["n05"]], 942)
    T._steps(g, LIFE + 20)
    assert g.nodes.sf_usual(["n05"])[0][:2] == (1.0, 1.0)


# ---- L1: one node shown for one occurrence is one fact

def test_a_cell_shown_twice_for_an_occurrence_nobody_holds_yet_is_counted_once():
    g, mark, mon = F._line_mind()
    g.step()
    occ = F._hand(g, [["n07"]], 951, channel=0)                 # no channel: nobody will hold it
    for learn in (False, True):                                 # two showings, two watches, one node, one occurrence
        assert mon.note_shown(["n05"], learn=learn, cue_source=951, cue_occurrence=occ) == 1
    g.step()
    assert F._arr(mon)["cues_for_no_held_arrival"] == 1
