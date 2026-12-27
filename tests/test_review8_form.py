# ---- Changelog ----
# [2026-12-27 09:09] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 21) -- CREATE
# What: outside review 8's own cases (review8_findings.md beside the brief): M1 (two clocks for one comparison), L1 (a refused
#       hand-over that ends unbegun was not counted), L2 (one waiting pair counted twice), L3 (an old event that does not say which of
#       its cells were marked gave a door), L4 (a save that names occurrences only by their ends was dropped in silence).
# Why:  addendum 21: "Each with a behaviour test seen failing on c00cdd8 / 34ec521".
# How:  the rig is test_occurrence_record_form's.
# -------------------
import logging

import msgpack

import cc_ng_organism as org
import test_occurrence_record_form as F
import test_surfacing_selftune as T
from test_occurrence_record_form import EDGE, LIFE, THREAD
from test_review5_form import QUIET, _fires


def _written(data, path):
    with open(path, "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    return str(path)


# ---- M1: when the queue came on and when a hand-over was made are told by one clock, the line's

def test_a_hand_over_made_while_the_queue_was_off_is_not_taken_after_a_restore_to_an_earlier_step(tmp_path):
    """The line has stamped step 1; the same mind is put back to its step 0, takes one step with the queue off, and is handed
    something. Then the queue comes on. The hand-over came first: the cell it fires has taken part in nothing."""
    g = T._graph()
    mark, mon = T._marked(g), T._mon(g)
    path = str(tmp_path / "at_0.msgpack")
    g.checkpoint(path)
    T._steps(g, 2)
    g.nodes.sf_configure(False)
    g.restore(path)
    assert int(g.timestep) == 0
    g.nodes.set_cause_ledger(True)
    g.synapses.arrive_set_on(True)
    g.step()
    assert F._hand(g, [["n05"]], 961)
    g.nodes.sf_configure(True)
    assert mon.note_shown(["n09"], learn=False) == 1
    assert _fires(g, "n05", 3)
    T._steps(g, LIFE + 20)
    assert g.nodes.sf_usual(["n05"])[0][:2] == (0.0, 0.0), "an arrival from before the queue came on was counted"
    assert F._arr(mon)["made_on_the_stamp_the_queue_came_on_at"] == 1
    assert mon.note_shown(["n09"], learn=False) == 1            # and the line's clock goes on: a later one is read as ever
    F._hand(g, [["n05"]], 962)
    T._steps(g, LIFE + 20)
    assert g.nodes.sf_usual(["n05"])[0][:2] == (1.0, 1.0)


# ---- L1: a refusal is counted once, though the refused hand-over ends without ever beginning

def test_a_refused_hand_over_that_ends_without_beginning_is_counted_once():
    g = T._graph()
    mark, mon = T._marked(g), T._mon(g)
    assert mon.note_shown(["n09"], learn=False) == 1
    assert F._hand(g, [["n05"], [], ["n05"]], 963)              # before the first pass there ever was
    g.remove_node("n05")                                        # its one cell is gone before it lands
    T._steps(g, 6)
    a = F._arr(mon)
    assert (a["begun"], a["made_on_the_stamp_the_queue_came_on_at"], a["made_before_the_queue_came_on"]) == (0, 1, 0)


# ---- L2: one node waiting for one occurrence is counted once, whichever counter it is

def test_a_waiting_pair_whose_watch_makes_room_for_its_own_node_is_counted_once():
    """The queue's 256 watches are full and the oldest is n000's, shown for a hand-over nobody will hold. n000 is shown for it
    again, in the other learning mode: its old watch makes room for its new one."""
    g = T._graph(300)
    mark, mon = T._marked(g), T._mon(g)
    g.step()
    occ = F._hand(g, [["n290"]], 964, channel=0)
    first = sorted(g.nodes.keys())[0]
    others = [n for n in sorted(g.nodes.keys()) if n != first][:255]
    assert mon.note_shown([first], learn=False, cue_source=964, cue_occurrence=occ) == 1
    assert mon.note_shown(others, learn=False) == 255
    was = g.nodes.sf_engagement()[3]
    assert mon.note_shown([first], learn=True, cue_source=964, cue_occurrence=occ) == 1
    assert g.nodes.sf_engagement()[3] == was + 1, "the rig's queue was not full: nothing was tried"
    g.step()
    a = F._arr(mon)
    assert (a["cues_let_go_untold"], a["cues_for_no_held_arrival"]) == (0, 1)


# ---- L3: an event of an older save does not say which of its cells were marked, so it gives no door

def test_an_older_saves_stimulation_gives_its_firing_the_cause_and_no_door(tmp_path):
    """A cell is marked through the thread's door, and on the same step an event of the same cause only names it, through the
    edge's. A save of before does not say which event marked it: no door is guessed."""
    g, mark, mon = F._line_mind()
    T._steps(g, 2)
    t = int(g.timestep)
    mark.seed(g.nodes, ["n05"], t, 965, THREAD, 0)
    mark.seed(g.nodes, [], t, 965, EDGE, 1, ["n05"])
    path = str(tmp_path / "now.msgpack")
    g.checkpoint(path)
    data = F._saved(path)

    def fired_from(p):
        g2, mark2, _ = F._cold(p)
        g2.stimulate("n05", 3.0 * float(g2.nodes["n05"].threshold))
        assert _fires(g2, "n05")
        return mark2.provenance(g2.nodes, ["n05"])[0], mark2.provenance_stats()["own_stimulation_not_kept"]
    assert fired_from(path) == ((965, THREAD, 0, False), 0)     # this save says it
    events = data["cause_record"]["mark"][6]
    assert len(events) == 2 and {len(e) for e in events} == {7}
    for e in events:
        del e[6:]
    assert fired_from(_written(data, tmp_path / "before.msgpack")) == ((965, 0, 0, False), 1)


# ---- L4: a save that names occurrences only by their ends is refused aloud

def test_a_save_that_names_occurrences_only_by_their_ends_is_counted_and_said(tmp_path, caplog):
    g, mark, mon = F._line_mind()
    g.step()
    path = str(tmp_path / "now.msgpack")
    g.checkpoint(path)
    data = F._saved(path)
    data.pop("arrival_occurrences", None)
    data["arrival_line"] = []
    data["cause_record"] = {"mark": [None, None, [], [], [], [], [], [], [[1.0, 7, False], [1.0, 8, True]]]}
    with caplog.at_level(logging.ERROR):
        g2, _, _ = F._cold(_written(data, tmp_path / "ends.msgpack"))
    assert org.cc_cause_stats(g2)["arrive_saved_occurrences_refused_no_counter"] == 2
    assert any("REFUSED" in r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
