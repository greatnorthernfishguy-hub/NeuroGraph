# ---- Changelog ----
# [2026-12-25 23:21] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: an arrival begins where it lands (the
#   re-form after the landing's third outside REJECT, part A)
# What: on the real native stores and the normal step: nobody says an arrival. A marked landing that carries the
#       channel field (which door's hook gave this text) begins one, in the same queue step as the parts of its
#       first step; a landing without the field begins none; one that only presented cells is counted apart. A
#       landing of a cause whose arrival is open CONTINUES it, and the response is measured from the last landing
#       (law review 19b: contiguity); pieces a whole response apart are two arrivals, and so the same prompt sent
#       later opens again. An event that leaves the mark's record before the queue was told is a lost arrival,
#       counted. Each score says how many of its arrivals were long ones. The saying code is gone.
# Why:  Josh 12-25 on the third REJECT: "Reform. Brain-like and not database shaped."; law review 19 and 19b
#       (~/.cache/he-store/land1225/reform_brief.md, part A and the addendum); self-tuner outcome design
#       section 32; round 3 finding 1.
# How:  the shown-mind rig of test_surfacing_selftune. On the round-3 heads every case here fails at the seed's
#       new argument (there is no channel field there): what they pin is the form, not a fault found by a run.
# -------------------
import inspect

import pytest

import cc_ng_organism as org
import neuro_foundation as NF
import test_surfacing_selftune as T

PROMPT = 1          # the channel field: the prompt hook gave this text
LIFE = 69           # a response by the default mark: (depth 2 + 1) x (window 20 + look-back 3) engine steps


def _land(g, mark, nid, cause, channel=PROMPT, fire=True):
    """A piece of text lands on this node now under this cause; it fires at the next step."""
    assert mark.seed(g.nodes, [nid], g.timestep, cause, 1, 1, None, channel) == 1
    if fire:
        T._warm(g, nid, 1.60)


def _arr(mon):
    return mon.tuning_stats()["outcome"]["arrivals"]


def test_a_marked_landing_with_the_channel_begins_an_arrival_and_its_first_step_is_counted():
    """Law review 19, part A, condition 1: the arrival is opened from the landing BEFORE the parts of the same
    report are taken, so the shown node the landing itself fires took part."""
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05", "n06"], learn=False) == 2
    g.step()
    _land(g, mark, "n05", 700)
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8 and by["n06"]["excess"] == 0.0
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["lost"], a["presented_only"]) == (1, 0, 1, 0, 0)
    assert mon.tuning_stats()["outcome"]["counted_later"] == 1


def test_a_landing_without_the_channel_begins_no_arrival():
    """The mind's own reply, a tool's cue, the Tonic's thread: a seed that no hook's text came with."""
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _land(g, mark, "n05", 701, channel=0)
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE + 40)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    assert (out["arrivals"]["begun"], out["counted_later"], out["watches_met_no_arrival"]) == (0, 0, 1)


def test_a_landing_that_only_presented_cells_begins_no_arrival_and_is_counted_apart():
    """Condition 4: "landed" means at least one cell MARKED."""
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert mark.seed(g.nodes, [], g.timestep, 702, 1, 1, ["n05"], PROMPT) == 0
    T._steps(g, 3)
    a = _arr(mon)
    assert (a["begun"], a["presented_only"]) == (0, 1)


def test_a_text_that_keeps_arriving_is_one_arrival_measured_from_its_last_landing():
    """Law review 19b, contiguity. Pieces of one cause land 30 steps apart; the fourth, 100 steps after the
    first (past one response from the FIRST, inside one from the last before it), lands on the shown node. It
    took part: one arrival, continued three times, settled one response after its LAST landing and not before."""
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    for nid in ("n06", "n07", "n08"):
        _land(g, mark, nid, 703)
        T._steps(g, 30)
    T._steps(g, 10)
    _land(g, mark, "n05", 703)                      # 100 steps after the first landing
    assert "n05" in g.step().fired_node_ids
    T._steps(g, LIFE - 10)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["open"]) == (1, 3, 0, 1)
    T._steps(g, 20)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"], a["open"]) == (1, 3, 1, 0)
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 1 and out["arrivals"]["parts_after_response"] == 0
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8
    # law review 19b, condition 3: the score says which of its arrivals were long ones, to be read apart
    assert (by["n05"]["arrivals"], by["n05"]["arrivals_long"], by["n05"]["taken_part"], by["n05"]["taken_part_long"]) == (1, 1, 1, 1)
    # condition 4: the watch was held open past the span one response from the first landing would have given it
    assert out["watches_held_longer"] == 1


def test_pieces_a_whole_response_apart_are_two_arrivals_so_the_same_prompt_sent_later_opens_again():
    """The stated consequence of contiguity, and the only key: is an arrival of this cause open."""
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _land(g, mark, "n06", 704)
    T._steps(g, LIFE + 11)
    _land(g, mark, "n07", 704)
    T._steps(g, LIFE + 11)
    a = _arr(mon)
    assert (a["begun"], a["continued"], a["settled"]) == (2, 0, 2)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert (by["n05"]["arrivals"], by["n05"]["arrivals_long"]) == (2, 0)


def test_a_landing_that_leaves_the_marks_record_before_the_queue_is_told_is_a_lost_arrival():
    """Condition 2. The mark's record holds so many events; more than that laid between two of its steps: the
    oldest leave it untold."""
    g, mark, mon = T._shown_mind()
    g.step()
    held = mark.ring_stats()
    cap = 1 << 16
    for i in range(cap + 3):
        assert mark.seed(g.nodes, ["n06"], g.timestep, 800 + i, 1, 1, None, PROMPT) == 1
    T._steps(g, 2)
    a = _arr(mon)
    assert a["lost"] == 3, (a, held, mark.ring_stats())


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
    g, mark, mon = T._shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _land(g, mark, "n05", 705)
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
