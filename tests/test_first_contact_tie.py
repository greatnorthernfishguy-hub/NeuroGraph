# ---- Changelog ----
# [2026-12-23 23:40] DudeMan CC (Claude Fable 5.2, laptop; SQ11; Josh 2026-12-23 "Yes, build section 3.2") -- CREATE
# What: the tie at first contact as behaviour, on real native stores and the normal step: after ONE experience
#   (A, then B two steps later, one cause) A alone lifts the whole B population far above its uncued level; B alone
#   does not lift A; lived in the other order, A does not lift B; an unrelated cue lifts its own partner and not B;
#   a population fired at A's own timing under ANOTHER cause does not lift B. Sleep settles: with the corrected fade
#   a once-lived tie survives one sleep and is gone at the second, a much-lived one becomes an ordinary link and
#   stays. Without growth by cause, or without the sleep's settling, no tie is made at all.
# Why:  docs superpowers/specs/2026-12-17-how-an-act-enters-the-mind-design.md 3.2 rows 1 and 2, section 10; the
#   outside look's Addendum 5 and its test corrections; law review 12-23 conditions 1, 6, 9.
# How:  tests/small_circuit_transfer.py is the rig (run it by hand for the full read). Each test runs in its own
#   process state as far as the cause switches go: they are environment variables, cleared before and after.
# -------------------
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ng_tract = pytest.importorskip("ng_tract")
pytestmark = pytest.mark.skipif(not hasattr(ng_tract.SynapseStore, "cofire_tally_tie"),
                                reason="this ng_tract has no cofire_tally_tie")

import small_circuit_transfer as rig  # noqa: E402

ON = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5}
CAUSE_KEYS = ("CC_NG_HOMEO_CAUSE", "CC_NG_GROWTH_CAUSE")


@pytest.fixture(autouse=True)
def _causes_cleared():
    for k in CAUSE_KEYS:
        os.environ.pop(k, None)
    yield
    for k in CAUSE_KEYS:
        os.environ.pop(k, None)


def test_one_experience_ties_and_a_lone_cue_re_stirs_its_partner_only():
    out, wiring, stats = rig.one_experience(ON, repeats=1, spacing=22, cause=True, show=False)
    assert wiring == "A>B 25, U>V 25", wiring          # earlier to later, inside one cause, nothing else
    assert stats.get("first_tied") == 50 and not stats.get("first_blocked_cap")
    uncued = out["nothing cued -> B"][1]
    cued = out["A alone -> B"]
    assert cued[1] > 0.5 and cued[1] > 20 * uncued, (cued, uncued)      # the whole population, not one cell
    assert cued[0] - cued[1] < 0.1                                       # no handful of cells chosen by position
    for name in ("order reversed at the probe: B alone -> A", "order reversed in the living (B then A): A alone -> B",
                 "unrelated cue: U alone -> B", "another experience at A's own timing: Z alone -> B"):
        assert out[name][1] < 2 * uncued + 0.01, (name, out[name], uncued)
    assert out["the unrelated cue's own partner: U alone -> V"][1] > 0.5


def test_without_growth_by_cause_no_tie_is_made():
    out, wiring, stats = rig.one_experience(ON, repeats=1, spacing=22, cause=False, show=False)
    assert wiring == "none" and not stats.get("first_tied")


def test_without_the_sleeps_settling_no_tie_is_made():
    out, wiring, stats = rig.one_experience({"sprout_first_contact_enabled": True}, repeats=1, spacing=22,
                                            cause=True, show=False)
    assert wiring == "none" and not stats.get("first_tied")


def test_sleep_removes_an_unrepeated_tie_and_keeps_an_established_one():
    ex = dict(ON, sprout_tally_horizon_steps=3000.0)
    rows, st, ab, uv = rig.sleep_settles(ex, uv=8, second_after=300, show=False)
    (_, before, _), (_, first, t1), (_, second, t2) = rows
    assert before == (25, 25)
    assert first == (25, 25)                 # lived once, 100 steps before the sleep: kept once
    assert second == (0, 25)                 # not lived again: gone; lived eight times: an ordinary link now
    assert t2["tied_held"] == 0 and t2["tied_reached_bar"] == 25
    assert st.get("tie_removed_sleep") == 25 and not st.get("tie_removed_weight_risen")
    assert ab[1] < 0.05 and uv[1] > 0.5      # and the lone cue says the same


def test_an_old_tie_is_removed_at_the_sleep_and_its_cue_stirs_nothing():
    rows, st, ab, uv = rig.sleep_settles(ON, uv=1, show=False)       # the fade as running (50 steps)
    assert rows[0][1] == (25, 25) and rows[1][1] == (0, 25)
    assert st.get("tie_removed_sleep") == 25
    assert ab[1] < 0.05 and uv[1] > 0.5


# ---- [2026-12-23 23:59] the first outside review of the tie (REJECT, eight): one test per finding it reproduced ----
def _lived_ab(extra=None, uv=0):
    """A then B once under one cause (and nothing else); returns the mind with its 25 ties held."""
    import logging
    logging.disable(logging.WARNING)
    try:
        rig.causes_on()
        g = rig.bare1(dict(ON, **(extra or {})))
        for _ in range(5):
            g.step()
        rig.give(g, ("A",), "cc:conv::ab")
        g.step(); g.step()
        rig.give(g, ("B",), "cc:conv::ab")
        for _ in range(4):
            g.step()
    finally:
        logging.disable(logging.NOTSET)
    return g


def _ab_ids(g):
    return [g._find_synapse(a, b).synapse_id for a in rig.ids("A") for b in rig.ids("B")
            if g._find_synapse(a, b) is not None]


def test_a_tie_whose_link_another_hand_removed_crosses_like_any_pair():      # finding 1
    g = _lived_ab({"sprout_tally_horizon_steps": 3000.0})
    assert len(_ab_ids(g)) == 25
    for sid in _ab_ids(g):
        g._remove_synapse_internal(sid)
    assert len(_ab_ids(g)) == 0
    for k in range(6):                       # lived again and again: the pair reaches the bar
        for _ in range(8):
            g.step()
        rig.give(g, ("A",), "cc:conv::ab%d" % k)
        g.step(); g.step()
        rig.give(g, ("B",), "cc:conv::ab%d" % k)
        g.step(); g.step()
    ts = dict(g.synapses.cofire_tally_tie_stats())
    assert ts["tied_at_bar_link_gone"] == 25 and ts["tied_reached_bar"] == 0
    assert len(_ab_ids(g)) == 25             # the links were made again, as for any pair at the bar


def test_one_failed_removal_does_not_strand_the_rest(monkeypatch):           # finding 2
    g = _lived_ab()
    ids_ = _ab_ids(g)
    real = g._remove_synapse_internal
    state = {"n": 0}

    def flaky(sid):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("injected")
        return real(sid)
    monkeypatch.setattr(g, "_remove_synapse_internal", flaky)
    for _ in range(400):                     # the once-lived ties fade under the floor
        g.step()
    g._sprout_tally_sleep_retract()
    st = g._sprout_tally_stats_dict()
    assert st.get("tie_remove_failed") == 1 and st.get("tie_removed_sleep") == 24
    assert len(_ab_ids(g)) == 1 and len(ids_) == 25
    assert dict(g.synapses.cofire_tally_tie_stats())["lost_waiting"] == 0


def test_a_failed_creation_leaves_no_untold_link(monkeypatch):               # finding 3
    import logging
    logging.disable(logging.WARNING)
    try:
        rig.causes_on()
        g = rig.bare1(ON)
        for _ in range(5):
            g.step()
        real = g.create_synapse
        state = {"n": 0}

        def flaky(*a, **k):
            state["n"] += 1
            if state["n"] == 2:
                raise RuntimeError("injected")
            return real(*a, **k)
        monkeypatch.setattr(g, "create_synapse", flaky)
        rig.give(g, ("A",), "cc:conv::ab")
        g.step(); g.step()
        rig.give(g, ("B",), "cc:conv::ab")
        for _ in range(4):
            g.step()
    finally:
        logging.disable(logging.NOTSET)
    st = g._sprout_tally_stats_dict()
    assert st.get("first_create_failed") == 1 and st.get("first_tied") == 24 and not st.get("first_tie_not_taken")
    assert len(_ab_ids(g)) == 24
    assert dict(g.synapses.cofire_tally_tie_stats())["tied_held"] == 24      # every link made is held by its place


def test_the_count_takes_a_tie_only_for_a_pair_it_just_placed():             # finding 5
    g = _lived_ab()
    a, b = rig.ids("A")[0], rig.ids("B")[0]
    sid = g._find_synapse(a, b).synapse_id
    assert g.synapses.cofire_tally_last_firsts() == [] or (a, b) not in [tuple(x) for x in g.synapses.cofire_tally_last_firsts()]
    assert g.synapses.cofire_tally_tie([(a, b, sid)]) == 0                   # already tied, and not a fresh placement
    u, v = rig.ids("U")[0], rig.ids("V")[0]
    other = g.create_synapse(u, v, weight=0.1, delay=1)
    assert g.synapses.cofire_tally_tie([(u, v, other.synapse_id)]) == 0      # a pair the count never placed


@pytest.mark.parametrize("keep", [0, 0.0, 1, 1.5, True, "half"])
def test_a_settling_the_sleep_could_not_run_makes_no_tie(keep):              # finding 6
    out, wiring, stats = rig.one_experience({"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": keep},
                                            repeats=1, spacing=22, cause=True, show=False)
    assert wiring == "none" and not stats.get("first_tied")


def test_a_sleep_with_the_setting_off_reads_no_birth_weight_setting():       # finding 7
    import logging
    logging.disable(logging.WARNING)
    try:
        g = rig.bare1({})
        for _ in range(3):
            g.step()
        g.config["initial_sprouting_weight"] = None
        assert g._sprout_tally_sleep_retract() == 0
    finally:
        logging.disable(logging.NOTSET)


def test_a_removed_tie_is_judged_against_the_weight_it_was_tied_at():        # finding 7, second half
    g = _lived_ab()
    sid = _ab_ids(g)[0]
    g.synapses[sid].weight = 0.15                                            # learning raised it
    g.config["initial_sprouting_weight"] = 0.2                               # the setting changed since
    for _ in range(400):
        g.step()
    g._sprout_tally_sleep_retract()
    st = g._sprout_tally_stats_dict()
    assert st.get("tie_removed_weight_risen", 0) >= 1 and not st.get("tie_removed_weight_fallen")
