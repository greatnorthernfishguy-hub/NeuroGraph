# ---- Changelog ----
# [2026-12-25 04:27] DudeMan CC -- the status dict gains the four counts of the places among partners of one step.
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
# [2026-12-24 00:35] DudeMan CC -- the tests follow the RE-FORM (second outside review; law review 12-24): the
#   provisional mark is on the link, the count knows no link, sleep settles from the links, nothing is removed awake,
#   and a provisional link does not stop its own pair from holding or re-taking its place.
# [2026-12-24 01:02] DudeMan CC -- outside review 3 (REJECT, ten): the prune sweep never takes a provisional link; the
#   sleep's removals are told to the save guardian's ledger and are in the sleep's record; a sleep with the count
#   off still settles; a preview settles nothing and counts nothing; a promoted link is marked changed; the rail's
#   order (promotion before the ten-a-call limit) tested with ten ordinary crossings first; a failure INSIDE the
#   making of a link.
# [2026-12-24 01:48] DudeMan CC -- outside review 4 (REJECT, nine): with a second ordinary link between the same two nodes the
#   PROMOTED link is the one marked changed; a node whose other link is provisional keeps its last-link fair chance;
#   a count switched off in place still ages its places at each sleep; a removal that raises after the link left
#   the store is counted and told; a preview counts nothing in the prune sweep; the sleep's EVENT says what the
#   sleep left, in all three sleeps; a negative k is refused by the surprise touch itself.
# -------------------
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ng_tract = pytest.importorskip("ng_tract")
pytestmark = pytest.mark.skipif(not hasattr(ng_tract.SynapseStore, "cofire_tally_settle_provisional"),
                                reason="this ng_tract has no cofire_tally_settle_provisional")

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
    assert t2["provisional_links"] == 0 and t2["promoted_at_bar"] == 25 and st.get("tie_promoted") == 25
    assert st.get("tie_removed_sleep") == 25 and not st.get("tie_removed_weight_risen")
    assert ab[1] < 0.05 and uv[1] > 0.5      # and the lone cue says the same


def test_an_old_tie_is_removed_at_the_sleep_and_its_cue_stirs_nothing():
    rows, st, ab, uv = rig.sleep_settles(ON, uv=1, show=False)       # the fade as running (50 steps)
    assert rows[0][1] == (25, 25) and rows[1][1] == (0, 25)
    assert st.get("tie_removed_sleep") == 25
    assert ab[1] < 0.05 and uv[1] > 0.5


# ---- [2026-12-24] the two outside reviews of the tie (REJECT, eight and eight), in the re-formed mechanism ----
PROV = {"creation_mode": "first_contact", "provisional": True, "born_weight": 0.1}


def _lived_ab(extra=None, before=None):
    """A then B once under one cause (and nothing else); returns the mind with its 25 provisional links."""
    import logging
    logging.disable(logging.WARNING)
    try:
        rig.causes_on()
        g = rig.bare1(dict(ON, **(extra or {})))
        if before is not None:
            before(g)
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


def _again(g, tag, first="A", then="B"):
    import logging
    logging.disable(logging.WARNING)
    try:
        for _ in range(8):
            g.step()
        rig.give(g, (first,), "cc:conv::%s" % tag)
        g.step(); g.step()
        rig.give(g, (then,), "cc:conv::%s" % tag)
        g.step(); g.step()
    finally:
        logging.disable(logging.NOTSET)


def _ab(g, x="A", y="B"):
    return [g._find_synapse(a, b) for a in rig.ids(x) for b in rig.ids(y) if g._find_synapse(a, b) is not None]


def test_a_first_meeting_link_is_born_with_its_own_note():
    g = _lived_ab()
    links = _ab(g)
    assert len(links) == 25
    for syn in links:
        m = dict(syn.metadata)
        assert m.get("creation_mode") == "first_contact" and m.get("provisional") is True
        assert abs(m.get("born_weight") - syn.weight) < 1e-9
    assert g.first_contact_status() == {"placed": 25, "provisional_links": 25, "provisional_with_place": 25,
                                        "promoted_at_bar": 0, "provisional_unreadable": 0,
                                        # [2026-12-25] the count's places among partners of one step
                                        "same_step_places_ran_out": 0, "same_step_partners_not_reached": 0,
                                        "feeds_without_steps": 0, "same_step_draws": 0}


def test_a_link_another_hand_removed_is_simply_made_at_the_bar_like_any_pair():      # review 1, finding 1
    g = _lived_ab({"sprout_tally_horizon_steps": 3000.0})
    for syn in _ab(g):
        g._remove_synapse_internal(syn.synapse_id)
    assert len(_ab(g)) == 0
    for k in range(6):                       # lived again and again: the pair reaches the bar
        _again(g, "ab%d" % k)
    links = _ab(g)
    assert len(links) == 25                  # every pair linked again, none twice
    fc, st = g.first_contact_status(), g._sprout_tally_stats_dict()
    ordinary = [x for x in links if not dict(x.metadata).get("provisional")]
    # the ten-a-call limit on links MADE at the bar is today's rail: 10 are made there; the pairs it stopped gave up
    # their place, meet again as first meetings, and are provisional links holding a place (nothing is orphaned)
    assert len(ordinary) == 10 and st.get("blocked_cap") == 15
    assert fc["provisional_links"] == 15 and fc["provisional_with_place"] == 15


def test_more_than_ten_pairs_at_the_bar_are_all_promoted():
    """[2026-12-24] the per-call limit bounds links MADE; a provisional link that reached the bar is promoted first."""
    g = _lived_ab({"sprout_tally_horizon_steps": 3000.0})
    for k in range(6):
        _again(g, "ab%d" % k)
    fc, st = g.first_contact_status(), g._sprout_tally_stats_dict()
    assert st.get("tie_promoted") == 25 and not st.get("blocked_cap")
    assert fc["provisional_links"] == 0 and fc["promoted_at_bar"] == 25 and len(_ab(g)) == 25
    g._sprout_tally_sleep_retract()
    assert len(_ab(g)) == 25


def test_a_removal_that_fails_is_met_again_at_the_next_sleep(monkeypatch):           # review 1 finding 2, review 2 finding 3
    g = _lived_ab()
    real = g._remove_synapse_internal
    state = {"n": 0}

    def flaky(sid):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("injected")
        return real(sid)
    monkeypatch.setattr(g, "_remove_synapse_internal", flaky)
    for _ in range(400):                     # the once-lived pairs fade under the floor
        g.step()
    g._sprout_tally_sleep_retract()
    st = g._sprout_tally_stats_dict()
    assert st.get("tie_remove_failed") == 1 and st.get("tie_removed_sleep") == 24 and len(_ab(g)) == 1
    assert g.first_contact_status()["provisional_links"] == 1      # the one left still carries its note
    g._sprout_tally_sleep_retract()                                # the next sleep meets it again
    assert len(_ab(g)) == 0 and st.get("tie_removed_sleep") == 25


def test_a_creation_that_fails_leaves_nothing_half_made(monkeypatch):                # review 1 finding 3, review 2 finding 4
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
    assert st.get("first_create_failed") == 1 and st.get("first_tied") == 24
    links = _ab(g)
    assert len(links) == 24 and all(dict(x.metadata).get("provisional") is True for x in links)
    fc = g.first_contact_status()
    assert fc["provisional_links"] == 24 and fc["provisional_with_place"] == 24 and fc["placed"] == 25


def test_a_provisional_link_whose_pair_holds_no_place_goes_at_the_sleep_and_an_ordinary_link_stays():
    # review 1 finding 5, review 2 findings 5 and 6: nothing binds a link to a place, so a link noted provisional for
    # a pair the count never placed (a stale list, a surprise touch, any other hand) is settled like every other one
    g = _lived_ab()
    u, v = rig.ids("U")[0], rig.ids("V")[0]
    stray = g.create_synapse(u, v, weight=0.1, delay=1, metadata=dict(PROV)).synapse_id
    plain = g.create_synapse(rig.ids("U")[1], rig.ids("V")[1], weight=0.1, delay=1).synapse_id
    assert g.first_contact_status()["provisional_links"] == 26
    g._sprout_tally_sleep_retract()          # A>B still hold their places (lived 4 steps ago)
    assert stray not in g.synapses and plain in g.synapses and len(_ab(g)) == 25


def test_ties_made_earlier_are_settled_with_the_setting_off():                       # review 2, finding 1
    g = _lived_ab()
    g.config["sprout_first_contact_enabled"] = False
    for _ in range(400):
        g.step()
    assert len(_ab(g)) == 25                 # nothing is removed while awake
    g._sprout_tally_sleep_retract()
    assert len(_ab(g)) == 0 and g._sprout_tally_stats_dict().get("tie_removed_sleep") == 25


def test_a_pair_that_lost_its_place_and_recurs_takes_it_again_and_is_kept():         # law review 12-24, option C
    ex = {"sprout_tally_horizon_steps": 3000.0}
    g = _lived_ab(ex)
    assert g.synapses.cofire_tally_clear() == 25          # the count is lost (as at a restart: it is not saved)
    assert g.first_contact_status()["provisional_with_place"] == 0 and len(_ab(g)) == 25
    _again(g, "ab2")                                      # the experience is lived again
    fc = g.first_contact_status()
    assert fc["provisional_with_place"] == 25 and fc["provisional_links"] == 25 and len(_ab(g)) == 25   # no second link
    g._sprout_tally_sleep_retract()
    assert len(_ab(g)) == 25
    # and the same loss with no recurrence: gone at the sleep
    h = _lived_ab(ex)
    h.synapses.cofire_tally_clear()
    h._sprout_tally_sleep_retract()
    assert len(_ab(h)) == 0


def test_a_provisional_link_the_other_way_round_still_blocks_the_pair():             # law review 12-24, condition 1
    import logging
    logging.disable(logging.WARNING)
    try:
        rig.causes_on()
        g = rig.bare1(ON)
        for _ in range(5):
            g.step()
        for a in rig.ids("A"):
            for b in rig.ids("B"):
                g.create_synapse(b, a, weight=0.001, delay=1, metadata=dict(PROV))      # later -> earlier
    finally:
        logging.disable(logging.NOTSET)
    _again(g, "ab")
    assert len(_ab(g)) == 0 and len(_ab(g, "B", "A")) == 25
    assert g.first_contact_status()["placed"] == 0


def test_the_note_is_saved_with_the_link(tmp_path):                                  # law review 12-24, condition 6
    g = _lived_ab()
    before = g.first_contact_status()["provisional_links"]
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    import logging
    logging.disable(logging.WARNING)
    try:
        h = rig.bare1(ON)
        h.restore(path)
    finally:
        logging.disable(logging.NOTSET)
    after = h.first_contact_status()
    assert before == 25 and after["provisional_links"] == 25
    assert after["provisional_with_place"] == 0          # the count is not saved: said, counted, and settled at sleep


@pytest.mark.parametrize("keep", [0, 0.0, 1, 1.5, True, "half"])
def test_a_settling_the_sleep_could_not_run_makes_no_tie(keep):                      # review 1, finding 6
    out, wiring, stats = rig.one_experience({"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": keep},
                                            repeats=1, spacing=22, cause=True, show=False)
    assert wiring == "none" and not stats.get("first_tied")


def test_a_sleep_with_the_setting_off_reads_no_birth_weight_setting():               # review 1, finding 7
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


def test_a_removed_link_is_judged_against_the_weight_it_was_born_at():               # review 1, finding 7
    g = _lived_ab()
    sid = _ab(g)[0].synapse_id
    g.synapses[sid].weight = 0.15                                            # learning raised it
    g.config["initial_sprouting_weight"] = 0.2                               # the setting changed since
    for _ in range(400):
        g.step()
    g._sprout_tally_sleep_retract()
    st = g._sprout_tally_stats_dict()
    assert st.get("tie_removed_weight_risen", 0) >= 1 and not st.get("tie_removed_weight_fallen")


# ---- [2026-12-24] outside review 3 (REJECT, ten) ----
needs_among = pytest.mark.skipif(not hasattr(ng_tract.SynapseStore, "provisional_among"),
                                 reason="this ng_tract has no provisional_among")


@needs_among
def test_the_prune_sweep_never_takes_a_provisional_link_awake():                     # review 3, finding 2
    g = _lived_ab({"grace_period": 20, "sprout_tally_horizon_steps": 3000.0})
    for _ in range(80):                      # far past the grace period, at birth weight, never repeated
        g.step()
    assert len(_ab(g)) == 25
    assert g.first_contact_status()["provisional_with_place"] == 25
    assert g._sprout_tally_stats_dict().get("tie_prune_left", 0) > 0     # the sweep did choose them, and left them


@needs_among
def test_the_sleeps_removals_are_told_to_the_ledger_and_are_in_its_record():        # review 3, finding 1
    g = _lived_ab()
    told = []
    g._event_handlers.setdefault("pruned", []).append(lambda count=0, **_: told.append(count))
    cycles = []
    g._event_handlers.setdefault("sleep_cycle", []).append(lambda **r: cycles.append(r))
    for _ in range(400):
        g.step()
    before = len(g.synapses)
    rec = g.sleep_cycle()
    assert len(_ab(g)) == 0
    assert before - len(g.synapses) <= sum(told)          # every link that went is explained to the ledger
    assert rec["synapses_after"] == len(g.synapses) and rec.get("first_contact_removed") == 25
    assert cycles and cycles[-1]["synapses_after"] == len(g.synapses)


@needs_among
def test_a_sleep_with_the_count_switched_off_still_settles_saved_provisional_links():   # review 3, finding 3
    g = _lived_ab()
    g.synapses.cofire_tally_clear()          # as after a restart: the notes are saved, the places are not
    g.config["sprout_tally_enabled"] = False
    g.config["sprout_first_contact_enabled"] = False
    assert len(_ab(g)) == 25
    g.sleep_cycle()
    assert len(_ab(g)) == 0


@needs_among
def test_a_preview_of_the_sleep_settles_nothing_and_counts_nothing():               # review 3, finding 4
    g = _lived_ab()
    st = g._sprout_tally_stats_dict()
    before = dict(st)
    g.sleep_observe()
    assert len(_ab(g)) == 25 and not st.get("tie_removed_sleep")
    assert {k: v for k, v in st.items() if k.startswith("tie_")} == {k: v for k, v in before.items() if k.startswith("tie_")}
    assert g.first_contact_status()["provisional_with_place"] == 25


def test_a_promoted_link_is_marked_changed_for_the_next_incremental_save():          # review 3, finding 8
    g = _lived_ab({"sprout_tally_horizon_steps": 3000.0})
    ids_ = {x.synapse_id for x in _ab(g)}
    st = g._sprout_tally_stats_dict()
    for k in range(6):
        if st.get("tie_promoted"):
            break
        g._dirty_synapses.clear()            # as an incremental save does
        _again(g, "ab%d" % k)
    assert st.get("tie_promoted") == 25
    assert ids_ <= set(g._dirty_synapses)


def test_promotion_comes_before_the_ten_a_call_limit():                               # review 3, finding 10
    g = _lived_ab()
    us, vs = rig.ids("U"), rig.ids("V")
    crossings = [(u, v) for u in us for v in vs][:10] + [(rig.ids("A")[0], rig.ids("B")[0])]
    assert len(crossings) == 11
    r = {"crossings": 0, "blocked_cap": 0, "blocked_missing": 0, "blocked_existing": 0, "blocked_degree": 0}
    made = g._sprout_tally_rails(crossings, r, at_bar=True)
    assert len(made) == 10 and r.get("tie_promoted") == 1 and r["blocked_cap"] == 0
    assert not dict(g._find_synapse(rig.ids("A")[0], rig.ids("B")[0]).metadata).get("provisional")


def test_a_failure_inside_the_making_of_a_link_leaves_nothing_half_made(monkeypatch):   # review 3, finding 10
    import logging
    import neuro_foundation as nf
    logging.disable(logging.WARNING)
    try:
        rig.causes_on()
        g = rig.bare1(ON)
        for _ in range(5):
            g.step()
        real = nf.Synapse
        state = {"n": 0}

        def flaky(*a, **k):
            if dict(k.get("metadata") or {}).get("creation_mode") == "first_contact":
                state["n"] += 1
                if state["n"] == 2:
                    raise RuntimeError("injected")
            return real(*a, **k)
        monkeypatch.setattr(nf, "Synapse", flaky)
        rig.give(g, ("A",), "cc:conv::ab")
        g.step(); g.step()
        rig.give(g, ("B",), "cc:conv::ab")
        for _ in range(4):
            g.step()
    finally:
        logging.disable(logging.NOTSET)
    st = g._sprout_tally_stats_dict()
    assert st.get("first_create_failed") == 1 and st.get("first_tied") == 24
    links = _ab(g)
    assert len(links) == 24 and all(dict(x.metadata).get("provisional") is True for x in links)
    n_adj = sum(len(g._outgoing.get(a, ())) for a in rig.ids("A"))
    assert n_adj == 24                        # no adjacency entry for a link that was not made


# ---- [2026-12-24 01:48] outside review 4 (REJECT, nine) ----
def _promote_names_links():
    try:
        return isinstance(rig.bare1(ON).synapses.provisional_promote("a", "b"), list)
    except Exception:  # noqa: BLE001
        return False


needs_ids = pytest.mark.skipif(not _promote_names_links(),
                               reason="this ng_tract's provisional_promote does not name the links it promoted")


@needs_ids
def test_with_a_parallel_ordinary_link_the_promoted_link_is_the_one_marked_changed():    # review 4, finding 1
    junk = {}

    def before(g):
        junk["id"] = g.create_synapse(rig.ids("U")[0], rig.ids("V")[0], weight=0.3).synapse_id
    g = _lived_ab({"sprout_tally_horizon_steps": 3000.0}, before=before)
    a, b = rig.ids("A")[0], rig.ids("B")[0]
    prov = g._find_synapse(a, b).synapse_id
    plain = g.create_synapse(a, b, weight=0.3).synapse_id
    g._remove_synapse_internal(junk["id"])       # the ordinary parallel link moves into the freed, lower row
    g._dirty_synapses.clear()                    # as an incremental save does
    r = {"crossings": 0, "blocked_cap": 0, "blocked_missing": 0, "blocked_existing": 0, "blocked_degree": 0}
    assert g._sprout_tally_rails([(a, b)], r, at_bar=True) == [] and r.get("tie_promoted") == 1
    assert prov in g._dirty_synapses
    assert not dict(g.synapses[prov].metadata).get("provisional")
    assert "provisional" not in dict(g.synapses[plain].metadata or {})


@needs_ids
def test_a_node_whose_other_link_is_provisional_keeps_its_last_link_fair_chance():      # review 4, finding 2
    g = _lived_ab({"grace_period": 20, "prune_protected_faint_links": True})
    a = rig.ids("A")[0]

    def links(n):
        return set(g._outgoing.get(n, ())) | set(g._incoming.get(n, ()))
    assert len(links(a)) == 6                    # its anchor link and five provisional ones
    for _ in range(400):                         # far past the grace period; the pairs' places fade
        g.step()
    g.sleep_cycle()
    assert g.first_contact_status()["provisional_links"] == 0     # the sleep settled them all away
    left = links(a)
    assert len(left) == 1                        # the ordinary link was held: the node is not cut off
    assert "last_link_since" in dict(g.synapses[next(iter(left))].metadata or {})


@needs_ids
def test_a_count_switched_off_in_place_still_ages_its_places_at_each_sleep():           # review 4, finding 3
    g = _lived_ab()
    g.config["sprout_tally_enabled"] = False     # in place: the places are still there, and nothing feeds them
    g.config["sprout_first_contact_enabled"] = False
    assert g.first_contact_status()["provisional_with_place"] == 25
    for _ in range(6):
        g.sleep_cycle()
    assert len(_ab(g)) == 0


@needs_ids
def test_a_removal_that_raises_after_the_link_left_is_counted_and_told(monkeypatch):    # review 4, finding 6
    g = _lived_ab()
    real = g._remove_synapse_internal
    state = {"n": 0}

    def half(sid):
        state["n"] += 1
        real(sid)
        if state["n"] == 1:
            raise RuntimeError("injected after the link left the store")
    monkeypatch.setattr(g, "_remove_synapse_internal", half)
    told = []
    g._event_handlers.setdefault("pruned", []).append(lambda count=0, **_: told.append(count))
    for _ in range(400):
        g.step()
    told.clear()
    before = len(g.synapses)
    g._sprout_tally_sleep_retract()
    st = g._sprout_tally_stats_dict()
    assert len(_ab(g)) == 0 and before - len(g.synapses) == 25 == sum(told)
    assert st.get("tie_remove_partial") == 1 and st.get("tie_removed_sleep") == 25 and not st.get("tie_remove_failed")


@needs_ids
def test_a_preview_counts_nothing_in_the_prune_sweep_either():                          # review 4, finding 7
    g = _lived_ab({"grace_period": 20, "sprout_tally_horizon_steps": 3000.0})
    for _ in range(80):
        g.step()
    st = g._sprout_tally_stats_dict()
    was = st.get("tie_prune_left", 0)
    assert was > 0
    g.sleep_observe()
    assert st.get("tie_prune_left", 0) == was and len(_ab(g)) == 25


DISUSE = {"sleep_disuse_enabled": True, "structural_plasticity_in_sleep": True, "sleep_downscale_d0": 0.1,
          "sleep_downscale_h": 0.05, "sleep_weight_grace_sleeps": 1, "sleep_last_link_grace_sleeps": 2,
          "sleep_credit_shield_kappa": 0.15}


@needs_ids
@pytest.mark.parametrize("mode", ["plain", "disuse", "chunked"])
def test_the_sleeps_event_says_what_the_sleep_left(mode):                               # review 4, finding 8
    extra = {} if mode == "plain" else dict(DISUSE)
    if mode == "chunked":
        extra.update({"sleep_clearance_chunk_seconds": 0.05, "sleep_clearance_chunk_gap_seconds": 0.0})
    g = _lived_ab(extra)
    told, cycles = [], []
    g._event_handlers.setdefault("pruned", []).append(lambda count=0, **_: told.append(count))
    g._event_handlers.setdefault("sleep_cycle", []).append(lambda **r: cycles.append(r))
    for _ in range(400):
        g.step()
    told.clear()
    before = len(g.synapses)
    rec = g.sleep_cycle()
    assert len(_ab(g)) == 0 and rec.get("disuse", False) == (mode != "plain")
    ev = cycles[-1]
    assert ev["synapses_after"] == len(g.synapses) == rec["synapses_after"]
    assert ev.get("first_contact_removed") == 25 and "tally_retracted" in ev
    assert ev["pruned"] == before - len(g.synapses) == sum(told)      # the ledger's two sums agree


@needs_ids
def test_the_surprise_touch_refuses_a_negative_k_itself():                              # review 4, finding 9
    g = _lived_ab()
    with pytest.raises(ValueError):
        g.synapses.cofire_tally_surprise("a", "zz", 30, -1, 4.0, 0.98, 0.3, 5)
    assert list(g.synapses.cofire_tally_last_firsts()) == []


@needs_ids
def test_the_capture_keeps_first_contacts_counts_of_its_own_instant(tmp_path):          # review 4, finding 5
    from openclaw_hook import NeuroGraphMemory
    ng = NeuroGraphMemory(workspace_dir=str(tmp_path), config={"tonic": {"enabled": False},
                                                               "peer_bridge": {"enabled": False}})
    calls = []
    real = ng.graph.first_contact_status

    def spy():
        calls.append(bool(ng.graph._step_lock._is_owned()))
        return dict(real(), provisional_links=7)
    ng.graph.first_contact_status = spy
    ng._capture_checkpoint_state()
    assert calls == [True]                                   # read once, inside the capture's own lock hold
    assert ng._first_contact_at_capture["provisional_links"] == 7

    def boom():
        raise RuntimeError("x")
    ng.graph.first_contact_status = boom
    ng._capture_checkpoint_state()                           # a failed read never stops a capture, and is kept
    assert ng._first_contact_at_capture == {"read_error": "RuntimeError"}
