# ---- Changelog ----
# [2026-12-26 17:55] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 13) -- one sender landing twice under two causes: the driving
#   cause, the group's expectation and its weight are as the rule of ng-tract-rs 59f92e4 gives them. Passes on 59f92e4.
# [2026-12-25 00:35] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: the section 5 rig of the what-arrived design
# What: on the real native stores and the normal step, one hand-made group over m1 and m2 with the target tgt: what
#       moves the target's weight when CC_NG_HE_EXPECT_ARRIVED is on, case by case (design 3.2's table), and that
#       the rule is refused, said and counted where it cannot be honoured.
# Why:  Josh 2026-12-24 "Yes, please do"; 2026-12-23 "Yes, build section 3.2". Design: docs superpowers/specs/
#       2026-12-24-what-arrived-and-what-the-mind-made-design.md 3.2 and 5 (every new test fails on the parent wheel).
# How:  no skip on a wheel without the rule: there the engine refuses and these tests FAIL, as they must.
# [2026-12-25 00:41] DudeMan CC -- design 3.3, the old brake: a group whose targets are its own members, kicked once or
#       stimulated for a while from the thread's door, then left alone. With group habituation the group stops after 3
#       firings under either rule; the rule is refused where habituation is off (there only the regulator would end it).
# [2026-12-25 01:00] DudeMan CC -- law review 8: the window is judged by the arrival's own step (its last step counts, the step
#       after does not); a restore drops the open occasions; the kernel itself keeps the old lowering without group
#       habituation; four tests now prove what their names say (the resting cell is really stimulated and really
#       resting; "not an observation" is read from its own count; the two rules are each checked in force).
# [2026-12-25 01:33] DudeMan CC -- the outside look's twelfth read: an echo is the same occasion (the window stays the
#       first firing's; a new presentation opens the next); the stimulation that brought the firing about cannot
#       confirm it; what a deposit alone raised or continued is counted apart.
# [2026-12-25 02:04] DudeMan CC -- the outside code review: a value of 3 is refused; each graph reports its own state;
#       a confirmation at the ceiling is counted as a confirmation (three counts renamed).
# [2026-12-25 02:58] DudeMan CC -- after the diagnostic copy run EXPA_1225: an occasion opened for a group with no target
#       is counted (the run moved no weight and nothing said whether its four groups had a target).
# -------------------
import pytest

import cc_ng_organism as org
from neuro_foundation import Graph

D, P, WIN = 0.02, 0.05, 5           # WIN: he_output_learning_window, the engine's default


def _mind(monkeypatch, mode, groups="1", targets=("tgt",)):
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "through_groups"):
        pytest.skip("ng_tract without through_groups")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", groups)
    monkeypatch.setenv("CC_NG_HE_EXPECT_ARRIVED", str(mode))
    monkeypatch.setattr(org, "_CC_EXPECT", {"asked": 0, "in_force": 0, "refused": None, "warned": None})
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True,
           "he_target_unlearn_enabled": True, "he_target_unlearn_d": D, "he_target_unlearn_p": P,
           "he_target_unlearn_floor": 0.1, "he_habituation_enabled": True}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in ("m1", "m2", "tgt", "other"):
        g.create_node(node_id=nid)
    g.create_node(node_id="anchor")                 # never fires: it only keeps the unlinked cells from being collected
    for nid in ("m1", "m2", "tgt", "other"):
        g.create_synapse("anchor", nid, weight=0.05, delay=1)
    he = g.create_hyperedge({"m1", "m2"}, output_targets=list(targets), hyperedge_id="h0")
    he.activation_count = 100
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()
            and hasattr(g.hyperedges, "set_cause_mark")):
        pytest.skip("this build does not run the native step with a native hyperedge store")
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()                                   # the rule's first read only takes its place in the record
    return g


def _w(g):
    """The one group's one target weight (a target never written has full weight)."""
    _, ws = g.hyperedges.target_weights_all()
    assert len(ws) <= 1
    return round(float(ws[0]), 4) if ws else 1.0


def _arrive(g, nid, cause, door="edge", hand="deposit", stim=False, k=0.2):
    cur = k * float(g.nodes[nid].threshold)
    assert org.cc_cause_seed(g, [nid], [cur], source=cause, door=door, hand=hand if door == "edge" else None) == 1
    if stim:
        g.stimulate(nid, cur)


def _occasion(g, cause, door="edge", door2=None, then=(), after_one_step=(), settle=9, at=None, watch=None, kick=()):
    """The group's two members are stimulated as one experience (through `door`; m2 through `door2` if given); the
    group fires on the next step. `then`: arrivals right after the firing; `after_one_step`: one step later; `at`:
    {k: [arrivals]} made k steps after the firing's step (k = 0 is `then`). `watch`: a list that receives, per step
    after the firing, the set of rig cells that fired. `kick`: cells stimulated to fire right after the firing with
    NO seed (the mind's own activity: no arrival is recorded for it)."""
    at = dict(at or {})
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        d = door2 if (door2 and nid == "m2") else door
        assert org.cc_cause_seed(g, [nid], [cur], source=cause, door=d, hand="deposit" if d == "edge" else None) == 1
        g.stimulate(nid, cur)
    r = g.step()
    assert "h0" in list(r.fired_hyperedge_ids or []), "the rig's group did not fire"
    for a in list(then) + list(at.get(0, ())):
        _arrive(g, *a[:2], **(a[2] if len(a) > 2 else {}))
    for nid in kick:
        g.stimulate(nid, 2.0 * float(g.nodes[nid].threshold))
    r = g.step()
    if watch is not None:
        watch.append(set(r.fired_node_ids or []))
    for a in list(after_one_step) + list(at.get(1, ())):
        _arrive(g, *a[:2], **(a[2] if len(a) > 2 else {}))
    for k in range(settle):
        r = g.step()
        if watch is not None:
            watch.append(set(r.fired_node_ids or []))
        assert "h0" not in list(r.fired_hyperedge_ids or []), "the group fired again inside the settling steps"
        for a in at.get(k + 2, ()):
            _arrive(g, *a[:2], **(a[2] if len(a) > 2 else {}))


def _st(g):
    return {k[len("expect_"):]: v for k, v in org.cc_cause_stats(g).items() if k.startswith("expect_")}


def test_the_rule_is_in_force_and_says_so(monkeypatch):
    g = _mind(monkeypatch, 1)
    st = _st(g)
    assert (st["asked"], st["in_force"], st["refused"]) == (1, 1, None)
    assert g.hyperedges.expect_arrived() == 1


def test_an_observed_absence_lowers_and_an_arrival_raises_and_silence_moves_nothing(monkeypatch):
    g = _mind(monkeypatch, 1)
    assert _w(g) == 1.0
    # the experience went on arriving (the same cause, at another node) and the target did not come: down, each time
    for i in range(3):
        _occasion(g, "turn-%d" % i, then=[("other", "turn-%d" % i)])
    assert _w(g) == round(1.0 - 3 * D, 4)
    # nothing more arrived: silence is not evidence (today's rule would lower here)
    _occasion(g, "turn-quiet")
    assert _w(g) == round(1.0 - 3 * D, 4)
    # the target arrives from outside inside the window, twice: raised once for the occasion, and not lowered
    _occasion(g, "turn-yes", then=[("tgt", "turn-yes"), ("tgt", "turn-yes")])
    assert _w(g) == round(1.0 - 3 * D + P, 4)
    st = _st(g)
    assert (st["fired_from_the_edge"], st["targets_lowered_by_an_observed_absence"], st["targets_confirmed_by_an_arrival"],
            st["occasions_the_experience_went_on"], st["occasions_nothing_more_arrived"]) == (5, 3, 1, 4, 1)
    assert st["occasions_open"] == 0 and st["steps_arrivals_could_not_be_read"] == 0


def test_an_arrival_is_read_from_the_stimulation_also_when_the_cell_is_resting(monkeypatch):
    g = _mind(monkeypatch, 1)
    for i in range(3):                                              # three absences first: room under the ceiling of 1
        _occasion(g, "turn-a%d" % i, then=[("other", "turn-a%d" % i)])
    w0 = _w(g)
    assert w0 == round(1.0 - 3 * D, 4)
    # the target fires by the mind's own activity on the step after the group's firing (no arrival), and rests; the
    # arrival then lands on it, with its current, and cannot fire it: it still counts
    seen = []
    _occasion(g, "turn-b", kick=("tgt",), after_one_step=[("tgt", "turn-b", {"stim": True, "k": 2.0})], watch=seen)
    assert "tgt" in seen[0], "the target did not fire on the step after the group's firing"
    assert "tgt" not in seen[1], "the target was not resting when the arrival landed on it"
    assert _w(g) == round(w0 + P, 4)


def test_an_unrelated_arrival_is_no_observation_and_any_arrival_on_the_target_confirms(monkeypatch):
    g = _mind(monkeypatch, 1)
    for i in range(3):
        _occasion(g, "turn-a%d" % i, then=[("other", "turn-a%d" % i)])
    w0 = _w(g)
    assert w0 == round(1.0 - 3 * D, 4)
    n0 = _st(g)
    _occasion(g, "turn-b", then=[("other", "another-turn")])       # another experience arrived: not an observation
    assert _w(g) == w0
    n1 = _st(g)
    assert n1["occasions_nothing_more_arrived"] == n0["occasions_nothing_more_arrived"] + 1   # read, and judged silence
    assert n1["occasions_the_experience_went_on"] == n0["occasions_the_experience_went_on"]
    _occasion(g, "turn-c", then=[("tgt", "another-turn-2")])       # the target arrived from outside: confirmed
    assert _w(g) == round(w0 + P, 4)
    n2 = _st(g)
    assert n2["targets_confirmed_by_an_arrival"] == 1 and n2["targets_confirmed_by_another_causes_arrival"] == 1
    assert n2["occasions_nothing_more_arrived"] == n1["occasions_nothing_more_arrived"] + 1   # its own cause did not go on


@pytest.mark.parametrize("door,key", [("thread", "fired_from_the_thread"), ("relived", "fired_relived")])
def test_a_firing_from_the_minds_own_thread_or_relived_moves_nothing(monkeypatch, door, key):
    g = _mind(monkeypatch, 1)
    _occasion(g, "turn-a", then=[("other", "turn-a")])
    w0 = _w(g)
    _occasion(g, "turn-b", door=door, then=[("other", "turn-b"), ("tgt", "turn-b")])
    _occasion(g, "turn-c", door=door)
    assert _w(g) == w0
    st = _st(g)
    assert st[key] == 2 and st["fired_from_the_edge"] == 1


def test_a_mixed_door_is_no_arrival_and_is_counted(monkeypatch):
    g = _mind(monkeypatch, 1)
    _occasion(g, "turn-a", then=[("other", "turn-a")])
    w0 = _w(g)
    _occasion(g, "turn-b", door="edge", door2="relived", then=[("other", "turn-b")])
    assert _w(g) == w0
    assert _st(g)["fired_door_mixed"] == 1


def test_first_contact_only_reads_a_nudge_and_not_a_deposit(monkeypatch):
    g = _mind(monkeypatch, 2)
    assert _st(g)["in_force"] == 2
    for i in range(3):
        _occasion(g, "turn-a%d" % i, then=[("other", "turn-a%d" % i, {"hand": "nudge"})])
    w0 = _w(g)
    assert w0 == round(1.0 - 3 * D, 4)
    _occasion(g, "turn-b", then=[("tgt", "turn-b", {"hand": "deposit"}), ("other", "turn-b", {"hand": "deposit"})])
    assert _w(g) == w0                                              # deposits: nothing arrived, in this reading
    _occasion(g, "turn-c", then=[("tgt", "turn-c", {"hand": "nudge"})])
    assert _w(g) == round(w0 + P, 4)


def test_off_the_rule_is_as_it_was_every_firing_lowers(monkeypatch):
    g = _mind(monkeypatch, 0)
    _occasion(g, "turn-a")
    _occasion(g, "turn-b", then=[("tgt", "turn-b")])
    assert _w(g) <= round(1.0 - 2 * D + P, 4) and _w(g) < 1.0
    st = _st(g)
    assert (st["asked"], st["in_force"], st["refused"], st["fired_from_the_edge"]) == (0, 0, None, 0)


def test_without_the_mark_through_groups_it_is_refused_and_said(monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.ERROR, logger=org.logger.name):
        g = _mind(monkeypatch, 1, groups="0")
    st = _st(g)
    assert st["in_force"] == 0 and "CC_NG_CAUSE_GROUPS" in (st["refused"] or "")
    assert any("REFUSED" in r.getMessage() for r in caplog.records)
    assert g.hyperedges.expect_arrived() is None
    _occasion(g, "turn-a")
    assert _w(g) == round(1.0 - D, 4)                               # the rule as it was: the firing lowered it


# ---- design 3.3: the old brake ("every firing lowers the target weights") and what holds its job ----

def _self_refiring(monkeypatch, mode, hab=True):
    """A group over four cells whose targets are those same cells (the fixture of test_stability_s `_two_assemblies`,
    on the native stores with the cause mark). Returns the mind and its cells."""
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    monkeypatch.setenv("CC_NG_HE_EXPECT_ARRIVED", str(mode))
    monkeypatch.setattr(org, "_CC_EXPECT", {"asked": 0, "in_force": 0, "refused": None, "warned": None})
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True,
           "he_target_unlearn_enabled": True, "he_target_unlearn_d": D, "he_target_unlearn_p": P,
           "he_target_unlearn_floor": 0.1, "he_habituation_enabled": hab, "he_experience_threshold": 1,
           "decay_rate": 0.97, "default_threshold": 0.85, "three_factor_enabled": False}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    cells = ["L%d" % i for i in range(4)]
    for nid in cells:
        g.create_node(node_id=nid)
    g.create_node(node_id="anchor")
    for nid in cells:
        g.create_synapse("anchor", nid, weight=0.05, delay=1)
    he = g.create_hyperedge(set(cells), activation_threshold=0.5, output_targets=list(cells), output_weight=1.0,
                            hyperedge_id="h0")
    he.is_learnable = False
    he.activation_count = 10
    he.pattern_completion_strength = 0.6
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()
            and hasattr(g.hyperedges, "set_cause_mark")):
        pytest.skip("this build does not run the native step with a native hyperedge store")
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    return g, cells


def _drive(g, cells, steps, stim_at, door="thread"):
    """Run `steps` steps, stimulating every cell (through `door`) before each step named in `stim_at`. Returns the
    group's firing (0 or 1) per step."""
    fired = []
    for k in range(steps):
        if k in stim_at:
            for nid in cells:
                cur = 2.0 * float(g.nodes[nid].threshold)
                assert org.cc_cause_seed(g, [nid], [cur], source="tonic", door=door,
                                         hand="deposit" if door == "edge" else None) == 1
                g.stimulate(nid, cur)
        fired.append(1 if "h0" in list(g.step().fired_hyperedge_ids or []) else 0)
    return fired


def _ws(g):
    _, ws = g.hyperedges.target_weights_all()
    return [round(float(w), 4) for w in ws]


@pytest.mark.parametrize("door", ["thread", "edge"])
def test_brake_one_kick_a_self_refiring_group_stops_by_habituation_with_the_rule_on(monkeypatch, door):
    g, cells = _self_refiring(monkeypatch, 1)
    assert _st(g)["in_force"] == 1
    fired = _drive(g, cells, 300, {0}, door=door)
    assert 1 <= sum(fired) <= 5 and sum(fired[20:]) == 0          # measured 3; the old lowering alone gave 7
    assert all(w == 1.0 for w in _ws(g))                          # nothing arrived: no expectation moved
    st = _st(g)
    key = "fired_from_the_edge" if door == "edge" else "fired_from_the_thread"
    assert st[key] == sum(fired)
    if door == "edge":
        # the first firing is the seeds'; each later one is the group re-fired by what its own push stirred, with
        # the edge's cause carried on and no new arrival: an ECHO. It is counted, and it is the same occasion.
        assert sum(fired) >= 2, "the rig's group did not re-fire: no echo was tested"
        assert st["fired_from_the_edge_again_with_no_new_arrival"] == sum(fired) - 1
        assert st["occasions_nothing_more_arrived"] == 1 and st["occasions_the_experience_went_on"] == 0


def test_brake_sustained_stimulation_from_the_thread_then_rest_stops_and_moves_no_weight(monkeypatch):
    g, cells = _self_refiring(monkeypatch, 1)
    fired = _drive(g, cells, 300, set(range(0, 60, 3)))
    assert sum(fired[:60]) == 20                                  # it fires with each stimulation and not between
    assert sum(fired[60:]) == 0                                   # and stops when the stimulation stops
    assert all(w == 1.0 for w in _ws(g))
    st = _st(g)
    assert st["fired_from_the_thread"] == 20 and st["targets_lowered_by_an_observed_absence"] == 0


def test_brake_the_rule_is_as_fast_to_stop_as_the_rule_as_it_was(monkeypatch):
    counts = {}
    for mode in (0, 1):
        g, cells = _self_refiring(monkeypatch, mode)
        assert _st(g)["in_force"] == mode                         # each arm really runs the rule it names
        counts[mode] = sum(_drive(g, cells, 300, {0}))
    assert counts[1] <= counts[0] and counts[0] >= 1


def test_brake_without_group_habituation_the_rule_is_refused_and_the_old_lowering_brakes(monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.ERROR, logger=org.logger.name):
        g, cells = _self_refiring(monkeypatch, 1, hab=False)
    st = _st(g)
    assert st["in_force"] == 0 and "habituation" in (st["refused"] or "")
    assert any("REFUSED" in r.getMessage() for r in caplog.records)
    fired = _drive(g, cells, 300, {0})
    assert sum(fired) <= 10 and sum(fired[40:]) == 0              # measured 7: the old lowering holds it
    assert all(w < 1.0 for w in _ws(g))


# ---- law review 8: the window by the arrival's own step, a restore, and the kernel's own guard ----

def _three_absences(g, tag):
    for i in range(3):
        _occasion(g, "%s-%d" % (tag, i), then=[("other", "%s-%d" % (tag, i))])
    assert _w(g) == round(1.0 - 3 * D, 4)
    return _w(g)


def test_an_arrival_made_on_the_windows_last_step_counts_and_one_made_a_step_later_does_not(monkeypatch):
    g = _mind(monkeypatch, 1)
    w0 = _three_absences(g, "turn-a")
    # the same cause went on arriving early in the window; the target arrives WIN - 1 steps after the firing's step:
    # it lands on the window's last step, and is read on the step that closes the window. It arrived: raised.
    _occasion(g, "turn-b", then=[("other", "turn-b")], at={WIN - 1: [("tgt", "turn-b")]})
    assert _w(g) == round(w0 + P, 4)
    # one step later it lands after the window: not this occasion's, and the observed absence stands
    w1 = _w(g)
    _occasion(g, "turn-c", then=[("other", "turn-c")], at={WIN: [("tgt", "turn-c")]})
    assert _w(g) == round(w1 - D, 4)


def test_the_experience_going_on_is_judged_by_step_too(monkeypatch):
    g = _mind(monkeypatch, 1)
    w0 = _three_absences(g, "turn-a")
    n0 = _st(g)
    _occasion(g, "turn-b", at={WIN: [("other", "turn-b")]})        # the same cause, after the window: silence
    assert _w(g) == w0
    assert _st(g)["occasions_nothing_more_arrived"] == n0["occasions_nothing_more_arrived"] + 1
    _occasion(g, "turn-c", at={WIN - 1: [("other", "turn-c")]})    # on the window's last step: an observed absence
    assert _w(g) == round(w0 - D, 4)


def test_a_restore_of_the_pass_state_drops_the_open_occasions_and_the_place(monkeypatch):
    g = _mind(monkeypatch, 1)
    w0 = _three_absences(g, "turn-a")
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        assert org.cc_cause_seed(g, [nid], [cur], source="turn-b", door="edge", hand="deposit") == 1
        g.stimulate(nid, cur)
    assert "h0" in list(g.step().fired_hyperedge_ids or [])
    _arrive(g, "other", "turn-b")                                  # the experience goes on: an absence in the making
    assert _st(g)["occasions_open"] == 1
    assert g.hyperedges.pass_state_load({}, {}) is True            # what a restore does to the pass state
    assert _st(g)["occasions_open"] == 0
    n0 = _st(g)
    for _ in range(9):
        g.step()
    assert _w(g) == w0                                             # the dropped occasion settled nothing
    n1 = _st(g)
    assert n1["targets_lowered_by_an_observed_absence"] == n0["targets_lowered_by_an_observed_absence"]
    # and the rule goes on working afterwards (its first read after the restore only takes its place)
    _occasion(g, "turn-c", then=[("other", "turn-c")])
    assert _w(g) == round(w0 - D, 4)


def test_the_kernel_itself_keeps_the_old_lowering_without_group_habituation(monkeypatch):
    g, cells = _self_refiring(monkeypatch, 1, hab=False)           # the engine refuses; the store is then told directly
    assert _st(g)["in_force"] == 0
    g.hyperedges.set_expect_arrived(1)
    # the next sync would take it back: hold it for this test, which is about the kernel
    monkeypatch.setattr(org, "_cc_expect_sync", lambda graph, mark: False)
    fired = _drive(g, cells, 300, {0}, door="edge")
    st = _st(g)
    assert st["steps_without_group_habituation"] >= 300 and st["fired_from_the_edge"] == 0
    assert sum(fired) <= 10 and sum(fired[40:]) == 0 and all(w < 1.0 for w in _ws(g))


# ---- the outside look's twelfth read: an echo is the same occasion ----

def _kick(g, cells, cause="turn-x", hand="deposit"):
    for nid in cells:
        cur = 2.0 * float(g.nodes[nid].threshold)
        assert org.cc_cause_seed(g, [nid], [cur], source=cause, door="edge", hand=hand) == 1
        g.stimulate(nid, cur)


def test_an_echo_neither_restarts_nor_lengthens_the_window(monkeypatch):
    g, cells = _self_refiring(monkeypatch, 1)
    _kick(g, cells)
    fired_at = []
    for k in range(WIN + 1):                                       # iterations 0 .. WIN
        if "h0" in list(g.step().fired_hyperedge_ids or []):
            fired_at.append(k)
    f = fired_at[0]
    assert len(fired_at) >= 2 and fired_at[1] <= f + WIN - 1, "the group did not echo inside its first window"
    for _ in range(f):                                             # reach the end of iteration f + WIN
        g.step()
    # the same cause arrives again (not on a target) one step AFTER the first firing's window, and inside the window
    # an echo would have had if it had opened or restarted one: the first occasion saw nothing go on. Nothing moves.
    _arrive(g, "anchor", "turn-x")
    later = sum(1 for _ in range(3 * WIN) if "h0" in list(g.step().fired_hyperedge_ids or []))
    for _ in range(3 * WIN):
        g.step()
    st = _st(g)
    assert all(w == 1.0 for w in _ws(g))
    assert st["targets_lowered_by_an_observed_absence"] == 0 and st["occasions_the_experience_went_on"] == 0
    assert st["fired_from_the_edge_again_with_no_new_arrival"] >= 1
    # [law review 9] the cause arrived OFF the group's members: the turn going on, not a new presentation to this
    # group. An echo after it is still the first occasion: one occasion in all, settled late and counted so.
    assert later >= 1, "no echo came after the arrival: the off-member case was not tested"
    assert st["occasions_nothing_more_arrived"] == 1 and st["occasions_open"] == 0
    assert st["occasions_settled_late_held_by_echoes"] == 1 and st["steps_occasions_were_held_past_their_window"] >= 1
    assert st["occasions_opened_long_after_the_cause_last_arrived"] == 0


def test_a_new_presentation_of_the_cause_closes_the_occasion_and_opens_the_next(monkeypatch):
    g, cells = _self_refiring(monkeypatch, 1)
    _kick(g, cells)
    assert "h0" in list(g.step().fired_hyperedge_ids or [])
    g.step()
    _kick(g, cells)                                                # presented again inside the window: lands on the targets
    again = [1 if "h0" in list(g.step().fired_hyperedge_ids or []) else 0 for _ in range(4 * WIN)]
    assert sum(again) >= 1, "the second presentation did not fire the group"
    st = _st(g)
    assert st["occasions_the_experience_went_on"] >= 1             # the first occasion closed as an experience that went on
    assert st["occasions_the_experience_went_on"] + st["occasions_nothing_more_arrived"] >= 2
    assert st["targets_confirmed_by_an_arrival"] >= 1 and st["occasions_open"] == 0


def test_the_stimulation_that_brought_the_firing_about_cannot_confirm_it(monkeypatch):
    g = _mind(monkeypatch, 1)
    w0 = _three_absences(g, "turn-a")
    n0 = _st(g)
    _arrive(g, "tgt", "turn-b")                                    # the target arrives WITH the cue, as one moment
    _occasion(g, "turn-b")
    assert _w(g) == w0                                             # being there together is no anticipation
    n1 = _st(g)
    assert n1["targets_confirmed_by_an_arrival"] == n0["targets_confirmed_by_an_arrival"]
    assert n1["fired_from_the_edge"] == n0["fired_from_the_edge"] + 1


def test_what_a_deposit_alone_raised_or_continued_is_counted_apart(monkeypatch):
    g = _mind(monkeypatch, 1)
    _three_absences(g, "turn-a")                                   # three occasions that went on by a deposit alone
    st = _st(g)
    assert st["occasions_the_experience_went_on_by_a_deposit_alone"] == 3
    _occasion(g, "turn-b", then=[("tgt", "turn-b", {"hand": "deposit"})])
    _occasion(g, "turn-c", then=[("tgt", "turn-c", {"hand": "nudge"})])
    _occasion(g, "turn-d", then=[("tgt", "another-turn", {"hand": "deposit"})])
    st = _st(g)
    assert st["targets_confirmed_by_an_arrival"] == 3
    assert st["targets_confirmed_by_the_same_causes_deposit_alone"] == 1
    assert st["targets_confirmed_by_another_causes_arrival"] == 1
    assert st["occasions_the_experience_went_on_by_a_deposit_alone"] == 4      # turn-b's; turn-c went on by first contact


# ---- the outside code review of the build ----

def test_a_value_that_is_not_0_1_or_2_is_refused_and_said(monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.ERROR, logger=org.logger.name):
        g = _mind(monkeypatch, 3)
    st = _st(g)
    assert st["in_force"] == 0 and "not 0, 1 or 2" in (st["refused"] or "")
    assert g.hyperedges.expect_arrived() is None
    assert any("REFUSED" in r.getMessage() for r in caplog.records)


def test_each_graph_reports_its_own_state(monkeypatch):
    g1 = _mind(monkeypatch, 1)
    assert _st(g1)["in_force"] == 1
    g0 = _mind(monkeypatch, 0)                                      # a second graph, asked for the rule as it was
    assert _st(g0)["in_force"] == 0 and _st(g0)["asked"] == 0
    st = _st(g1)
    assert st["in_force"] == 1 and st["asked"] == 1 and st["refused"] is None


def test_a_confirmation_at_the_ceiling_is_counted_and_raises_nothing(monkeypatch):
    g = _mind(monkeypatch, 1)
    assert _w(g) == 1.0
    _occasion(g, "turn-a", then=[("tgt", "turn-a")])
    assert _w(g) == 1.0
    assert _st(g)["targets_confirmed_by_an_arrival"] == 1


def _open(g, cause):
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        assert org.cc_cause_seed(g, [nid], [cur], source=cause, door="edge", hand="deposit") == 1
        g.stimulate(nid, cur)
    assert "h0" in list(g.step().fired_hyperedge_ids or [])


def test_an_occasion_that_ends_while_what_arrived_cannot_be_read_is_dropped_not_settled(monkeypatch):
    g = _mind(monkeypatch, 1)
    w0 = _three_absences(g, "turn-a")
    _open(g, "turn-b")
    _arrive(g, "other", "turn-b")                                  # the experience went on
    g.step()
    _arrive(g, "tgt", "turn-b")                                    # and the target arrived: a confirmation in the making
    monkeypatch.setattr(org, "_cc_expect_sync", lambda graph, m: True)
    g.hyperedges.set_cause_mark(None)                              # the mark cannot be read from here on
    for _ in range(9):
        g.step()
    assert _w(g) == w0                                             # (before the repair: lowered, the arrival unseen)
    assert _st(g)["occasions_dropped_unread_or_group_replaced"] == 1


def test_a_group_made_again_under_its_id_inherits_no_open_occasion(monkeypatch):
    g = _mind(monkeypatch, 1)
    _open(g, "turn-b")
    _arrive(g, "other", "turn-b")                                  # an observed absence in the making, for the OLD group
    del g.hyperedges["h0"]
    h2 = g.create_hyperedge({"m1", "m2"}, output_targets=["tgt"], hyperedge_id="h0")
    h2.activation_count = 100
    for _ in range(9):
        g.step()
    assert _w(g) == 1.0                                            # (before the repair: the new group's target lowered)
    st = _st(g)
    assert st["targets_lowered_by_an_observed_absence"] == 0 and st["occasions_dropped_unread_or_group_replaced"] == 1


def test_an_occasion_opened_for_a_group_with_no_target_is_counted(monkeypatch):
    g = _mind(monkeypatch, 1)
    _occasion(g, "turn-a", then=[("other", "turn-a")])
    assert _st(g)["occasions_opened_for_a_group_with_no_target"] == 0      # this group has one
    g2 = _mind(monkeypatch, 1, targets=())
    _occasion(g2, "turn-b", then=[("other", "turn-b")])
    _occasion(g2, "turn-c")
    st = _st(g2)
    assert st["fired_from_the_edge"] == 2 and st["occasions_opened_for_a_group_with_no_target"] == 2
    assert st["targets_lowered_by_an_observed_absence"] == 0 and st["targets_confirmed_by_an_arrival"] == 0


def test_one_sender_landing_twice_under_two_causes_is_driven_by_the_later_landing_and_teaches_the_group_nothing(monkeypatch):
    """[brief addendum 13] The cause that DROVE a firing is read by this rule, so how it is chosen is the mind's dynamics.
    A relay fires under cause A and then under cause B. Its strong current (A's) and, a step later, its weak one (B's)
    reach both members inside one look-back and fire them together. The mark they take is A's (the strongest input's);
    what drove them is B's (the sender's LATEST landing). So the group's firing is "driven by a later cause": no
    occasion opens, and A going on without the target lowers nothing. (Choosing the cause by strength says A, opens
    an occasion and lowers the target: seen on a scratch build with that choice, each of the three by itself.)"""
    g = _mind(monkeypatch, 1)
    mark = org.cc_cause_mark(g)
    g.create_node(node_id="relay")
    g.nodes["relay"].refractory_period = 1
    thr = float(g.nodes["m1"].threshold)
    for m in ("m1", "m2"):
        g.create_synapse("relay", m, weight=0.7 * thr, delay=2)

    def relay_fires(cause):
        cur = 2.0 * float(g.nodes["relay"].threshold)
        assert org.cc_cause_seed(g, ["relay"], [cur], source=cause, door="edge", hand="deposit") == 1
        g.stimulate("relay", cur)
        assert "relay" in g.step().fired_node_ids

    relay_fires("turn-a")
    for m in ("m1", "m2"):
        g.create_synapse("relay", m, weight=0.6 * thr, delay=1)      # only its next firing goes this way
    assert not {"m1", "m2"} & set(g.step().fired_node_ids)
    was = _st(g)["fired_driven_by_a_later_cause"]
    relay_fires("turn-b")                                            # A's strong current lands on this step
    r = g.step()                                                     # B's weak one lands: both members fire
    assert {"m1", "m2"} <= set(r.fired_node_ids) and "h0" in list(r.fired_hyperedge_ids or [])
    a, b = org._cc_source_id("turn-a"), org._cc_source_id("turn-b")
    assert [mark.driven(g.nodes, [m])[0] for m in ("m1", "m2")] == [b, b]
    assert mark.fired_source("m1", int(g.timestep), 0, g.nodes) == a
    _arrive(g, "other", "turn-a")                                    # A goes on arriving, and the target does not come
    for _ in range(WIN + 4):
        g.step()
    st = _st(g)
    assert st["fired_driven_by_a_later_cause"] == was + 1 and st["fired_from_the_edge"] == 0
    assert _w(g) == 1.0
