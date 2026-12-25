# ---- Changelog ----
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
# -------------------
import pytest

import cc_ng_organism as org
from neuro_foundation import Graph

D, P = 0.02, 0.05


def _mind(monkeypatch, mode, groups="1"):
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
    he = g.create_hyperedge({"m1", "m2"}, output_targets=["tgt"], hyperedge_id="h0")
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


def _arrive(g, nid, cause, door="edge", hand="deposit", stim=False):
    cur = 0.2 * float(g.nodes[nid].threshold)
    assert org.cc_cause_seed(g, [nid], [cur], source=cause, door=door, hand=hand if door == "edge" else None) == 1
    if stim:
        g.stimulate(nid, cur)


def _occasion(g, cause, door="edge", door2=None, then=(), after_one_step=(), settle=9):
    """The group's two members are stimulated as one experience (through `door`; m2 through `door2` if given); the
    group fires on the next step. `then`: arrivals right after the firing; `after_one_step`: one step later."""
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        d = door2 if (door2 and nid == "m2") else door
        assert org.cc_cause_seed(g, [nid], [cur], source=cause, door=d, hand="deposit" if d == "edge" else None) == 1
        g.stimulate(nid, cur)
    r = g.step()
    assert "h0" in list(r.fired_hyperedge_ids or []), "the rig's group did not fire"
    for a in then:
        _arrive(g, *a[:2], **(a[2] if len(a) > 2 else {}))
    r = g.step()
    for a in after_one_step:
        _arrive(g, *a[:2], **(a[2] if len(a) > 2 else {}))
    for _ in range(settle):
        r = g.step()
        assert "h0" not in list(r.fired_hyperedge_ids or []), "the group fired again inside the settling steps"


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
    assert (st["fired_from_the_edge"], st["targets_lowered_by_an_observed_absence"], st["targets_raised_by_an_arrival"],
            st["occasions_the_experience_went_on"], st["occasions_nothing_more_arrived"]) == (5, 3, 1, 4, 1)
    assert st["occasions_open"] == 0 and st["steps_arrivals_could_not_be_read"] == 0


def test_an_arrival_is_read_from_the_stimulation_also_when_the_cell_is_resting(monkeypatch):
    g = _mind(monkeypatch, 1)
    for i in range(3):                                              # three absences first: room under the ceiling of 1
        _occasion(g, "turn-a%d" % i, then=[("other", "turn-a%d" % i)])
    w0 = _w(g)
    assert w0 == round(1.0 - 3 * D, 4)
    # one step after the firing the group's own push has fired the target: it rests, and the arrival still counts
    _occasion(g, "turn-b", after_one_step=[("tgt", "turn-b")])
    assert _w(g) == round(w0 + P, 4)


def test_an_unrelated_arrival_is_no_observation_and_any_arrival_on_the_target_confirms(monkeypatch):
    g = _mind(monkeypatch, 1)
    for i in range(3):
        _occasion(g, "turn-a%d" % i, then=[("other", "turn-a%d" % i)])
    w0 = _w(g)
    assert w0 == round(1.0 - 3 * D, 4)
    _occasion(g, "turn-b", then=[("other", "another-turn")])       # another experience arrived: not an observation
    assert _w(g) == w0
    _occasion(g, "turn-c", then=[("tgt", "another-turn-2")])       # the target arrived from outside: confirmed
    assert _w(g) == round(w0 + P, 4)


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
