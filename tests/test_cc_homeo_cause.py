"""Regulation follows cause (TRIAL, CC_NG_HOMEO_CAUSE): the engine side.

# ---- Changelog ----
# [2026-12-25 06:05] DudeMan CC -- law review 11 condition 5: the real-wheel act test reads what a clear lost (wheel_door7).
# [2026-12-25 05:55] DudeMan CC (Claude Fable 5.2, laptop; SQ11; door set, law review 11 conditions 3 and 4, the rename) -- the
#   act kind is named written_back (it was returned); cc_act_said says what became of the act through outcome; each ring's
#   first overflow is said by itself (the acts ring was silent when the stimulations ring had already warned).
# [2026-12-25 05:10] DudeMan CC (Claude Fable 5.2, laptop; SQ11; door set, fourth outside review finding 1) -- a spike already sent
# What: one new case (another cause seeded on the node whose spike is on its way: the receiver keeps the first cause
#       and door); the same-cause case now reads the edge for the receiver (it read "mixed").
# Why:  law review 11 condition 1: a test that fails on wheel b927132 (both do, on wheel_door5).
# How:  the real wheel, the normal step; needs ng-tract-rs 9d15865 (wheel_door6).
# [2026-12-04] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, regulation proposal 2026-12-04) -- CREATE
# What: off by default (no mark, no hook, the store never called); on: one mark, given to the store once, a seed hook
#       on the graph; a changed setting or a new store is followed; a store that cannot take a mark logs once; the
#       concept reactivation and the Tonic's drive seed the mark at the step they stimulate; a real mind step with the
#       real stores leaves background drive out of the regulator's input and keeps voltages as they were.
# Why:  Josh 2026-12-04: regulation follows cause "Yes"; the Tonic's thread counts "Yes".
# How:  fakes for the store and the mark where only the wiring is tested; real Graph + ng_tract where the effect is.
# [2026-12-05] + regulation in lived time: the switch rides on the cause mark, is applied once, is put back after a
#       restore, follows its setting, and a node store without it logs once.
# -------------------
"""
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import cc_ng_organism as org  # noqa: E402
from neuro_foundation import Graph  # noqa: E402
from tonic_thread import tonic_unified_drive  # noqa: E402


class _Mark:
    def __init__(self, **kw):
        self.kw = kw
        self.seeds = []

    def seed(self, nodes, ids, ts):
        self.seeds.append((list(ids), ts))
        return len(ids)


class _Store:
    def __init__(self):
        self.calls = []

    def set_cause_mark(self, mark=None):
        self.calls.append(mark)

    def cause_mark_on(self):
        return bool(self.calls and self.calls[-1] is not None)


class _Nodes:
    def __init__(self):
        self.ledger = []
        self.notes = []
        self.resets = 0

    def set_cause_ledger(self, on):
        self.ledger.append(on)

    def cause_ledger_on(self):
        return bool(self.ledger and self.ledger[-1])

    def cause_note(self, ids, currents=None):
        self.notes.append((list(ids), currents))
        return len(ids)

    def input_ledger_reset(self):
        self.resets += 1
        return 5


class _G:
    def __init__(self, store):
        self.synapses = store
        self.hyperedges = _Store()
        self.nodes = _Nodes()
        self.timestep = 7


@pytest.fixture
def fake_mark(monkeypatch):
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_Mark))
    for k in ("CC_NG_HOMEO_CAUSE", "CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HOMEO_CAUSE_RESET",
              "CC_NG_HOMEO_TIME", "CC_NG_HOMEO_TIME_STEP_SECS", "CC_NG_HOMEO_TIME_GAP_SECS", "CC_NG_HOMEO_TIME_ADD_CAP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("CC_NG_CAUSE_GROUPS", raising=False)
    for k in ("CC_NG_HE_FOLLOW", "CC_NG_HE_FOLLOW_MIN", "CC_NG_HE_FOLLOW_FADE", "CC_NG_HE_FOLLOW_GAP"):
        monkeypatch.delenv(k, raising=False)
    for k in ("CC_NG_GROWTH_CAUSE", "CC_NG_TONIC_HE_BONUS", "CC_NG_HE_FADE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(org, "_CC_CAUSE_WARNED", [False] * 6)


def test_off_by_default_nothing_is_called(fake_mark):
    assert org.cc_cause_params() == {"on": False, "depth": 2, "window": 20, "lookback": 3, "reset": False,
                                     "groups": False}
    st = _Store(); g = _G(st)
    assert org.cc_cause_mark(g) is None and org.cc_enable_cause(g) is False
    assert org.cc_cause_seed(g, ["a"]) == 0
    assert st.calls == [] and "_evoked_seed" not in g.__dict__


def test_on_one_mark_given_once_and_a_seed_hook(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    st = _Store(); g = _G(st)
    m = org.cc_cause_mark(g)
    assert isinstance(m, _Mark) and m.kw == dict(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    assert org.cc_cause_mark(g) is m and org.cc_enable_cause(g) is True
    assert st.calls == [m] and g.hyperedges.calls == [m]     # the hyperedge store gets the same mark
    assert g.nodes.ledger == [True]                          # and the sensor is switched once
    assert org.cc_cause_seed(g, ["a", None, "b"]) == 2
    assert g.__dict__["_evoked_seed"](["c"]) == 1
    assert m.seeds == [(["a", "b"], 7), (["c"], 7)]
    assert g.nodes.notes == [(["a", "b"], None), (["c"], None)]   # what is stimulated on purpose is noted in the ledger
    assert org.cc_cause_seed(g, ["x", "y", "z"], [0.5, 0.0, -1.0]) == 1      # nothing stimulates y or z
    assert m.seeds[-1] == (["x"], 7) and g.nodes.notes[-1] == (["x"], [0.5])


def test_a_changed_setting_a_new_store_and_off_are_followed(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    st = _Store(); g = _G(st)
    m1 = org.cc_cause_mark(g)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_DEPTH", "3")
    m2 = org.cc_cause_mark(g)
    assert m2 is not m1 and m2.kw["max_depth"] == 3 and st.calls == [m1, m2]
    g.synapses = _Store()                          # a restore: the new store is told
    m3 = org.cc_cause_mark(g)
    assert g.synapses.calls == [m3]
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "0")
    assert org.cc_cause_mark(g) is None
    assert g.synapses.calls == [m3, None] and "_evoked_seed" not in g.__dict__
    assert g.hyperedges.calls[-1] is None and g.nodes.ledger[-1] is False
    assert org.cc_cause_mark(g) is None and g.synapses.calls == [m3, None]


def test_a_store_that_cannot_take_a_mark_logs_once_and_changes_nothing(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _G(object())
    with caplog.at_level("ERROR"):
        assert org.cc_cause_mark(g) is None and org.cc_cause_seed(g, ["a"]) == 0
        g2 = _G(object())
        assert org.cc_cause_mark(g2) is None
    assert sum("set_cause_mark" in r.getMessage() for r in caplog.records) == 1
    assert "_evoked_seed" not in g.__dict__


def test_a_seed_that_raises_never_breaks_the_caller(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _G(_Store())
    m = org.cc_cause_mark(g)
    m.seed = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    assert org.cc_cause_seed(g, ["a"]) == 0


def test_a_restore_that_clears_the_same_stores_is_put_right(fake_mark, monkeypatch):
    """Review (Grok 4.7, 2026-12-05, blocker): Graph.restore clears the same store objects; the node store's ledger
    goes back to off while the key still matches."""
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    st = _Store(); g = _G(st)
    m = org.cc_cause_mark(g)
    g.nodes.ledger.append(False)                             # what NodeStore.clear() does to the switch
    assert org.cc_cause_mark(g) is m and g.nodes.ledger[-1] is True
    st.calls.append(None)                                    # and a store that lost its mark
    assert org.cc_cause_mark(g) is m and st.calls[-1] is m and g.hyperedges.calls[-1] is m
    n0 = len(g.nodes.ledger)
    assert org.cc_enable_cause(g) is True and len(g.nodes.ledger) == n0      # nothing to put right: nothing called
    g.hyperedges.calls.append(None)                          # [2026-12-06 review] the hyperedge store cleared alone
    k0 = len(st.calls)
    assert org.cc_cause_mark(g) is m and g.hyperedges.calls[-1] is m and len(st.calls) == k0


class _TimedNodes(_Nodes):
    def __init__(self):
        super().__init__()
        self.lived = []

    def set_lived_time(self, on, step_secs, gap_secs, add_cap, pass_steps):
        assert pass_steps == 25.0                                # the engine's scaling interval (review 2026-12-06)
        self.lived.append((on, step_secs, gap_secs, add_cap))

    def lived_time_on(self):
        return bool(self.lived and self.lived[-1][0])

    def lived_pass_steps(self):
        return getattr(self, "pass_steps", 25.0)

    def lived_pass_steps_set(self, v):
        self.pass_steps = v


def test_lived_time_rides_on_the_cause_mark_and_survives_a_restore(fake_mark, monkeypatch):
    """[2026-12-05] regulation in lived time (Josh: "Lived time", "I'm good with busy day")."""
    assert org.cc_lived_time_params() == {"on": False, "step_secs": 3.0, "gap_secs": 1200.0, "add_cap": 8.0}
    monkeypatch.setenv("CC_NG_HOMEO_TIME", "1")
    g = _G(_Store()); g.nodes = _TimedNodes()
    assert org.cc_cause_mark(g) is None and g.nodes.lived == []          # without the cause switch it is not applied
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_HOMEO_TIME_STEP_SECS", "2.5")
    m = org.cc_cause_mark(g)
    assert m is not None and g.nodes.lived == [(True, 2.5, 1200.0, 8.0)]
    assert org.cc_cause_mark(g) is m and len(g.nodes.lived) == 1          # set once
    g.nodes.lived.append((False, 0, 0, 0))                                # what a restore's clear does to the switch
    assert org.cc_cause_mark(g) is m and g.nodes.lived[-1] == (True, 2.5, 1200.0, 8.0)
    g.config = {"scaling_interval": 40}                                   # [2026-12-06 review] the interval changed later
    n_set = len(g.nodes.lived)
    assert org.cc_cause_mark(g) is m and g.nodes.pass_steps == 40.0 and len(g.nodes.lived) == n_set   # followed, the clock untouched
    g.config = {}
    g.nodes.pass_steps = 25.0
    monkeypatch.delenv("CC_NG_HOMEO_TIME")
    assert org.cc_cause_mark(g) is m and g.nodes.lived[-1][0] is False    # the setting is followed
    monkeypatch.setenv("CC_NG_HOMEO_TIME", "1")
    monkeypatch.delenv("CC_NG_HOMEO_CAUSE")
    org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert g.nodes.lived[-1][0] is False                                  # the mark went: lived time goes with it


def test_a_node_store_without_lived_time_logs_once_and_regulation_is_unchanged(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_HOMEO_TIME", "1")
    g = _G(_Store())
    with caplog.at_level("ERROR"):
        assert org.cc_cause_mark(g) is not None and org.cc_cause_mark(g) is not None
    assert sum("CC_NG_HOMEO_TIME" in r.getMessage() for r in caplog.records) == 1


def test_the_ledger_reset_runs_once_and_only_when_asked(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g0 = _G(_Store())
    org.cc_cause_mark(g0)
    assert g0.nodes.resets == 0                              # not asked
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_RESET", "1")      # read when a mark is first set (a process start)
    g = _G(_Store())
    org.cc_cause_mark(g)
    assert g.nodes.resets == 1
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_DEPTH", "3")       # a new mark in the same process: not again
    org.cc_cause_mark(g)
    assert g.nodes.resets == 1


def test_a_failure_while_setting_the_mark_up_never_breaks_the_caller(fake_mark, monkeypatch):
    """Review (Grok 4.7, 2026-12-04): cc_cause_mark sat outside the guard."""
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "cc_cause_mark", lambda graph, params=None: (_ for _ in ()).throw(RuntimeError("boom")))
    assert org.cc_cause_seed(_G(_Store()), ["a"]) == 0


def test_concept_reactivation_seeds_before_it_stimulates(fake_mark, monkeypatch):
    order = []
    amounts = []
    monkeypatch.setattr(org, "cc_cause_seed",
                        lambda graph, ids, currents=None, source=None, door=None, hand=None: (order.append(("seed", list(ids))), amounts.extend(currents or [])) and 0)
    g = Graph()
    g.create_node(node_id="cc:concept::x")
    real = g.stimulate
    g.stimulate = lambda nid, cur: order.append(("stim", nid)) or real(nid, cur)
    org._cc_concept_reactivate(g, "cc:concept::x", {"reactivate": 1.1}, None)
    assert order == [("seed", ["cc:concept::x"]), ("stim", "cc:concept::x")]
    assert amounts and amounts[0] > 0


def test_the_tonic_drive_tells_the_observer_and_runs_without_one():
    g = Graph(config={"tonic_unified_step": True})
    for nid in ("a", "b"):
        g.create_node(node_id=nid)
    tonic_unified_drive(g, ["a"], [1.0], 1)        # no observer: as before
    seen = []
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append((list(ids), list(currents), g.timestep))
    t0 = g.timestep
    tonic_unified_drive(g, ["a", "b"], [1.0, 0.5], 1)
    assert seen == [(["a", "b"], [1.0, 0.5], t0)]
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: (_ for _ in ()).throw(RuntimeError("boom"))
    tonic_unified_drive(g, ["a"], [1.0], 1)        # an observer that raises does not break the drive
    assert g.timestep == t0 + 2


def _native_mind():
    import ng_tract
    if not hasattr(ng_tract.SynapseStore, "set_cause_mark"):
        pytest.skip("ng_tract without set_cause_mark")
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
    g = Graph(config=cfg, native_node_store=True)
    for nid in ("seed", "bgx", "t1", "t2"):
        g.create_node(node_id=nid)
    g.create_synapse("seed", "t1", weight=0.3, delay=1)
    g.create_synapse("bgx", "t2", weight=0.3, delay=1)
    if not (getattr(g, "_native_nodes", False) and hasattr(g.synapses, "set_cause_mark") and g._prop_native()):
        pytest.skip("this build does not run the native step")
    return g


def _run(g, seed_hook):
    g.step()                                       # the sensor's first observation seeds its baseline
    for nid in ("seed", "bgx"):
        nd = g.nodes[nid]
        if nid == "seed" and seed_hook:
            org.cc_cause_seed(g, [nid], [2.0 * float(nd.threshold)])
        g.stimulate(nid, 2.0 * float(nd.threshold))
    g.step(); g.step(); g.step()
    ema = dict(zip([n for n in ("seed", "bgx", "t1", "t2")], g.nodes.s2_state()[3]))
    return ema, {n: float(g.nodes[n].voltage) for n in ("t1", "t2")}


def test_a_real_step_leaves_background_out_of_the_regulators_input(monkeypatch):
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "0")
    off_ema, off_v = _run(_native_mind(), False)
    assert off_ema["t1"] > 0 and off_ema["t2"] > 0           # without the switch every input counts
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    on_ema, on_v = _run(g, True)
    assert on_ema["t1"] > 0                                  # reached from the seeded node
    assert on_ema["t2"] == 0.0                               # reached from background firing only
    assert on_v == off_v                                     # what the nodes received is the same
    assert on_ema["seed"] > 0                                # the stimulation itself is caused input
    assert g.nodes.cause_state()["events_total"] >= 2


# ---- [2026-12-07] the mark passes through hyperedges (CC_NG_CAUSE_GROUPS) ----
class _MarkG(_Mark):
    through_groups = False


def test_groups_switch_builds_the_mark_with_through_groups_and_a_change_rebuilds_it(fake_mark, monkeypatch):
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkG))
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    st = _Store(); g = _G(st)
    m0 = org.cc_cause_mark(g)
    assert "through_groups" not in m0.kw                     # off: the call as before
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    m1 = org.cc_cause_mark(g)
    assert m1 is not m0 and m1.kw["through_groups"] is True
    assert st.calls[-1] is m1 and g.hyperedges.calls[-1] is m1
    assert org.cc_cause_mark(g) is m1                        # idempotent


def test_groups_switch_on_an_older_wheel_logs_once_and_the_mark_is_as_before(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    g = _G(_Store())
    with caplog.at_level("ERROR"):
        m = org.cc_cause_mark(g)
        monkeypatch.setenv("CC_NG_HOMEO_CAUSE_DEPTH", "3")
        org.cc_cause_mark(g)
    assert m.kw == dict(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    assert sum("CC_NG_CAUSE_GROUPS" in r.getMessage() for r in caplog.records) == 1


def _group_mind():
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "through_groups"):
        pytest.skip("ng_tract without through_groups")
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in ("m1", "m2", "tgt", "other"):
        g.create_node(node_id=nid)
    he = g.create_hyperedge({"m1", "m2"}, output_targets=["tgt"], hyperedge_id="h0")
    he.activation_count = 100                                # an experienced group: its output is at full strength
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()
            and hasattr(g.hyperedges, "set_cause_mark")):
        pytest.skip("this build does not run the native step with a native hyperedge store")
    return g


def _group_run(g):
    g.step()
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        org.cc_cause_seed(g, [nid], [cur])
        g.stimulate(nid, cur)
    g.step()                                                 # the members fire and the group with them
    for nid in ("tgt", "other"):
        g.stimulate(nid, 2.0 * float(g.nodes[nid].threshold))    # both then fire; only tgt was driven by the group
    g.step(); g.step()
    mark = g.__dict__["_cc_cause_state"][1]
    return dict(zip(("m1", "m2", "tgt", "other"), mark.depths(g.nodes, ["m1", "m2", "tgt", "other"], int(g.timestep))))


def test_a_real_step_marks_what_a_caused_group_brings_up_only_with_the_switch(monkeypatch):
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_CAUSE_GROUPS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _group_mind()
    assert org.cc_enable_cause(g) is True
    d = _group_run(g)
    assert g.hyperedges.cause_counts()[1] >= 1               # the group fired caused
    assert d["m1"] == 0 and d["m2"] == 0 and d["tgt"] == -1 and d["other"] == -1
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    g = _group_mind()
    assert org.cc_enable_cause(g) is True
    d = _group_run(g)
    assert d["m1"] == 0 and d["m2"] == 0 and d["tgt"] == 1 and d["other"] == -1


# ---- [2026-12-07] hyperedge output targets by occasions (CC_NG_HE_FOLLOW) ----
class _FollowStore(_Store):
    def __init__(self):
        super().__init__()
        self.follow = None
        self.sets = 0

    def set_follow_occasions(self, *a):
        self.sets += 1
        self.follow = tuple(a) if a else None

    def follow_occasions(self):
        return self.follow


def test_follow_switch_sets_the_store_once_and_follows_a_change(fake_mark, monkeypatch):
    g = _G(_Store()); g.hyperedges = _FollowStore()
    org.cc_cause_mark(g)
    assert g.hyperedges.sets == 0                             # off: the store is asked, never set
    monkeypatch.setenv("CC_NG_HE_FOLLOW", "1")
    org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert g.hyperedges.follow == (3.0, 20000.0, 50, False) and g.hyperedges.sets == 1
    monkeypatch.setenv("CC_NG_HE_FOLLOW", "2"); monkeypatch.setenv("CC_NG_HE_FOLLOW_MIN", "2")
    org.cc_cause_mark(g)
    assert g.hyperedges.follow == (2.0, 20000.0, 50, True) and g.hyperedges.sets == 2
    g.hyperedges.follow = None                                # a restore cleared the store: put back
    org.cc_cause_mark(g)
    assert g.hyperedges.follow == (2.0, 20000.0, 50, True)
    monkeypatch.setenv("CC_NG_HE_FOLLOW", "0")
    org.cc_cause_mark(g)
    assert g.hyperedges.follow is None


def test_follow_switch_on_a_store_without_it_logs_once(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HE_FOLLOW", "1")
    g = _G(_Store())
    with caplog.at_level("ERROR"):
        org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert sum("CC_NG_HE_FOLLOW" in r.getMessage() for r in caplog.records) == 1


# ---- [2026-12-07] growth follows cause (CC_NG_GROWTH_CAUSE): sources, the stores' switch, the discovery filter ----
class _MarkS(_Mark):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.src = {}

    def seed(self, nodes, ids, ts, source=None):
        self.seeds.append((list(ids), ts, source))
        for i in ids:
            self.src[i] = -2 if source is None else source
        return len(ids)

    def sources(self, nodes, ids, ts):
        return [self.src.get(i, -1) for i in ids]


class _GrowStore(_FollowStore):
    def __init__(self):
        super().__init__()
        self.growth = False
        self.growth_sets = 0

    def set_growth_cause(self, on=False):
        self.growth_sets += 1
        self.growth = bool(on)

    def growth_cause(self):
        return self.growth


def _grow_world(monkeypatch, mark_cls=_MarkS):
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=mark_cls))
    g = _G(_GrowStore()); g.hyperedges = _GrowStore(); g.config = {}
    return g


def test_a_source_number_is_stable_and_the_tonic_has_its_own():
    a = org._cc_source_id("cc:conv::abc")
    assert a == org._cc_source_id("cc:conv::abc") and 2 <= a < 2 ** 31
    assert org._cc_source_id("cc:conv::abd") != a and org._cc_source_id("tonic") == 1


def test_a_seed_carries_its_source_from_the_caller_or_from_the_driver(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _grow_world(monkeypatch)
    m = org.cc_cause_mark(g)
    org.cc_cause_seed(g, ["a"])                                  # nobody says: the mark's own source
    org.cc_cause_seed(g, ["b"], source="cc:conv::t1")
    g.__dict__["_evoked_source"] = "tonic"
    g.__dict__["_evoked_seed"](["c"])                            # the hook the Tonic's drive calls
    assert [x[2] for x in m.seeds] == [None, org._cc_source_id("cc:conv::t1"), 1]


def test_a_wheel_without_sources_is_seeded_as_before(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _G(_Store())
    m = org.cc_cause_mark(g)
    assert org.cc_cause_seed(g, ["a"], source="cc:conv::t1") == 1 and m.seeds == [(["a"], 7)]


def test_growth_switch_sets_both_stores_and_follows_the_settings(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _grow_world(monkeypatch)
    org.cc_cause_mark(g)
    assert g.synapses.growth_sets == 0 and g.hyperedges.growth_sets == 0     # off: asked, never set
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "1")
    org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert g.synapses.growth and g.hyperedges.growth and g.synapses.growth_sets == 1
    g.synapses.growth = False                                    # a restore cleared one store
    org.cc_cause_mark(g)
    assert g.synapses.growth
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "0")                 # the mark goes: growth cannot follow it
    org.cc_cause_mark(g)
    assert not g.synapses.growth and not g.hyperedges.growth


def test_growth_switch_without_the_mark_or_on_an_older_wheel_logs_once(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "1")
    g = _grow_world(monkeypatch)
    with caplog.at_level("ERROR"):
        org.cc_cause_mark(g); org.cc_cause_mark(g)               # no CC_NG_HOMEO_CAUSE
    assert not g.synapses.growth
    assert sum("CC_NG_GROWTH_CAUSE" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(org, "_CC_CAUSE_WARNED", [False] * 6)
    caplog.clear()
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g2 = _G(_Store())                                            # stores with no growth setting
    with caplog.at_level("ERROR"):
        org.cc_cause_mark(g2); org.cc_cause_mark(g2)
    assert sum("CC_NG_GROWTH_CAUSE" in r.getMessage() for r in caplog.records) == 1


def test_the_tonic_bonus_is_set_only_when_asked(fake_mark, monkeypatch):
    g = _grow_world(monkeypatch)
    org.cc_cause_mark(g)
    assert "tonic_he_bonus" not in g.config
    monkeypatch.setenv("CC_NG_TONIC_HE_BONUS", "0")
    org.cc_cause_mark(g)
    assert g.config["tonic_he_bonus"] == 0.0
    monkeypatch.setenv("CC_NG_TONIC_HE_BONUS", "junk")
    org.cc_cause_mark(g)
    assert g.config["tonic_he_bonus"] == 0.0                     # a bad value changes nothing


def test_discovery_is_offered_marked_nodes_one_cause_at_a_time(fake_mark, monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _grow_world(monkeypatch)
    m = org.cc_cause_mark(g)
    fired = ["a", "b", "c", "d", "e"]
    assert org.cc_growth_groups(g, fired) == [fired]             # off: as given
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "1")
    org.cc_cause_mark(g)
    assert org.cc_growth_groups(g, fired) == []                  # nothing marked: nothing offered
    m.src.update({"a": 5, "b": 5, "c": 9})
    assert org.cc_growth_groups(g, fired) == [["a", "b"], ["c"]] # every cause, each apart (review 12-07)


def test_the_drive_names_its_source_while_the_observer_runs_and_puts_the_key_back():
    g = Graph(config={"tonic_unified_step": True})
    for nid in ("a", "b"):
        g.create_node(node_id=nid)
    seen = []
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append(g.__dict__.get("_evoked_source"))
    tonic_unified_drive(g, ["a"], [1.0], 1)
    tonic_unified_drive(g, ["a"], [1.0], 1, None, source="tonic")
    assert seen == [None, "tonic"] and "_evoked_source" not in g.__dict__
    g.__dict__["_evoked_source"] = "cc:conv::t1"                 # a replay left its turn there
    tonic_unified_drive(g, ["a"], [1.0], 1, None, source="tonic")
    assert seen[-1] == "tonic" and g.__dict__["_evoked_source"] == "cc:conv::t1"


# ---- [2026-12-07] growth follows cause on the real engine: a caused pair strengthens, a background pair does not ----
def _growth_run(monkeypatch, growth):
    import ng_tract
    if not hasattr(ng_tract.SynapseStore, "set_growth_cause"):
        pytest.skip("ng_tract without growth follows cause")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_CAUSE_GROUPS", "CC_NG_HE_FOLLOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "1" if growth else "0")
    # seed -> t1 and bgx -> t2, three-factor on by default; both stores native (the switch asks for both)
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in ("seed", "bgx", "t1", "t2"):
        g.create_node(node_id=nid)
    g.create_synapse("seed", "t1", weight=0.3, delay=1)
    g.create_synapse("bgx", "t2", weight=0.3, delay=1)
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()):
        pytest.skip("this build does not run the native step with both native stores")
    assert org.cc_enable_cause(g) is True
    assert bool(g.synapses.growth_cause()) is growth and bool(g.hyperedges.growth_cause()) is growth
    g.step()
    for nid in ("seed", "bgx"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        if nid == "seed":
            org.cc_cause_seed(g, [nid], [cur], source="cc:conv::turn-1")
        g.stimulate(nid, cur)
    g.step()                                                 # seed and bgx fire
    for nid in ("t1", "t2"):
        g.stimulate(nid, 2.0 * float(g.nodes[nid].threshold))
    g.step()                                                 # t1 (fed by the seeded node) and t2 (fed by background) fire
    tr = {}
    for syn in g.synapses.values():
        tr[(syn.pre_node_id, syn.post_node_id)] = float(syn.eligibility_trace)
    return tr, g


def test_a_real_step_strengthens_only_the_caused_pair_with_the_switch(monkeypatch):
    off, _g = _growth_run(monkeypatch, False)
    assert off[("seed", "t1")] > 0 and off[("bgx", "t2")] > 0            # without the switch every pair is traced
    on, g = _growth_run(monkeypatch, True)
    assert on[("seed", "t1")] == pytest.approx(off[("seed", "t1")])      # the caused pair: as before
    assert on[("bgx", "t2")] == 0.0                                      # the background pair: nothing
    kept, held = g.synapses.growth_counts()[:2]
    assert kept >= 1 and held >= 1


# ---- [2026-12-07] a hyperedge fades from disuse (CC_NG_HE_FADE) ----
def _fade_mind():
    import ng_tract
    if not hasattr(ng_tract.HyperedgeStore, "fade_members"):
        pytest.skip("ng_tract without fade_members")
    g = Graph(config={"sleep_downscale_d0": 0.1, "sleep_downscale_h": 0.05}, native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "b", "c", "d"):
        g.create_node(node_id=nid)
    g.create_synapse("a", "b", weight=0.3)
    g.create_hyperedge({"a", "b", "c"}, hyperedge_id="kept")
    g.create_hyperedge({"b", "c", "d"}, member_weights={"b": 0.02, "c": 0.02, "d": 0.015}, hyperedge_id="faded")
    if not getattr(g, "_native_he", False):
        pytest.skip("this build has no native hyperedge store")
    return g


def test_fade_is_off_by_default(monkeypatch):
    monkeypatch.delenv("CC_NG_HE_FADE", raising=False)
    g = _fade_mind()
    assert org.cc_group_fade(g) == {"ran": False, "hyperedges": 0, "members": 0, "removed": 0}
    assert set(g.hyperedges.keys()) == {"kept", "faded"} and g.hyperedges["kept"].member_weights["a"] == 1.0


def test_fade_scales_every_group_and_removes_the_one_with_nothing_left(monkeypatch):
    monkeypatch.setenv("CC_NG_HE_FADE", "1")
    g = _fade_mind()
    res = org.cc_group_fade(g)
    assert res["ran"] and res["hyperedges"] == 2 and res["removed"] == 1
    assert set(g.hyperedges.keys()) == {"kept"}
    assert g.hyperedges["kept"].member_weights["a"] == pytest.approx(1.0 * (1 - 0.1 * 0.05 / 1.05))
    assert set(g.nodes.keys()) >= {"a", "b", "c", "d"} and len(list(g.synapses.keys())) == 1     # nodes and links stay
    assert "faded" not in g._node_hyperedges.get("d", set())


def test_fade_does_nothing_when_the_sleep_does_not_scale_links(monkeypatch):
    monkeypatch.setenv("CC_NG_HE_FADE", "1")
    g = _fade_mind()
    g.config["sleep_downscale_d0"] = 0.0
    assert org.cc_group_fade(g)["ran"] is False and set(g.hyperedges.keys()) == {"kept", "faded"}


def test_fade_on_a_store_without_it_logs_once(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HE_FADE", "1")
    g = _G(_Store())
    with caplog.at_level("ERROR"):
        assert org.cc_group_fade(g)["ran"] is False and org.cc_group_fade(g)["ran"] is False
    assert sum("CC_NG_HE_FADE" in r.getMessage() for r in caplog.records) == 1


def test_the_tonic_engines_drive_names_the_tonic_too():
    import tonic_engine
    g = Graph(config={"tonic_unified_step": True})
    g.create_node(node_id="a")
    seen = []
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append(g.__dict__.get("_evoked_source"))
    tonic_engine._tonic_unified_drive(g, ["a"], [1.0], 1, None)
    assert seen == ["tonic"] and "_evoked_source" not in g.__dict__


# ---- [2026-12-07] CC_NG_GROWTH_CAUSE=2: both ways ----
class _GrowStore2(_GrowStore):
    def __init__(self):
        super().__init__()
        self.both = False

    def set_growth_cause(self, on=False, both_ways=False):
        self.growth_sets += 1
        self.growth, self.both = bool(on), bool(on and both_ways)

    def growth_both_ways(self):
        return self.both


def test_growth_value_two_sets_the_both_ways_form_and_a_change_is_followed(fake_mark, monkeypatch):
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkS))
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _G(_GrowStore2()); g.hyperedges = _GrowStore2(); g.config = {}
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "2")
    org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert g.synapses.growth and g.synapses.both and g.hyperedges.both and g.synapses.growth_sets == 1
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "1")
    org.cc_cause_mark(g)
    assert g.synapses.growth and not g.synapses.both and not g.hyperedges.both
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "0")
    org.cc_cause_mark(g)
    assert not g.synapses.growth and not g.synapses.both


def test_growth_value_two_on_a_wheel_without_it_logs_once_and_runs_the_plain_form(fake_mark, monkeypatch, caplog):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "2")
    g = _grow_world(monkeypatch)                                # stores with growth but no both-ways form
    with caplog.at_level("ERROR"):
        org.cc_cause_mark(g); org.cc_cause_mark(g)
    assert g.synapses.growth and g.hyperedges.growth
    assert sum("CC_NG_GROWTH_CAUSE=2" in r.getMessage() for r in caplog.records) == 1


# ---- [2026-12-07] growth follows cause on the real engine: SPROUTING, by both of the engine's paths into the tally ----
# Why: GROWTH1_1207's first two hours showed "tally fed 0, left out 0": the native step reaches the tally through
#      PredictionBook.sprout_tally_feed, which the gate did not cover, so links sprouted from background as before.
def _sprout_run(monkeypatch, growth, native_feed):
    import ng_tract
    if not hasattr(ng_tract.SynapseStore, "growth_both_ways"):
        pytest.skip("ng_tract without growth follows cause")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_CAUSE_GROUPS", "CC_NG_HE_FOLLOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "2" if growth else "0")
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True,
           "sprout_tally_enabled": True, "sprout_tally_slots": 8, "sprout_tally_theta": 2.0,
           "sprout_tally_horizon_steps": 50, "native_sprout_feed_enabled": bool(native_feed)}
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "e", "c", "d"):
        g.create_node(node_id=nid)
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()):
        pytest.skip("this build does not run the native step with both native stores")
    assert org.cc_enable_cause(g) is True
    g.step()
    for _occasion in range(3):                               # three occasions, more than the co-activation gap apart
        for first, second in ((("a", "c"), ("e", "d")),):
            org.cc_cause_seed(g, ["a", "e"], [1.0, 1.0], source="cc:conv::turn-1")     # a and e: one cause; c, d: none
            for nid in first:
                g.stimulate(nid, 2.0 * float(g.nodes[nid].threshold))
            g.step()
            for nid in second:
                g.stimulate(nid, 2.0 * float(g.nodes[nid].threshold))
            g.step()
        for _ in range(8):
            g.step()
    pairs = {(s.pre_node_id, s.post_node_id) for s in g.synapses.values()}
    return pairs, g


@pytest.mark.parametrize("native_feed", [False, True])
def test_a_real_step_sprouts_only_between_nodes_of_one_cause_with_the_switch(monkeypatch, native_feed):
    off, _g = _sprout_run(monkeypatch, False, native_feed)
    assert ("a", "e") in off and ("c", "d") in off           # without the switch any repeated co-firing sprouts
    on, g = _sprout_run(monkeypatch, True, native_feed)
    assert ("a", "e") in on                                  # one cause at both ends
    assert not ({("c", "d"), ("a", "d"), ("c", "e")} & on)   # background, and a cause on one side only
    fed, left = g.synapses.growth_counts()[2:]
    assert fed >= 1 and left >= 1


# ---- [2026-12-12] the Tonic cycle's sprout damper follows the pair's cause (config sprout_keep_source) ----
# Why: since 10-21 the Tonic's drive runs the whole mind's step, so the RD s5 (B) damper was halving every pair that
#      reached the bar in a step the Tonic ran, a turn's included (Josh 2026-12-12: "You can begin it").
def _damped_run(monkeypatch, source, keep_source, native_feed=True):
    import ng_tract
    if not hasattr(ng_tract.SynapseStore, "cofire_tally_last_sources"):
        pytest.skip("ng_tract without cofire_tally_last_sources")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_CAUSE_GROUPS", "CC_NG_HE_FOLLOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_GROWTH_CAUSE", "2")
    cfg = {"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
           "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True,
           "sprout_tally_enabled": True, "sprout_tally_slots": 8, "sprout_tally_theta": 2.0,
           "sprout_tally_horizon_steps": 50, "native_sprout_feed_enabled": bool(native_feed)}
    if keep_source is not None:
        cfg["sprout_keep_source"] = keep_source
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "e", "c", "d"):
        g.create_node(node_id=nid)
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he", False) and g._prop_native()):
        pytest.skip("this build does not run the native step with both native stores")
    assert org.cc_enable_cause(g) is True
    damp = (1.5, 0.0)                                        # the damper at its hardest: every drawn pair is dropped
    g.step(structural_damping=damp)
    for _occasion in range(3):
        org.cc_cause_seed(g, ["a", "e"], [1.0, 1.0], source=source)
        g.stimulate("a", 2.0 * float(g.nodes["a"].threshold))
        g.step(structural_damping=damp)
        g.stimulate("e", 2.0 * float(g.nodes["e"].threshold))
        g.step(structural_damping=damp)
        for _ in range(8):
            g.step(structural_damping=damp)
    pairs = {(s.pre_node_id, s.post_node_id) for s in g.synapses.values()}
    return pairs, g._sprout_tally_stats_dict()


# [review 2026-12-12, Codex] both of the engine's paths into the tally (the daemon's default is the candidate-list one)
@pytest.mark.parametrize("native_feed", [False, True])
def test_without_the_key_the_damper_is_drawn_for_every_pair_as_before(monkeypatch, native_feed):
    import neuro_foundation as NFm
    draws = []
    real = NFm.random.random
    monkeypatch.setattr(NFm.random, "random", lambda: (draws.append(1), real())[1])
    pairs, st = _damped_run(monkeypatch, "cc:conv::turn-1", None, native_feed)
    assert ("a", "e") not in pairs and st.get("damped_dropped", 0) >= 1 and "damped_spared" not in st
    assert len(draws) == st["damped_dropped"]                # one draw per accepted pair, as before


@pytest.mark.parametrize("native_feed", [False, True])
def test_with_the_key_a_turns_pair_is_kept_whole_in_a_damped_step(monkeypatch, native_feed):
    import neuro_foundation as NFm
    draws = []
    real = NFm.random.random
    monkeypatch.setattr(NFm.random, "random", lambda: (draws.append(1), real())[1])
    pairs, st = _damped_run(monkeypatch, "cc:conv::turn-1", org._CC_SRC_TONIC, native_feed)
    assert ("a", "e") in pairs
    assert st.get("damped_spared", 0) >= 1 and st.get("damped_dropped", 0) == 0 and draws == []
    assert st.get("sprouted_src_other", 0) >= 1 and st.get("sprouted_src_keep", 0) == 0
    assert st.get("sprouted_src_unknown", 0) == 0


@pytest.mark.parametrize("native_feed", [False, True])
def test_with_the_key_the_threads_own_pair_is_still_drawn(monkeypatch, native_feed):
    pairs, st = _damped_run(monkeypatch, "tonic", org._CC_SRC_TONIC, native_feed)
    assert ("a", "e") not in pairs
    assert st.get("damped_dropped", 0) >= 1 and st.get("damped_spared", 0) == 0


def test_the_present_cause_for_the_queue_is_the_turns_own_source_number():
    """[2026-12-08] cc_surfacing_present leaves the number the turn's recognition seeds the mark with."""
    import types
    import cc_ng_organism as O
    g = types.SimpleNamespace()
    k = O.cc_surfacing_present(g, "cc:conv::abc")
    assert k == O._cc_source_id("cc:conv::abc") and g.__dict__["_surfacing_cause"] == k and k >= 2
    assert O.cc_surfacing_present(g, None) == 0 and "_surfacing_cause" not in g.__dict__


def test_a_status_read_never_calls_the_function_that_writes_to_the_stores(monkeypatch):
    """[2026-12-19] cc_cause_stats runs on a status thread without the mind's lock: it must not call cc_cause_mark."""
    import types
    monkeypatch.setattr(org, "cc_cause_mark", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    assert "error" not in org.cc_cause_stats(types.SimpleNamespace(hyperedges=None))


def test_a_bad_bonus_value_is_not_unset_and_is_said_once(monkeypatch, caplog):
    """[2026-12-19 second review] unset = the name absent. Empty, blank, malformed, nan and inf are bad values: nothing
    changes, a saved bonus stays, and the value is said once."""
    import logging
    import types
    monkeypatch.setattr(org, "_CC_BONUS_BAD", [None])
    for bad in ("", "   ", "abc", "nan", "inf", "-inf"):
        monkeypatch.setenv("CC_NG_TONIC_HE_BONUS", bad)
        p = org.cc_growth_params()
        assert p["he_bonus"] is None and p["he_bonus_unset"] is False, bad
        g = types.SimpleNamespace(config={"tonic_he_bonus": 0.0}, synapses=None, hyperedges=None)
        org._cc_growth_sync(g, None)
        assert g.config["tonic_he_bonus"] == 0.0, bad
    org.cc_growth_params()
    org.cc_growth_params()
    assert caplog.text.count("not a finite number") == 6     # once per bad value, however often it is read
    monkeypatch.setenv("CC_NG_TONIC_HE_BONUS", "0.02")
    assert org.cc_growth_params()["he_bonus"] == 0.02
    monkeypatch.delenv("CC_NG_TONIC_HE_BONUS")
    assert org.cc_growth_params()["he_bonus_unset"] is True


def test_the_cause_counters_can_be_read_for_a_status(monkeypatch):
    """[2026-12-19] cc_cause_stats: read-only, never raises, leaves out what a store does not have."""
    import types

    class _H:
        def cause_counts(self):
            return (5, 3, 9)

        def cause_group_lost(self):
            return 2
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    g = types.SimpleNamespace(hyperedges=_H())
    g.__dict__["_surfacing_cause"] = 77
    out = org.cc_cause_stats(g)
    assert out["groups_fired"] == 5 and out["groups_fired_caused"] == 3 and out["group_currents_noted"] == 9
    assert out["group_notes_lost_mark_busy"] == 2 and out["present_cause"] == 77
    # [2026-12-19 second review] what is IN FORCE is reported, not what was asked: no mark installed here
    assert out["mark_through_groups_asked"] is True and out["mark_installed"] is False and out["mark_through_groups"] is False

    class _M:
        def through_groups_on(self):
            return True

    class _H2(_H):
        def cause_mark_on(self):
            return True

        def cause_read_lost(self):
            return 4
    g2 = types.SimpleNamespace(hyperedges=_H2())
    g2.__dict__["_cc_cause_state"] = ("key", _M())
    out = org.cc_cause_stats(g2)
    assert out["mark_installed"] is True and out["mark_through_groups"] is True and out["mark_on_group_store"] is True
    assert out["group_reads_lost_mark_busy"] == 4 and out["replay_revisit_failed"] >= 0
    g2.__dict__["_cc_cause_state"] = ("key", object())     # an older wheel's mark cannot say
    assert org.cc_cause_stats(g2)["mark_through_groups"] is None
    assert "mark_marks_node_gone" not in org.cc_cause_stats(g2)
    # [2026-12-22 23:10] the mark is kept by node: what it forgot because a node was REMOVED, and how many it holds
    # (the 22:14 counters of "following" a repack are gone with the function: a repack moves nothing now)

    class _M2(_M):
        def nodes_gone(self):
            return (2, 7, 1, 3)

        def held(self):
            return 41

        def ring_unchecked(self):
            return 4
    g2.__dict__["_cc_cause_state"] = ("key", _M2())
    out = org.cc_cause_stats(g2)
    assert (out["mark_marks_node_gone"], out["mark_last_firings_node_gone"], out["mark_group_notes_node_gone"],
            out["mark_ring_names_node_gone"], out["mark_nodes_held"]) == (2, 7, 1, 3, 41)
    assert "mark_row_repacks_followed" not in out and "mark_marks_carried" not in out
    assert out["mark_ring_reads_unchecked"] == 4                  # [2026-12-23 00:10]


def test_the_cause_marks_look_back_comes_from_the_environment(fake_mark, monkeypatch):
    """[2026-12-22 22:14] It was a literal 3 in cc_cause_mark's call. Default unchanged; a change makes a new mark,
    as a changed depth or window does."""
    monkeypatch.delenv("CC_NG_HOMEO_CAUSE_LOOKBACK", raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    assert org.cc_cause_params()["lookback"] == 3
    st = _Store(); g = _G(st)
    m1 = org.cc_cause_mark(g)
    assert m1.kw["lookback"] == 3
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_LOOKBACK", "5")
    m2 = org.cc_cause_mark(g)
    assert m2 is not m1 and m2.kw["lookback"] == 5 and org.cc_cause_mark(g) is m2


# ---- [2026-12-24] which door a stimulation came through (design "what arrived, and what the mind made" 3.1) ----
# What: cc_cause_seed hands door and hand to the mark's seed; said by the caller, else what the driver left on the
#       graph, else unstated; an unknown name and a wheel without the record are counted and logged, never silent.
# Why:  a replay's seed was the same as the first arrival. How: a stand-in mark that keeps what it was handed.
class _MarkD(_MarkS):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.doors = []

    def seed(self, nodes, ids, ts, source=None, door=0, hand=0):
        self.doors.append((list(ids), door, hand))
        return super().seed(nodes, ids, ts, source)

    def door_stats(self):
        return ((0, 3, 1, 2), (0, 5, 1, 2), 4, 7, 1, 0)

    # [2026-12-24 19:08] the act record's stand-in: keeps what it was handed
    def act(self, nodes, ids, ts, cue=None, present=None):
        self.__dict__.setdefault("acts_said", []).append((list(ids), ts, cue, present))
        return (len(ids), 0)

    def act_stats(self):
        return (2, 9, 1, 2, 5)


@pytest.fixture
def door_mark(fake_mark, monkeypatch):
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkD))
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_DOOR_COUNTS", {k: 0 for k in org._CC_DOOR_COUNTS})
    monkeypatch.setattr(org, "_CC_DOOR_WARNED", [False] * len(org._CC_DOOR_WARNED))
    g = _G(_Store())
    return g, org.cc_cause_mark(g)


def test_the_door_and_the_hand_reach_the_mark_as_said_by_the_caller(door_mark):
    g, m = door_mark
    org.cc_cause_seed(g, ["a"], door="edge", hand="deposit")
    org.cc_cause_seed(g, ["b"], door="edge", hand="nudge")
    org.cc_cause_seed(g, ["c"], door="thread")
    org.cc_cause_seed(g, ["d"], door="relived")
    org.cc_cause_seed(g, ["e"])                                   # nobody said: unstated
    assert m.doors == [(["a"], 1, 2), (["b"], 1, 1), (["c"], 2, 0), (["d"], 3, 0), (["e"], 0, 0)]
    assert set(org._CC_DOOR_COUNTS.values()) == {0}


def test_a_driver_that_cannot_pass_arguments_leaves_the_door_on_the_graph(door_mark):
    g, m = door_mark
    g.__dict__["_evoked_door"], g.__dict__["_evoked_hand"] = "edge", "nudge"
    g.__dict__["_evoked_seed"](["a"])                             # through the graph's seed hook, as the parser does
    org.cc_cause_seed(g, ["b"], door="relived")                   # what the caller says wins over what is left,
    assert m.doors == [(["a"], 1, 1), (["b"], 3, 0)]              # and a stated door with no hand has NO hand


def test_a_name_this_code_does_not_know_is_counted_and_logged_not_silent(door_mark, caplog):
    import logging
    g, m = door_mark
    with caplog.at_level(logging.ERROR):
        org.cc_cause_seed(g, ["a"], door="window")
        org.cc_cause_seed(g, ["b"], door="edge", hand="foot")
    assert m.doors == [(["a"], 0, 0), (["b"], 1, 0)]              # recorded, as unstated
    assert org._CC_DOOR_COUNTS["unknown_door_name"] == 1 and org._CC_DOOR_COUNTS["unknown_hand_name"] == 1
    assert len([r for r in caplog.records if "is not a name this code knows" in r.getMessage()]) == 1
    # [2026-12-24 19:08, outside review finding 8] both unknown at once: BOTH are counted (only the door was)
    org.cc_cause_seed(g, ["c"], door="window", hand="foot")
    assert org._CC_DOOR_COUNTS["unknown_door_name"] == 2 and org._CC_DOOR_COUNTS["unknown_hand_name"] == 2


def test_a_hand_is_recorded_at_the_edge_only(door_mark, caplog):
    """[2026-12-24 19:08, outside review finding 4] The Tonic's drive (or a replay) running inside an edge caller's
    hold leaves its own door on the graph and the edge caller's hand is still there: the seed took that hand."""
    import logging
    g, m = door_mark
    g.__dict__["_evoked_door"], g.__dict__["_evoked_hand"] = "thread", "nudge"     # as the nested drive leaves them
    g.__dict__["_evoked_seed"](["a"])
    g.__dict__["_evoked_door"] = "relived"
    g.__dict__["_evoked_seed"](["b"])
    g.__dict__["_evoked_door"] = "edge"
    g.__dict__["_evoked_seed"](["c"])                              # at the edge the hand IS the seed's
    assert m.doors == [(["a"], 2, 0), (["b"], 3, 0), (["c"], 1, 1)]
    assert org._CC_DOOR_COUNTS["hand_not_at_the_edge"] == 0        # nothing was STATED wrongly
    with caplog.at_level(logging.ERROR):
        org.cc_cause_seed(g, ["d"], door="thread", hand="deposit")     # stated wrongly: counted, said, no hand
        org.cc_cause_seed(g, ["e"], door="thread", hand="deposit")
    assert m.doors[-2:] == [(["d"], 2, 0), (["e"], 2, 0)]
    assert org._CC_DOOR_COUNTS["hand_not_at_the_edge"] == 2
    assert len([r for r in caplog.records if "at the edge" in r.getMessage()]) == 1


def test_a_seed_that_fails_is_counted_every_time(door_mark):
    """[2026-12-24 19:08, outside review finding 8] The failure was said once and counted nowhere."""
    g, m = door_mark
    m.seed = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no"))
    assert org.cc_cause_seed(g, ["a"], door="edge") == 0 and org.cc_cause_seed(g, ["b"], door="edge") == 0
    assert org._CC_DOOR_COUNTS["seed_failed"] == 2
    assert org.cc_cause_stats(g)["door_seed_failed"] == 2


def test_an_act_returned_is_one_event_and_an_act_only_composed_is_a_count(door_mark, monkeypatch):
    """[2026-12-24 19:08] design section 12 with law review 4: the mark records the act of putting a context out only
    when the host says it went back to the harness; composed-only is counted. The cue's cause and the present
    cause are handed on as they stand; nothing is stimulated."""
    g, m = door_mark
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    monkeypatch.setattr(org, "_CC_ACT_NO_CUE", [0])
    assert org.cc_act_said(g, ["a", "b"], cue_cause=77) == 0                  # composed, not returned
    assert "acts_said" not in m.__dict__ and org._CC_ACTS["composed_not_written_back"] == 1
    g.__dict__["_surfacing_cause"] = 5
    assert org.cc_act_said(g, ["a", "", "b"], cue_cause=77, written_back=True) == 2
    assert m.acts_said == [(["a", "b"], g.timestep, 77, 5)]
    g.__dict__.pop("_surfacing_cause")
    assert org.cc_act_said(g, ["a"], written_back=True) == 1 and m.acts_said[-1][2:] == (None, None)
    assert org.cc_act_said(g, [], written_back=True) == 0 and org._CC_ACTS["empty"] == 1
    assert len(m.seeds) == 0                                                   # saying an act seeds nothing
    out = org.cc_cause_stats(g)
    assert out["act_record"] is True and (out["act_events"], out["act_nodes"], out["act_unknown_ids"],
                                           out["act_events_held"], out["act_events_aged_out"]) == (2, 9, 1, 2, 5)
    assert (out["act_said_recorded"], out["act_said_composed_not_written_back"], out["act_said_empty"]) == (2, 1, 1)
    assert out["act_said_cue_not_stated"] == 1                                 # the one recorded with no cue


def test_an_act_that_cannot_be_recorded_is_counted_and_said(fake_mark, monkeypatch, caplog):
    import logging
    import threading
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkS))     # a wheel without acts
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    g = _G(_Store()); org.cc_cause_mark(g)
    with caplog.at_level(logging.WARNING):
        assert org.cc_act_said(g, ["a"], written_back=True) == 0
        g2 = _G(_Store())                                                       # no mark at all
        assert org.cc_act_said(g2, ["a"], written_back=True) == 0
    assert org._CC_ACTS["no_function"] == 1 and org._CC_ACTS["mark_off"] == 1
    assert len([r for r in caplog.records if "NOT recorded" in r.getMessage()]) == 2
    assert org.cc_cause_stats(g)["act_record"] is False
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkD))
    g3 = _G(_Store()); org.cc_cause_mark(g3)
    g3._step_lock = threading.Lock()
    g3._step_lock.acquire()                                                     # a step holds the mind
    assert org.cc_act_said(g3, ["a"], written_back=True, lock_wait_s=0.01) == 0 and org._CC_ACTS["lock_busy"] == 1
    g3._step_lock.release()
    assert org.cc_act_said(g3, ["a"], written_back=True, lock_wait_s=0.01) == 1 and not g3._step_lock.locked()


def test_a_wheel_without_the_door_record_still_lays_the_mark_and_says_so(fake_mark, monkeypatch, caplog):
    import logging
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkS))
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_DOOR_COUNTS", {k: 0 for k in org._CC_DOOR_COUNTS})
    monkeypatch.setattr(org, "_CC_DOOR_WARNED", [False] * len(org._CC_DOOR_WARNED))
    g = _G(_Store()); m = org.cc_cause_mark(g)
    with caplog.at_level(logging.ERROR):
        assert org.cc_cause_seed(g, ["a"], door="edge", hand="deposit") == 1
        assert org.cc_cause_seed(g, ["b"], source="turn-1", door="thread") == 1
    assert [s[0] for s in m.seeds] == [["a"], ["b"]] and m.seeds[1][2] is not None
    assert org._CC_DOOR_COUNTS["wheel_without_doors"] == 2
    assert len([r for r in caplog.records if "has no door record" in r.getMessage()]) == 1


def test_a_turn_recognised_while_laid_down_and_one_recognised_in_sleep_say_different_doors(monkeypatch):
    got = []
    monkeypatch.setattr(org, "cc_cause_seed",
                        lambda graph, ids, currents=None, source=None, door=None, hand=None: got.append((door, hand)) or 0)
    g = Graph()
    for nid in ("cc:concept::x", "cc:concept::y"):
        g.create_node(node_id=nid)
    org._cc_concept_reactivate(g, "cc:concept::x", {"reactivate": 1.1}, None, door="edge", hand="deposit")
    org._cc_concept_reactivate(g, "cc:concept::y", {"reactivate": 1.1}, None, door="relived")
    assert got == [("edge", "deposit"), ("relived", None)]


def test_the_thread_says_its_door_only_while_the_observer_runs_and_replay_says_relived():
    g = Graph(config={"tonic_unified_step": True})
    g.create_node(node_id="a")
    seen = []
    g.__dict__["_evoked_seed"] = lambda ids, currents=None: seen.append(g.__dict__.get("_evoked_door"))
    tonic_unified_drive(g, ["a"], [1.0], 1, door="thread")
    assert seen == ["thread"] and "_evoked_door" not in g.__dict__
    tonic_unified_drive(g, ["a"], [1.0], 1)                       # nobody said
    assert seen == ["thread", None]
    org._cc_replay_drive(g, ["a"], 1.1, tonic_unified_drive, source="turn-1")
    assert seen[-1] == "relived" and "_evoked_door" not in g.__dict__ and "_evoked_source" not in g.__dict__


def test_the_door_counts_are_in_the_cause_status(door_mark):
    g, m = door_mark
    g.__dict__["_cc_cause_state"] = g.__dict__.get("_cc_cause_state") or (None, m)
    out = org.cc_cause_stats(g)
    assert out["door_record"] is True
    assert (out["door_seeds_unstated"], out["door_seeds_edge"], out["door_seeds_thread"], out["door_seeds_relived"]) == (0, 3, 1, 2)
    assert (out["door_nodes_edge"], out["door_events_held"], out["door_events_aged_out"]) == (5, 4, 7)
    # [2026-12-24 19:08] a mark carries its door; the two "asked and ..." counts went with the inference they counted
    assert out["door_groups_passed_mixed"] == 1 and out["door_seeds_landed_on_nothing"] == 0
    assert "door_asked_and_mixed" not in out and "door_asked_and_none" not in out
    assert out["door_tonic_drives_reach_the_record"] is False     # this stand-in mind has no unified Tonic
    assert out["door_wheel_without_doors"] == 0 and out["door_unknown_door_name"] == 0


def test_on_the_real_wheel_the_door_is_recorded_when_it_happens_and_read_back(monkeypatch):
    """[2026-12-24] The native record itself (ng-tract-rs cc-laptop-door-20261224): skipped on a wheel without it."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "door_stats"):
        pytest.skip("this ng_tract wheel has no door record")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_DOOR_COUNTS", {k: 0 for k in org._CC_DOOR_COUNTS})
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    t = int(g.timestep)
    assert org.cc_cause_seed(g, ["seed"], [1.0], source="turn-1", door="edge", hand="nudge") == 1
    assert org.cc_cause_seed(g, ["bgx"], [1.0], door="thread") == 1
    landed = m.arrivals(g.nodes, ["seed", "bgx", "t1", "nobody"], t)
    assert [[(a[0], a[2], a[3]) for a in x] for x in landed] == [[(t, 1, 1)], [(t, 2, 0)], [], []]
    assert landed[0][0][1] != landed[1][0][1]                 # two causes
    assert m.doors(g.nodes, ["seed", "bgx", "t1"], t) == [1, 2, -1]
    g.step()
    t2 = int(g.timestep)
    assert org.cc_cause_seed(g, ["t2"], [1.0], source="turn-1", door="relived") == 1    # the same turn, re-lived
    assert m.doors(g.nodes, ["t2"], t2) == [3]                # its own seed is a replay's
    assert m.doors(g.nodes, ["seed"], t2) == [1]              # the mark laid by the arrival stays an arrival's
    assert m.arrivals(g.nodes, ["seed"], t2) == [[]]          # nothing landed on it THIS step
    assert [(a[0], a[2]) for a in m.arrivals(g.nodes, ["seed"], t2, 5)[0]] == [(t, 1)]
    st = org.cc_cause_stats(g)
    assert (st["door_seeds_unstated"], st["door_seeds_edge"], st["door_seeds_thread"], st["door_seeds_relived"]) == (0, 1, 1, 1)
    assert st["door_record"] is True and st["door_events_held"] == 3 and st["door_wheel_without_doors"] == 0
    with pytest.raises(ValueError):
        m.seed(g.nodes, ["seed"], t2, None, 9, 0)             # a door the record does not know is refused, not stored
    # [2026-12-24 19:08, outside review finding 9] a seed call none of whose ids is a node: counted, no event
    if len(m.door_stats()) == 6 and hasattr(m, "act"):
        held = m.door_stats()[2]
        org.cc_cause_seed(g, ["nobody"], [1.0], source="turn-1", door="edge", hand="nudge")
        assert m.door_stats()[5] == 1 and m.door_stats()[2] == held
        assert org.cc_cause_stats(g)["door_seeds_landed_on_nothing"] == 1


def test_on_the_real_wheel_a_mark_passed_along_a_link_carries_the_door_of_the_input_it_took_its_cause_from(monkeypatch):
    """[2026-12-24 19:08, outside review finding 1] The door is part of the mark and travels with the cause. A later
    seed of the SAME cause through another door, on a node that has nothing to do with this path, changes nothing
    (read from the seeds in reach it made the answer "mixed", or a definite wrong door)."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "act"):
        pytest.skip("this ng_tract wheel infers a mark's door instead of carrying it")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    g.step()
    cur = 2.0 * float(g.nodes["seed"].threshold)
    org.cc_cause_seed(g, ["seed"], [cur], source="turn-1", door="edge", hand="nudge")
    g.stimulate("seed", cur)
    g.step()                                                  # seed fires
    org.cc_cause_seed(g, ["bgx"], [1.0], source="turn-1", door="relived")      # the same cause, re-lived, elsewhere
    g.stimulate("t1", 2.0 * float(g.nodes["t1"].threshold))
    g.step(); g.step()                                        # t1 fires with seed's current landed on it
    t = int(g.timestep)
    assert m.depths(g.nodes, ["seed", "t1", "bgx"], t) == [0, 1, 0]
    assert m.doors(g.nodes, ["seed", "t1", "bgx"], t) == [1, 1, 3]
    assert m.door_stats()[4] == 0                             # nothing was mixed


def test_on_the_real_wheel_an_act_is_an_event_of_its_own_and_stimulates_nothing(monkeypatch):
    """[2026-12-24 19:08] design section 12: the act record holds the step, the cue's cause, the present cause and
    the nodes put out; it lays no mark and gives no charge; an id that is no node is counted."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "act"):
        pytest.skip("this ng_tract wheel has no act record")
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    g.step()
    t = int(g.timestep)
    v0 = [float(g.nodes[n].voltage) for n in ("t1", "t2")]
    org.cc_surfacing_present(g, "turn-7")
    cue = org.cc_cue_cause("what the cue said")
    assert org.cc_act_said(g, ["t1", "t2", "nobody"], cue_cause=cue, written_back=True) == 2
    _p = org._cc_source_id("turn-7")
    if hasattr(m, "act_kinds"):
        # [22:59, Josh 12-24] composed and not delivered: an event too, of its own kind (the last number: 0)
        assert org.cc_act_said(g, ["t1"], cue_cause=cue) == 1
        assert m.acts(g.nodes, ["t1", "t2", "seed", "nobody"], t) == [
            [(t, cue, _p, 1), (t, cue, _p, 0)], [(t, cue, _p, 1)], [], []]
        assert m.act_stats()[:4] == (2, 3, 1, 2) and m.act_kinds() == (1, 1, 1, 1)
        st2 = org.cc_cause_stats(g)
        assert (st2["act_events_written_back_held"], st2["act_events_not_written_back_held"], st2["act_said_as_not_written_back"],
                st2["act_record_keeps_undelivered"]) == (1, 1, 1, True)
    else:
        assert org.cc_act_said(g, ["t1"], cue_cause=cue) == 0                  # this wheel: composed only is a count
        assert [[a[:3] for a in x] for x in m.acts(g.nodes, ["t1", "t2", "seed", "nobody"], t)] == [
            [(t, cue, _p)], [(t, cue, _p)], [], []]
        assert m.act_stats()[:4] == (1, 2, 1, 1)
    assert m.depths(g.nodes, ["t1", "t2"], t) == [-1, -1]                      # no mark was laid
    assert m.doors(g.nodes, ["t1", "t2"], t) == [-1, -1]
    assert [float(g.nodes[n].voltage) for n in ("t1", "t2")] == v0             # no charge was given
    assert m.arrivals(g.nodes, ["t1"], t) == [[]]                              # and it is not a stimulation
    g.step()
    assert m.acts(g.nodes, ["t1"], int(g.timestep)) == [[]]                    # nothing was put out THIS step
    _two = hasattr(m, "act_kinds")                                             # the undelivered act is an event too
    assert [a[0] for a in m.acts(g.nodes, ["t1"], int(g.timestep), 5)[0]] == ([t, t] if _two else [t])
    st = org.cc_cause_stats(g)
    assert (st["act_events"], st["act_nodes"], st["act_unknown_ids"], st["act_events_held"]) == (
        (2, 3, 1, 2) if _two else (1, 2, 1, 1))
    # kept as an event of its own kind it is no longer "composed only, a count" (that slot is for an older wheel)
    assert (st["act_said_recorded"], st["act_said_composed_not_written_back"]) == ((1, 0) if _two else (1, 1))
    if hasattr(m, "ring_emptied"):
        # [2026-12-25, law review 11 condition 5] letting every mark go with events held says what each record lost
        assert (st["act_events_lost_when_the_marks_were_let_go"], st["times_the_marks_were_let_go_with_events_held"]) == (0, 0)
        m.clear()
        st3 = org.cc_cause_stats(g)
        assert (st3["act_events_lost_when_the_marks_were_let_go"], st3["door_events_lost_when_the_marks_were_let_go"],
                st3["times_the_marks_were_let_go_with_events_held"], st3["act_events_held"]) == (2, 0, 1, 0)


def _group_door_run(g, door, source="turn-9", again=None, door2=None):
    """Seed the group's two members (through one door, or m2 through `door2`), let the group bring its target up,
    read the doors. `again`: the same cause seeded once more through another door on a node outside the group."""
    g.step()
    for nid in ("m1", "m2"):
        cur = 2.0 * float(g.nodes[nid].threshold)
        d = door2 if (door2 and nid == "m2") else door
        org.cc_cause_seed(g, [nid], [cur], source=source, door=d, hand="deposit" if d == "edge" else None)
        g.stimulate(nid, cur)
    if again:                                                 # the same cause, a second door, inside the reach
        org.cc_cause_seed(g, ["other"], [1.0], source=source, door=again)
    g.step()                                                 # the members fire and the group with them
    g.stimulate("tgt", 2.0 * float(g.nodes["tgt"].threshold))    # tgt then fires, driven by the group
    g.step(); g.step()
    mark = g.__dict__["_cc_cause_state"][1]
    t = int(g.timestep)
    return (mark.depths(g.nodes, ["m1", "tgt"], t), mark.doors(g.nodes, ["m1", "m2", "tgt"], t), mark.door_stats())


def test_on_the_real_wheel_a_mark_passed_through_a_group_reads_the_door_of_its_cause(monkeypatch):
    """[2026-12-24 law review 3, finding 2; re-formed 19:08 after the outside review] A group passes the cause on to
    what it brings up, and the door with it: the door its members carry that cause by. Members that carry the one
    cause through DIFFERENT doors pass "mixed" (never a guess), counted. A seed of the same cause through another
    door on a node outside the group mixes nothing: it is not how the cause reached the target."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "door_stats"):
        pytest.skip("this ng_tract wheel has no door record")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    for door, want in (("edge", 1), ("thread", 2), ("relived", 3)):
        g = _group_mind()
        assert org.cc_enable_cause(g) is True
        depths, doors, _ = _group_door_run(g, door)
        assert depths == [0, 1], (door, depths)               # the target was marked THROUGH the group
        assert doors == [want, want, want], (door, doors)
    if not hasattr(ng_tract.EvokedMark, "act"):
        pytest.skip("this ng_tract wheel infers a mark's door instead of carrying it")
    g = _group_mind()
    assert org.cc_enable_cause(g) is True
    depths, doors, stats = _group_door_run(g, "edge", again="relived")
    assert depths == [0, 1]
    assert doors == [1, 1, 1] and stats[4] == 0               # a seed elsewhere is not this path: nothing mixed
    g = _group_mind()
    assert org.cc_enable_cause(g) is True
    depths, doors, stats = _group_door_run(g, "edge", door2="relived")
    assert depths == [0, 1]
    assert doors == [1, 3, -3]                                # each member its own door; the target: mixed
    assert stats[4] == 1                                      # counted once, where the group passed it on


# ---- [2026-12-24 19:48] second outside review of the door record (design section 15) ----
def test_an_act_is_recorded_for_the_moment_its_answer_was_written(door_mark, monkeypatch):
    """Finding 2: the host reads the step and the present cause when it writes the answer (cc_act_moment) and
    hands them on; the record is made with THOSE, whatever the mind has moved on to by then."""
    g, m = door_mark
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    g.__dict__["_surfacing_cause"] = 5
    step, present = org.cc_act_moment(g)
    assert (step, present) == (int(g.timestep), 5)
    g.timestep = int(g.timestep) + 3                    # the mind steps on, and another turn becomes present
    g.__dict__["_surfacing_cause"] = 9
    assert org.cc_act_said(g, ["a"], cue_cause=77, written_back=True, at_step=step, present_cause=present) == 1
    assert m.acts_said[-1] == (["a"], step, 77, 5)
    assert org.cc_act_said(g, ["a"], cue_cause=77, written_back=True, at_step=step, present_cause=None) == 1
    assert m.acts_said[-1] == (["a"], step, 77, None)   # "no present cause then" is an answer, not "read it now"
    assert org.cc_act_moment(object()) == (None, None)  # not readable: said so, never raised
    # [third outside review 2] the step and the present cause are a pair that stood together: a mind that moves
    # between the reads is read again, and one that never stands still is counted
    monkeypatch.setattr(org, "_CC_ACT_MOMENT_MOVING", [0])

    class _Moving:
        def __init__(self, steps):
            self._steps = iter(steps)
            self.__dict__["_surfacing_cause"] = 5

        @property
        def timestep(self):
            return next(self._steps)
    assert org.cc_act_moment(_Moving([40, 41, 41, 41])) == (41, 5) and org._CC_ACT_MOMENT_MOVING[0] == 0
    # [2026-12-25, fifth outside review 9] a moment that never stood still is NOT readable (the last pair was given)
    assert org.cc_act_moment(_Moving(range(100, 120))) == (None, None) and org._CC_ACT_MOMENT_MOVING[0] == 1
    assert org.cc_cause_stats(g)["act_moment_read_while_moving"] == 1


def test_a_native_panic_in_the_seed_or_the_act_is_counted_and_an_interrupt_is_not_swallowed(door_mark, monkeypatch):
    """Finding 8: PyO3's PanicException is a BaseException, not an Exception."""
    g, m = door_mark
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    monkeypatch.setattr(org, "_CC_CAUSE_WARNED", [False] * len(org._CC_CAUSE_WARNED))
    PanicException = type("PanicException", (BaseException,), {})

    def boom(*a, **k):
        raise PanicException("the native code panicked")
    monkeypatch.setattr(m, "seed", boom, raising=False)
    monkeypatch.setattr(m, "act", boom, raising=False)
    assert org.cc_cause_seed(g, ["a"], door="edge", hand="nudge") == 0
    assert org._CC_DOOR_COUNTS["seed_failed"] == 1
    assert org.cc_act_said(g, ["a"], written_back=True) == 0 and org._CC_ACTS["failed"] == 1

    def stop(*a, **k):
        raise KeyboardInterrupt()
    monkeypatch.setattr(m, "seed", stop, raising=False)
    monkeypatch.setattr(m, "act", stop, raising=False)
    with pytest.raises(KeyboardInterrupt):
        org.cc_cause_seed(g, ["a"], door="edge", hand="nudge")
    with pytest.raises(KeyboardInterrupt):
        org.cc_act_said(g, ["a"], written_back=True)
    assert org._CC_DOOR_COUNTS["seed_failed"] == 1 and org._CC_ACTS["failed"] == 1


class _MarkInfers(_MarkS):
    """The first door wheel: it has door_stats and no act record; its last two numbers counted other things."""
    def seed(self, nodes, ids, ts, source=None, door=0, hand=0):
        return super().seed(nodes, ids, ts, source)

    def door_stats(self):
        return ((0, 3, 1, 2), (0, 5, 1, 2), 4, 7, 11, 13)


def test_an_inferring_wheels_numbers_are_never_given_under_the_carried_doors_names(fake_mark, monkeypatch):
    """Finding 6."""
    monkeypatch.setitem(sys.modules, "ng_tract", types.SimpleNamespace(EvokedMark=_MarkInfers))
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _G(_Store()); org.cc_cause_mark(g)
    out = org.cc_cause_stats(g)
    assert out["door_record"] is True and out["door_wheel_infers_the_door"] is True
    assert "door_groups_passed_mixed" not in out and "door_seeds_landed_on_nothing" not in out
    assert "door_seeds_made_a_mark_mixed" not in out


def test_on_the_real_wheel_a_node_seeded_again_through_another_door_never_passes_on_a_definite_wrong_door(monkeypatch):
    """Finding 1: A is stimulated at the edge and fires; before its spike lands on B, A is seeded again by the SAME
    cause through another door. B was brought up by the edge arrival. The wheel before this said "relived" for B
    (the reseed overwrote the door A's earlier spike is read with). Now A's mark says it was stimulated through both
    doors (mixed, counted), and B never reads as a definite door it did not come through."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "act"):
        pytest.skip("this ng_tract wheel infers a mark's door instead of carrying it")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    g.step()
    cur = 2.0 * float(g.nodes["seed"].threshold)
    org.cc_cause_seed(g, ["seed"], [cur], source="turn-1", door="edge", hand="nudge")
    g.stimulate("seed", cur)
    g.step()                                                  # seed fires; its spike is on its way to t1
    org.cc_cause_seed(g, ["seed"], [1.0], source="turn-1", door="relived")     # the same cause, the same node, re-lived
    g.stimulate("t1", 2.0 * float(g.nodes["t1"].threshold))
    g.step(); g.step()
    t = int(g.timestep)
    assert m.depths(g.nodes, ["seed", "t1"], t) == [0, 1]
    doors = m.doors(g.nodes, ["seed", "t1"], t)
    assert doors[1] != 3, "t1 was brought up by the edge arrival and reads as re-lived"
    # [2026-12-25, fourth outside review finding 1] A's firing is read from the record made when it fired: it carried
    # the edge then, so B reads the edge (before: "mixed", from A's slot as it stood after the second seed)
    assert doors == [-3, 1]
    assert m.ring_stats()[0] == 1 and org.cc_cause_stats(g)["door_seeds_made_a_mark_mixed"] == 1
    # the stimulations themselves are still told apart, each with its own door
    assert [(a[2]) for a in m.arrivals(g.nodes, ["seed"], t, 5)[0]] == [1, 3]


def test_on_the_real_wheel_a_spike_already_sent_keeps_its_cause_when_another_cause_is_seeded_on_its_node(monkeypatch):
    """[2026-12-25] Fourth outside review, finding 1 (law review 11 condition 1): A is stimulated by one cause at the
    edge and fires; before its spike lands on B, ANOTHER cause is seeded on A through another door. B was brought up
    by the first cause's arrival. The wheel before this read A's slot as it stood and gave B the later cause and
    door. A's firing is now read from the record made when it fired."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "act"):
        pytest.skip("this ng_tract wheel infers a mark's door instead of carrying it")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    g.step()
    cur = 2.0 * float(g.nodes["seed"].threshold)
    org.cc_cause_seed(g, ["seed"], [cur], source="turn-1", door="edge", hand="nudge")
    g.stimulate("seed", cur)
    g.step()                                                  # seed fires under turn-1; its spike is on its way to t1
    org.cc_cause_seed(g, ["seed"], [1.0], source="turn-2", door="relived")     # another cause, the same node
    g.stimulate("t1", 2.0 * float(g.nodes["t1"].threshold))
    g.step(); g.step()
    t = int(g.timestep)
    one, two = org._cc_source_id("turn-1"), org._cc_source_id("turn-2")
    assert m.depths(g.nodes, ["seed", "t1"], t) == [0, 1]
    assert m.sources(g.nodes, ["seed", "t1"], t) == [two, one], "t1 was brought up by turn-1's arrival"
    assert m.doors(g.nodes, ["seed", "t1"], t) == [3, 1]
    assert m.door_stats()[4] == 0 and m.ring_stats()[0] == 0  # nothing mixed: two causes, each its own


def test_on_the_real_wheel_an_act_said_late_is_kept_at_the_step_it_happened_and_old_news_is_not_kept(monkeypatch):
    """Findings 2 and 5: an act recorded a few steps after its answer was written is read back at the step of the
    answer; an event said for a step already beyond the keep is not kept, and brings nothing back."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "ring_stats"):
        pytest.skip("this ng_tract wheel does not age its events against the newest step")
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    g.step()
    org.cc_surfacing_present(g, "turn-7")
    step, present = org.cc_act_moment(g)
    g.step(); g.step()
    org.cc_surfacing_present(g, "turn-8")
    assert org.cc_act_said(g, ["t1"], cue_cause=4, written_back=True, at_step=step, present_cause=present) == 1
    assert [a[:3] for a in m.acts(g.nodes, ["t1"], step)[0]] == [(step, 4, org._cc_source_id("turn-7"))]
    assert m.acts(g.nodes, ["t1"], int(g.timestep)) == [[]]
    assert org.cc_act_said(g, ["t2"], cue_cause=4, written_back=True) == 1         # a later act, in order after it
    assert [a[0] for a in m.acts(g.nodes, ["t1", "t2"], int(g.timestep), 5)[0]] == [step]
    held = m.act_stats()[3]
    aged = m.act_stats()[4]
    m.act(g.nodes, ["t1"], int(g.timestep) + 500, 4, None)                     # the mind is far on
    assert tuple(m.act(g.nodes, ["t1"], step, 4, None))[:2] == (1, 0)          # old news said now
    assert m.acts(g.nodes, ["t1"], step) == [[]]                               # is not kept, and brings nothing back
    assert m.act_stats()[3] == 1 and m.act_stats()[4] == aged + held + 1


def test_a_full_event_ring_is_said_in_the_log_not_only_in_a_status(door_mark, monkeypatch, caplog):
    """[2026-12-24 20:12, law review 6] the first event a full ring lets go, and each further hundred, is a WARNING."""
    import logging
    g, m = door_mark
    monkeypatch.setattr(org, "_CC_RING_FULL_SEEN", {})
    dropped = {"n": 0}
    monkeypatch.setattr(m, "ring_stats", lambda: (0, dropped["n"], 0, 65536), raising=False)
    with caplog.at_level(logging.WARNING):
        org.cc_cause_seed(g, ["a"], door="edge", hand="nudge")
        assert "is FULL (" not in caplog.text            # nothing let go: nothing said
        dropped["n"] = 1
        org.cc_cause_seed(g, ["a"], door="edge", hand="nudge")
        dropped["n"] = 50
        org.cc_cause_seed(g, ["a"], door="edge", hand="nudge")
        assert caplog.text.count("is FULL (") == 1
        dropped["n"] = 130
        org.cc_act_said(g, ["a"], written_back=True)
        assert caplog.text.count("is FULL (") == 2
        # [third outside review] another mark's first let-go event is said too, whatever this one has let go

        class _Other:
            def ring_stats(self):
                return (0, 1, 0, 65536)
        org._cc_ring_watch(_Other())
        assert caplog.text.count("is FULL (") == 3
        org._cc_ring_watch(m)                                       # and this mark's count is still its own
        assert caplog.text.count("is FULL (") == 3
        # [law review 11, condition 4] the ACTS' ring overflowing for the first time is said, though the stimulations'
        # ring of the same mark had already let 130 go (one count for both rings kept it silent)
        monkeypatch.setattr(m, "ring_stats", lambda: (0, 130, 1, 65536), raising=False)
        org._cc_ring_watch(m)
        assert caplog.text.count("is FULL (") == 4 and "record of acts is FULL" in caplog.text
        # and what became of a saying is handed to the caller (condition 3)
        why = []
        assert org.cc_act_said(g, ["a"], written_back=True, outcome=why) == 1 and why == ["recorded"]
        assert org.cc_act_said(g, [], written_back=True, outcome=why) == 0 and why == ["recorded", "empty"]


# ---- [2026-12-24 22:20] third outside review of the door and act record ----
def test_on_the_real_wheel_two_acts_recorded_in_the_other_order_are_read_oldest_first(monkeypatch):
    """Two answers written one step apart whose recording threads finish in the other order: the record is in the
    order the acts HAPPENED. On the wheel before this (b0d5a1f) the read came back newest first."""
    import ng_tract
    if not hasattr(ng_tract.EvokedMark, "ring_stats"):
        pytest.skip("this ng_tract wheel has no bounded act record")
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    t = int(g.timestep) + 10
    assert tuple(m.act(g.nodes, ["t1"], t + 1, 2, None))[:2] == (1, 0)     # the later answer's record is made first
    assert tuple(m.act(g.nodes, ["t1"], t, 1, None))[:2] == (1, 0)         # then the earlier answer's
    assert tuple(m.act(g.nodes, ["t1"], t + 1, 3, None))[:2] == (1, 0)
    assert [(a[0], a[1]) for a in m.acts(g.nodes, ["t1"], t + 1, 5)[0]] == [(t, 1), (t + 1, 2), (t + 1, 3)]
    assert m.act_stats()[3] == 3


# ---- [2026-12-24 22:59] Josh: a context composed and not delivered is still something the mind did ----
def test_an_act_composed_and_not_written_back_is_handed_on_as_its_own_kind_when_the_record_keeps_it(door_mark, monkeypatch):
    """The engine hands the native record every act with what the host said of it; a record that keeps returned acts
    only (the stand-in mark here, or an earlier wheel) still gets a count and no event."""
    g, m = door_mark
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    assert org.cc_act_said(g, ["a"], cue_cause=7) == 0 and org._CC_ACTS["composed_not_written_back"] == 1
    assert "acts_said" not in m.__dict__
    kinds = []
    monkeypatch.setattr(m, "act_kinds", lambda: (0, 0, 0, 0), raising=False)
    monkeypatch.setattr(m, "act", lambda nodes, ids, ts, cue=None, present=None, written_back=True: (
        kinds.append((list(ids), cue, written_back)), (len(ids), 0))[1], raising=False)
    assert org.cc_act_said(g, ["a", "b"], cue_cause=7) == 2
    assert org.cc_act_said(g, ["a"], cue_cause=7, written_back=True) == 1
    assert kinds == [(["a", "b"], 7, False), (["a"], 7, True)]
    assert (org._CC_ACTS["recorded_not_written_back"], org._CC_ACTS["recorded"], org._CC_ACTS["composed_not_written_back"]) == (1, 1, 1)


# ---- [2026-12-25 06:11] law review 11 condition 6 (door set, fourth outside review 8): the seed's three duties ----
def test_on_the_real_wheel_a_cell_presented_with_no_charge_given_is_in_the_event_and_keeps_its_own_mark(monkeypatch):
    """A parser nudge stopped at the charge ceiling re-marked the cell under the new cause and entered the whole nudge
    in the regulator's ledger. The arrival is true (the event names the cell); nothing was given (no mark, no entry)."""
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_DOOR_COUNTS", {k: 0 for k in org._CC_DOOR_COUNTS})
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    m = org.cc_cause_mark(g)
    if not hasattr(m, "presented_stats"):
        pytest.skip("this ng_tract wheel's seed takes no presented cells")
    g.step()
    t = int(g.timestep)
    assert org.cc_cause_seed(g, ["t1"], [0.2], source="the-thought", door="thread") == 1
    c1, c2 = org._cc_source_id("the-thought"), org._cc_source_id("turn-8")
    # the edge presents t1 (no charge could be given) and gives t2 its charge
    assert org.cc_cause_seed(g, ["t2"], [0.1], source="turn-8", door="edge", hand="nudge", presented=["t1", "t2", "nobody"]) == 1
    assert m.doors(g.nodes, ["t1", "t2"], t) == [2, 1]                         # t1 keeps the thread's mark
    assert m.sources(g.nodes, ["t1", "t2"], t) == [c1, c2] if hasattr(m, "sources") else True
    assert m.arrivals(g.nodes, ["t1", "t2"], t) == [[(t, c1, 2, 0), (t, c2, 1, 1)], [(t, c2, 1, 1)]]
    assert m.presented_stats() == (1, 0)                                       # t2 was given charge: named once, marked
    # presented only: an event, no mark, and the return says nothing was marked
    assert org.cc_cause_seed(g, [], [], source="turn-9", door="edge", hand="nudge", presented=["t1"]) == 0
    assert m.doors(g.nodes, ["t1"], t) == [2] and m.presented_stats() == (2, 1)
    assert [a[1] for a in m.arrivals(g.nodes, ["t1"], t)[0]] == [c1, c2, org._cc_source_id("turn-9")]
    st = org.cc_cause_stats(g)
    assert (st["door_cells_presented_charge_unmoved"], st["door_seeds_that_gave_no_charge_and_were_presented"],
            st["door_presented_not_recorded_this_wheel"], st["door_seeds_landed_on_nothing"]) == (2, 1, 0, 0)
    # the graph's observer (what the parser calls) passes the list on
    assert g.__dict__["_evoked_seed"]([], [], presented=["t2"]) == 0 and m.presented_stats() == (3, 2)
    # nothing given and nothing presented: no event, as before
    assert org.cc_cause_seed(g, [], [], presented=[]) == 0 and org.cc_cause_seed(g, ["t1"], [0.0]) == 0


def test_a_wheel_whose_seed_takes_no_presented_cells_is_said_in_a_count(monkeypatch):
    calls = []

    class _OldMark:
        def door_stats(self):
            return ((0,) * 4, (0,) * 4, 0, 0, 0, 0)

        def seed(self, nodes, ids, timestep, source=None, door=0, hand=0):
            calls.append(list(ids))
            return len(ids)
    monkeypatch.setattr(org, "_CC_DOOR_COUNTS", {k: 0 for k in org._CC_DOOR_COUNTS})
    monkeypatch.setattr(org, "cc_cause_mark", lambda graph: _OldMark())
    monkeypatch.setattr(org, "_cc_ring_watch", lambda mark: None)
    noted = []
    g = types.SimpleNamespace(nodes=types.SimpleNamespace(cause_note=lambda ids, cur: noted.append(list(ids))), timestep=3)
    assert org.cc_cause_seed(g, ["a"], [0.2], door="edge", hand="nudge", presented=["b", "c"]) == 1
    assert calls == [["a"]] and noted == [["a"]] and org._CC_DOOR_COUNTS["presented_not_recorded_this_wheel"] == 2
    assert org.cc_cause_seed(g, [], [], door="edge", hand="nudge", presented=["b"]) == 0
    assert calls == [["a"]] and noted == [["a"]] and org._CC_DOOR_COUNTS["presented_not_recorded_this_wheel"] == 3


# ---- [2026-12-25 07:44] door set, fifth outside review finding 8: "recorded" only when the event is held ----
def _act_mind(monkeypatch):
    import ng_tract
    if not getattr(ng_tract.EvokedMark, "act_says_kept", False):
        pytest.skip("this ng_tract wheel's act() does not say whether its event is held")
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setattr(org, "_CC_ACTS", {k: 0 for k in org._CC_ACT_SLOTS})
    g = _native_mind()
    assert org.cc_enable_cause(g) is True
    return g, org.cc_cause_mark(g)


def test_an_act_said_for_a_step_the_record_no_longer_keeps_is_not_called_recorded(monkeypatch):
    g, m = _act_mind(monkeypatch)
    g.step()
    old = int(g.timestep)
    m.act(g.nodes, ["t1"], old + 500, 4, None)                  # the record has been told of a far later step
    why = []
    assert org.cc_act_said(g, ["t1"], cue_cause=4, written_back=True, at_step=old, present_cause=None, outcome=why) == 0
    assert why == ["not_held_too_old"]
    st = org.cc_cause_stats(g)
    assert (st["act_said_recorded"], st["act_said_not_held_too_old"]) == (0, 1)
    assert m.acts(g.nodes, ["t1"], old) == [[]]


def test_the_act_goes_to_the_mark_in_force_when_the_lock_is_had_not_the_one_seen_before_the_wait(monkeypatch):
    import threading
    g, m = _act_mind(monkeypatch)
    g.step()
    why, done = [], []
    with g._step_lock:                                          # the writer waits here
        th = threading.Thread(target=lambda: done.append(org.cc_act_said(g, ["t1"], cue_cause=4, written_back=True,
                                                                           lock_wait_s=20.0, outcome=why)))
        th.start()
        import time
        time.sleep(0.3)                                         # it has read the kept mark and is waiting
        monkeypatch.setenv("CC_NG_HOMEO_CAUSE_LOOKBACK", "5")   # a setting changes: the mark is replaced
        m2 = org.cc_cause_mark(g)
        assert m2 is not m
    th.join(20.0)
    assert done == [1] and why == ["recorded"]
    assert (m.act_stats()[0], m2.act_stats()[0], m2.act_stats()[3]) == (0, 1, 1)    # the event is in the mark in force


def test_what_a_mark_held_when_it_was_replaced_is_counted(monkeypatch):
    g, m = _act_mind(monkeypatch)
    g.step()
    assert org.cc_act_said(g, ["t1"], cue_cause=4, written_back=True) == 1
    assert "act_events_lost_when_the_mark_was_replaced" not in org.cc_cause_stats(g)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_LOOKBACK", "5")
    assert org.cc_cause_mark(g) is not m
    st = org.cc_cause_stats(g)
    assert (st["act_events_lost_when_the_mark_was_replaced"], st["times_the_mark_was_replaced_with_events_held"]) == (1, 1)
    assert st["act_events_held"] == 0


def test_the_status_says_the_cause_travels_with_the_spike(monkeypatch):
    g, m = _act_mind(monkeypatch)
    if not hasattr(m, "link_stats"):
        pytest.skip("this ng_tract wheel reconstructs what a spike carried")
    g.step()
    st = org.cc_cause_stats(g)
    assert st["cause_travels_with_the_spike"] is True
    assert (st["cause_readings_over_several_steps"], st["cause_steps_read_late"], st["cause_currents_dropped_undelivered"]) == (0, 0, 0)
