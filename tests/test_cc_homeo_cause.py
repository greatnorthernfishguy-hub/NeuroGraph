"""Regulation follows cause (TRIAL, CC_NG_HOMEO_CAUSE): the engine side.

# ---- Changelog ----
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
    monkeypatch.setattr(org, "_CC_CAUSE_WARNED", [False, False, False, False])


def test_off_by_default_nothing_is_called(fake_mark):
    assert org.cc_cause_params() == {"on": False, "depth": 2, "window": 20, "reset": False, "groups": False}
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
                        lambda graph, ids, currents=None: (order.append(("seed", list(ids))), amounts.extend(currents or [])) and 0)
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
