"""Sleep replay, stage A (TRIAL, CC_NG_SLEEP_REPLAY): the engine side.

# ---- Changelog ----
# [2026-12-21 11:06] DudeMan CC (Claude Fable 5.2, laptop; SQ11; outside review of the log-only lines): a night that fails part way
#       still reports its work; a commit that cannot count reads None.
# [2026-12-19 20:20] the replay tag has NO ceiling (ng-tract-rs 61977e0; the approached ceiling of 0c2d45b's wheel was
#       rejected in outside review): expected tags are plain sums again; a turn the store does not hold is not noted.
# [2026-12-05] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: off by default; it does not run without the cause mark or without the store's chooser; an episode is driven
#       forward (turn, phrases, concepts), spaced, with a commit scoped to it after each pass, sized by surprise; a turn
#       arriving stops it between passes; the floor is held while it runs and released after, also on an error; the
#       Tonic's drive gives way to another thread's replay and to nothing else.
# Why:  docs superpowers/specs/2026-11-29-sleep-replay-design.md s7 (Josh 2026-12-05: "yes to build the replay half").
# [2026-12-06] review fixes (Grok 4.7): the commit is the links-only sweep (no hyperedge thresholds), with a fallback; the
#       floor is renewed before every drive.
# How:  fakes for the graph and the drive where the sequencing is tested; the real tonic_unified_drive for giving way.
# -------------------
"""
import threading
import time
import types

import pytest

import cc_ng_organism as org
import tonic_thread


class _Node:
    def __init__(self, concept=None, also=()):
        self.threshold, self.voltage, self.intrinsic_excitability = 1.0, 0.2, 2.0
        self.metadata = {"_cc_concept_id": concept, "_cc_concept_also": list(also)} if concept else {}


class _Nodes(dict):
    def __init__(self, cands):
        super().__init__()
        self.cands = cands
        self.asked = []

    def replay_candidates(self, since, k, stir):
        self.asked.append((since, k, stir))
        return self.cands[:k]


class _G:
    def __init__(self, cands):
        self.nodes = _Nodes(cands)
        for i, c in (("t1", None), ("t1::tree::a", "c1"), ("t1::tree::b", "c2"), ("t2", None), ("t2::tree::x", "c1"),
                     ("c1", None), ("c2", None)):
            self.nodes[i] = _Node(c)
        self._step_lock = threading.RLock()
        self.timestep = 100
        self.rewards = []
        self.he_rewards = []
        self.config = {"learning_rate": 0.03}
        self.synapses = types.SimpleNamespace(apply_eligibility_reward=self._links_only)

    def _links_only(self, strength, lr, scope, **kw):
        assert lr == 0.03 and self._step_lock._is_owned()
        self.rewards.append((round(strength, 6), frozenset(scope)))

    def inject_reward(self, strength, scope=None):          # the whole reward, hyperedge thresholds included
        self.he_rewards.append((round(strength, 6), frozenset(scope)))


CANDS = [("t1", ["t1::tree::a", "t1::tree::b"], 0, 90, 0.0, 0.8), ("t2", ["t2::tree::x"], 1, 10, 0.3, 0.2)]


@pytest.fixture
def rig(monkeypatch):
    for k in ("CC_NG_SLEEP_REPLAY", "CC_NG_SLEEP_REPLAY_EPISODES", "CC_NG_SLEEP_REPLAY_PASSES", "CC_NG_SLEEP_REPLAY_GAP",
              "CC_NG_SLEEP_REPLAY_GAIN", "CC_NG_SLEEP_REPLAY_STRENGTH", "CC_NG_SLEEP_REPLAY_MAX_SECS",
              "CC_NG_NODE_HOMEO_INPUT_RATE_MIN", "CC_NG_SLEEP_REPLAY_TAG", "CC_NG_SLEEP_REPLAY_TAG_SPEND",
              "CC_NG_SLEEP_REPLAY_TAG_FADE", "CC_NG_SLEEP_REPLAY_TAG_REVISIT"):
        monkeypatch.delenv(k, raising=False)
    drives = []

    def drive(graph, ids, currents, steps, stats):
        drives.append((list(ids), [round(c, 6) for c in currents], graph.__dict__.get("_cc_replay_floor") is not None))
        graph.timestep += steps
    monkeypatch.setattr(tonic_thread, "tonic_unified_drive", drive)
    monkeypatch.setattr(org, "cc_cause_mark", lambda g, params=None: object())
    return drives


def test_off_by_default_and_the_settings(rig):
    assert org.cc_replay_params() == {"on": False, "episodes": 20, "passes": 4, "gap": 2, "gain": 1.0, "strength": 1.1,
                                      "stir": 0.0005, "max_secs": 900.0,
                                      "tag": False, "tag_spend": 0.3, "tag_fade": 0.7, "tag_revisit": 0.25}   # 12-06
    g = _G(CANDS)
    assert org.cc_sleep_replay(g, 50)["stopped"] == "off" and rig == [] and g.nodes.asked == []


def test_it_does_not_run_without_the_cause_mark_or_the_chooser(rig, monkeypatch):
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    g = _G(CANDS)
    monkeypatch.setattr(org, "cc_cause_mark", lambda g_, params=None: None)
    assert org.cc_sleep_replay(g, 50)["stopped"] == "regulation follows cause is off" and rig == []
    monkeypatch.setattr(org, "cc_cause_mark", lambda g_, params=None: object())
    g.nodes = {}
    assert org.cc_sleep_replay(g, 50)["stopped"] == "the node store has no replay_candidates" and rig == []
    g = _G([])
    assert org.cc_sleep_replay(g, 50)["stopped"] == "nothing to replay" and g.rewards == []


def test_an_episode_runs_forward_spaced_and_is_committed_after_each_pass(rig, monkeypatch):
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "2")
    monkeypatch.setenv("CC_NG_NODE_HOMEO_INPUT_RATE_MIN", "0.00005")
    g = _G(CANDS)
    res = org.cc_sleep_replay(g, 50)
    assert g.nodes.asked == [(50, 20, 0.00005)]
    one = [(["t1"], [0.44], True), (["t1::tree::a", "t1::tree::b"], [0.44, 0.44], True), (["c1", "c2"], [0.44, 0.44], True),
           ([], [], True), ([], [], True)]                       # 1.1 x (1.0 - 0.2) / 2.0, then two empty steps
    assert rig[:10] == one + one
    assert [d[0] for d in rig[10:15]] == [["t2"], ["t2::tree::x"], ["c1"], [], []]
    s1 = frozenset({"t1", "t1::tree::a", "t1::tree::b", "c1", "c2"})
    s2 = frozenset({"t2", "t2::tree::x", "c1"})
    assert g.rewards == [(1.0, s1), (1.0, s1), (0.625, s2), (0.625, s2)]     # 0.5 + 0.5 x 0.2 / 0.8
    assert g.he_rewards == []                                    # the commit is on links only (review 2026-12-06)
    assert res["ran"] and res["episodes"] == 2 and res["passes"] == 4 and res["today"] == 1 and res["stirred"] == 1
    assert res["steps"] == 20 and res["stimulated"] == 2 * 5 + 2 * 3 and res["stopped"] is None
    assert "_cc_replay_floor" not in g.__dict__                 # the floor is given back


def test_a_turn_arriving_stops_it_between_passes(rig, monkeypatch):
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    g = _G(CANDS)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 2
    res = org.cc_sleep_replay(g, 50, should_stop=stop)
    assert res["stopped"] == "a turn arrived" and res["passes"] == 2 and res["episodes"] == 1 and len(g.rewards) == 2
    assert "_cc_replay_floor" not in g.__dict__


def test_an_error_never_reaches_the_sleep_and_the_floor_is_given_back(rig, monkeypatch):
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    g = _G(CANDS)

    def boom(strength, lr, scope, **kw):
        raise RuntimeError("x")
    g.synapses.apply_eligibility_reward = boom
    res = org.cc_sleep_replay(g, 50)
    assert res["stopped"].startswith("error") and "_cc_replay_floor" not in g.__dict__


def test_a_store_without_the_native_sweep_falls_back_to_the_whole_reward(rig, monkeypatch):
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "1")
    g = _G(CANDS[:1])
    g.synapses = types.SimpleNamespace()
    assert org.cc_sleep_replay(g, 50)["stopped"] is None and len(g.he_rewards) == 1 and g.rewards == []


def test_the_floor_is_renewed_before_every_drive(rig, monkeypatch):
    """Review (2026-12-06): one slow step must not outlive the floor."""
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "1")
    g = _G(CANDS[:1])
    seen = []

    def drive(graph, ids, currents, steps, stats):
        seen.append(graph.__dict__["_cc_replay_floor"][0] - time.monotonic())
        graph.__dict__["_cc_replay_floor"] = (0.0, -1)          # as if the step took longer than the deadline
        graph.timestep += steps
    monkeypatch.setattr(tonic_thread, "tonic_unified_drive", drive)
    org.cc_sleep_replay(g, 50)
    assert len(seen) == 5 and all(left > 100.0 for left in seen)


def test_the_tonic_drive_gives_way_to_another_threads_replay_only():
    class G:
        def __init__(self):
            self._step_lock = threading.RLock()
            self.config = {}
            self.timestep = 0
            self.stim = []

        def stimulate(self, nid, cur):
            self.stim.append(nid)

        def step(self, **kw):
            self.timestep += 1
            return types.SimpleNamespace(fired_node_ids=[], synapses_sprouted=0, synapses_pruned=0)
    g = G()
    stats = {}
    g.__dict__["_cc_replay_floor"] = (time.monotonic() + 60.0, -1)             # held by some other thread
    r = tonic_thread.tonic_unified_drive(g, ["a"], [1.0], 1, stats)
    assert r.steps_run == 0 and g.stim == [] and g.timestep == 0 and stats == {"gave_way": 1}
    g.__dict__["_cc_replay_floor"] = (time.monotonic() - 1.0, -1)              # a floor that ran out silences nothing
    try:
        tonic_thread.tonic_unified_drive(g, ["a"], [1.0], 1, {})
    except Exception:
        pass                                                                    # the stand-in graph is not a full engine
    assert g.stim == ["a"]
    g.stim.clear()
    g.__dict__["_cc_replay_floor"] = (time.monotonic() + 60.0, threading.get_ident())   # the replay itself drives
    try:
        tonic_thread.tonic_unified_drive(g, ["b"], [1.0], 1, {})
    except Exception:
        pass
    assert g.stim == ["b"]


def test_end_to_end_on_the_real_stores(monkeypatch):
    """The built replay on a real native graph: the chooser finds the turn, the drives step the engine, replay counts
    as caused input, the commit moves the episode's links, and the floor is given back."""
    import ng_tract
    from neuro_foundation import Graph
    if not (hasattr(ng_tract.NodeStore, "replay_candidates") and hasattr(ng_tract.SynapseStore, "set_cause_mark")):
        pytest.skip("ng_tract without the replay chooser")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HOMEO_TIME", "CC_NG_SLEEP_REPLAY_EPISODES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "3")
    g = Graph(config={"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
                      "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True},
              native_node_store=True)
    if not (getattr(g, "_native_nodes", False) and g._prop_native()):
        pytest.skip("this build does not run the native step")
    turn, a, b, c = "cc:conv::t1", "cc:conv::t1::tree::alpha", "cc:conv::t1::tree::beta", "cc:concept::x"
    g.create_node(node_id=turn)
    for ph in (a, b):
        g.create_node(node_id=ph, metadata={"_cc_concept_id": c})
    g.create_node(node_id=c)
    g.create_node(node_id="cc:conv::other")                       # a turn with no phrases is not an episode
    links = {}
    for pre, post, w in ((turn, a, 0.2), (turn, b, 0.2), (a, c, 0.2), (b, c, 0.2), (c, a, 0.15)):
        links[(pre, post)] = g.create_synapse(pre, post, weight=w, delay=1)
    assert org.cc_enable_cause(g) is True
    g.step(); g.step()                                            # the sensor's first observations
    got = list(g.nodes.replay_candidates(-1, 20, 0.0))
    assert [x[0] for x in got] == [turn] and list(got[0][1]) == [a, b]
    before = {k: float(g.synapses.get_weight(getattr(v, "synapse_id", v))) for k, v in links.items()}
    ts0 = g.timestep
    res = org.cc_sleep_replay(g, -1)
    assert res["stopped"] is None and res["ran"] and res["episodes"] == 1 and res["passes"] == 3, res
    assert res["steps"] == g.timestep - ts0 == 3 * (3 + 2) and res["stimulated"] == 3 * 4
    assert "_cc_replay_floor" not in g.__dict__
    ema = dict(zip(list(g.nodes.keys()), g.nodes.s2_state()[3]))
    assert ema[turn] > 0 and ema[a] > 0 and ema[c] > 0 and ema["cc:conv::other"] == 0.0      # replay is caused input
    after = {k: float(g.synapses.get_weight(getattr(v, "synapse_id", v))) for k, v in links.items()}
    assert after[(turn, a)] > before[(turn, a)] and after[(a, c)] > before[(a, c)], (before, after)   # forward links earned weight



# ---- [2026-12-06] the replay tag (CC_NG_SLEEP_REPLAY_TAG) ----
def _tag_graph(monkeypatch):
    import ng_tract
    from neuro_foundation import Graph
    if not (hasattr(ng_tract.NodeStore, "replay_by_tag") and hasattr(ng_tract.SynapseStore, "set_cause_mark")):
        pytest.skip("ng_tract without the replay tag")
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HOMEO_TIME", "CC_NG_SLEEP_REPLAY_EPISODES",
              "CC_NG_SLEEP_REPLAY_TAG_SPEND", "CC_NG_SLEEP_REPLAY_TAG_FADE", "CC_NG_SLEEP_REPLAY_TAG_REVISIT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "1")
    g = Graph(config={"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
                      "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True},
              native_node_store=True)
    if not (getattr(g, "_native_nodes", False) and g._prop_native()):
        pytest.skip("this build does not run the native step")
    c = "cc:concept::x"
    g.create_node(node_id=c)
    for t, phs in (("cc:conv::t1", ("a", "b", "c")), ("cc:conv::t2", ("d",)), ("cc:conv::t3", ("e",))):
        g.create_node(node_id=t)
        for ph in phs:
            pid = t + "::tree::" + ph
            g.create_node(node_id=pid, metadata={"_cc_concept_id": c} if t != "cc:conv::t3" else {})
            g.create_synapse(t, pid, weight=0.2, delay=1)
            if t != "cc:conv::t3":
                g.create_synapse(pid, c, weight=0.2, delay=1)
                g.create_synapse(c, pid, weight=0.15, delay=1)
    assert org.cc_enable_cause(g) is True
    g.step(); g.step()
    return g, c


def test_the_tag_switch_off_is_the_12_05_chooser_and_nothing_is_tagged(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.delenv("CC_NG_SLEEP_REPLAY_TAG", raising=False)
    assert org.cc_replay_tag_on(g) is False
    org._cc_replay_tag_revisit(g, c)
    assert "_cc_tag_revisits" not in g.__dict__                 # nothing is even queued
    assert org.cc_replay_tag_note(g, "cc:conv::t1") is False and org.cc_replay_tag_settle(g) == 0
    assert g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2"]) == [0.0, 0.0]
    asked = []
    real = g.nodes.replay_candidates
    monkeypatch.setattr(org, "cc_replay_tag_settle", lambda graph: asked.append("settle") or 0)
    res = org.cc_sleep_replay(g, -1)
    assert res["ran"] and res["episodes"] >= 1 and "tags_left" not in res and asked == []   # the 12-05 chooser ran
    assert list(real(-1, 20, 0.0))


def test_a_turn_is_tagged_by_its_surprise_after_its_deposit(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    assert isinstance(org.cc_prediction_misses(g), int)         # the engine's own counter is there
    monkeypatch.setattr(org, "cc_prediction_misses", lambda graph: graph.__dict__.get("_misses", 0))
    assert org.cc_replay_tag_note(g, "cc:conv::t1") is True
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [0.1]     # taggable from the deposit on
    g.step(); g.step()
    g.__dict__["_misses"] = 4                                   # 2 a step: the first turn has no average yet -> 0.5
    assert org.cc_replay_tag_note(g, "cc:conv::t2") is True     # settles t1, notes t2
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [pytest.approx(0.5)]
    g.step(); g.step()
    g.__dict__["_misses"] = 16                                  # 6 a step against the usual 2 -> 0.75
    assert org.cc_replay_tag_note(g, "cc:conv::t3") is True
    assert g.nodes.replay_tag_get(["cc:conv::t2"]) == [pytest.approx(0.75)]
    assert org.cc_replay_tag_settle(g) == 1                     # no step behind t3 yet: the neutral 0.5
    assert g.nodes.replay_tag_get(["cc:conv::t3"]) == [pytest.approx(0.5)]
    assert org.cc_replay_tag_settle(g) == 0                     # settled once, not twice


def test_a_turn_the_store_does_not_hold_is_not_reported_as_noted(monkeypatch):
    # [2026-12-19 outside review] the note said True and queued a settlement for a node that is not there
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    assert org.cc_replay_tag_note(g, "cc:conv::nobody") is False
    assert not g.__dict__.get("_cc_tag_pending")


def test_a_note_from_before_a_restore_is_dropped_and_the_turn_keeps_its_first_tag(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setattr(org, "cc_prediction_misses", lambda graph: graph.__dict__.get("_misses", 50))
    assert org.cc_replay_tag_note(g, "cc:conv::t1") is True
    g.__dict__["_misses"] = 10                                  # the mind's counter is now behind the note
    assert org.cc_replay_tag_settle(g) == 0
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [0.1] and g.__dict__["_cc_tag_pending"] == []


def test_a_revisit_waits_for_the_deposit_is_shared_and_leaves_the_turns_own_phrases_out(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG_REVISIT", "0.4")
    monkeypatch.setattr(org, "cc_prediction_misses", lambda graph: 0)
    org._cc_replay_tag_revisit(g, c)
    assert g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2"]) == [0.0, 0.0]     # queued, nothing raised yet
    org.cc_replay_tag_drop(g)                                                        # the deposit was rolled back
    assert org.cc_replay_tag_note(g, "cc:conv::t3") is True
    assert g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2"]) == [0.0, 0.0]
    org._cc_replay_tag_revisit(g, c)                                                 # t2's own deposit brings c up
    assert org.cc_replay_tag_note(g, "cc:conv::t2") is True
    t1, t2 = g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2"])
    assert t1 == pytest.approx(0.4)             # all of it to the OTHER turn under the concept (3 of 3 phrases)
    assert t2 == pytest.approx(0.1)             # the depositing turn gets its first tag only, no revisit of itself


def test_a_concept_already_at_threshold_still_counts_as_a_revisit(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    g.nodes[c].voltage = float(g.nodes[c].threshold) + 1.0
    org._cc_concept_reactivate(g, c, {"reactivate": 1.1}, [])
    assert g.__dict__.get("_cc_tag_revisits") == [c]


def test_replay_takes_the_largest_tags_and_spends_them_and_the_sleep_fades_every_tag(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "2")
    g.nodes.replay_tag_add(["cc:conv::t1", "cc:conv::t2", "cc:conv::t3"], [0.2, 0.9, 0.6])
    res = org.cc_sleep_replay(g, -1)
    assert res["stopped"] is None and res["episodes"] == 2 and "tags_left" not in res, res
    assert [t[0] for t in res["turns"]] == [0.9, 0.6] and all(t[2] >= 1 for t in res["turns"])    # tag, pay, passes
    assert res["turns"][0][1] == pytest.approx(1.0) and res["turns"][1][1] == pytest.approx(0.5 + 0.5 * 0.6 / 0.9, abs=1e-3)
    t1, t2, t3 = g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2", "cc:conv::t3"])
    assert (t1, t2, t3) == (pytest.approx(0.2), pytest.approx(0.9 * 0.3), pytest.approx(0.6 * 0.3))   # spent, not faded
    assert org.cc_replay_tag_fade(g) == 3                                                  # the sleep's own fade
    t1, t2, t3 = g.nodes.replay_tag_get(["cc:conv::t1", "cc:conv::t2", "cc:conv::t3"])
    assert t2 == pytest.approx(0.9 * 0.3 * 0.7) and t3 == pytest.approx(0.6 * 0.3 * 0.7)    # replayed: spent, then faded
    assert t1 == pytest.approx(0.2 * 0.7)                                                  # not replayed: faded only
    assert [x[0] for x in g.nodes.replay_by_tag(1)] == ["cc:conv::t2"]
    res = org.cc_sleep_replay(g, -1, should_stop=lambda: True)                             # a night cut short ...
    assert res["stopped"] == "a turn arrived"
    assert org.cc_replay_tag_fade(g) == 3                                                  # ... still fades at its sleep
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [pytest.approx(0.2 * 0.7 * 0.7)]
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "0")
    assert org.cc_replay_tag_fade(g) is None                                               # tag off: nothing fades
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [pytest.approx(0.2 * 0.7 * 0.7)]


def test_the_sleeps_fade_settles_waiting_turns_first(monkeypatch):
    # [2026-12-19 outside reviews] a forced sleep runs no replay, so nothing had settled the day's last turns; and
    # the settling and the fade are one hold of the step lock
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setattr(org, "cc_prediction_misses", lambda graph: 0)
    assert org.cc_replay_tag_note(g, "cc:conv::t1") is True     # a real waiting turn: 0.1 until it is settled
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [0.1] and g.__dict__["_cc_tag_pending"]
    held, real_settle, real_fade = [], org.cc_replay_tag_settle, g.nodes.replay_tag_fade

    class Nodes:
        def __getattr__(self, name):
            return getattr(real_nodes, name)

        def replay_tag_fade(self, keep, *a):
            held.append(("fade", g._step_lock._is_owned()))
            return real_fade(keep, *a)
    real_nodes = g.nodes
    monkeypatch.setattr(org, "cc_replay_tag_settle",
                        lambda graph: (held.append(("settle", graph._step_lock._is_owned())), real_settle(graph))[1])
    g.nodes = Nodes()
    try:
        assert org.cc_replay_tag_fade(g) == 1
    finally:
        g.nodes = real_nodes
    assert held == [("settle", True), ("fade", True)]           # in that order, under one hold
    assert not g.__dict__["_cc_tag_pending"]
    assert g.nodes.replay_tag_get(["cc:conv::t1"]) == [pytest.approx(0.5 * 0.7)]    # settled to 0.5, THEN faded


# ---- [2026-12-20] replay says what it did (outside look, order of work 1: trustworthy observation) ----

def test_replay_reports_the_turns_what_fired_and_what_the_commits_changed(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "2")
    g.nodes.replay_tag_add(["cc:conv::t1", "cc:conv::t2", "cc:conv::t3"], [0.2, 0.9, 0.6])
    res = org.cc_sleep_replay(g, -1)
    rows = res["turns"]
    assert [t[3] for t in rows] == ["cc:conv::t2", "cc:conv::t3"]          # WHICH turns, in the night's order
    assert all(t[4] is True for t in rows) and res["today"] == 2 and res["stirred"] == 0   # created after step -1
    assert res["stimulated"] == sum(t[5] for t in rows) > 0
    assert res["fired"] == sum(t[6] for t in rows)
    assert res["committed"] == sum(t[7] for t in rows)
    assert 0 < res["fired"] <= res["stimulated"] and res["fired_all"] >= res["fired"]      # a real drive fires them
    assert res["missing"] == 0


def test_with_the_tag_a_turn_older_than_the_last_replay_is_not_counted_as_todays(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "2")
    g.nodes.replay_tag_add(["cc:conv::t2", "cc:conv::t3"], [0.9, 0.6])
    res = org.cc_sleep_replay(g, int(g.timestep) + 5)          # the last replay was AFTER every turn was created
    assert res["episodes"] == 2 and res["today"] == 0 and res["stirred"] == 2
    assert all(t[4] is False for t in res["turns"])


def test_the_drive_counts_an_id_with_no_node_and_what_fired(rig, monkeypatch):
    g = _G([])
    fired = types.SimpleNamespace(fired_entries=[types.SimpleNamespace(node_id="t1"),
                                                 types.SimpleNamespace(node_id="elsewhere")])

    def drive(graph, ids, currents, steps, stats):
        return fired
    seen = {}
    n = org._cc_replay_drive(g, ["t1", "t1::tree::a", "gone"], 1.1, drive, source="t1", seen=seen)
    assert n == 2 and seen == {"fired": 1, "fired_all": 2, "missing": 1, "no_need": 0}
    g.nodes["t1"].voltage = g.nodes["t1"].threshold             # already there: stimulated with no current
    org._cc_replay_drive(g, ["t1"], 1.1, drive, seen=seen)
    assert seen["no_need"] == 1 and seen["fired"] == 2
    assert org._cc_replay_drive(g, ["t1"], 1.1, lambda *a: None) == 1      # no `seen`, a drive returning nothing: as before


def test_the_commit_returns_how_many_links_it_changed(rig):
    g = _G([])
    g.synapses = types.SimpleNamespace(apply_eligibility_reward=lambda s, lr, scope, **kw: 7)
    assert org._cc_replay_commit(g, 1.0, {"t1"}) == 7
    g.synapses = types.SimpleNamespace()
    assert org._cc_replay_commit(g, 1.0, {"t1"}) is None and g.he_rewards       # the fallback does not count


# ---- [2026-12-21] outside review of the report: partial work is reported, an uncounted commit is unknown ----

def test_a_night_that_fails_part_way_still_reports_what_it_did(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "1")     # ONE turn, failing in its FIRST commit: without the
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])             # fix every total below is 0
    ts0 = int(g.timestep)

    def first_commit_fails(graph, reward, scope):
        raise RuntimeError("commit failed")
    monkeypatch.setattr(org, "_cc_replay_commit", first_commit_fails)
    res = org.cc_sleep_replay(g, -1)
    assert str(res["stopped"]).startswith("error")
    assert res["passes"] == 0                                   # no whole pass was done
    assert res["stimulated"] > 0 and res["fired"] > 0           # but its drives were, and are in the totals
    assert int(g.timestep) > ts0 and res["steps"] == int(g.timestep) - ts0     # and the steps it advanced


def test_a_commit_that_cannot_count_makes_the_total_unknown_not_zero(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "1")
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])
    monkeypatch.setattr(org, "_cc_replay_commit", lambda graph, reward, scope: None)   # the fallback path's answer
    res = org.cc_sleep_replay(g, -1)
    assert res["episodes"] == 1 and res["committed"] is None and res["turns"][0][7] is None


def test_a_turn_that_fails_after_a_whole_pass_is_counted_and_listed_and_the_report_says_incomplete(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_PASSES", "3")       # the fixture replays one pass; this needs a second
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])
    real, n = org._cc_replay_commit, {"i": 0}

    def second_commit_fails(graph, reward, scope):
        n["i"] += 1
        if n["i"] == 2:
            raise RuntimeError("commit failed")
        return real(graph, reward, scope)
    monkeypatch.setattr(org, "_cc_replay_commit", second_commit_fails)
    res = org.cc_sleep_replay(g, -1)
    assert res["incomplete"] is True and str(res["stopped"]).startswith("error")
    assert res["passes"] == 1 and res["episodes"] == 1 and res["today"] + res["stirred"] == 1
    assert len(res["turns"]) == 1 and res["turns"][0][2] == 1 and res["turns"][0][3] == "cc:conv::t2"
    assert res["turns"][0][5] == res["stimulated"] > 0


def test_a_whole_night_is_not_marked_incomplete(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])
    res = org.cc_sleep_replay(g, -1)
    assert res["ran"] and "incomplete" not in res and len(res["turns"]) == res["episodes"]


def test_a_drive_that_raises_leaves_a_report_marked_incomplete(monkeypatch):
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "1")
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])

    def drive_raises(*a, **k):
        raise RuntimeError("drive failed")
    monkeypatch.setattr(org, "_cc_replay_drive", drive_raises)
    res = org.cc_sleep_replay(g, -1)
    assert res["incomplete"] is True and res["turns"][0][2] == 0      # the turn is listed, with no whole pass


def test_a_failure_in_the_turns_report_ends_the_replay_before_its_tag_is_spent_as_it_always_did(monkeypatch):
    """[2026-12-21 fourth outside check] the report lines must not swallow their own failure: that would let the
    night go on (spend the tag, replay the next turn) where it used to stop."""
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "2")
    g.nodes.replay_tag_add(["cc:conv::t2", "cc:conv::t3"], [0.9, 0.6])
    spent, commits = [], []
    real_spend, real_commit = g.nodes.replay_tag_spend, org._cc_replay_commit
    monkeypatch.setattr(org, "_cc_replay_commit", lambda *a: (commits.append(1), real_commit(*a))[1])

    once = {"n": 0}

    def round_fails_once(*a):                           # the REAL report lines run; their first rounding fails
        once["n"] += 1
        if once["n"] == 1:
            raise MemoryError("no room for the row")
        return round(*a)
    monkeypatch.setattr(org, "round", round_fails_once, raising=False)
    try:
        g.nodes.replay_tag_spend = lambda ids, f: (spent.append(list(ids)), real_spend(ids, f))[1]
    except (AttributeError, TypeError):
        spent = None                                    # a native store that takes no attribute: commits still tell
    res = org.cc_sleep_replay(g, -1)
    assert str(res["stopped"]).startswith("error") and res["incomplete"] is True
    assert len(commits) == 1                            # the second turn was never replayed
    assert spent in (None, [])                          # and no tag was spent


def test_a_failure_reading_the_final_step_count_is_still_an_error_stop(monkeypatch):
    """[2026-12-21 fifth outside check] the last read of the step count ends the replay as an error, as it always did:
    the caller decides what to persist from `stopped`."""
    g, c = _tag_graph(monkeypatch)
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_TAG", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_EPISODES", "1")
    monkeypatch.setenv("CC_NG_SLEEP_REPLAY_GAP", "0")
    g.nodes.replay_tag_add(["cc:conv::t2"], [0.9])
    armed = {"on": False, "fired": 0}
    real_spend = g.nodes.replay_tag_spend

    class _G(type(g)):                                  # the step count becomes a property that can fail once
        def _get(self):
            if armed["on"] and not armed["fired"]:
                armed["fired"] = 1
                raise MemoryError("final tally")
            return self.__dict__["timestep"]

        def _set(self, v):
            self.__dict__["timestep"] = v
        timestep = property(_get, _set)
    g.__class__ = _G
    real_commit = org._cc_replay_commit

    def commit_then_arm(*a):                            # after the last commit nothing steps again (gap 0, one pass)
        k = real_commit(*a)
        armed["on"] = True
        return k
    monkeypatch.setattr(org, "_cc_replay_commit", commit_then_arm)
    res = org.cc_sleep_replay(g, -1)
    assert armed["fired"] == 1
    assert res["stopped"] == "error: MemoryError('final tally')" and res["incomplete"] is True
