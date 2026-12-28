# ---- Changelog ----
# [2026-12-27] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 26) -- CREATE: the laptop mind's own experience
#   (the gateway tract, drained by the daemon's autosave loop) is taken in with NO settling of the corpus callosum after it.
# What: the REAL daemon loop (loaded by path) and the REAL drain on a REAL mind with its cause mark. (a) After a drain the step
#   clock has not moved, everything waiting was taken, and nothing holds back the next batch. (b) A mark laid just before a drain
#   is alive after it, and a surfacing right after a drain has its queue items. (c) The callosum is untouched: a merge from the
#   other mind settles as before, by the two settings, and its guard holds the clock for a node that is not bound.
# Why: docs 9703a6b4b (2026-09-30, "D24") put the callosum's pacing (25 nodes, 250 idle steps) on this drain. A mark lives 20
#   steps and the queue fades in about 22: after every batch nothing was marked and the queue was empty. Josh, 12-27: "The
#   callosum path has never been for the experience ... This is a restore (with the updated work), and not a fresh build."
# How: both settings are SET here as on the live line: this road does not read them. Only the embedder and the dual pass are
#   stand-ins (each turn makes N bound nodes). The daemon: Z12_D24_DAEMON_UNDER_TEST, else ~/docs/scripts/cc-ng-daemon.py.
# Seen failing on the parent (engine 5effc92, daemon a96fe0230): (a) and (b); (c) passes before and after.
# -------------------
import importlib.util
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

_TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_TREE))
sys.path.insert(0, str(_TREE / "tests"))

import cc_ng_organism as org  # noqa: E402
import ng_embed  # noqa: E402
import ng_tract  # noqa: E402
import test_cc_merge_whole_graph_guard as M  # noqa: E402  (the merge's own two-mind rig)
from test_surfacing_reads_without_the_step_lock import _mind, _stir  # noqa: E402  (a mind with its cause mark and queue)

DAEMON = Path(os.environ.get("Z12_D24_DAEMON_UNDER_TEST") or os.path.expanduser("~/docs/scripts/cc-ng-daemon.py")).resolve()
_N = [0]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    tract = tmp_path / "turns.tract"
    for k in [k for k in os.environ if k.startswith("CC_NG_DRAIN_") or k == "CC_NG_IN_TRANSIT_IDS_PATH"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_BATCH_SIZE", "25")               # the callosum's settings, as on the live line
    monkeypatch.setenv("CC_NG_IDLE_STEPS", "250")
    monkeypatch.setenv("CC_NG_COMPUTE_OUTSIDE_LOCK", "0")
    monkeypatch.setenv("CC_GATEWAY_TRACT_PATH", str(tract))
    monkeypatch.setenv("CC_GATEWAY_CONDUIT_PATH", str(tmp_path / "conduit"))
    g, mark, mon = _mind(monkeypatch, links=[(1, 2, 3.0), (59, 0, 0.01)] + [(k, k + 1, 0.01) for k in range(3, 59)])   # every cell bound
    monkeypatch.setattr(ng_embed, "embed", lambda t: t)
    monkeypatch.setattr(org, "trickle_gateway_conduit", lambda *a, **k: None)
    for name in ("cc_update_probation", "surface_wants", "generate_emergent_want", "persist_cc_commons"):
        monkeypatch.setattr(org, name, lambda *a, **k: None)
    seen = []

    def turn(graph, vdb, text, emb, state, **kw):
        label, n = str(text).split("|")
        seen.append(label)
        ids = ["cc:conv::%s::%d" % (label, i) for i in range(int(n))]
        for nid in ids:
            graph.create_node(node_id=nid, metadata={})
        for nid in ids[1:]:
            graph.create_synapse(ids[0], nid, weight=0.2)
        return True
    monkeypatch.setattr(org, "run_conversational_dual_pass", turn)
    _N[0] += 1
    spec = importlib.util.spec_from_file_location("experience_drain_daemon_%d" % _N[0], str(DAEMON))
    d = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = d
    spec.loader.exec_module(d)
    assert _TREE in Path(sys.modules["cc_ng_organism"].__file__).resolve().parents
    if getattr(g, "_concurrent_lock", None) is None:
        g._concurrent_lock = threading.RLock()
    state = d.DaemonState()
    state.running, state.ng = True, types.SimpleNamespace(graph=g, vector_db=None)
    d.STATE = state
    monkeypatch.setattr(d, "_guarded_save", lambda *a, **k: True)
    left = [0]

    def sleep(_):
        left[0] -= 1
        if left[0] < 0:
            d.STATE.running = False
    monkeypatch.setattr(d, "time", types.SimpleNamespace(sleep=sleep, time=time.time, monotonic=time.monotonic))

    def write(*turns):
        for label, n in turns:
            ng_tract.deposit_experience(raw=("%s|%d" % (label, n)).encode(), source="cc_gateway", tract_paths=[str(tract)])

    def pulses(n):
        left[0], d.STATE.running = n, True
        d._autosave_loop()
    return types.SimpleNamespace(g=g, mark=mark, mon=mon, write=write, pulses=pulses, seen=seen,
                                 waiting=lambda: tract.stat().st_size if tract.exists() else 0)


def _queue(mon):
    return [e["node_id"] for e in mon.get_surfaced()]


# ---- (a) no idle steps follow

def test_no_step_follows_a_drain_and_the_clock_still_moves_by_a_step(rig):
    rig.write(("a", 10), ("b", 10))
    before = rig.g.timestep
    rig.pulses(3)
    assert rig.seen == ["a", "b"] and rig.waiting() == 0
    assert rig.g.timestep == before                              # (the parent: + 250)
    rig.g.step()
    assert rig.g.timestep == before + 1


def test_everything_waiting_is_taken_in_one_pass_not_by_the_callosums_batch(rig):
    rig.write(("a", 20), ("b", 20), ("c", 20))
    rig.pulses(1)
    assert rig.seen == ["a", "b", "c"] and rig.waiting() == 0    # (the parent: a and b, then 250 steps before c)


def test_a_node_that_is_not_bound_does_not_keep_experience_waiting(rig):
    rig.g.create_node("not-bound")                               # the callosum's guard is about its own steps; there are none here
    rig.write(("a", 5))
    rig.pulses(1)
    assert rig.seen == ["a"] and rig.waiting() == 0


# ---- (b) what was stirred is still there

def test_a_mark_and_the_queue_outlive_a_drain(rig):
    _stir(rig.g, 1, "turn-a")
    rig.g.step()
    assert "n00002" in rig.g.step().fired_node_ids
    assert _queue(rig.mon) == ["n00002"]
    depth = rig.mark.depths(rig.g.nodes, ["n00002"], int(rig.g.timestep))
    assert depth[0] >= 0
    rig.write(("a", 10), ("b", 10))
    rig.pulses(1)
    assert rig.seen == ["a", "b"]
    assert rig.mark.depths(rig.g.nodes, ["n00002"], int(rig.g.timestep)) == depth
    assert _queue(rig.mon) == ["n00002"]                         # (the parent: [])


# ---- (c) the callosum's own road, untouched

@pytest.fixture
def two_minds(tmp_path, monkeypatch):
    monkeypatch.delenv("CC_NG_IN_TRANSIT_IDS_PATH", raising=False)
    monkeypatch.setenv("CC_NG_BATCH_SIZE", "25")
    monkeypatch.setenv("CC_NG_IDLE_STEPS", "250")
    sg, sv = M.Graph(), M.SimpleVectorDB()
    M._pair(sg, sv, "A", 0)
    path = M._export(sg, sv, tmp_path)
    return path, dict(local_machine_id="laptop", expected_embedding_model="test-model", membership_path=str(tmp_path / "m.txt"))


def test_a_merge_from_the_other_mind_settles_for_its_250_steps_and_asks_its_guard(two_minds, monkeypatch):
    """A real merge_cc_topology batch: its unbound check runs before the pass and again before each of the ten slices."""
    path, kw = two_minds
    g = M.Graph()
    asked, real = [], M.tmg.held_unbound_nodes

    def held(graph, ids, landed=None):
        asked.append((graph.timestep, set(ids) == set(graph.nodes), bool(landed)))
        return real(graph, ids, landed)
    monkeypatch.setattr(M.tmg, "held_unbound_nodes", held)
    st = M.tmg.merge_cc_topology(g, M.SimpleVectorDB(), path, **kw)
    assert st["consolidation_steps"] == 250 and st["consolidation_passes"] == 1 and g.timestep == 250
    assert asked == [(0, True, True)] + [(t, True, True) for t in range(0, 250, 25)]


def test_a_merge_does_not_settle_over_a_node_that_is_not_bound(two_minds):
    path, kw = two_minds
    g = M.Graph()
    g.create_node("not-bound")
    st = M.tmg.merge_cc_topology(g, M.SimpleVectorDB(), path, **kw)
    assert st["consolidation_steps"] == 0 and st["consolidation_blocked_batches"] == 1
    assert g.timestep == 0 and "not-bound" in g.nodes
