# ---- Changelog ----
# [2027-01-01] DudeMan CC (Claude Opus 5.6, laptop; rework0101 wiring) -- CREATE
# What: the mind's side of "the body hears the mind": the host's one call (cc_conduct_mind) sets the wheel's StepCarrier as the step's observer, and
#       then every real step is one frame in the ring; what fired is in it with the direction the store holds, also of a node born and fired between
#       two saves and of one removed in the very step it fired in; the cause is carried; an observer that fails costs the step nothing and is
#       counted; a mind with the carrier ends in the same checkpoint as one without; the sleep's observe copy writes no frame.
# Why:  docs: the wiring order of 2027-01-01 (law review 50). The body's side: Elmer's tests/test_body_hears.py.
# How:  a real Graph on the native stores and the real wheel. StepCarrier.last_frame() is the wheel's own look for tests.
# -------------------
import os
import random
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import ng_tract
import cc_ng_organism as org
import neuro_foundation as nf
from neuro_foundation import CheckpointMode

if not hasattr(ng_tract, "StepCarrier"):
    pytest.skip("this ng_tract has no StepCarrier", allow_module_level=True)

DIM = 32


@pytest.fixture(autouse=True)
def _no_live_switches(monkeypatch):
    for k in [k for k in os.environ if k.startswith(("CC_NG_", "NG_TRACT_"))]:
        monkeypatch.delenv(k)


def _dir(seed):
    v = np.random.RandomState(seed).randn(DIM).astype(np.float32)
    return nf.pack_poincare_dir(v / np.linalg.norm(v))


def _mind(n=12, native=True, he=True, **config):
    g = nf.Graph(dict({"native_propagation_enabled": True}, **config), native_node_store=native, native_hyperedge_store=native and he)
    for i in range(n):
        g.create_node(node_id="n%02d" % i, metadata={"cc": True})
    r = random.Random(3)
    for k in range(3 * n):
        a, b = r.sample(range(n), 2)
        g.create_synapse("n%02d" % a, "n%02d" % b, weight=r.uniform(0.2, 0.9))
    if native:
        g.create_hyperedge({"n00", "n01", "n02"}, output_targets=["n03"])
        g.nodes.pdir_adopt()
        for i in range(n):
            g.nodes.pdir_set("n%02d" % i, _dir(i))
    return g


def _fire(g, *ids):
    for nid in ids:
        g.nodes[nid].voltage = 5.0
        g.nodes[nid].refractory_remaining = 0
    return g.step()


def _ids(monkeypatch):
    c = types.SimpleNamespace(n=0)

    def uuid4():
        import uuid
        c.n += 1
        return uuid.UUID(int=c.n)
    monkeypatch.setattr(nf.uuid, "uuid4", uuid4)


def test_every_real_step_is_one_frame_and_what_fired_is_in_it():
    g = _mind()
    c = org.cc_conduct_mind(g)
    assert g.__dict__["_mind_did"] is c and c.figures()["fresh"] is True
    for k in range(6):
        r = _fire(g, "n%02d" % k, "n%02d" % (k + 1))
        f = c.last_frame()
        assert f["timestep"] == r.timestep and [x["id"] for x in f["nodes"]] == r.fired_node_ids
        assert [x["id"] for x in f["hyperedges"]] == r.fired_hyperedge_ids
        for x in f["nodes"]:
            assert x["direction"] == _dir(int(x["id"][1:]))
    r = g.step()                                                       # also a step in which nothing was driven
    s = c.figures()
    assert s["steps_asked"] == s["frames_appended"] == s["frames_not_read"] == 7 and s["steps_not_carried"] == 0
    assert s["nodes_without_direction"] == 0 and s["steps_fired_count_differs"] == 0 and "_mind_did_errors" not in g.__dict__


def test_a_group_that_fires_is_in_the_frame():
    g = _mind()
    c = org.cc_conduct_mind(g)
    r = _fire(g, "n00", "n01", "n02")
    assert len(r.fired_hyperedge_ids) == 1 and [x["id"] for x in c.last_frame()["hyperedges"]] == r.fired_hyperedge_ids
    assert c.figures()["steps_hyperedges_not_captured"] == 0


def test_a_node_born_and_fired_between_two_saves_has_its_direction_in_the_frame():
    from universal_ingestor import SimpleVectorDB
    g = _mind()
    c = org.cc_conduct_mind(g)
    v = np.random.RandomState(99).randn(DIM).astype(np.float32)
    org._cc_deposit_memory_node(g, SimpleVectorDB(), "born", v, "text", {"cc": True})
    r = _fire(g, "born")
    assert "born" in r.fired_node_ids
    got = {x["id"]: x["direction"] for x in c.last_frame()["nodes"]}
    assert got["born"] == nf.pack_poincare_dir(org._cc_embed_to_poincare_dir(v))


def test_a_node_removed_in_the_step_it_fired_in_keeps_its_direction_in_the_frame():
    g = _mind()
    c = org.cc_conduct_mind(g)
    g.register_event_handler("spikes", lambda node_ids=(), **kw: "n05" in node_ids and g.remove_node("n05"))
    r = _fire(g, "n05", "n06")
    assert "n05" in r.fired_node_ids and "n05" not in g.nodes
    got = {x["id"]: x["direction"] for x in c.last_frame()["nodes"]}
    assert got["n05"] == _dir(5) and c.figures()["nodes_gone_at_exit"] == 1


def test_the_cause_of_a_firing_is_carried(monkeypatch):
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    g = _mind()
    c = org.cc_conduct_mind(g)
    assert org.cc_cause_mark(g) is not None
    g.stimulate("n07", 5.0)
    org.cc_cause_seed(g, ["n07"], [5.0], source="a turn", door="edge", hand="deposit")
    r = g.step()
    assert r.fired_node_ids == ["n07"]
    x = c.last_frame()["nodes"][0]
    assert x["cause_src"] == org._cc_source_id("a turn") and c.figures()["nodes_cause_unknown"] == 0
    assert c.figures()["steps_without_cause_mark"] == 0


def test_the_diffpc_of_the_mind_is_handed_over_before_the_first_step():
    g = _mind(prediction_receiver_enabled=True, diffpc_receiver_enabled=True)
    if g._stab_diffpc_receiver() is None:
        pytest.skip("this engine's defaults do not run the receiver")
    c = org.cc_conduct_mind(g)
    mine = g.__dict__["_diffpc"]
    _fire(g, "n01")
    assert g.__dict__["_diffpc"] is mine and c.figures()["steps_without_diffpc"] == 0


def test_an_observer_that_fails_costs_the_step_nothing_and_is_counted():
    g, h = _mind(), _mind()
    g.__dict__["_mind_did"] = lambda result: 1 / 0
    assert _fire(g, "n01").fired_node_ids == _fire(h, "n01").fired_node_ids
    assert g.__dict__["_mind_did_errors"] == 1 and "_mind_did_errors" not in h.__dict__
    c = org.cc_conduct_mind(g)
    with pytest.raises(AttributeError):
        c(types.SimpleNamespace(timestep=1))                           # a result without its fields: said to the caller, and counted
    assert c.figures()["steps_failed_result"] == 1 and c.figures()["frames_appended"] == 0


def test_a_mind_with_the_carrier_ends_in_the_same_checkpoint(monkeypatch, tmp_path):
    seed = str(tmp_path / "seed.msgpack")
    _mind(40).checkpoint(seed, CheckpointMode.FULL)
    out, took = [], []
    for with_carrier in (False, True):
        g = nf.Graph({"native_propagation_enabled": True}, native_node_store=True, native_hyperedge_store=True)
        g.restore(seed)
        g.nodes.pdir_adopt()
        _ids(monkeypatch)
        if with_carrier:
            c = org.cc_conduct_mind(g)
        r = random.Random(5)
        random.seed(5), np.random.seed(5)
        t0 = time.perf_counter()
        for _ in range(60):
            _fire(g, *["n%02d" % i for i in r.sample(range(40), 6)])
        took.append(time.perf_counter() - t0)
        p = str(tmp_path / ("%s.msgpack" % with_carrier))
        g.checkpoint(p, CheckpointMode.FULL)
        out.append(open(p, "rb").read())
    assert out[0] == out[1] and c.figures()["frames_appended"] == 60
    print("MEASURE 60 steps: without %.1f ms, with the carrier %.1f ms" % (took[0] * 1e3, took[1] * 1e3))


@pytest.mark.parametrize("groups", ["native", "python"])
def test_the_sleeps_observe_copy_writes_no_frame_of_the_living_mind(groups):
    """Ruling W6. The copy is a shallow copy of the Graph object, its observer with it, and the carrier holds the LIVING mind's stores."""
    g = _mind(he=groups == "native")
    c = org.cc_conduct_mind(g)
    _fire(g, "n01")
    shadow, _hold = g._sleep_observe_shadow_graph(None)
    try:
        shadow.step()
    except AttributeError:                       # with native groups the copy cannot step at all: it holds them as a plain dict
        assert groups == "native"
    assert c.figures()["steps_asked"] == 1 and "_mind_did" not in shadow.__dict__ and g.__dict__["_mind_did"] is c
    g.sleep_observe()
    assert c.figures()["steps_asked"] == 1
    _fire(g, "n02")
    assert c.figures()["frames_appended"] == 2


def test_it_is_refused_loudly_without_the_native_stores_and_for_a_second_time():
    with pytest.raises(RuntimeError, match="native node store"):
        org.cc_conduct_mind(_mind(native=False))
    g = _mind()
    org.cc_conduct_mind(g)
    with pytest.raises(ValueError, match="already has a live carrier"):
        org.cc_conduct_mind(g)


def test_the_hosted_organ_that_takes_from_it_is_given_it(monkeypatch):
    got = []
    monkeypatch.setattr(org, "_cc_module_instances", {"immunis": object(), "elmer": types.SimpleNamespace(take_from=got.append)})
    assert org.cc_body_takes_from("the carrier") == ["elmer"] and got == ["the carrier"]


def test_nothing_of_the_old_conduit_is_here():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert not os.path.exists(os.path.join(root, "ng_topology_delta.py"))
    for f in ("neuro_foundation.py", "openclaw_hook.py", "cc_ng_organism.py", "tonic_thread.py"):
        code = "\n".join(x for x in open(os.path.join(root, f)).read().splitlines() if not x.lstrip().startswith("#"))
        assert "ng_topology_delta" not in code and "proto_unibrain" not in code, f
