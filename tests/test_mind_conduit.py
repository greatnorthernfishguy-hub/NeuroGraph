"""The mind's conduit to its own body (brief conduit1229 PART A): what is written, when, and what happens when it cannot be.

# ---- Changelog ----
# [2026-12-29 14:10] DudeMan CC (same brief, addendum 2 point 3) -- every fired node's vector on the entry: order, no cap, nil for a node
#       without one (counted, said), no lookup (counted, said once), the Rust reader's numbers unchanged, a printed measurement.
# [2026-12-29 13:40] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 PART A) -- created
# What: tests of ng_topology_delta.py, the note at Graph.step()'s exit, the Tonic's after-cycle call on every cycle,
#       and the restored hook in openclaw_hook.py.
# Why:  the conduit must tell every real step, raw, on the mind's own clock; switched off it must do nothing; full or
#       failing it must never stop a step and never drop in silence.
# How:  a made-up ET_TRACTS_DIR per test (tmp_path); entries are read back with the wheel's own TractReader.
# -------------------
"""
import logging
import os
import subprocess
import sys

import msgpack
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ng_tract  # noqa: E402
import ng_topology_delta as td  # noqa: E402
import neuro_foundation as nf  # noqa: E402
import tonic_thread as tt  # noqa: E402
from test_tonic_unified import _graph, _thread, _warm  # noqa: E402

FIELDS = {"timestep", "fired_node_ids", "fired_hyperedge_ids", "synapses_pruned", "synapses_sprouted",
          "predictions_confirmed", "predictions_surprised"}


@pytest.fixture(autouse=True)
def _tracts(tmp_path, monkeypatch):
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    assert td.conduit_path().startswith(str(tmp_path)), "the test's conduit is under the test's own folder"
    assert nf.__file__.startswith(ROOT) and tt.__file__.startswith(ROOT) and td.__file__.startswith(ROOT)
    yield


def _on(g, **extra):
    g.config["mind_conduit"] = True
    g.config.update(extra)
    return td.ensure_line(g)


def _entries():
    p = td.conduit_path()
    if not os.path.exists(p):
        return []
    return list(ng_tract.TractReader(open(p, "rb").read()))


def _raw(e):
    return msgpack.unpackb(bytes(e.raw()), raw=False)


# --------------------------------------------------------------------------- off does nothing

def test_absent_key_installs_nothing_and_writes_nothing():
    g, ids = _graph()
    assert td.ensure_line(g) is None and "_mind_did" not in g.__dict__
    _warm(g, ids)
    for _ in range(5):
        g.step()
    assert td.deposit_step_deltas(g) == 0
    assert not os.path.exists(td.conduit_path())
    assert "_mind_conduit_stats" not in g.__dict__, "off: not even the counts are made"


def test_false_key_and_switching_off_take_the_line_away():
    g, _ = _graph(extra={"mind_conduit": False})
    assert td.ensure_line(g) is None
    assert _on(g) is not None and "_mind_did" in g.__dict__
    g.config["mind_conduit"] = False
    g.step()                                    # told once more: the line is still installed
    assert td.deposit_step_deltas(g) == 0       # ... and the next cycle's end takes it away, writing nothing
    assert "_mind_did" not in g.__dict__ and not os.path.exists(td.conduit_path())


# --------------------------------------------------------------------------- on: one raw entry per real step

def test_every_step_is_one_raw_entry_read_back_by_the_wheel():
    g, ids = _graph()
    _on(g)
    _warm(g, ids)
    results = [g.step() for _ in range(7)]
    assert td.deposit_step_deltas(g) == 7
    es = _entries()
    assert len(es) == 7
    for sr, e in zip(results, es):
        assert type(e).__name__ == "PyTopologyEntry", "the type the body's encoder takes on its Rust path"
        assert e.source == "neurograph"
        d = _raw(e)
        assert set(d) == FIELDS, "raw: the step's own fields and nothing else (no label, no verdict)"
        assert d["timestep"] == sr.timestep
        assert d["fired_node_ids"] == [str(n) for n in sr.fired_node_ids]
        assert d["fired_hyperedge_ids"] == [str(h) for h in sr.fired_hyperedge_ids]
        assert d["synapses_pruned"] == sr.synapses_pruned and d["synapses_sprouted"] == sr.synapses_sprouted
        assert d["predictions_confirmed"] == sr.predictions_confirmed
        assert d["predictions_surprised"] == sr.predictions_surprised
    assert any(_raw(e)["fired_node_ids"] for e in es), "the scenario fires: the test is not of empty steps only"
    assert len(ng_tract.extract_topology_features(es[0], 4)) > 0
    st = td.conduit_stats(g)
    assert st["steps_told"] == 7 and st["entries_written"] == 7 and st["cycles_written"] == 1
    assert st["last_timestep"] == g.timestep and st["write_errors"] == 0


def test_a_silent_step_is_written_too():
    g, _ = _graph()
    _on(g)
    sr = g.step()
    assert not sr.fired_node_ids
    assert td.deposit_step_deltas(g) == 1
    assert _raw(_entries()[0])["fired_node_ids"] == []


def test_every_stepper_tells_the_line_whoever_drives():
    g, ids = _graph()
    _on(g)
    t0 = g.timestep
    g.step()                                                        # a turn / the autostep
    g.step_n(3)                                                     # the idle steps after a drain
    tt.tonic_unified_drive(g, ids[:4], [1.0] * 4, 2, {"steps": 0, "primed": 0, "fired": 0, "sprouted": 0,
                                                     "pruned": 0}, source="tonic", door="thread")
    assert g.timestep - t0 == 6
    assert td.conduit_stats(g)["steps_told"] == 6
    assert td.deposit_step_deltas(g) == 6
    assert [_raw(e)["timestep"] for e in _entries()] == list(range(t0 + 1, t0 + 7)), "in the mind's own order"


def test_the_tonic_cycle_writes_at_its_end_also_when_nothing_fired_and_when_nothing_is_active():
    g, ids = _graph()
    _on(g)
    th = _thread(g)
    calls = []
    th._post_cycle_hook = lambda r: calls.append(r) or td.deposit_step_deltas(g)
    real = (th._read_active_nodes, th._read_recent_spikes)
    th._read_active_nodes = lambda he_index: []
    th._read_recent_spikes = lambda: []
    g.step()                                    # some other stepper, while the Tonic rests
    out = th.ouroboros_cycle()                  # nothing active, nothing recent: the early exit
    assert out["active_count"] == 0 and calls == [None], "the hook is called on a resting cycle"
    assert len(_entries()) == g.timestep >= 1, "a step taken while the Tonic rests is written at that cycle's end"
    th._read_active_nodes, th._read_recent_spikes = real
    _warm(g, ids)
    out = th.ouroboros_cycle()
    assert out["active_count"] > 0 and len(calls) == 2 and calls[1] is not None
    es = _entries()
    assert len(es) == td.conduit_stats(g)["steps_told"] == g.timestep, "every step the mind took is on the conduit"


def test_an_active_cycle_in_which_nothing_fires_still_writes_its_steps():
    g, ids = _graph()
    _on(g)
    for n in g.nodes.values():
        n.threshold = 1e9                       # nothing can fire
    th = _thread(g)
    calls = []
    th._post_cycle_hook = lambda r: calls.append(r) or td.deposit_step_deltas(g)
    th._read_active_nodes = lambda he_index: [(ids[0], 0.5), (ids[1], 0.4)]
    out = th.ouroboros_cycle()
    assert out["active_count"] == 2 and out["fired"] == 0
    assert len(calls) == 1 and calls[0] is not None, "the hook is called though nothing fired"
    es = _entries()
    assert len(es) == g.timestep >= 1 and all(_raw(e)["fired_node_ids"] == [] for e in es)


def test_the_line_keeps_the_newest_steps_result():
    g, _ = _graph()
    line = _on(g)
    assert line.last is None
    g.step()
    sr = g.step()
    assert line.last is sr
    td.deposit_step_deltas(g)
    assert line.last is sr, "writing the entries out does not take it away"


def test_a_failing_hook_is_counted_and_said_and_the_cycle_goes_on(caplog):
    g, ids = _graph()
    th = _thread(g)

    def boom(_r):
        raise RuntimeError("no")
    th._post_cycle_hook = boom
    _warm(g, ids)
    with caplog.at_level(logging.WARNING):
        out = th.ouroboros_cycle()
    assert out["active_count"] > 0
    assert th._unified_stats["post_cycle_errors"] == 1
    assert any("after-cycle hook failed" in r.getMessage() for r in caplog.records)


def test_the_restored_hook_in_openclaw_hook_writes_to_the_one_conduit(tmp_path):
    from openclaw_hook import NeuroGraphMemory
    cfg = {"tonic": {"enabled": True, "latent_engine_enabled": False}, "peer_bridge": {"enabled": False}}
    ng = NeuroGraphMemory(workspace_dir=str(tmp_path / "ws"), config=cfg)
    hook = ng._tonic_thread._post_cycle_hook
    assert hook is not None
    ng.graph.step()
    hook(None)                                               # switch absent: nothing
    assert not os.path.exists(td.conduit_path()) and "_mind_did" not in ng.graph.__dict__
    ng.graph.config["mind_conduit"] = True
    hook(None)                                               # installs the line; nothing was waiting
    a = ng.graph.step()
    b = ng.graph.step()
    hook(None)
    assert [_raw(e)["timestep"] for e in _entries()] == [a.timestep, b.timestep]
    assert all(_raw(e)["fired_node_embeddings"] == [] for e in _entries()), "the hook hands the lookup over: the field is there"
    import numpy as np
    from types import SimpleNamespace
    vec = np.linspace(-1.0, 1.0, 768, dtype=np.float32)
    ng.vector_db.embeddings["n-has"] = vec                   # the mind's own vector store, the class SimpleVectorDB
    ng.graph._mind_did(SimpleNamespace(timestep=991, fired_node_ids=["n-has", "n-has-not"], fired_hyperedge_ids=[],
                                       synapses_pruned=0, synapses_sprouted=0, predictions_confirmed=0, predictions_surprised=0))
    hook(None)
    last = _raw(_entries()[-1])
    assert last["timestep"] == 991 and last["fired_node_embeddings"] == [vec.tobytes(), None]
    assert td.conduit_stats(ng.graph)["embeddings_missing"] == 1 and td.conduit_stats(ng.graph)["entries_without_embeddings"] == 0
    made = sorted(os.listdir(os.path.dirname(td.conduit_path())))
    assert made == ["proto_unibrain.tract"], "ONE conduit: no peer fan-out (%r)" % made
    assert sorted(os.listdir(str(tmp_path / "tracts"))) == ["neurograph"]


# --------------------------------------------------------------------------- every fired node's own vector
def _fired(n, t=1):
    from types import SimpleNamespace
    return SimpleNamespace(timestep=t, fired_node_ids=["n%04d" % i for i in range(n)], fired_hyperedge_ids=["h1"],
                           synapses_pruned=2, synapses_sprouted=3, predictions_confirmed=1, predictions_surprised=4)


def _vectors(n, dim=768, missing=()):
    import numpy as np
    rng = np.random.default_rng(7)
    return {"n%04d" % i: rng.standard_normal(dim).astype(np.float32) for i in range(n) if i not in missing}


def test_the_entry_carries_every_fired_nodes_vector_in_firing_order_with_no_cap(caplog):
    import numpy as np
    g, _ = _graph()
    line = _on(g)
    vs = _vectors(300, missing=(5, 211))                     # far more than 32: nothing is cut, nothing is chosen
    sr = _fired(300)
    line(sr)
    with caplog.at_level(logging.WARNING, logger="neurograph.mind_conduit"):
        assert td.deposit_step_deltas(g, embedding_of=vs.get) == 1
    d = _raw(_entries()[0])
    assert set(d) == FIELDS | {"fired_node_embeddings"}, "raw: the vectors and the step's own fields, no label, no verdict"
    assert d["fired_node_ids"] == sr.fired_node_ids and len(d["fired_node_embeddings"]) == 300
    for nid, got in zip(d["fired_node_ids"], d["fired_node_embeddings"]):
        if nid in vs:
            assert np.array_equal(np.frombuffer(got, dtype="<f4"), vs[nid]), "the mind's own vector, bit for bit"
        else:
            assert got is None
    st = td.conduit_stats(g)
    assert (st["fired_nodes_written"], st["embeddings_written"], st["embeddings_missing"]) == (300, 298, 2)
    assert st["embedding_bytes_written"] == 298 * 768 * 4 and st["entry_bytes_max"] == st["bytes_written"]
    assert "2 fired node(s)" in caplog.text and "SimpleVectorDB" in caplog.text, "a fired node without a vector is said"


def test_a_lookup_that_raises_costs_one_vector_not_the_entry():
    g, _ = _graph()
    line = _on(g)
    vs = _vectors(4)
    def lookup(n):
        if n == "n0002":
            raise RuntimeError("boom")
        return vs[n]
    line(_fired(4))
    assert td.deposit_step_deltas(g, embedding_of=lookup) == 1
    embs = _raw(_entries()[0])["fired_node_embeddings"]
    assert [e is None for e in embs] == [False, False, True, False]
    assert td.conduit_stats(g)["embeddings_missing"] == 1 and td.conduit_stats(g)["write_errors"] == 0


def test_with_no_lookup_handed_over_the_field_is_absent_counted_and_said_once(caplog):
    g, _ = _graph()
    line = _on(g)
    with caplog.at_level(logging.WARNING, logger="neurograph.mind_conduit"):
        for t in (1, 2, 3):
            line(_fired(3, t))
            td.deposit_step_deltas(g)
    assert all(set(_raw(e)) == FIELDS for e in _entries())
    assert td.conduit_stats(g)["entries_without_embeddings"] == 3 and caplog.text.count("no lookup of the mind's vectors") == 1


def test_the_rust_reader_gives_the_same_eight_numbers_with_the_vectors_on_the_entry():
    g, _ = _graph()
    line = _on(g)
    line(_fired(40, 1))
    td.deposit_step_deltas(g)                                # without the vectors
    line(_fired(40, 1))
    td.deposit_step_deltas(g, embedding_of=_vectors(40).get) # the same step with them
    a, b = _entries()
    fa, fb = ng_tract.extract_topology_features(a, 8), ng_tract.extract_topology_features(b, 8)
    assert [list(map(float, x)) for x in fa[1:]] == [list(map(float, x)) for x in fb[1:]] and len(fa[1]) == 8
    assert type(b).__name__ == "PyTopologyEntry" and len(bytes(b.raw())) > len(bytes(a.raw())) + 40 * 768 * 4


def test_what_an_entry_weighs_and_what_its_append_costs(capsys):
    """A measurement, printed (run with -s): the entry's bytes and the append's time by fired nodes a step."""
    import time
    g, _ = _graph()
    line = _on(g, mind_conduit_max_bytes=0)
    rows = []
    for n in (0, 10, 50, 100, 250, 500, 1000):
        vs = _vectors(n)
        before = td.conduit_stats(g)["bytes_written"]
        t0 = time.perf_counter()
        for t in range(5):                                   # a tick's five steps, appended back to back
            line(_fired(n, t))
        td.deposit_step_deltas(g, embedding_of=vs.get)
        ms = (time.perf_counter() - t0) * 1000.0
        size = (td.conduit_stats(g)["bytes_written"] - before) // 5
        rows.append((n, size, ms))
        assert size >= n * 768 * 4
    with capsys.disabled():
        for n, size, ms in rows:
            print("MEASURE fired=%d entry_bytes=%d five_entries_ms=%.2f" % (n, size, ms))


# --------------------------------------------------------------------------- the conduit changes nothing in the mind

def _run_scenario(conduit):
    import random
    import tonic_unified_scenario as sc
    from tonic_engine import EngineConfig, TonicEngine
    g, ids = sc.build("on")
    if conduit:
        _on(g)
    thread = tt.TonicThread(g, {}, config=tt.TonicConfig(valence_enabled=False))
    if conduit:
        thread._post_cycle_hook = lambda r: td.deposit_step_deltas(g)
    eng = TonicEngine(g, {}, thread, config=EngineConfig(activation_strength=1.0), require_shared_body=True)
    thread.set_latent_engine(eng)
    eng._model = object()
    eng._shared_body = object()
    tick = {"i": 0}

    def fake(features):
        i = tick["i"]
        tick["i"] += 1
        return [(ids[(i * 7 + k * 5) % len(ids)], 0.6 + 0.1 * k) for k in range(4)]
    eng._model_inference = fake
    random.seed(99)
    for t in range(12):
        eng._generate_latent_token_inner()
        if t % 2 == 1:
            g.stimulate(ids[(t * 3) % len(ids)], 1.2)
            g.step()
    return sc.digest(g, thread), g


def test_switched_on_the_mind_is_the_same_mind():
    d_off, g_off = _run_scenario(False)
    d_on, g_on = _run_scenario(True)
    assert g_on.timestep == g_off.timestep > 12
    assert d_on == d_off, "writing what it did changes nothing in what the mind does"
    td.deposit_step_deltas(g_on)
    assert len(_entries()) == g_on.timestep, "and every one of its steps is on the conduit"


BASE_TREE = os.environ.get("MIND_CONDUIT_BASE_TREE", "")


def _scenario(tree, mode):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=tree, HF_HUB_OFFLINE="1")
    out = subprocess.run([sys.executable, os.path.join(HERE, "tonic_unified_scenario.py"), mode],
                         cwd="/tmp", env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(not os.path.isdir(BASE_TREE), reason="MIND_CONDUIT_BASE_TREE (the branch's base, 3d540d2) not given")
@pytest.mark.parametrize("mode", ["absent", "false", "on"])
def test_absent_key_is_byte_identical_to_the_branch_base(mode):
    assert _scenario(ROOT, mode) == _scenario(BASE_TREE, mode)


# --------------------------------------------------------------------------- when it cannot write

def test_a_full_conduit_never_blocks_a_step_is_counted_and_said_once_per_state_change(caplog):
    g, ids = _graph()
    _on(g, mind_conduit_max_bytes=600)
    _warm(g, ids)
    with caplog.at_level(logging.WARNING, logger="neurograph.mind_conduit"):
        for _ in range(6):
            for _ in range(5):
                g.step()
            td.deposit_step_deltas(g)
        st = td.conduit_stats(g)
        assert g.timestep == 30, "the mind stepped on"
        assert st["entries_written"] >= 1 and st["entries_skipped_conduit_full"] >= 20
        assert st["entries_written"] + st["entries_skipped_conduit_full"] == st["steps_told"] == 30
        assert st["conduit_full"] is True and st["conduit_full_times"] == 1
        full = [r for r in caplog.records if "is at its bound" in r.getMessage()]
        assert len(full) == 1, "one WARNING for the state, not one per entry"
        n_before = len(_entries())
        open(td.conduit_path(), "wb").close()               # its reader empties it
        g.step()
        assert td.deposit_step_deltas(g) == 1
        assert st["conduit_full"] is False
        assert len([r for r in caplog.records if "taking entries again" in r.getMessage()]) == 1
        assert n_before == st["entries_written"] - 1 and len(_entries()) == 1


def test_a_full_line_is_counted_and_said(caplog):
    g, _ = _graph()
    g.config["mind_conduit"] = True
    g.__dict__[td.LINE_ATTR] = td.MindLine(td.conduit_stats(g), maxlen=3)
    with caplog.at_level(logging.WARNING, logger="neurograph.mind_conduit"):
        for _ in range(8):
            g.step()                                         # nothing ends a cycle: nothing takes from the line
        assert td.deposit_step_deltas(g) == 3
    st = td.conduit_stats(g)
    assert st["steps_told"] == 8 and st["steps_lost_line_full"] == 5
    assert any("5 steps not written" in r.getMessage() for r in caplog.records)


def test_the_line_holds_four_of_the_drains_idle_batches():
    assert td.LINE_MAX >= 4 * 250


def test_a_write_that_fails_is_counted_and_said_and_nothing_raises(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("ET_TRACTS_DIR", str(blocker))        # the tracts root is a FILE: nothing can be made under it
    g, _ = _graph()
    _on(g)
    g.step()
    g.step()
    with caplog.at_level(logging.WARNING, logger="neurograph.mind_conduit"):
        assert td.deposit_step_deltas(g) == 0
    st = td.conduit_stats(g)
    assert st["write_errors"] == 2 and st["entries_written"] == 0
    assert any("could not be written" in r.getMessage() for r in caplog.records)


def test_an_observer_that_raises_never_breaks_the_step_and_is_counted():
    g, _ = _graph()

    def boom(_sr):
        raise RuntimeError("no")
    g.__dict__["_mind_did"] = boom
    sr = g.step()
    assert sr.timestep == g.timestep == 1
    g.step()
    assert g.__dict__["_mind_did_errors"] == 2


def test_the_conduit_is_one_path_under_the_tracts_root(tmp_path):
    assert td.conduit_path() == os.path.join(str(tmp_path / "tracts"), "neurograph", "proto_unibrain.tract")
