"""The mind's conduit to its own body, the writing side (brief conduit1229 PART A, addendum 15): what is written, when, and
what happens when it cannot be.

# ---- Changelog ----
# [2026-12-30 14:07] DudeMan CC (laptop; addendum 23, outside review 5) -- the wheel's cap against the bound; no count outlives its line; the step a capture holds
# [2026-12-30 10:18] DudeMan CC (laptop; addendum 22, outside review 4 M1) -- a loss inside the quiet minute is said by the next call after it
# [2026-12-30 05:25] DudeMan CC (laptop; addendum 21, outside review 3 H1) -- the entry in flight; a bound of 0 at WARNING
# [2026-12-30 02:14] DudeMan CC (laptop; addendum 20, outside review 2: W2, W3, F1) -- a node collected in the step it fired in; one append an entry;
#       losses said while a drain hangs
# [2026-12-29 22:06] DudeMan CC (laptop; addendum 15, outside review 1: H1, H2, M1, M4, M6, M7) -- rewritten for the shipped lifecycle
# What: the mind is built by openclaw_hook.NeuroGraphMemory where the lifecycle matters (its first step, a mind with no
#       body, the digest); a slow append is injected and the step's time watched; a failed write stays queued; the
#       bound begins and ends at ERROR; a vector replaced or deleted between firing and drain.
# Why:  the earlier file armed the line by hand and drained it from a Tonic hook: it never met a first step, a slow
#       disk, or a mind whose Tonic does not run.
# How:  a made-up ET_TRACTS_DIR per test (tmp_path); entries are read back with the wheel's own TractReader.
# [2026-12-29 13:40] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 PART A) -- created
# -------------------
"""
import logging
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import msgpack
import numpy as np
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
from universal_ingestor import SimpleVectorDB  # noqa: E402

STEP_FIELDS = {"timestep", "fired_node_ids", "fired_hyperedge_ids", "synapses_pruned", "synapses_sprouted",
               "predictions_confirmed", "predictions_surprised"}
FIELDS = STEP_FIELDS | {"fired_node_embeddings"}
LOG = "neurograph.mind_conduit"


@pytest.fixture(autouse=True)
def _tracts(tmp_path, monkeypatch):
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    assert td.conduit_path().startswith(str(tmp_path)), "the test's conduit is under the test's own folder"
    assert nf.__file__.startswith(ROOT) and tt.__file__.startswith(ROOT) and td.__file__.startswith(ROOT)
    yield


def _on(g, vectors=None, **extra):
    g.config["mind_conduit"] = True
    g.config.update(extra)
    return td.arm(g, SimpleVectorDB() if vectors is None else vectors)


def _entries():
    p = td.conduit_path()
    return list(ng_tract.TractReader(open(p, "rb").read())) if os.path.exists(p) else []


def _raw(e):
    return msgpack.unpackb(bytes(e.raw()), raw=False)


def _fired(n, t=1, first=0):
    return SimpleNamespace(timestep=t, fired_node_ids=["n%04d" % i for i in range(first, first + n)], fired_hyperedge_ids=["h1"],
                           synapses_pruned=2, synapses_sprouted=3, predictions_confirmed=1, predictions_surprised=4)


def _store(n, missing=()):
    rng, db = np.random.default_rng(7), SimpleVectorDB()
    for i in range(n):
        v = rng.standard_normal(768).astype(np.float32)
        if i not in missing:
            db.insert("n%04d" % i, v)
    return db


def _mind(tmp_path, **cfg):
    """The mind as its host builds it (openclaw_hook.NeuroGraphMemory), no latent engine and so no body."""
    from openclaw_hook import NeuroGraphMemory
    conf = {"tonic": {"enabled": True, "latent_engine_enabled": False}, "peer_bridge": {"enabled": False}}
    conf.update(cfg)
    return NeuroGraphMemory(workspace_dir=str(tmp_path / "ws"), config=conf)


# --------------------------------------------------------------------------- the switch

def test_absent_key_installs_nothing_and_writes_nothing(tmp_path):
    ng = _mind(tmp_path)
    for _ in range(3):
        ng.graph.step()
    assert "_mind_did" not in ng.graph.__dict__ and "_mind_conduit_stats" not in ng.graph.__dict__
    assert td.deposit_step_deltas(ng.graph) == 0 and not os.path.exists(td.conduit_path())


def test_false_key_keeps_the_newest_step_only_and_writes_nothing(tmp_path):
    ng = _mind(tmp_path, mind_conduit=False)
    sr = ng.graph.step()
    line = ng.graph.__dict__["_mind_did"]
    assert line.last is sr and len(line) == 0, "the host's metrics have their step though the conduit is off"
    assert td.deposit_step_deltas(ng.graph) == 0 and not os.path.exists(td.conduit_path())


def test_switched_off_and_on_while_the_mind_runs_is_counted_and_said(caplog):
    g, _ = _graph()
    line = _on(g)
    g.step(), g.step()
    g.config["mind_conduit"] = False
    with caplog.at_level(logging.WARNING, logger=LOG):
        assert td.deposit_step_deltas(g) == 0
        assert len(line) == 0 and td.conduit_stats(g)["steps_discarded_switched_off"] == 2
        assert "2 queued steps were not written" in caplog.text
        g.step()
        g.config["mind_conduit"] = True
        td.deposit_step_deltas(g)
        sr = g.step()
        assert td.deposit_step_deltas(g) == 1 and _raw(_entries()[0])["timestep"] == sr.timestep


def test_switched_on_without_an_armed_line_is_an_error(caplog):
    g, _ = _graph()
    g.config["mind_conduit"] = True
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 0 and td.deposit_step_deltas(g) == 0
    assert caplog.text.count("no line was armed") == 1


# --------------------------------------------------------------------------- the shipped lifecycle

def test_the_minds_first_step_is_on_the_conduit(tmp_path):
    ng = _mind(tmp_path, mind_conduit=True)
    first = ng.graph.step()                                    # nothing was called between the building and this
    assert td.deposit_step_deltas(ng.graph) == 1
    d = _raw(_entries()[0])
    assert d["timestep"] == first.timestep and set(d) == FIELDS


def test_the_real_mind_writes_its_fired_nodes_own_vectors(tmp_path):
    ng = _mind(tmp_path, mind_conduit=True)
    vec = np.random.default_rng(3).standard_normal(768).astype(np.float32)
    ng.graph.create_node(node_id="has")
    ng.graph.create_node(node_id="has-not")
    ng.vector_db.insert("has", vec)
    for n in ("has", "has-not"):
        ng.graph.nodes[n].voltage = 5.0
    sr = ng.graph.step()
    assert {"has", "has-not"} <= set(sr.fired_node_ids)
    td.deposit_step_deltas(ng.graph)
    d = _raw(_entries()[0])
    got = dict(zip(d["fired_node_ids"], d["fired_node_embeddings"]))
    assert np.array_equal(np.frombuffer(got["has"], "<f4"), ng.vector_db.get_embedding("has").astype("<f4"))
    assert got["has-not"] is None and td.conduit_stats(ng.graph)["embeddings_missing"] >= 1
    assert os.listdir(os.path.dirname(td.conduit_path())) == ["proto_unibrain.tract"], "ONE conduit, no peer fan-out"


def test_with_no_body_and_no_tonic_cycle_the_mind_steps_and_is_written_and_bounded(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(td, "MIN_MAX_BYTES", 1000)
    ng = _mind(tmp_path, mind_conduit=True, mind_conduit_max_bytes=2000)
    assert getattr(ng._tonic_thread, "_latent_engine", None) is None, "no body is loaded and the Tonic does not run"
    with caplog.at_level(logging.ERROR, logger=LOG):
        for _ in range(30):
            ng.graph.step()
            td.deposit_step_deltas(ng.graph)                   # the host's own clock
    st = td.conduit_stats(ng.graph)
    assert ng.graph.timestep == 30 and st["entries_written"] >= 1
    assert st["entries_written"] + st["entries_skipped_at_the_bound"] == st["steps_told"] == 30
    assert os.path.getsize(td.conduit_path()) <= 2000, "the bound is never overshot"


def test_the_tonics_cycle_writes_nothing_itself(tmp_path, monkeypatch):
    ng = _mind(tmp_path, mind_conduit=True)
    ng.graph.create_node(node_id="a")
    ng.graph.nodes["a"].voltage = 5.0
    ng.graph.step()
    calls = []
    monkeypatch.setattr(ng_tract, "deposit_topology", lambda *a: calls.append(a))
    ng._tonic_thread.ouroboros_cycle()
    assert calls == [], "the file is never written from inside the Tonic's cycle (it can hold the host's graph lock)"
    assert len(ng.graph.__dict__["_mind_did"]) >= 1


# --------------------------------------------------------------------------- one raw entry per real step

def test_every_step_is_one_raw_entry_read_back_by_the_wheel():
    g, ids = _graph()
    _on(g)
    _warm(g, ids)
    results = [g.step() for _ in range(7)]
    assert td.deposit_step_deltas(g) == 7
    es = _entries()
    assert len(es) == 7
    for sr, e in zip(results, es):
        assert type(e).__name__ == "PyTopologyEntry" and e.source == "neurograph"
        d = _raw(e)
        assert set(d) == FIELDS, "raw: the step's own fields and vectors, no label, no verdict"
        assert d["timestep"] == sr.timestep and d["fired_node_ids"] == [str(n) for n in sr.fired_node_ids]
        assert d["fired_hyperedge_ids"] == [str(h) for h in sr.fired_hyperedge_ids]
        assert (d["synapses_pruned"], d["synapses_sprouted"]) == (sr.synapses_pruned, sr.synapses_sprouted)
        assert (d["predictions_confirmed"], d["predictions_surprised"]) == (sr.predictions_confirmed, sr.predictions_surprised)
    assert any(_raw(e)["fired_node_ids"] for e in es), "the scenario fires"
    st = td.conduit_stats(g)
    assert st["steps_told"] == st["entries_written"] == 7 and st["last_timestep"] == g.timestep
    assert st["bytes_written"] == os.path.getsize(td.conduit_path()), "FRAME_OVERHEAD is the wheel's own"


def test_every_stepper_tells_the_line_whoever_drives_and_a_silent_step_too():
    g, ids = _graph()
    _on(g)
    t0 = g.timestep
    g.step()
    g.step_n(3)
    tt.tonic_unified_drive(g, ids[:4], [1.0] * 4, 2, {"steps": 0, "primed": 0, "fired": 0, "sprouted": 0,
                                                     "pruned": 0}, source="tonic", door="thread")
    assert g.timestep - t0 == 6 and td.deposit_step_deltas(g) == 6
    got = [_raw(e) for e in _entries()]
    assert [d["timestep"] for d in got] == list(range(t0 + 1, t0 + 7)), "in the mind's own order"
    assert got[0]["fired_node_ids"] == []


def test_every_fired_nodes_vector_in_firing_order_with_no_cap(caplog):
    g, _ = _graph()
    db = _store(300, missing=(5, 211))
    line = _on(g, db)
    line(_fired(300))
    with caplog.at_level(logging.WARNING, logger=LOG):
        assert td.deposit_step_deltas(g) == 1
    d = _raw(_entries()[0])
    assert len(d["fired_node_ids"]) == len(d["fired_node_embeddings"]) == 300
    for nid, got in zip(d["fired_node_ids"], d["fired_node_embeddings"]):
        own = db.get_embedding(nid)
        assert (got is None) if own is None else np.array_equal(np.frombuffer(got, "<f4"), own.astype("<f4"))
    st = td.conduit_stats(g)
    assert (st["fired_nodes_written"], st["embeddings_written"], st["embeddings_missing"]) == (300, 298, 2)
    assert "held no vector for 2 fired node(s)" in caplog.text


def test_the_rust_reader_gives_the_same_eight_numbers_with_the_vectors_on_the_entry():
    a = td.pack_step(_fired(40))
    b = td.pack_step(_fired(40), [_store(40).get_embedding("n%04d" % i) for i in range(40)])
    os.makedirs(os.path.dirname(td.conduit_path()))
    for raw in (a, b):
        ng_tract.deposit_topology(raw, "neurograph", [td.conduit_path()])
    fa, fb = (ng_tract.extract_topology_features(e, 8) for e in _entries())
    assert [list(map(float, x)) for x in fa[1:]] == [list(map(float, x)) for x in fb[1:]] and len(fa[1]) == 8


# --------------------------------------------------------------------------- what the vectors are when the store changes

def test_a_vector_replaced_or_deleted_after_the_firing_does_not_change_what_was_taken():
    g, _ = _graph()
    db = _store(3)
    line = _on(g, db)
    was = [db.get_embedding("n%04d" % i).copy() for i in range(3)]
    line(_fired(3))
    db.insert("n0000", -np.ones(768, dtype=np.float32))        # replaced: insert() puts a new array under the id
    db.delete("n0001")
    td.deposit_step_deltas(g)
    got = _raw(_entries()[0])["fired_node_embeddings"]
    assert all(np.array_equal(np.frombuffer(b, "<f4"), w.astype("<f4")) for b, w in zip(got, was))
    assert td.conduit_stats(g)["embeddings_missing"] == 0 and td.conduit_stats(g)["steps_captured_late"] == 0


def test_a_node_that_fires_and_is_collected_in_the_same_step_is_carried_with_its_vector(tmp_path):
    """Review 2 W2: the entry said nil, as though the mind had held no vector for it."""
    ng = _mind(tmp_path, mind_conduit=True)
    g = ng.graph
    for n in ("lives", "goes"):
        g.create_node(node_id=n)
        ng.vector_db.insert(n, np.random.default_rng(len(n)).standard_normal(768).astype(np.float32))
        g.nodes[n].voltage = 5.0
    was = ng.vector_db.get_embedding("goes").astype("<f4").tobytes()
    real, once = g._structural_plasticity, []

    def and_collects(*a, **k):                                 # the sweep's own act, inside this step
        out = real(*a, **k)
        if not once:
            once.append(1)
            if "goes" in g.nodes:
                g.remove_node("goes")
                g._emit("nodes_collected", count=1, timestep=g.timestep, node_ids=["goes"])
        return out
    g._structural_plasticity = and_collects
    sr = g.step()
    assert once and "goes" in sr.fired_node_ids and ng.vector_db.get_embedding("goes") is None, "it fired and its row is gone"
    td.deposit_step_deltas(g)
    d = _raw(_entries()[0])
    assert dict(zip(d["fired_node_ids"], d["fired_node_embeddings"]))["goes"] == was
    assert g.__dict__["_mind_did"]._going == {}, "kept for the one step only"
    assert td.conduit_stats(g)["embeddings_missing"] == 0


def test_a_busy_vector_store_never_holds_the_step_and_the_late_look_up_is_said(caplog):
    g, _ = _graph()
    db = _store(3)
    line = _on(g, db)
    held, go = threading.Event(), threading.Event()

    def hold():
        with db._lock:
            held.set()
            go.wait(10)
    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    t0 = time.perf_counter()
    line(_fired(3))
    took = time.perf_counter() - t0
    go.set()
    t.join()
    assert took < 0.5, "the step did not wait for the store's lock"
    db.delete("n0001")                                         # gone between the firing and the drain
    with caplog.at_level(logging.WARNING, logger=LOG):
        td.deposit_step_deltas(g)
    got = _raw(_entries()[0])["fired_node_embeddings"]
    assert [b is None for b in got] == [False, True, False]
    st = td.conduit_stats(g)
    assert st["steps_captured_late"] == 1 and st["embeddings_missing"] == 1
    assert "may be newer than the firing, or gone" in caplog.text


# --------------------------------------------------------------------------- the step never waits

def test_a_slow_append_holds_no_lock_of_the_mind_and_no_step(tmp_path, monkeypatch):
    ng = _mind(tmp_path, mind_conduit=True)
    g, real = ng.graph, ng_tract.deposit_topology
    inside, out = threading.Event(), threading.Event()

    def slow(*a):
        if not inside.is_set():                                # one slow append is enough
            inside.set()
            time.sleep(0.8)
            out.set()
        return real(*a)
    monkeypatch.setattr(ng_tract, "deposit_topology", slow)
    for _ in range(4):
        g.step()
    t = threading.Thread(target=td.deposit_step_deltas, args=(g,))
    t.start()
    assert inside.wait(10)
    took = []
    while not out.is_set():
        t0 = time.perf_counter()
        g.step()
        took.append(time.perf_counter() - t0)
        time.sleep(0.005)
    t.join()
    assert len(took) >= 5 and max(took) < 0.4, "no step waited for the append (%d steps, longest %.3f s)" % (len(took), max(took))
    td.deposit_step_deltas(g)
    assert len(_entries()) == g.timestep and td.conduit_stats(g)["steps_lost_line_full"] == 0


def test_the_sync_for_a_host_that_leaves_without_exit_hooks():
    g, _ = _graph()
    _on(g)
    ng_tract.sync_tracts()
    for _ in range(3):
        g.step()
    td.deposit_step_deltas(g)
    td.sync_conduit()
    assert ng_tract.sync_tracts() == 0, "nothing is left unsynced"


def test_two_drains_at_once_write_each_step_once(monkeypatch):
    g, _ = _graph()
    _on(g)
    real = td.pack_step                                         # the window: an entry was looked at and has not left the queue yet
    monkeypatch.setattr(td, "pack_step", lambda *a: (time.sleep(0.01), real(*a))[1])
    for _ in range(20):
        g.step()
    ts = [threading.Thread(target=td.deposit_step_deltas, args=(g,)) for _ in range(4)]
    [t.start() for t in ts], [t.join() for t in ts]
    td.deposit_step_deltas(g)
    assert [_raw(e)["timestep"] for e in _entries()] == list(range(1, 21))


def test_an_observer_that_raises_never_breaks_the_step_and_is_said(caplog):
    g, _ = _graph()
    line = _on(g)

    def boom(_sr):
        raise RuntimeError("no")
    g.__dict__["_mind_did"] = boom
    assert g.step().timestep == g.timestep == 1
    assert g.__dict__["_mind_did_errors"] == 1
    g.__dict__["_mind_did"] = line
    with caplog.at_level(logging.ERROR, logger=LOG):
        td.deposit_step_deltas(g)
    assert "could not be told to the line" in caplog.text


# --------------------------------------------------------------------------- when it cannot write

def test_a_full_queue_is_counted_and_said_as_an_error(caplog):
    g, _ = _graph()
    _on(g)
    td.conduit_stats(g)["line_max"] = 3
    for _ in range(8):
        g.step()
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 3
    st = td.conduit_stats(g)
    assert st["steps_told"] == 8 and st["steps_lost_line_full"] == 5 and "5 steps were LOST" in caplog.text
    assert td.LINE_MAX >= 4 * 250, "four of the drain's idle batches fit"


def test_a_loss_inside_the_quiet_minute_stays_owed_and_is_said_after_it(caplog):
    """Review 4 M1: it was marked as said when the line was held back; with no later loss it never appeared."""
    g, _ = _graph()
    _on(g)
    st = td.conduit_stats(g)
    with caplog.at_level(logging.ERROR, logger=LOG):
        st["steps_lost_line_full"] = 1
        td.say_losses(g)
        st["steps_lost_line_full"] = 3
        td.say_losses(g)
        assert "1 steps were LOST" in caplog.text and "3 steps were LOST" not in caplog.text
        g.__dict__["_mind_conduit_said"]["steps_lost_line_full"] -= td.SAY_EVERY_S
        td.say_losses(g)
        assert "3 steps were LOST" in caplog.text
        n = len(caplog.records)
        g.__dict__["_mind_conduit_said"]["steps_lost_line_full"] -= td.SAY_EVERY_S
        td.say_losses(g)
    assert len(caplog.records) == n, "said once"


@pytest.mark.parametrize("on_the_file", [False, True])
def test_a_failed_append_is_said_and_never_tried_again(monkeypatch, caplog, on_the_file):
    """Review 2 W3: the wheel does not say whether the frame is there; a second append could tell the body one step twice."""
    g, _ = _graph()
    _on(g)
    for _ in range(3):
        g.step()
    real, calls = ng_tract.deposit_topology, []

    def fails_once(*a):
        calls.append(1)
        if on_the_file or len(calls) != 2:
            real(*a)
        if len(calls) == 2:
            open(td.conduit_path(), "wb").close()              # its reader consumed and emptied the file meanwhile
            raise OSError("fdatasync")
    monkeypatch.setattr(ng_tract, "deposit_topology", fails_once)
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 2
        assert td.deposit_step_deltas(g) == 0
    st = td.conduit_stats(g)
    assert st["entries_in_flight"] == 0 and len(calls) == 3 and st["appends_failed"] == 1 and st["entries_written"] == 2 and len(g.__dict__["_mind_did"]) == 0
    assert "the append of step 2" in caplog.text and "not tried again" in caplog.text
    assert [_raw(e)["timestep"] for e in _entries()] == [3]


def test_losses_are_said_while_a_drain_hangs(monkeypatch, caplog):
    g, _ = _graph()
    _on(g)
    td.conduit_stats(g)["line_max"] = 1
    inside, go = threading.Event(), threading.Event()
    monkeypatch.setattr(ng_tract, "deposit_topology", lambda *a: (inside.set(), go.wait(30)))
    g.step()
    t = threading.Thread(target=td.deposit_step_deltas, args=(g,), daemon=True)
    t.start()
    assert inside.wait(5)
    for _ in range(4):
        g.step()
    with caplog.at_level(logging.ERROR, logger=LOG):
        td.say_losses(g)                                       # from the host's other clock
    st = td.conduit_stats(g)
    assert (st["entries_in_flight"], st["in_flight_step"], st["entries_written"]) == (1, 1, 0), "off the queue, not answered: named"
    go.set()
    t.join(5)
    assert "steps were LOST" in caplog.text and st["entries_in_flight"] == 0


def test_a_file_that_cannot_be_looked_at_is_a_failure_not_an_empty_file(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("ET_TRACTS_DIR", str(blocker))
    g, _ = _graph()
    _on(g)
    g.step()
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 0
    st = td.conduit_stats(g)
    assert st["stat_errors"] == 1 and st["entries_written"] == 0 and len(g.__dict__["_mind_did"]) == 1
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def test_a_length_that_cannot_be_read_writes_nothing_and_keeps_the_steps(monkeypatch, caplog):
    g, _ = _graph()
    _on(g)
    g.step()
    td.deposit_step_deltas(g)
    g.step()
    real = os.stat

    def refused(p, *a, **k):
        if str(p) == td.conduit_path():
            raise PermissionError("no")
        return real(p, *a, **k)
    monkeypatch.setattr(td.os, "stat", refused)
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 0
    monkeypatch.setattr(td.os, "stat", real)
    assert td.conduit_stats(g)["stat_errors"] == 1 and "cannot be looked at" in caplog.text and len(_entries()) == 1, "not taken for an empty file"
    assert td.deposit_step_deltas(g) == 1 and [_raw(e)["timestep"] for e in _entries()] == [1, 2]


def test_the_bound_begins_and_ends_at_error_and_every_skipped_step_is_counted(monkeypatch, caplog):
    monkeypatch.setattr(td, "MIN_MAX_BYTES", 1000)
    g, _ = _graph()
    _on(g, mind_conduit_max_bytes=1500)
    with caplog.at_level(logging.ERROR, logger=LOG):
        for _ in range(30):
            g.step()
            td.deposit_step_deltas(g)
        st = td.conduit_stats(g)
        assert st["at_the_bound"] is True and st["at_the_bound_times"] == 1
        assert st["entries_written"] + st["entries_skipped_at_the_bound"] == 30
        assert os.path.getsize(td.conduit_path()) <= 1500
        assert len([r for r in caplog.records if "is at its bound" in r.getMessage()]) == 1, "said when it begins"
        skipped = st["entries_skipped_at_the_bound"]
        open(td.conduit_path(), "wb").close()                  # its reader empties it
        g.step()
        assert td.deposit_step_deltas(g) == 1 and st["at_the_bound"] is False
        assert "%d steps were NOT written" % skipped in caplog.text, "said when it ends, with the count"


def test_one_entry_larger_than_the_bound_is_named_and_the_next_ones_are_written(monkeypatch, caplog):
    monkeypatch.setattr(td, "MIN_MAX_BYTES", 1000)
    g, _ = _graph()
    line = _on(g, _store(10), mind_conduit_max_bytes=5000)
    line(_fired(10, 1))                                        # about 31 kB
    line(_fired(1, 2))
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 1
    st = td.conduit_stats(g)
    assert st["entries_larger_than_the_bound"] == 1 and st["at_the_bound"] is False
    assert "larger than the bound" in caplog.text and _raw(_entries()[0])["timestep"] == 2


@pytest.mark.parametrize("value,bound,refused", [
    (None, 64 << 20, False), ("", 64 << 20, False), ("0", 0, False), (0, 0, False), (1 << 20, 1 << 20, False),
    ("67108864", 64 << 20, False), (-5, 64 << 20, True), ("1000", 64 << 20, True), ("many", 64 << 20, True)])
def test_what_the_bound_means(value, bound, refused, caplog):
    got, problem = td.resolve_bound(value)
    assert got == bound and (problem is not None) == refused
    g, _ = _graph()
    with caplog.at_level(logging.INFO, logger=LOG):
        line = _on(g, mind_conduit_max_bytes=value)
    assert td.conduit_stats(g)["bound_bytes"] == bound and (line is None) == (bound == 0)
    assert ("REFUSED" in caplog.text) == refused, "said when the mind is built"
    assert ("NOT ARMED" in caplog.text and "0, no bound" in caplog.text) == (bound == 0), "no bound is over every cap of the wheel"


@pytest.mark.parametrize("cap,bound,armed", [("2097152", 2 << 20, True), ("2097151", 2 << 20, False), (None, 64 << 20, True), (None, (64 << 20) + 1, False),
                                             ("many", 64 << 20, True), ("5", 64 << 20, True), (" 3145728 ", 4 << 20, False)])
def test_the_conduit_does_not_arm_while_the_wheel_cuts_frames_it_may_write(monkeypatch, caplog, cap, bound, armed):
    """Review 5 H2: a last frame over the wheel's cap is cut as torn though its reader had acknowledged it."""
    monkeypatch.delenv("NG_TRACT_DRAIN_CHUNK_BYTES", raising=False) if cap is None else monkeypatch.setenv("NG_TRACT_DRAIN_CHUNK_BYTES", cap)
    g, _ = _graph()
    with caplog.at_level(logging.ERROR, logger=LOG):
        line = _on(g, mind_conduit_max_bytes=bound)
    g.step()
    assert (line is not None) == armed == (td.deposit_step_deltas(g) == 1)
    said = [r for r in caplog.records if "NOT ARMED" in r.getMessage()]
    assert len(said) == (0 if armed else 1) and all(str(bound) in r.getMessage() and str(td.wheel_frame_cap()) in r.getMessage() for r in said)


@pytest.mark.parametrize("over", [0, 1])
def test_the_real_wheel_cuts_a_last_frame_over_its_cap_and_no_other(over):
    """The rule wheel_frame_cap() stands for, held to the wheel itself: a new process with that cap makes its first append."""
    g, _ = _graph()
    _on(g)
    g.step()
    td.deposit_step_deltas(g)
    path = td.conduit_path()
    small = os.path.getsize(path)
    ng_tract.deposit_topology(b"x" * 500, "neurograph", [path])
    large = os.path.getsize(path) - small
    code = "import ng_tract, sys; ng_tract.deposit_topology(b'y', 'neurograph', [sys.argv[1]])"
    err = subprocess.run([sys.executable, "-c", code, path], check=True, capture_output=True, text=True, timeout=60,
                         env=dict(os.environ, NG_TRACT_DRAIN_CHUNK_BYTES=str(large - over))).stderr
    assert small < large and ("TORN TAIL repaired" in err) == bool(over)


def test_a_conduit_that_may_not_arm_is_not_switched_on_later_either(monkeypatch, caplog):
    g, _ = _graph()
    g.config["mind_conduit"] = False
    td.arm(g, None)
    monkeypatch.setenv("NG_TRACT_DRAIN_CHUNK_BYTES", "1000")
    g.config["mind_conduit"] = True
    with caplog.at_level(logging.ERROR, logger=LOG):
        assert td.deposit_step_deltas(g) == 0
    assert "NOT switched on" in caplog.text and g.__dict__["_mind_did"].queueing is False


def test_the_last_of_several_failed_appends_is_said_with_its_step(monkeypatch, caplog):
    """Review 5 M2: one line with the first count; the later ones had a count and no line."""
    g, _ = _graph()
    _on(g)
    monkeypatch.setattr(ng_tract, "deposit_topology", lambda *a: 1 / 0)
    for _ in range(4):
        g.step()
    with caplog.at_level(logging.ERROR, logger=LOG):
        td.deposit_step_deltas(g)
        assert caplog.text.count("the append of step") == 1 and "the append of step 1 " in caplog.text
        td.deposit_step_deltas(g)
        n = len(caplog.records)
        assert n == 1, "the quiet minute"
        g.__dict__["_mind_conduit_said"]["append"] -= td.SAY_EVERY_S
        td.deposit_step_deltas(g)                              # nothing queued any more, no new loss
        assert '"append"; 3 more of this kind since the last line, the first at step 2, the last at step 4' in caplog.text
        td.say_losses(g)
    assert len(caplog.records) == n + 1, "once"


def test_a_capture_keeps_the_step_it_holds(tmp_path):
    """The host's line at its exit names it. A step after the capture does not change it."""
    ng = _mind(tmp_path, mind_conduit=True)
    ng.graph.create_node(node_id="a")
    for _ in range(3):
        ng.graph.step()
    held = []
    real = ng.graph.capture_checkpoint
    ng.graph.capture_checkpoint = lambda **k: (held.append(ng.graph._step_lock._is_owned()), real(**k))[1]
    got = ng._capture_checkpoint_state()
    ng.graph.step()
    assert held == [True] and ng._step_at_capture == got["counts"]["timestep"] == 3 and ng.graph.timestep == 4


# --------------------------------------------------------------------------- the conduit changes nothing in the mind

_PRODUCTION = """
import os, random, sys
sys.path.insert(0, sys.argv[2])
import tonic_unified_scenario as sc
from openclaw_hook import NeuroGraphMemory
random.seed(1234)
conf = {"tonic": {"enabled": True, "latent_engine_enabled": False}, "peer_bridge": {"enabled": False}}
if sys.argv[3] != "absent":
    conf["mind_conduit"] = sys.argv[3] == "on"
ng = NeuroGraphMemory(workspace_dir=sys.argv[1], config=conf)
g = ng.graph
ids = ["n%02d" % i for i in range(40)]
for n in ids:
    g.create_node(node_id=n)
for a in ids:
    for b in random.sample(ids, 4):
        if a != b and g._find_synapse(a, b) is None:
            g.create_synapse(a, b, weight=random.uniform(0.05, 0.9), delay=random.randint(1, 4))
random.seed(99)
for t in range(12):
    for k in range(4):
        g.stimulate(ids[(t * 7 + k * 5) % len(ids)], 1.2)
    g.step()
    ng._tonic_thread.ouroboros_cycle()
    if sys.argv[3] == "on":
        import ng_topology_delta
        ng_topology_delta.deposit_step_deltas(g)
print("steps", g.timestep, "module", "ng_topology_delta" in sys.modules, "DIGEST", sc.digest(g, ng._tonic_thread))
"""
BASE_TREE = os.environ.get("MIND_CONDUIT_BASE_TREE", "")


def _production(tree, mode, tmp_path):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=tree, HF_HUB_OFFLINE="1")
    ws = str(tmp_path / ("%s-%s" % (os.path.basename(tree), mode)))
    out = subprocess.run([sys.executable, "-c", _PRODUCTION, ws, HERE, mode], cwd="/tmp", env=env, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    last = out.stdout.strip().splitlines()[-1]
    return last.split("DIGEST", 1)


def test_the_mind_built_by_its_host_is_the_same_mind_with_the_conduit_on(tmp_path):
    absent, off, on = (_production(ROOT, m, tmp_path) for m in ("absent", "false", "on"))
    assert absent[1] == off[1] == on[1], "telling what it did changes nothing in what the mind does"
    assert "module False" in absent[0] and "module True" in on[0], "absent: this module is not even imported"
    assert len(_entries()) == int(on[0].split()[1]), "every one of its steps is on the conduit"


@pytest.mark.skipif(not os.path.isdir(BASE_TREE), reason="MIND_CONDUIT_BASE_TREE (the branch's base, 3d540d2) not given")
def test_the_mind_is_the_bases_mind_with_the_key_absent_and_with_it_on(tmp_path):
    base = _production(BASE_TREE, "absent", tmp_path)[1]
    assert _production(ROOT, "absent", tmp_path)[1] == base and _production(ROOT, "on", tmp_path)[1] == base


def _scenario(tree, mode):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=tree, HF_HUB_OFFLINE="1")
    out = subprocess.run([sys.executable, os.path.join(HERE, "tonic_unified_scenario.py"), mode],
                         cwd="/tmp", env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(not os.path.isdir(BASE_TREE), reason="MIND_CONDUIT_BASE_TREE (the branch's base, 3d540d2) not given")
@pytest.mark.parametrize("mode", ["absent", "false", "on"])
def test_the_tonic_scenario_gives_the_bases_digest(mode):
    """The unified Tonic's own modes, with the conduit's key absent: the same digest on both trees."""
    assert _scenario(ROOT, mode) == _scenario(BASE_TREE, mode)


# --------------------------------------------------------------------------- measurements (run with -s)

def test_what_a_step_pays_and_what_an_entry_weighs(capsys):
    rows = []
    for n in (0, 10, 50, 100, 250, 1000):
        g, _ = _graph()
        line = _on(g, _store(n))
        for t in range(50):
            line(_fired(n, t))
        t0 = time.perf_counter()
        td.deposit_step_deltas(g)
        ms = (time.perf_counter() - t0) * 1000.0
        st = td.conduit_stats(g)
        rows.append((n, st["entry_bytes_max"], st["capture_ms_sum"] / 50, st["capture_ms_max"], ms / 50))
        assert st["entries_written"] + st["entries_skipped_at_the_bound"] == 50
    with capsys.disabled():
        for r in rows:
            print("MEASURE fired=%d frame_bytes=%d on_the_step_ms_mean=%.4f max=%.4f drain_ms_per_entry=%.2f" % r)
