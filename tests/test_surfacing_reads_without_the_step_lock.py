# ---- Changelog ----
# [2026-12-27 13:23] DudeMan CC (brief addendum 23, law review 23) -- the stress FORCES thread switches: the switch interval at its smallest, the garbage
#       collector run at every allocation it counts, objects with finalizers made all the while, cells whose firing history and
#       values are Python objects that run Python when a step uses them. On an engine that still takes the step lock for the reads
#       the lock is bypassed, so the same stress runs on it.
# [2026-12-27 13:13] DudeMan CC (Claude Opus 5.6, laptop; the parent's order of 12-27 13:10) -- CREATE
# What: (1) a surfacing gets its queue items while a step holds the step lock for a second (fails on the landed 51fe6cb: the queue is
#       refused after 0.2 s). (2) The three reads of the cause mark (scan, depths, sources) on many threads, with no lock, while the
#       mind steps, the Tonic drives, saves capture, recalls sweep and cells come and go: no step call fails, no read raises,
#       and it prints how many reads fell between two parts of one step. (3) A surfacing read holds nothing while Python runs; the
#       control: a read that does makes a step fail, and this rig sees it. (4) A read that fails is left out alone, counted.
# Why:  the landing put those reads under the step lock with a bounded wait; 5 of 17 surfacings lost their whole queue.
# How:  the real stores, the real step, the real Tonic drive. NG_STRESS_SECONDS (default 15) sets the length, NG_STRESS_NODES the size.
# -------------------
import collections
import gc
import os
import random
import sys
import threading
import time
import traceback

import pytest

import cc_ng_organism as org
import neuro_foundation as NF
import test_surfacing_selftune as T
from neuro_foundation import CheckpointMode, Graph

SCAN = NF.ng_tract.surfacing_scan


def _mind(monkeypatch, n=60, links=(), groups=0):
    for k in ("CC_NG_HOMEO_CAUSE_DEPTH", "CC_NG_HOMEO_CAUSE_WINDOW", "CC_NG_HE_EXPECT_ARRIVED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE", "1")
    monkeypatch.setenv("CC_NG_CAUSE_GROUPS", "1")
    monkeypatch.setenv("CC_NG_ARRIVE_IN_ORDER", "1")
    g = Graph(config={"native_propagation_enabled": True, "node_homeo_evidence_enabled": True,
                      "node_homeo_input_evidence_enabled": True, "syn_scale_evidence_enabled": True,
                      "he_habituation_enabled": True, "native_recall_enabled": True, "tonic_unified_step": True,
                      "surfacing_native_scan": True, "surfacing_mark_admit": True, "surfacing_selftune": True,
                      "surfacing_by_cause": True, "surfacing_one_place": True, "orphan_node_grace_period": 10 ** 9},
              native_node_store=True, native_hyperedge_store=True)
    for i in range(n):
        g.create_node("n%05d" % i)
    for a, b, w in links:
        g.create_synapse("n%05d" % a, "n%05d" % b, weight=w, delay=1)
    r = random.Random(3)
    for k in range(groups):
        g.create_hyperedge({"n%05d" % r.randrange(n) for _ in range(5)}, output_targets=["n%05d" % r.randrange(n)],
                           hyperedge_id="g%d" % k)
    assert org.cc_enable_cause(g) is True
    mon = T._mon(g)
    g.step()
    return g, org.cc_cause_mark(g), mon


def _stir(g, i, cause):
    nid = "n%05d" % i
    cur = 2.5 * float(g.nodes[nid].threshold)
    org.cc_cause_seed(g, [nid], [cur], source=cause, door="edge", hand="deposit")
    g.stimulate(nid, cur)


def test_a_surfacing_has_its_queue_items_while_a_step_holds_the_lock_for_a_second(monkeypatch):
    g, mark, mon = _mind(monkeypatch, links=[(1, 2, 3.0)])
    _stir(g, 1, "turn-a")
    g.step()
    assert "n00002" in g.step().fired_node_ids                  # brought up by what was stimulated: it belongs in the queue
    assert [e["node_id"] for e in mon.get_surfaced()] == ["n00002"]
    inside, go, asked = threading.Event(), threading.Event(), g._he_ps_to_native

    def slow():                                                 # a real step, a second long, in the middle of its work
        inside.set()
        go.wait(1.0)
        return asked()
    monkeypatch.setattr(g, "_he_ps_to_native", slow)
    t = threading.Thread(target=g.step)
    t.start()
    assert inside.wait(5)
    got = [e["node_id"] for e in mon.get_surfaced()]
    still = t.is_alive()
    go.set()
    t.join(10)
    assert still, "the step was over before the surfacing: nothing was tried"
    assert got == ["n00002"]


@pytest.mark.parametrize("fails", ["scan", "depths", "queue", "weights"])
def test_a_read_that_fails_is_left_out_alone_and_counted(monkeypatch, caplog, fails):
    """Each read of the queue raises what a borrow that is taken raises. The surfacing goes out with what the others gave."""
    g, mark, mon = _mind(monkeypatch, links=[(1, 2, 3.0), (1, 3, 3.0)])
    _stir(g, 1, "turn-a")
    g.step()
    assert {"n00002", "n00003"} <= set(g.step().fired_node_ids)
    warm = {"node_id": "n00003", "content": "warm", "score": 0.5}   # what the tuner's queue holds: warm, and here only there
    only = lambda items: [e for e in items if e["node_id"] == "n00002"]  # noqa: E731

    def broken(*a, **k):
        raise RuntimeError("Already mutably borrowed")
    fired = mon._native_surfaced
    monkeypatch.setattr(mon, "_native_surfaced", lambda k: only(fired(k) or []))
    monkeypatch.setattr(mon, "_selftune_surfaced", lambda k: [dict(warm)])
    assert [e["node_id"] for e in mon.get_surfaced()] == ["n00002", "n00003"]
    if fails == "scan":
        monkeypatch.setattr(NF.ng_tract, "surfacing_scan", _signed(broken))
    elif fails == "queue":
        monkeypatch.setattr(mon, "_selftune_surfaced", broken)
    elif fails == "weights":
        monkeypatch.setattr(mon, "tuned_weights", broken)
    else:
        class Mark:                                             # the graph's mark, but for the one question
            depths = broken
            sources = mark.sources
        real = mon._native_surfaced

        def native(k):
            got = real(k)
            mon._mark_in_force = Mark()
            return got
        monkeypatch.setattr(mon, "_native_surfaced", native)
    got = [e["node_id"] for e in mon.get_surfaced()]
    assert got == {"scan": ["n00003"], "depths": ["n00002"], "queue": ["n00002"], "weights": ["n00002", "n00003"]}[fails]
    assert mon.mark_ask_failed == 1 and any("the rest of the queue is shown" in r.getMessage() for r in caplog.records)


def _signed(fn):
    """`fn` with the text signature the monitor asks the real scan for."""
    class Scan:
        __text_signature__ = SCAN.__text_signature__

        def __call__(self, *a, **k):
            return fn(*a, **k)
    return Scan()


class _Life:
    """The mind at work on its own threads, every failure of a step call kept."""

    def __init__(self, g, mark):
        self.g, self.mark, self.stop = g, mark, threading.Event()
        self.failed, self.n, self.step_no, self.tid = [], collections.Counter(), 0, None
        real = g.step

        def step(*a, **k):
            with g._step_lock:
                self.step_no += 1
                self.tid = threading.get_ident()
                try:
                    return real(*a, **k)
                finally:
                    self.tid = None
        g.step = step

    def where(self):
        """(which step is under way, the line of Graph.step it stands at), or None between steps."""
        no, tid = self.step_no, self.tid
        f = sys._current_frames().get(tid) if tid else None
        while f is not None and f.f_code is not Graph.step.__code__:
            f = f.f_back
        return (no, f.f_lineno) if f is not None else None

    def run(self, name, body, pause=0.0):
        def loop():
            while not self.stop.is_set():
                try:
                    body()
                    self.n[name] += 1
                except BaseException as exc:  # noqa: BLE001 -- a Rust panic too
                    self.failed.append((name, type(exc).__name__, str(exc)[:160]))
                if pause:
                    time.sleep(pause)
        t = threading.Thread(target=loop, name=name, daemon=True)
        t.start()
        return t


class _Yields:
    """In a reference cycle and with a finalizer: the garbage collector runs Python, and other threads get in."""
    ended, over = 0, False

    def __init__(self):
        self.me = self

    def __del__(self):
        if not _Yields.over:                                    # what is left of them when the run is over goes quickly
            _Yields.ended += 1
            time.sleep(0)


class _History(NF.RingBuffer):
    """A firing history of a Python kind: the step's own append runs Python."""
    n = 0

    def append(self, x):
        _History.n += 1
        time.sleep(0)
        super().append(x)


class _Number:
    """A value the store cannot keep as a plain number: whoever takes it as one runs Python."""
    n = 0

    def __init__(self, x):
        self.x = x

    def __float__(self):
        _Number.n += 1
        time.sleep(0)
        return self.x

    def __mul__(self, o):
        return float(self) * o
    __rmul__ = __mul__


def _lost(g):
    d = g.synapses.delivery_stats() if hasattr(g.synapses, "delivery_stats") else ()
    return (int(g.hyperedges.cause_group_lost()), list(d))


def test_the_three_reads_and_the_mind_at_work_do_not_clash(monkeypatch, capsys):
    from tonic_thread import tonic_unified_drive
    secs, n = float(os.environ.get("NG_STRESS_SECONDS", "15")), int(os.environ.get("NG_STRESS_NODES", "600"))
    r = random.Random(11)
    g, mark, mon = _mind(monkeypatch, n=n, groups=n // 20,
                         links=[(*r.sample(range(n), 2), r.uniform(0.3, 1.6)) for _ in range(6 * n)])
    ids = ["n%05d" % i for i in range(n)]
    held = ids[::7]
    if hasattr(mon, "_mark_lock_take"):                         # the landed engine: its lock is bypassed, the rest is as it is
        monkeypatch.setattr(mon, "_mark_lock_take", lambda: None)
    life, lost0 = _Life(g, mark), _lost(g)
    reads, bad, between, at = collections.Counter(), [], collections.Counter(), collections.Counter()
    rows = [0]

    def stepper():
        rr = random.Random(time.perf_counter_ns())
        with g._step_lock:
            for _ in range(3):
                _stir(g, rr.randrange(n), "turn-%d" % rr.randrange(6))
        g.step()

    def hand_over():
        rr = random.Random(time.perf_counter_ns())
        with g._step_lock:
            ps = [[(ids[rr.randrange(n)], 2.0) for _ in range(5)] for _ in range(4)]
            g.synapses.arrive_hand(ps, 77 + rr.randrange(9), 1, 1, 0.0, 1)

    def tonic():
        rr = random.Random(time.perf_counter_ns())
        some = [ids[rr.randrange(n)] for _ in range(6)]
        tonic_unified_drive(g, some, [2.0] * 6, steps=5, source="tonic", door="thread")

    def save():
        with g._step_lock:
            for i in held:                                      # a save cannot write a value of the rig's own kind
                if not isinstance(g.nodes[i].intrinsic_excitability, float):
                    g.nodes[i].intrinsic_excitability = 1.0
            g.capture_checkpoint(mode=CheckpointMode.FULL, detach=True)

    def recall():
        rr = random.Random(time.perf_counter_ns())
        g.prime_and_propagate([ids[rr.randrange(n)] for _ in range(5)], [1.5] * 5, steps=3)

    def come_and_go():
        with g._step_lock:
            g.create_node("passing")
            g.remove_node("passing")

    def python_values():                                        # as they are used up by the steps they are put back
        with g._step_lock:
            for i in random.Random(time.perf_counter_ns()).sample(held, 20):
                g.nodes[i].spike_history = _History(100)
                g.nodes[i].intrinsic_excitability = _Number(1.0)

    def garbage():
        for _ in range(20):
            _Yields()

    def reading(kind, ask):
        def loop():
            while not life.stop.is_set():
                a = life.where()
                try:
                    got = ask()
                except BaseException as exc:  # noqa: BLE001 -- a Rust panic too
                    bad.append((kind, type(exc).__name__, str(exc)[:160]))
                    continue
                b = life.where()
                reads[kind] += 1
                time.sleep(0.0005)                               # the readers let the mind work
                if kind == "scan":
                    rows[0] += len(got[0])
                if a is not None and b is not None and a[0] == b[0]:
                    between[kind] += 1                           # it began and ended inside one step's hold of the lock
                    at[a[1]] += 1
        return loop
    some = ids[:40]
    asks = [("scan", lambda: SCAN(g.nodes, g.hyperedges, int(g.timestep), 0.95, 0.3, 0.5, 0.3, 0.2, 40, 0.3, 2.0, 10.0,
                                  mark=mark, source=7, one_place=True)),
            ("depths", lambda: mark.depths(g.nodes, some, int(g.timestep))),
            ("sources", lambda: mark.sources(g.nodes, some, int(g.timestep))),
            ("queue", g.nodes.sf_queue), ("get_surfaced", mon.get_surfaced), ("get_surfaced", mon.get_surfaced)]
    was, was_gc = sys.getswitchinterval(), gc.get_threshold()
    sys.setswitchinterval(1e-6)                                 # threads change hands as often as they can
    _Yields.over = False
    gc.collect()
    gc.freeze()                                                 # what was there before is not gone through each time
    gc.set_threshold(1)
    try:
        ts = [life.run("step", stepper), life.run("hand over", hand_over, 0.02), life.run("tonic", tonic, 0.005),
              life.run("save capture", save, 1.0), life.run("recall sweep", recall, 0.01), life.run("cells", come_and_go, 0.02),
              life.run("python values", python_values, 0.02), life.run("garbage", garbage, 0.002)]
        rs = [threading.Thread(target=reading(k, f), daemon=True) for k, f in asks]
        [t.start() for t in rs]
        time.sleep(secs)
        life.stop.set()
    finally:
        _Yields.over = True
        sys.setswitchinterval(was)
        gc.set_threshold(*was_gc)
        gc.unfreeze()
    [t.join(60) for t in ts + rs]
    stuck = {t.name: "".join(traceback.format_stack(sys._current_frames()[t.ident])[-3:]) for t in ts + rs if t.is_alive()}
    fire, mk = _line("_native(fired_ids, self.timestep"), _line("self.synapses.propagate_step(")
    part = {"before the cells fire": sum(v for k, v in at.items() if k <= fire),
            "fired, the mark not yet read": sum(v for k, v in at.items() if fire < k <= mk),
            "after the mark was read": sum(v for k, v in at.items() if k > mk)}
    with capsys.disabled():
        print("\nfinalizers run %d, histories appended to by a step %d, values taken through Python %d" % (_Yields.ended, _History.n, _Number.n))
        print("%d cells, %.0f s: work %s; steps in all %d\nreads %s (queue rows scanned out %d)\nof them inside one step %s: %s\n"
              "failed steps %d %s; reads that raised %d %s; mark-busy counts before %s after %s" % (
                  n, secs, dict(life.n), life.step_no, dict(reads), rows[0], dict(between), part, len(life.failed), life.failed[:3],
                  len(bad), bad[:3], lost0, _lost(g)))
    assert not stuck, "threads that did not end: %s" % stuck
    assert life.failed == [] and bad == []
    assert _lost(g)[0] == lost0[0] and mon.__dict__.get("mark_ask_failed", 0) == 0
    assert all(life.n[k] > 0 for k in ("step", "tonic", "save capture", "recall sweep", "hand over", "cells"))
    assert _Yields.ended > 0 and _History.n > 0 and _Number.n > 0, "the switches were not forced"
    assert rows[0] > 0 and all(between[k] > 0 for k in ("scan", "depths", "sources", "get_surfaced"))


def _line(text):
    import inspect
    src, first = inspect.getsourcelines(Graph.step)
    return first + max(i for i, l in enumerate(src) if text in l)


def _a_step_while(monkeypatch, read):
    """`read` is asked with a list of names that runs Python as it is read, and a step is taken meanwhile: what the step said."""
    g, mark, mon = _mind(monkeypatch)
    go, got = threading.Event(), []

    class Slow(collections.abc.Sequence):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            if i > 1:
                raise IndexError
            go.set()
            time.sleep(0.3)
            return "n00001"
    t = threading.Thread(target=lambda: got.append(read(g, mark, Slow())))
    t.start()
    assert go.wait(5)
    try:
        g.step()
        said = None
    except RuntimeError as exc:
        said = str(exc)
    t.join(10)
    assert len(got) == 1 and len(got[0]) == 2
    return said


@pytest.mark.parametrize("read", ["depths", "sources"])
def test_a_surfacing_read_holds_nothing_while_python_reads_its_arguments(monkeypatch, read):
    """[law review 23 (d)] Fails on the landed wheel d690e18: the step finds the mark held and raises."""
    assert _a_step_while(monkeypatch, lambda g, mark, ids: getattr(mark, read)(g.nodes, ids, 1)) is None


def test_a_read_that_does_hold_the_mark_while_python_runs_is_seen(monkeypatch):
    """(The rig's control.) `tags` is no surfacing read and holds the mark while its arguments are read: the step fails. If it
    did not, no case here could see a clash."""
    said = _a_step_while(monkeypatch, lambda g, mark, ids: mark.tags(g.nodes, ids, 1))
    assert said is not None and "mark" in said
