# ---- Changelog ----
# [2026-12-27] DudeMan CC (Claude Opus 5.6, laptop; brief addendum 26) -- was test_cc_drain_pacing.py. The node batch is gone from the
#   drain of the mind's own experience (the corpus callosum's pacing had been put on it by 81807e7 and docs 9703a6b4b); its tests went
#   with it. Kept: the receipt (the daemon's retry rule reads how a pass ended), the caller's lock, deposit only, and the drain being
#   byte-identical to e4ebf982, the module as it was BEFORE that pacing. Kept too: _cc_callosum_consolidate's loud failure (the merge's).
# What: a real Graph (tiny, in memory), run_conversational_dual_pass stubbed to make a KNOWN number of nodes a turn, tract bytes through
#   the real ng_tract. No checkpoint, no daemon, no embedder.
# -------------------
"""drain_ingest_tract: its receipt, its caller's lock, and its identity with the drain before the callosum's pacing."""
import logging
import os
import subprocess
import sys
import threading
import types
import importlib.util
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_WORKTREE))

BASE_COMMIT = "e4ebf982b1989fd9066d610b94853bc68bf70d37"

import cc_ng_organism  # noqa: E402
import cc_topology_merge  # noqa: E402
import ng_tract  # noqa: E402
from neuro_foundation import Graph  # noqa: E402

# Exec P379/#770 printed-path preamble: say exactly which files these tests exercise.
print("[P379/#770 preamble] cc_ng_organism     ->", Path(cc_ng_organism.__file__).resolve())
print("[P379/#770 preamble] cc_topology_merge  ->", Path(cc_topology_merge.__file__).resolve())
print("[P379/#770 preamble] worktree root      ->", _WORKTREE)


def test_module_under_test_resolves_inside_worktree():
    for mod in (cc_ng_organism, cc_topology_merge):
        p = Path(mod.__file__).resolve()
        assert _WORKTREE in p.parents, f"{mod.__name__} loaded from {p}, not from the worktree {_WORKTREE}"


# ---------------------------------------------------------------- helpers

class _SpyLock:
    """An RLock that records acquire/release so ordering is observable."""

    def __init__(self, events=None):
        self._l = threading.RLock()
        self.events = events if events is not None else []
        self.depth = 0

    def acquire(self, blocking=True, timeout=-1):
        ok = self._l.acquire(blocking, timeout)
        if ok:
            self.depth += 1
            self.events.append("acquire")
        return ok

    def release(self):
        self._l.release()
        self.depth -= 1
        self.events.append("release")

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False

    @property
    def held(self):
        return self.depth > 0


def _fake_dual_pass_factory(observed_lock=None, held_log=None):
    """Turn text is `label|n|mode`. Creates n nodes `label::i` (none if the label already landed -- content-hashed
    ids, an exact-repeat turn creates nothing). mode 'bound' wires them with synapses, 'unbound' leaves them bare."""

    def dual_pass(graph, vdb, text, emb, state):
        if held_log is not None and observed_lock is not None:
            held_log.append(observed_lock.held)
        label, n, mode = str(text).split("|")
        n = int(n)
        ids = [f"{label}::{i}" for i in range(n)]
        for nid in ids:
            if nid not in graph.nodes:
                graph.create_node(node_id=nid, metadata={"cc": True})
        if mode == "bound":
            for nid in ids[1:]:
                graph.create_synapse(ids[0], nid, weight=0.2)
        return True

    return dual_pass


@pytest.fixture
def rig(tmp_path, monkeypatch):
    import ng_embed
    monkeypatch.setattr(ng_embed, "embed", lambda text: text)
    monkeypatch.setattr(cc_ng_organism, "run_conversational_dual_pass", _fake_dual_pass_factory())
    g = Graph()
    g._concurrent_lock = _SpyLock()
    path = tmp_path / "turns.tract"

    def write(*turns):
        """turns: (label, n_nodes) or (label, n_nodes, mode)"""
        for t in turns:
            label, n = t[0], t[1]
            mode = t[2] if len(t) > 2 else "bound"
            ng_tract.deposit_experience(raw=f"{label}|{n}|{mode}".encode(), source="cc_gateway",
                                        tract_paths=[str(path)])

    def remaining():
        data = path.read_bytes() if path.exists() else b""
        return [e.content for e in ng_tract.TractReader(data)] if data else []

    return types.SimpleNamespace(graph=g, path=path, write=write, remaining=remaining,
                                 state={"last_forest_id": None}, tmp=tmp_path)


def _drain(rig, **kw):
    return cc_ng_organism.drain_ingest_tract(rig.graph, None, rig.state, tract_path=str(rig.path), **kw)


def test_consumed_bytes_are_exactly_the_removed_span(rig):
    rig.write(("a", 10), ("b", 10), ("c", 10), ("d", 10))
    original = rig.path.read_bytes()
    absorbed, consumed = _drain(rig, max_entries=3, receipt={}, return_consumed=True)
    assert absorbed == 3
    assert consumed + rig.path.read_bytes() == original   # byte-exact: nothing lost, nothing claimed twice
    assert consumed and rig.path.read_bytes()


# ---------------------------------------------------------------- the receipt

def test_receipt_is_reset_on_early_return_never_stale(rig):
    receipt = {"stale": True, "turns_taken": 9, "reason": "entries_cap_reached"}
    absorbed = _drain(rig, receipt=receipt)   # no tract file at all
    assert absorbed == 0
    assert receipt == {"turns_taken": 0, "reason": "no_batch"}


def test_the_receipt_says_how_many_turns_were_taken_and_why_the_pass_ended(rig):
    rig.write(("a", 30), ("b", 30), ("c", 30))
    receipt = {}
    assert _drain(rig, max_entries=2, receipt=receipt) == 2
    assert receipt == {"turns_taken": 2, "reason": "entries_cap_reached"} and len(rig.remaining()) == 1
    assert _drain(rig, receipt=receipt) == 1
    assert receipt == {"turns_taken": 1, "reason": "tract_exhausted"} and rig.remaining() == []


class _RaisingReceipt(dict):
    def __setitem__(self, k, v):
        raise RuntimeError("secret-detail-that-must-not-be-logged")

    def update(self, *a, **k):
        raise RuntimeError("secret-detail-that-must-not-be-logged")

    def clear(self):
        raise RuntimeError("secret-detail-that-must-not-be-logged")


def test_raising_receipt_changes_nothing_and_logs_class_only(rig, caplog):
    rig.write(("a", 10), ("b", 10), ("c", 10), ("d", 10))
    before = rig.path.read_bytes()
    with caplog.at_level(logging.DEBUG, logger=cc_ng_organism.logger.name):
        absorbed = _drain(rig, max_entries=3, receipt=_RaisingReceipt())
    assert absorbed == 3                                   # same result as with a good receipt
    assert len(rig.graph.nodes) == 30
    assert len(rig.remaining()) == 1                       # same truncation
    assert rig.path.read_bytes() != before
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "RuntimeError" in text and "secret-detail" not in text
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


# ---------------------------------------------------------------- P476(a): caller-locked, deposit-only

def test_drain_is_deposit_only_and_never_touches_the_callers_lock(rig, monkeypatch):
    held = []
    monkeypatch.setattr(cc_ng_organism, "run_conversational_dual_pass",
                        _fake_dual_pass_factory(rig.graph._concurrent_lock, held))
    consolidations = []
    monkeypatch.setattr(cc_ng_organism, "_cc_callosum_consolidate",
                        lambda *a, **k: consolidations.append(a) or True)
    rig.write(("a", 15), ("b", 15), ("c", 15))
    lock = rig.graph._concurrent_lock
    steps_before = rig.graph.timestep
    with lock:                                   # the CALLER holds it, exactly as the daemon's autosave does
        absorbed = _drain(rig, receipt={})
    assert absorbed == 3
    # The drain made ZERO acquire/release calls of its own: only the caller's pair.
    assert lock.events == ["acquire", "release"]
    # Every deposit ran while the caller's hold was in force (held for the deposit exactly as at the base).
    assert held and all(held)
    # Deposit-only: no step, no consolidation inside the drain.
    assert rig.graph.timestep == steps_before
    assert consolidations == []


def test_drain_default_return_types_unchanged(rig):
    rig.write(("a", 1))
    assert _drain(rig) == 1 and isinstance(_drain(rig), int)
    rig.write(("b", 1))
    out = _drain(rig, return_consumed=True)
    assert isinstance(out, tuple) and out[0] == 1 and isinstance(out[1], bytes)


def test_a_receipt_does_not_change_the_return_shape(rig):
    rig.write(("c", 1))
    out = _drain(rig, receipt={})
    assert out == 1 and isinstance(out, int)
    rig.write(("d", 1))
    out = _drain(rig, receipt={}, return_consumed=True)
    assert isinstance(out, tuple) and out[0] == 1 and isinstance(out[1], bytes)


# ---------------------------------------------------------------- P476(e): the DEBUG-swallow fix

class _StepBoom:
    """Minimal graph whose step() raises; the exception text is a canary that must never reach a log line."""
    timestep = 0

    def __init__(self):
        self._concurrent_lock = _SpyLock()
        self.calls = 0

    def step(self):
        self.calls += 1
        if self.calls >= 3:
            raise RuntimeError("canary-str-exc-must-not-be-logged")


def test_consolidate_failure_is_loud_with_class_name_and_still_returns_false(caplog, monkeypatch):
    monkeypatch.setenv("CC_CALLOSUM_LOCK_SLICE_STEPS", "25")
    g = _StepBoom()
    with caplog.at_level(logging.DEBUG, logger=cc_ng_organism.logger.name):
        result = cc_ng_organism._cc_callosum_consolidate(g, 10)
    assert result is False                                            # return value byte-identical
    loud = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert loud, "the consolidation failure was swallowed below WARNING (the silent class)"
    msg = "\n".join(r.getMessage() for r in loud)
    assert "RuntimeError" in msg
    assert "canary-str-exc" not in msg                                # class name only, never str(exc)
    assert not any(r.exc_info for r in loud)                          # no traceback carrying the message either


def test_consolidate_success_path_is_unchanged(caplog, monkeypatch):
    monkeypatch.setenv("CC_CALLOSUM_LOCK_SLICE_STEPS", "3")
    g = Graph()
    g._concurrent_lock = _SpyLock()
    t0 = g.timestep
    with caplog.at_level(logging.DEBUG, logger=cc_ng_organism.logger.name):
        assert cc_ng_organism._cc_callosum_consolidate(g, 7) is True
    assert g.timestep == t0 + 7
    # lock sliced 3+3+1, released between slices (3 acquire/release pairs), exactly as before
    assert g._concurrent_lock.events == ["acquire", "release"] * 3
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert cc_ng_organism._cc_callosum_consolidate(g, 0) is False     # idle_steps <= 0 -> no steps, False
    assert cc_ng_organism._cc_callosum_consolidate(None, 5) is False


# ---------------------------------------------------------------- byte-identity vs the base module

def _load_base_module(tmp_path):
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:cc_ng_organism.py"], cwd=str(_WORKTREE),
                         capture_output=True, check=True).stdout
    p = tmp_path / "cc_ng_organism_base_e4ebf982.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("cc_ng_organism_base_e4ebf982", str(p))
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolve string annotations through sys.modules[cls.__module__]; register before exec.
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return mod, p


def test_unset_parameters_are_byte_identical_to_the_base_module(tmp_path, monkeypatch):
    import ng_embed
    monkeypatch.setattr(ng_embed, "embed", lambda text: text)
    base, base_path = _load_base_module(tmp_path)
    print("[P379/#770 preamble] BASE module (git show %s) ->" % BASE_COMMIT[:8], base_path)
    assert base_path.parent == tmp_path
    for mod in (base, cc_ng_organism):
        monkeypatch.setattr(mod, "run_conversational_dual_pass", _fake_dual_pass_factory())
    assert base.drain_ingest_tract is not cc_ng_organism.drain_ingest_tract

    scenarios = [
        ("whole file", dict(), [("a", 10), ("b", 10), ("c", 10), ("d", 10)], True),
        ("max_entries=2", dict(max_entries=2), [("a", 3), ("b", 3), ("c", 3)], True),
        ("return_consumed", dict(return_consumed=True), [("a", 4), ("b", 4)], True),
        ("return_consumed+max_entries", dict(return_consumed=True, max_entries=1), [("a", 4), ("b", 4)], True),
        ("empty file", dict(), [], True),
        ("missing file", dict(), None, False),
    ]
    for name, kw, turns, create in scenarios:
        # ONE source tract per scenario (entries carry timestamps, so two independent writes differ in bytes);
        # base and tip each get a byte-identical copy.
        src_bytes = None
        if create:
            src = tmp_path / f"src_{name.replace(' ', '_').replace('+', '_').replace('=', '')}.tract"
            src.write_bytes(b"")
            for t in turns:
                ng_tract.deposit_experience(raw=f"{t[0]}|{t[1]}|bound".encode(), source="cc_gateway",
                                            tract_paths=[str(src)])
            src_bytes = src.read_bytes()
        outs = []
        for label, mod in (("base", base), ("tip", cc_ng_organism)):
            d = tmp_path / f"{name.replace(' ', '_').replace('+', '_').replace('=', '')}_{label}"
            d.mkdir()
            path = d / "turns.tract"
            if create:
                path.write_bytes(src_bytes)
            g = Graph()
            state = {"last_forest_id": None}
            ret = mod.drain_ingest_tract(g, None, state, tract_path=str(path), **kw)
            outs.append((ret, path.read_bytes() if path.exists() else None, sorted(g.nodes),
                         len(g.synapses), dict(state)))
        assert outs[0] == outs[1], f"tip diverges from base with params unset: {name}"

    # a corrupt file: parse failure -> file untouched, identical on both
    outs = []
    for label, mod in (("base", base), ("tip", cc_ng_organism)):
        d = tmp_path / f"corrupt_{label}"
        d.mkdir()
        path = d / "turns.tract"
        path.write_bytes(b"\xff\x00\x01garbage-not-a-tract")
        ret = mod.drain_ingest_tract(Graph(), None, {}, tract_path=str(path))
        outs.append((ret, path.read_bytes()))
    assert outs[0] == outs[1]
