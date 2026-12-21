# ---- Changelog ----
# [2026-10-23] Claude Code (Opus 5.5, laptop) — #920 finished on the retry tract (Josh "go ahead" 2026-10-23; Exec P497/P498/P503)
# What: tests for (1) the bounded retry -> durable append-only QUARANTINE on the retry tract (drain_ingest_tract max_retries),
#   (2) compute OUTSIDE the lock / commit INSIDE (prepare_ingest_tract + drain_ingest_tract prepared/prepared_only), and
#   (3) the vendored ng_embed split (prepare_dual_record + dual_record_outcome(prepared=)) keeping R3 atomicity.
# Why: P497 (bound, quarantine never discard, loud, compute outside / commit inside); the chief's literal count (attempts =
#   max_retries + 1).
# How: the drain tests use the REAL ng_tract writer/reader on tmp files and a FAKE ng_embed + fake dual pass (no model, no
#   network). The R3 tests use the REAL ng_embed class with its TID call replaced in-process (never the live TID) and the
#   embedding replaced by a deterministic fake. Nothing under ~/.claude is opened.
# [2026-12-20] DudeMan CC -- #1302: the bound does not count a retry while the phrase service is the one failing;
#   cc_drain_reoffer_quarantined puts set-aside turns back through the main tract.
# [2026-12-20, second review] DudeMan CC -- #1302 tests rewritten: each retry cycle is run AS THE DAEMON RUNS IT (one
# prepared turn at the head, per text, prepared only); brief recovery; known no-answer classes only; the real dual
# pass's landed count; ng_embed's per-thread class and status; diverted-copy cleanup; the re-offer's list written
# before the deposit, pending copies, came-back texts, a failing check, a failing list, two runs at once.
# -------------------
import hashlib
import inspect
import json
import logging
import os
import sys
import threading
import types

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

import pytest

import cc_ng_organism
import ng_tract

_REAL_HOME = os.path.expanduser("~")


def _safe(p):
    p = os.path.realpath(str(p))
    assert not p.startswith(os.path.join(_REAL_HOME, ".claude") + os.sep), p
    assert "plugins/neurograph" not in p, p
    return p


def _frame(tmp, text, n):
    p = _safe(tmp / ("f%d.tract" % n))
    if os.path.exists(p):
        os.remove(p)
    ng_tract.deposit_experience(raw=text.encode(), source="cc_gateway", tract_paths=[p])
    with open(p, "rb") as f:
        return f.read()


def _write(path, frames):
    with open(_safe(path), "wb") as f:
        f.write(b"".join(frames))
    return str(path)


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return b""


def _frames_of(data):
    out, off = [], 0
    r = ng_tract.TractReader(data)
    for _e in r:
        end = r.position()
        out.append(data[off:end])
        off = end
    return out


class _FakeNGEmbed:
    """Fake of the split ng_embed API (the signature check in prepared_dual_pass_supported reads `prepared`)."""
    calls = []
    lock = None
    seen_locked = []

    @classmethod
    def get_instance(cls):
        return cls()

    def embed_windows(self, text):
        return types.SimpleNamespace(windows=())

    def prepare_dual_record(self, content):
        _FakeNGEmbed.calls.append(content)
        if _FakeNGEmbed.lock is not None:
            _FakeNGEmbed.seen_locked.append(_FakeNGEmbed.lock.locked())
        if content.startswith("POISON"):
            return {"concepts": None, "tree_embeddings": [], "failure_class": "ReadTimeout"}
        return {"concepts": ["c"], "tree_embeddings": [[0.0]], "failure_class": None}

    def dual_record_outcome(self, ecosystem, content, embedding, target_id, success, strength=1.0, metadata=None,
                            *, windows=None, prepared=None):
        raise AssertionError("not used by the fake dual pass")


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = types.ModuleType("ng_embed")
    fake.embed = lambda text: [0.0]
    fake.NGEmbed = _FakeNGEmbed
    monkeypatch.setitem(sys.modules, "ng_embed", fake)
    monkeypatch.setattr(cc_ng_organism, "cc_gateway_tract_path",
                        lambda: (_ for _ in ()).throw(AssertionError("default tract path used")))
    _FakeNGEmbed.calls = []
    _FakeNGEmbed.lock = None
    _FakeNGEmbed.seen_locked = []
    with cc_ng_organism._DRAIN_TRY_MARK_LOCK:        # #1302: the marks and the landed count are per process
        cc_ng_organism._DRAIN_TRY_MARK.clear()
        cc_ng_organism._DRAIN_LANDED[0] = 0
    calls = []

    def dual(graph, vdb, text, emb, state, prepared=None):
        calls.append((text, prepared is not None))
        if prepared is not None:
            return bool(prepared.get("ok"))
        return not (text.startswith("POISON") or text.startswith("FALSE"))

    monkeypatch.setattr(cc_ng_organism, "run_conversational_dual_pass", dual)
    return types.SimpleNamespace(tmp=tmp_path, calls=calls)


def _drain(path, state=None, **kw):
    state = {"last_forest_id": None} if state is None else state
    r = cc_ng_organism.drain_ingest_tract(types.SimpleNamespace(nodes={}), None, state, tract_path=path, return_consumed=True, **kw)
    return r, state


def _retry_pass(path, state=None, max_retries=5, **kw):
    return _drain(path, state, hold_on_failure=True, retry_tract_path=path, max_retries=max_retries, **kw)


# ------------------------------------------------------------------ the bound, then quarantine
def test_bound_then_quarantine_after_max_retries_plus_one_attempts(env, caplog):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    state = {"last_forest_id": None}
    # attempt 1 was the main-tract failure that moved it here; retries 1..4 rotate, retry 5 quarantines
    for i in range(1, 5):
        _retry_pass(retry, state, max_retries=5)
        assert _read(retry) == poison, "retry %d must rotate, not drop" % i
        assert _read(retry + ".quarantine") == b""
        counts = json.load(open(retry + ".retries"))
        assert counts == {hashlib.sha256(poison).hexdigest(): i}
    _retry_pass(retry, state, max_retries=5)
    assert _read(retry) == b""                         # the tract moved past it
    assert _read(retry + ".quarantine") == poison      # WHOLE, byte-for-byte
    assert state["quarantined_total"] == 1
    assert json.load(open(retry + ".retries")) == {}   # its count ended
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    msg = errors[0].getMessage()
    assert "QUARANTINED" in msg and "class=ReadTimeout" not in msg   # fake dual pass: no prepared class here
    assert "after 6 attempts (= max_retries + 1), max_retries=5" in msg
    assert "turn=forest:" in msg and "entry:" + hashlib.sha256(poison).hexdigest()[:12] in msg
    assert "POISON" not in msg                         # never the text


def test_quarantine_error_carries_the_prepared_failure_class(env, caplog):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    state = {"last_forest_id": None}
    for _ in range(2):   # #1302: the first no-answer try is not counted; a turn lands elsewhere; the second is
        cache = {}
        cc_ng_organism.prepare_ingest_tract(retry, cache, max_entries=4)
        _retry_pass(retry, state, max_retries=1, prepared=cache, prepared_only=True)
        cc_ng_organism._drain_landed_note()
    err = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(err) == 1 and "class=ReadTimeout" in err[0]


def test_retry_count_is_durable_across_a_restart(env):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    for _ in range(2):
        _retry_pass(retry, {"last_forest_id": None}, max_retries=3)   # a fresh state each time = a restarted daemon
    assert _read(retry) == poison
    _retry_pass(retry, {"last_forest_id": None}, max_retries=3)
    assert _read(retry) == b"" and _read(retry + ".quarantine") == poison


def test_success_ends_the_count(env):
    good = _frame(env.tmp, "GOOD turn", 1)
    retry = _write(env.tmp / "retry.tract", [good])
    with open(retry + ".retries", "w") as f:
        json.dump({hashlib.sha256(good).hexdigest(): 3}, f)
    (n, consumed), _ = _retry_pass(retry)
    assert n == 1 and consumed == good and _read(retry) == b""
    assert json.load(open(retry + ".retries")) == {}


# ------------------------------------------------------------------ the quarantine file
def test_quarantine_is_append_only_and_idempotent(env):
    old = _frame(env.tmp, "OLD quarantined turn", 0)
    p1, p2 = _frame(env.tmp, "POISON one", 1), _frame(env.tmp, "POISON two", 2)
    retry = _write(env.tmp / "retry.tract", [p1, p2])
    with open(retry + ".quarantine", "wb") as f:
        f.write(old)
    _retry_pass(retry, max_retries=1)
    assert _read(retry + ".quarantine") == old + p1 + p2     # appended, never rewritten
    # crash between the quarantine fsync and the tract rewrite: the same frame comes round again
    retry2 = _write(env.tmp / "retry.tract", [p2])
    st = {"last_forest_id": None}
    _retry_pass(retry2, st, max_retries=1)
    assert _read(retry + ".quarantine") == old + p1 + p2     # not appended twice
    assert "quarantined_total" not in st                      # already present: not counted again


def test_quarantine_write_failure_rotates_and_never_drops(env, caplog, monkeypatch):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    monkeypatch.setattr(cc_ng_organism, "_drain_quarantine_frame", lambda p, f: (False, None, "OSError"))
    _retry_pass(retry, max_retries=1)
    assert _read(retry) == poison                              # still in the tract, whole
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(msgs) == 1 and "QUARANTINE FAILED" in msgs[0] and "quarantine_exc_type=OSError" in msgs[0]


def test_quarantine_fsyncs_file_and_directory_before_returning(env, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    path = _write(env.tmp / "t.tract", [])
    ok, stored, _ = cc_ng_organism._drain_quarantine_frame(path, b"abc")
    assert ok and stored == "appended" and len(synced) == 2
    ok, stored, _ = cc_ng_organism._drain_quarantine_frame(path, b"abc")
    assert ok and stored == "already_present" and len(synced) == 4   # synced again even when present


# ------------------------------------------------------------------ nothing is ever dropped
def test_nothing_dropped_mixed_pass(env):
    texts = ["GOOD a", "POISON b", "GOOD c", "POISON d", "GOOD e"]
    frames = [_frame(env.tmp, t, i) for i, t in enumerate(texts)]
    retry = _write(env.tmp / "retry.tract", frames)
    absorbed_total = 0
    for _ in range(4):
        (n, _c), _ = _retry_pass(retry, max_retries=2)
        absorbed_total += n
    left = _frames_of(_read(retry))
    quarantined = _frames_of(_read(retry + ".quarantine"))
    assert absorbed_total == 3
    assert sorted(left + quarantined) == sorted([frames[1], frames[3]])   # every failing frame is somewhere, whole
    assert quarantined == [frames[1], frames[3]]


def test_one_attempt_per_entry_per_pass_even_when_the_batch_exceeds_the_tract(env):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    _retry_pass(retry, max_retries=5, max_entries=8)
    assert [t for t, _ in env.calls] == ["POISON turn"]       # rotated to the end, but not re-attempted this pass


# ------------------------------------------------------------------ batch cap
def test_retry_batch_cap(env):
    frames = [_frame(env.tmp, "GOOD %d" % i, i) for i in range(6)]
    retry = _write(env.tmp / "retry.tract", frames)
    (n, consumed), _ = _retry_pass(retry, max_entries=4)
    assert n == 4 and consumed == b"".join(frames[:4]) and _read(retry) == b"".join(frames[4:])


# ------------------------------------------------------------------ off / default behaviour
def test_default_no_max_retries_rotates_without_bound_and_writes_no_sidecar(env):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    for _ in range(10):
        _drain(retry, hold_on_failure=True, retry_tract_path=retry)
    assert _read(retry) == poison
    assert not os.path.exists(retry + ".retries") and not os.path.exists(retry + ".quarantine")


def test_max_retries_on_the_main_pass_does_not_count(env):
    poison = _frame(env.tmp, "POISON turn", 1)
    main = _write(env.tmp / "turns.tract", [poison])
    retry = str(env.tmp / "retry.tract")
    _drain(main, hold_on_failure=True, retry_tract_path=retry, max_retries=1)
    assert _read(main) == b"" and _read(retry) == poison      # moved: attempt 1
    assert not os.path.exists(main + ".retries") and not os.path.exists(retry + ".retries")


def test_max_retries_without_hold_is_ignored(env):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    _drain(retry, retry_tract_path=retry, max_retries=1)   # hold off: the historical drop path, untouched by #920
    assert not os.path.exists(retry + ".quarantine") and not os.path.exists(retry + ".retries")


@pytest.mark.parametrize("bad", [0, -1, "5", True, 2.0])
def test_bad_max_retries_means_no_bound_with_one_warning(env, caplog, bad):
    poison = _frame(env.tmp, "POISON turn", 1)
    retry = _write(env.tmp / "retry.tract", [poison])
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    _retry_pass(retry, max_retries=bad)
    assert _read(retry) == poison and not os.path.exists(retry + ".quarantine")
    assert sum("max_retries is not a positive integer" in r.getMessage() for r in caplog.records) == 1


# ------------------------------------------------------------------ compute outside, commit inside
def test_prepared_only_stops_at_an_unprepared_turn_and_leaves_it_untouched(env):
    frames = [_frame(env.tmp, "GOOD %d" % i, i) for i in range(3)]
    path = _write(env.tmp / "turns.tract", frames)
    cache = {}
    s = cc_ng_organism.prepare_ingest_tract(path, cache, max_entries=2)
    assert s["prepared"] == 2 and s["supported"]
    rec = {}
    (n, consumed), _ = _drain(path, prepared=cache, prepared_only=True, receipt=rec, hold_on_failure=True)
    assert n == 2 and consumed == frames[0] + frames[1]
    assert _read(path) == frames[2] and rec["reason"] == "unprepared"
    assert env.calls == [("GOOD 0", True), ("GOOD 1", True)] and cache == {}   # used entries are removed


def test_prepared_only_with_hold_off_never_truncates_the_unprepared_turn(env):
    frames = [_frame(env.tmp, "GOOD %d" % i, i) for i in range(2)]
    path = _write(env.tmp / "turns.tract", frames)
    (n, consumed), _ = _drain(path, prepared={}, prepared_only=True)
    assert n == 0 and consumed == b"" and _read(path) == b"".join(frames)


def test_tid_runs_outside_the_lock_and_the_commit_inside(env):
    """The TID/embed compute (prepare) runs with the lock FREE; the drain under the lock calls no TID at all."""
    lock = threading.RLock()
    _FakeNGEmbed.lock = types.SimpleNamespace(locked=lambda: lock._is_owned())
    frames = [_frame(env.tmp, "GOOD %d" % i, i) for i in range(3)]
    path = _write(env.tmp / "turns.tract", frames)
    cache = {}
    cc_ng_organism.prepare_ingest_tract(path, cache, max_entries=3)        # no lock
    n_prepare_calls = len(_FakeNGEmbed.calls)
    with lock:
        (n, _c), _ = _drain(path, prepared=cache, prepared_only=True, hold_on_failure=True)
    assert n == 3
    assert n_prepare_calls == 3 and len(_FakeNGEmbed.calls) == 3           # nothing extracted under the lock
    assert _FakeNGEmbed.seen_locked == [False, False, False]


def test_prepare_stop_on_failure_bounds_tid_failures_to_one_per_pass(env):
    frames = [_frame(env.tmp, t, i) for i, t in enumerate(["POISON a", "POISON b", "GOOD c"])]
    path = _write(env.tmp / "retry.tract", frames)
    cache = {}
    s = cc_ng_organism.prepare_ingest_tract(path, cache, max_entries=3, stop_on_failure=True)
    assert s["failed"] == 1 and s["examined"] == 1 and s["classes"] == {"ReadTimeout": 1}
    # the drain then attempts exactly the one prepared (failed) turn and stops at the next
    (n, _c), _ = _retry_pass(path, max_retries=5, prepared=cache, prepared_only=True)
    assert n == 0 and _frames_of(_read(path)) == [frames[1], frames[2], frames[0]]


def test_prepare_skips_cached_successes_and_the_defer_size(env):
    frames = [_frame(env.tmp, "GOOD " + "x" * 50, 1), _frame(env.tmp, "GOOD short", 2)]
    path = _write(env.tmp / "turns.tract", frames)
    cache = {}
    s = cc_ng_organism.prepare_ingest_tract(path, cache, max_entries=4, defer_over_bytes=20)
    assert s["examined"] == 1 and _FakeNGEmbed.calls == ["GOOD short"]
    s = cc_ng_organism.prepare_ingest_tract(path, cache, max_entries=4, defer_over_bytes=20)
    assert s["cached"] == 1 and s["prepared"] == 0 and len(_FakeNGEmbed.calls) == 1


def test_prepare_never_writes_the_tract(env):
    frames = [_frame(env.tmp, "GOOD %d" % i, i) for i in range(2)]
    path = _write(env.tmp / "turns.tract", frames)
    before = os.stat(path)
    cc_ng_organism.prepare_ingest_tract(path, {}, max_entries=2)
    assert _read(path) == b"".join(frames) and os.stat(path).st_mtime_ns == before.st_mtime_ns


def test_prepare_unsupported_ng_embed_reports_unsupported(env, monkeypatch):
    mod = types.ModuleType("ng_embed")
    mod.NGEmbed = type("Old", (), {"dual_record_outcome": lambda self, ecosystem, content: None})
    monkeypatch.setitem(sys.modules, "ng_embed", mod)
    assert cc_ng_organism.prepared_dual_pass_supported() is False
    assert cc_ng_organism.prepare_ingest_tract(str(env.tmp / "x"), {}, 3)["supported"] is False


# ------------------------------------------------------------------ the vendored split + R3 (real ng_embed class)
@pytest.fixture
def real_embed(monkeypatch):
    sys.modules.pop("ng_embed", None)
    import importlib
    ne = importlib.import_module("ng_embed")
    assert os.path.realpath(ne.__file__).startswith(_REPO + os.sep)
    inst = ne.NGEmbed.__new__(ne.NGEmbed)
    ne.NGEmbed.__init__(inst, {"tid_endpoint": "http://127.0.0.1:9/never"})   # unroutable: the TID call is replaced below
    inst.embed_batch = lambda texts, **k: [[float(len(t))] for t in texts]
    return ne, inst


class _Eco:
    def __init__(self):
        self.writes = []

    def record_outcome(self, embedding, target_id, success, strength=1.0, metadata=None):
        self.writes.append(target_id)
        return {"ok": True}


def test_prepare_dual_record_is_pure_and_commit_writes_the_same(real_embed, monkeypatch):
    ne, inst = real_embed
    monkeypatch.setattr(inst, "_tid_extract_window", lambda content: ["alpha", "beta"])
    prep = inst.prepare_dual_record("some text")
    assert prep["concepts"] == ["alpha", "beta"] and prep["failure_class"] is None
    eco_a, eco_b = _Eco(), _Eco()
    monkeypatch.setattr(inst, "_tid_extract_window", lambda content: (_ for _ in ()).throw(AssertionError("TID in commit")))
    ra = inst.dual_record_outcome(eco_a, "some text", [0.0], "t", True, prepared=prep)
    monkeypatch.setattr(inst, "_tid_extract_window", lambda content: ["alpha", "beta"])
    rb = inst.dual_record_outcome(eco_b, "some text", [0.0], "t", True)
    assert eco_a.writes == eco_b.writes                       # the prepared commit writes exactly what the single call does
    assert eco_a.writes[0] == "t" and {"t::tree::alpha", "t::tree::beta"} <= set(eco_a.writes)
    assert ra["tree_ids"] == rb["tree_ids"]


def test_r3_prepared_failure_writes_nothing_and_names_the_class(real_embed, monkeypatch, caplog):
    ne, inst = real_embed
    import requests

    def boom(*a, **k):
        raise requests.exceptions.ReadTimeout("SECRET")
    monkeypatch.setattr(requests, "post", boom)
    prep = inst.prepare_dual_record("some text")
    assert prep == {"concepts": None, "tree_embeddings": [], "failure_class": "ReadTimeout", "failure_status": None}
    assert inst.stats["dual_pass"]["last_failure_class"] == "ReadTimeout"
    eco = _Eco()
    caplog.set_level(logging.WARNING, logger="ng_embed")
    with pytest.raises(ne.DualPassIncompleteError):
        inst.dual_record_outcome(eco, "some text", [0.0], "t", True, prepared=prep)
    assert eco.writes == []                                              # R3: no forest-only deposit
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "last_failure=ReadTimeout" in msg and "SECRET" not in msg


def test_r3_prepared_length_mismatch_writes_nothing(real_embed):
    ne, inst = real_embed
    eco = _Eco()
    with pytest.raises(ne.DualPassIncompleteError):
        inst.dual_record_outcome(eco, "x", [0.0], "t", True,
                                 prepared={"concepts": ["a", "b"], "tree_embeddings": [[0.0]], "failure_class": None})
    assert eco.writes == []


def test_default_dual_record_outcome_signature_unchanged_for_old_callers(real_embed):
    ne, _inst = real_embed
    p = inspect.signature(ne.NGEmbed.dual_record_outcome).parameters
    assert p["prepared"].kind is inspect.Parameter.KEYWORD_ONLY and p["prepared"].default is None
    assert list(p)[:8] == ["self", "ecosystem", "content", "embedding", "target_id", "success", "strength", "metadata"]


# ------------------------------------------------------------------ R3 on a REAL graph (real dual pass, TID replaced in-process)
@pytest.fixture
def real_graph(monkeypatch, tmp_path):
    sys.modules.pop("ng_embed", None)
    import importlib
    ne = importlib.import_module("ng_embed")
    monkeypatch.setattr(ne.NGEmbed, "_tid_extract_window", lambda self, content: ["alpha concept", "beta concept"])
    from openclaw_hook import NeuroGraphMemory
    ng = NeuroGraphMemory(workspace_dir=str(tmp_path / "ws"),
                          config={"tonic": {"enabled": False}, "peer_bridge": {"enabled": False}})
    return ne, ng


def _counts(ng):
    return len(ng.graph.nodes), len(ng.graph.synapses), len(ng.graph.hyperedges)


def test_r3_real_graph_prepared_failure_leaves_the_graph_untouched(real_graph, monkeypatch):
    ne, ng = real_graph
    monkeypatch.setattr(ne.NGEmbed, "_tid_extract_window", lambda self, content: None)
    text = "a turn whose extraction times out"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert prep["ok"] is False and prep["failure_class"] == "extraction_failed"
    before = _counts(ng)
    state = {"last_forest_id": None}
    assert cc_ng_organism.run_conversational_dual_pass(
        ng.graph, ng.vector_db, text, prep["embedding"], state, prepared=prep) is False
    assert _counts(ng) == before and state == {"last_forest_id": None}


def test_r3_real_graph_prepared_commit_equals_the_single_call(real_graph, tmp_path):
    ne, ng = real_graph
    from openclaw_hook import NeuroGraphMemory
    ng2 = NeuroGraphMemory(workspace_dir=str(tmp_path / "ws2"),
                           config={"tonic": {"enabled": False}, "peer_bridge": {"enabled": False}})
    text = "the same turn, prepared outside the lock or computed inline"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert prep["ok"] is True
    a = cc_ng_organism.run_conversational_dual_pass(ng.graph, ng.vector_db, text, prep["embedding"],
                                                     {"last_forest_id": None}, prepared=prep)
    from ng_embed import embed
    b = cc_ng_organism.run_conversational_dual_pass(ng2.graph, ng2.vector_db, text, embed(text),
                                                     {"last_forest_id": None})
    assert a is b is True
    ids_a = sorted(n for n in ng.graph.nodes if str(n).startswith("cc:conv::"))
    ids_b = sorted(n for n in ng2.graph.nodes if str(n).startswith("cc:conv::"))
    assert ids_a == ids_b and len(ids_a) >= 3      # forest + both trees, identical ids either way


# ------------------------------------------------------------------ #1302: a service that gives no answer is not the turn's fault
@pytest.fixture
def landed(env):
    """A clean landed-turn count and no marks. The env fixture replaces the dual pass, so a test says a turn landed
    elsewhere by calling cc_ng_organism._drain_landed_note() (what the real dual pass does on its True return)."""
    with cc_ng_organism._DRAIN_TRY_MARK_LOCK:
        cc_ng_organism._DRAIN_TRY_MARK.clear()
        cc_ng_organism._DRAIN_LANDED[0] = 0
    yield cc_ng_organism._drain_landed_note
    with cc_ng_organism._DRAIN_TRY_MARK_LOCK:
        cc_ng_organism._DRAIN_TRY_MARK.clear()
        cc_ng_organism._DRAIN_LANDED[0] = 0


def _dcycle(retry, state, cls, status=None, max_retries=5, ok=False):
    """One retry cycle AS THE DAEMON RUNS IT: only the turn at the head was prepared (the prepare stops at its first
    failure), and the drain is per text, prepared-only, four entries at most. So one attempt a cycle."""
    frames = _frames_of(_read(retry))
    if not frames:
        return None
    prep = {"ok": ok, "failure_class": None if ok else cls, "failure_status": status}
    return _retry_pass(retry, state, max_retries=max_retries, per_text=True, prepared_only=True, max_entries=4,
                       prepared={cc_ng_organism._drain_frame_key(frames[0]): prep})


def _counts_file(retry):
    return json.load(open(retry + ".retries")) if os.path.exists(retry + ".retries") else {}


@pytest.mark.parametrize("n_turns", [1, 2, 4])
def test_1302_no_answer_retries_are_never_counted_in_an_outage(env, landed, caplog, n_turns):
    frames = [_frame(env.tmp, "turn %d" % i, i) for i in range(n_turns)]
    retry = _write(env.tmp / "retry.tract", frames)
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    state = {"last_forest_id": None}
    for _ in range(12 * n_turns):                    # every turn tried twelve times, nothing landing anywhere
        _dcycle(retry, state, "HTTPError", 503)
    assert _read(retry + ".quarantine") == b""
    assert sorted(_frames_of(_read(retry))) == sorted(frames)
    assert _counts_file(retry) == {}
    assert state["retries_uncounted_total"] == 12 * n_turns
    assert len(env.calls) == 12 * n_turns            # one attempt a cycle, the daemon's own rate
    msgs = [r.getMessage() for r in caplog.records]
    assert any("retry NOT counted" in m and "class=HTTPError status=503" in m for m in msgs)
    assert not any("turn 0" in m for m in msgs)


def test_1302_one_landing_in_a_brief_recovery_buys_one_counted_failure_only(env, landed):
    f = [_frame(env.tmp, "healthy turn", 1)]
    retry = _write(env.tmp / "retry.tract", f)
    state = {"last_forest_id": None}
    _dcycle(retry, state, "ConnectionError")         # outage
    landed()                                         # the line comes back for one turn
    _dcycle(retry, state, "ConnectionError")         # down again: this one is counted (a landing was seen)
    for _ in range(8):
        _dcycle(retry, state, "ConnectionError")     # nothing has landed since: not counted
    assert _read(retry + ".quarantine") == b"" and _read(retry) == f[0]
    assert list(_counts_file(retry).values()) == [1]
    assert state["retries_uncounted_total"] == 9


def test_1302_two_bad_turns_on_a_working_service_are_quarantined(env, landed):
    frames = [_frame(env.tmp, "bad a", 1), _frame(env.tmp, "bad b", 2)]
    retry = _write(env.tmp / "retry.tract", frames)
    state = {"last_forest_id": None}
    for _ in range(10):                              # the service ANSWERED; the answers were unusable
        _dcycle(retry, state, "ExtractionUnreadableError")
    assert sorted(_frames_of(_read(retry + ".quarantine"))) == sorted(frames) and _read(retry) == b""
    assert state.get("retries_uncounted_total", 0) == 0


def test_1302_a_turn_that_never_gets_an_answer_is_counted_once_per_landing_seen(env, landed):
    f = [_frame(env.tmp, "times out", 1)]
    retry = _write(env.tmp / "retry.tract", f)
    state = {"last_forest_id": None}
    _dcycle(retry, state, "ReadTimeout")             # first try in this process: nothing to go on, not counted
    for _ in range(5):
        landed()                                     # someone else's turn landed in between
        _dcycle(retry, state, "ReadTimeout")
    assert _read(retry + ".quarantine") == f[0]
    assert state["retries_uncounted_total"] == 1
    assert cc_ng_organism._DRAIN_TRY_MARK == {}      # the mark ended with the turn


def test_1302_only_known_no_answer_failures_are_excused():
    na = cc_ng_organism._drain_no_answer_class
    for cls in ("ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "SSLError"):
        assert na(cls) is True, cls
    for st in (429, 500, 502, 503, 504, "503"):
        assert na("HTTPError", st) is True, st
    for st in (None, 400, 404, 413, 422, "x"):
        assert na("HTTPError", st) is False, st      # the service refused THIS turn, or said nothing usable
    for cls in ("JSONDecodeError", "KeyError", "IndexError", "ValueError", "SomethingNew", "", None,
                "ExtractionCutOffError", "ExtractionUnreadableError", "extraction_failed", "commit_failed",
                "prepare_raised:RuntimeError", "prepare_raised:ConnectionError"):
        assert na(cls) is False, cls


def test_1302_answers_that_are_malformed_and_local_failures_count_as_before(env, landed):
    for n, (cls, st) in enumerate((("prepare_raised:RuntimeError", None), ("commit_failed", None),
                                   ("extraction_failed", None), ("JSONDecodeError", None), ("KeyError", None),
                                   ("HTTPError", 422), ("HTTPError", None))):
        f = [_frame(env.tmp, "local %d" % n, n)]
        retry = _write(env.tmp / ("r_%d.tract" % n), f)
        state = {"last_forest_id": None}
        for _ in range(5):
            _dcycle(retry, state, cls, st)
        assert _read(retry + ".quarantine") == f[0], cls
        assert state.get("retries_uncounted_total", 0) == 0


def test_1302_the_mark_ends_when_the_turn_lands(env, landed):
    f = [_frame(env.tmp, "lands later", 1)]
    retry = _write(env.tmp / "retry.tract", f)
    state = {"last_forest_id": None}
    _dcycle(retry, state, "HTTPError", 502)
    assert len(cc_ng_organism._DRAIN_TRY_MARK) == 1
    _dcycle(retry, state, None, ok=True)
    assert _read(retry) == b"" and cc_ng_organism._DRAIN_TRY_MARK == {}


def test_1302_switch_off_is_the_old_count(env, landed, monkeypatch):
    monkeypatch.setenv("CC_NG_DRAIN_OUTAGE_AWARE", "0")
    frames = [_frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn b", 2)]
    retry = _write(env.tmp / "retry.tract", frames)
    state = {"last_forest_id": None}
    for _ in range(10):
        _dcycle(retry, state, "HTTPError", 503)
    assert sorted(_frames_of(_read(retry + ".quarantine"))) == sorted(frames)


def test_1302_a_copy_sent_straight_to_quarantine_takes_its_count_and_mark_with_it(env, landed):
    a1, a2 = _frame(env.tmp, "same text", 1), _frame(env.tmp, "same text", 2)
    retry = str(env.tmp / "retry.tract")
    key = "text:" + cc_ng_organism._drain_text_key("same text")
    state = {"last_forest_id": None}
    # two waiting frames, one pass allowed to move one: the count and the mark stay (a frame still waits)
    _write(retry, [a1, a2])
    _write(retry + ".quarantine", [_frame(env.tmp, "same text", 3)])
    json.dump({key: 3}, open(retry + ".retries", "w"))
    cc_ng_organism._DRAIN_TRY_MARK[key] = 0
    _retry_pass(retry, state, per_text=True, prepared_only=True, max_entries=1, prepared={})
    assert _counts_file(retry) == {key: 3} and key in cc_ng_organism._DRAIN_TRY_MARK
    # the last waiting frame leaves by the copy rule: both end
    _retry_pass(retry, state, per_text=True, prepared_only=True, max_entries=4, prepared={})
    assert _read(retry) == b"" and _counts_file(retry) == {} and cc_ng_organism._DRAIN_TRY_MARK == {}
    assert len(_frames_of(_read(retry + ".quarantine"))) == 3
    assert env.calls == []                           # none of them was attempted


# ------------------------------------------------------------------ #1302 on the REAL dual pass and the REAL ng_embed
def test_1302_the_real_dual_pass_counts_a_landed_turn_and_only_a_landed_turn(real_graph, monkeypatch):
    ne, ng = real_graph
    n0 = cc_ng_organism._DRAIN_LANDED[0]
    text = "a turn that lands with phrases"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert cc_ng_organism.run_conversational_dual_pass(
        ng.graph, ng.vector_db, text, prep["embedding"], {"last_forest_id": None}, prepared=prep) is True
    assert cc_ng_organism._DRAIN_LANDED[0] == n0 + 1
    monkeypatch.setattr(ne.NGEmbed, "_tid_extract_window", lambda self, content: [])
    text = "a turn the service found nothing in"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert prep["ok"] is True
    assert cc_ng_organism.run_conversational_dual_pass(
        ng.graph, ng.vector_db, text, prep["embedding"], {"last_forest_id": None}, prepared=prep) is True
    assert cc_ng_organism._DRAIN_LANDED[0] == n0 + 2            # an empty answer is still a landed turn
    monkeypatch.setattr(ne.NGEmbed, "_tid_extract_window", lambda self, content: None)
    text = "a turn whose extraction fails"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert cc_ng_organism.run_conversational_dual_pass(
        ng.graph, ng.vector_db, text, prep["embedding"], {"last_forest_id": None}, prepared=prep) is False
    assert cc_ng_organism._DRAIN_LANDED[0] == n0 + 2


def test_1302_a_turn_rolled_back_after_its_first_write_is_not_counted_as_landed(real_graph, monkeypatch):
    ne, ng = real_graph
    n0 = cc_ng_organism._DRAIN_LANDED[0]

    def boom(*a, **k):
        raise RuntimeError("bind failed")
    monkeypatch.setattr(cc_ng_organism, "_cc_bind_conversational_topology", boom)
    text = "a turn whose bind fails after the deposits"
    prep = cc_ng_organism.prepare_conversational_dual_pass(text)
    assert cc_ng_organism.run_conversational_dual_pass(
        ng.graph, ng.vector_db, text, prep["embedding"], {"last_forest_id": None}, prepared=prep) is False
    assert cc_ng_organism._DRAIN_LANDED[0] == n0


def test_1302_the_real_prepare_reports_its_own_calls_class_and_status_per_thread(real_graph, monkeypatch):
    ne, ng = real_graph
    import threading
    import requests
    emb = ne.NGEmbed.get_instance()
    monkeypatch.setattr(ne.NGEmbed, "_tid_extract_window", lambda self, c: self._tid_extract_window_once(c))
    gate = threading.Barrier(2)

    class _Resp:
        status_code = 503

    def post(url, json=None, timeout=None):
        text = json["messages"][1]["content"]
        gate.wait(timeout=10)                        # both calls are in flight together
        if "SLOW" in text:
            raise requests.exceptions.ReadTimeout("no answer")
        raise requests.exceptions.HTTPError("bad gateway", response=_Resp())
    monkeypatch.setattr(requests, "post", post)
    got = {}

    def run(name, text):
        got[name] = emb.prepare_dual_record(text)
    ts = [threading.Thread(target=run, args=("slow", "SLOW turn")), threading.Thread(target=run, args=("down", "other turn"))]
    [t.start() for t in ts]
    [t.join(20) for t in ts]
    assert (got["slow"]["concepts"], got["slow"]["failure_class"], got["slow"]["failure_status"]) == (None, "ReadTimeout", None)
    assert (got["down"]["concepts"], got["down"]["failure_class"], got["down"]["failure_status"]) == (None, "HTTPError", 503)


# ------------------------------------------------------------------ #1302: putting set-aside turns back
@pytest.fixture
def qdir(env, monkeypatch):
    monkeypatch.setenv("CC_NG_DRAIN_COPY_WINDOW_S", "0.0001")     # the quarantined stamps are older than the window
    return types.SimpleNamespace(retry=str(env.tmp / "retry.tract"), main=_safe(env.tmp / "main.tract"))


def _ledger(retry):
    p = retry + ".quarantine.reoffered"
    return json.load(open(p)) if os.path.exists(p) else {}


def test_1302_reoffer_end_to_end_as_the_daemon_takes_it(env, qdir, caplog):
    a, b = _frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn b", 2)
    _write(qdir.retry + ".quarantine", [a, a, b])
    before = _read(qdir.retry + ".quarantine")
    caplog.set_level(logging.WARNING, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["read"], out["reoffered"], out["skipped_duplicate"], out["failed"], out["stopped"]) == (3, 2, 1, 0, 0)
    assert _read(qdir.retry + ".quarantine") == before            # the record is untouched
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a", "turn b"]
    assert not any("turn a" in r.getMessage() for r in caplog.records)
    # the daemon's own main pass: prepare outside the lock against the quarantine, then drain per text, prepared only
    cache = {}
    s = cc_ng_organism.prepare_ingest_tract(qdir.main, cache, 4, quarantine_base=qdir.retry)
    assert s["prepared"] == 2 and s["quarantined_skipped"] == 0   # neither new entry is treated as a copy
    _drain(qdir.main, hold_on_failure=True, retry_tract_path=qdir.retry, per_text=True, prepared_only=True,
           prepared=cache)
    assert _read(qdir.main) == b"" and _read(qdir.retry) == b"" and _read(qdir.retry + ".quarantine") == before
    assert [c[0] for c in env.calls] == ["turn a", "turn b"]
    again = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)   # a second run offers nothing twice
    assert again["reoffered"] == 0 and again["already_reoffered"] == 2 and _read(qdir.main) == b""


def test_1302_reoffer_waits_out_the_copy_window(env):
    a = _frame(env.tmp, "fresh turn", 1)
    retry = str(env.tmp / "retry.tract")
    _write(retry + ".quarantine", [a])
    main = _safe(env.tmp / "main.tract")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(retry, main)       # default window: 30 minutes
    assert out["too_recent"] == 1 and out["reoffered"] == 0 and _read(main) == b""
    assert _ledger(retry) == {}


@pytest.mark.parametrize("where", ["main", "retry"])
def test_1302_reoffer_waits_while_a_copy_of_the_text_still_waits_in_a_tract(env, qdir, where):
    a = _frame(env.tmp, "turn a", 1)
    _write(qdir.retry + ".quarantine", [a])
    waiting = _write(qdir.main if where == "main" else qdir.retry, [_frame(env.tmp, "turn a", 2)])
    held = _read(waiting)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert out["pending_copy"] == 1 and out["reoffered"] == 0 and _ledger(qdir.retry) == {}
    assert _read(waiting) == held


def test_1302_a_text_that_came_back_to_the_quarantine_after_its_offer_is_offered_again(env, qdir):
    import time as _t
    old, new = _frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn a", 2)
    json.dump({cc_ng_organism._drain_frame_key(old): ["done", _t.time() - 60.0]},
              open(qdir.retry + ".quarantine.reoffered", "w"))
    _write(qdir.retry + ".quarantine", [old, new])                         # `new` was set aside AFTER that offer
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert out["reoffered"] == 1 and out["came_back"] == 1 and out["already_reoffered"] == 0
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]


def test_1302_a_failed_check_on_one_turn_does_not_lose_the_record_of_the_others(env, qdir, caplog):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn b", 2)])
    kb = cc_ng_organism._drain_text_key("turn b")

    def known(k):
        if k == kb:
            raise FileNotFoundError("the mind's copy is gone")
        return False
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=known)
    assert (out["reoffered"], out["known_check_failed"], out["stopped"]) == (1, 1, 0)
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["done"]
    assert any("already in the mind FAILED" in r.getMessage() for r in caplog.records)
    os.remove(qdir.main)                                                   # the daemon took turn a
    again = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: k != kb)
    assert (again["already_reoffered"], again["reoffered"]) == (1, 1)      # a (landed) is not deposited twice; b now is
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn b"]


def test_1302_when_the_list_cannot_be_written_nothing_is_deposited_and_the_run_stops(env, qdir, monkeypatch, caplog):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn b", 2)])

    def no_save(rpath, done):
        raise OSError("disk full")
    monkeypatch.setattr(cc_ng_organism, "_drain_reoffered_save", no_save)
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["stopped"]) == (0, 1) and _read(qdir.main) == b""
    assert any("STOPPED" in r.getMessage() and "NOT deposited" in r.getMessage() for r in caplog.records)


def test_1302_a_failed_deposit_is_taken_back_out_of_the_list(env, qdir, monkeypatch):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])

    def no_deposit(*a, **k):
        raise OSError("tract not writable")
    monkeypatch.setattr(ng_tract, "deposit_experience", no_deposit)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["failed"], out["stopped"]) == (0, 1, 0) and _read(qdir.main) == b""
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]        # never taken out: settled by the next run
    monkeypatch.undo()
    monkeypatch.setenv("CC_NG_DRAIN_COPY_WINDOW_S", "0.0001")
    blind = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (blind["unresolved"], blind["reoffered"]) == (1, 0) and _read(qdir.main) == b""   # cannot tell without the check
    seen = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False)
    assert seen["reoffered"] == 1 and [v[0] for v in _ledger(qdir.retry).values()] == ["done"]
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]


def test_1302_a_deposit_that_raises_after_writing_the_frame_is_not_deposited_twice(env, qdir, monkeypatch):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    real = ng_tract.deposit_experience

    def wrote_then_raised(*a, **k):
        real(*a, **k)
        raise OSError("sync failed after the write")
    monkeypatch.setattr(ng_tract, "deposit_experience", wrote_then_raised)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["failed"]) == (1, 0)
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["done"]
    os.remove(qdir.main)                                                   # the daemon landed and consumed it
    again = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: True)
    assert again["reoffered"] == 0 and _read(qdir.main) == b""


def test_1302_a_flush_that_fails_after_the_deposit_keeps_the_offer_recorded(env, qdir, monkeypatch, caplog):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])

    def no_fsync(path):
        raise OSError("fsync failed")
    monkeypatch.setattr(cc_ng_organism, "_drain_fsync_path", no_fsync)
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert out["reoffered"] == 1 and [v[0] for v in _ledger(qdir.retry).values()] == ["open"]   # not surely on disk
    assert out["flush_failed"] == 1                                # counted, not only logged (eighth outside review)
    assert any("could not be flushed" in r.getMessage() for r in caplog.records)
    still = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)     # the flush still fails
    assert (still["reoffered"], still["unresolved"]) == (0, 1)
    assert len(list(ng_tract.TractReader(_read(qdir.main)))) == 1                   # and nothing is deposited twice
    monkeypatch.undo()
    monkeypatch.setenv("CC_NG_DRAIN_COPY_WINDOW_S", "0.0001")
    os.remove(qdir.main)                                                            # a power cut lost the frame
    lost = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False)
    assert lost["reoffered"] == 1 and [v[0] for v in _ledger(qdir.retry).values()] == ["done"]
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]


def test_1302_a_done_turn_that_is_nowhere_is_reported_and_offered_only_on_request(env, qdir, caplog):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    assert cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)["reoffered"] == 1
    os.remove(qdir.main)                                    # it landed, then the mind was lost before its save
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    rep = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False)
    assert (rep["done_not_in_mind"], rep["reoffered"]) == (1, 0) and _read(qdir.main) == b""
    assert any("reoffer_done_if_absent" in r.getMessage() for r in caplog.records)
    go = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False,
                                                     reoffer_done_if_absent=True)
    assert go["reoffered"] == 1 and [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]


def test_1302_an_open_offer_of_a_came_back_text_is_made_again_from_the_same_frame(env, qdir, monkeypatch):
    import time as _t
    first = _sframe(env.tmp, "same words", 1, "cc_gateway.user")
    _t.sleep(0.05)
    offered_at = _t.time()
    _t.sleep(0.05)
    later = _sframe(env.tmp, "same words", 2, "cc_gateway.self")
    _write(qdir.retry + ".quarantine", [first, later])
    json.dump({cc_ng_organism._drain_frame_key(first): ["done", offered_at]},
              open(qdir.retry + ".quarantine.reoffered", "w"))
    real = ng_tract.deposit_experience

    def no_deposit(*a, **k):
        raise OSError("tract not writable")
    monkeypatch.setattr(ng_tract, "deposit_experience", no_deposit)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["failed"]) == (0, 1)
    monkeypatch.setattr(ng_tract, "deposit_experience", real)
    nxt = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False)
    assert nxt["reoffered"] == 1
    assert [(e.content, e.source) for e in ng_tract.TractReader(_read(qdir.main))] == [("same words", "cc_gateway.self")]


def test_1302_a_list_write_that_fails_after_its_rename_does_not_shut_the_turn_out(env, qdir, monkeypatch):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    real = cc_ng_organism._drain_reoffered_save

    def saved_then_raised(rpath, done):
        real(rpath, done)
        raise OSError("directory flush failed")
    monkeypatch.setattr(cc_ng_organism, "_drain_reoffered_save", saved_then_raised)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["stopped"]) == (0, 1) and _read(qdir.main) == b""
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]        # the list DID take the entry
    monkeypatch.setattr(cc_ng_organism, "_drain_reoffered_save", real)
    nxt = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False)
    assert nxt["reoffered"] == 1 and [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]


def test_1302_a_done_record_that_cannot_be_written_is_settled_not_repeated(env, qdir, monkeypatch):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    real = cc_ng_organism._drain_reoffered_save
    n = {"i": 0}

    def second_fails(rpath, done):
        n["i"] += 1
        if n["i"] == 2:
            raise OSError("disk full")
        real(rpath, done)
    monkeypatch.setattr(cc_ng_organism, "_drain_reoffered_save", second_fails)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["stopped"]) == (1, 1)
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]
    nxt = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)     # the frame still waits: settled
    assert (nxt["settled"], nxt["reoffered"]) == (1, 0)
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["turn a"]
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["done"]


def test_1302_a_settlement_that_cannot_be_recorded_is_counted(env, qdir, monkeypatch):
    """Eighth outside review: the SETTLEMENT write (an open offer found waiting, marked done) failing, not the first done."""
    a = _frame(env.tmp, "turn a", 1)
    _write(qdir.retry + ".quarantine", [a])
    json.dump({cc_ng_organism._drain_frame_key(a): ["open", 1.0]}, open(qdir.retry + ".quarantine.reoffered", "w"))
    _write(qdir.main, [_frame(env.tmp, "turn a", 2)])               # its frame waits: the offer can be settled

    def no_save(rpath, done):
        raise OSError("disk full")
    monkeypatch.setattr(cc_ng_organism, "_drain_reoffered_save", no_save)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["settle_unrecorded"], out["reoffered"]) == (1, 0)
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]


def test_1302_a_turn_written_behind_a_torn_first_frame_is_not_called_done(env, qdir, caplog):
    """Eighth outside review: the main tract holds ONE half-written frame (no whole frame for the writer's repair to
    measure from). The put-back's append lands behind it where no reader reaches it: the offer must stay open."""
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1), _frame(env.tmp, "turn b", 2)])
    whole = _frame(env.tmp, "a turn the gateway was writing when the power went", 3)
    with open(qdir.main, "wb") as f:
        f.write(whole[:len(whole) - 9])
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    reachable = [e.content for e in ng_tract.TractReader(_read(qdir.main))]
    if "turn a" in reachable:                                       # the writer repaired the tract: then done is true
        assert out["not_readable"] == 0 and out["reoffered"] == 2
        return
    assert (out["not_readable"], out["stopped"], out["reoffered"]) == (1, 1, 1)   # stopped at the first; b not offered
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]
    assert any("a reader" in r.getMessage() and "cannot reach it" in r.getMessage() for r in caplog.records)


def test_1302_a_read_back_that_fails_is_not_reported_as_a_damaged_tract(env, qdir, monkeypatch, caplog):
    """Ninth outside review: the check after the deposit raising is a failed READ; the frame may be fine."""
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    real = cc_ng_organism._drain_pending_text_keys
    n = {"i": 0}

    def second_read_fails(*paths):
        n["i"] += 1
        if n["i"] == 2:
            raise OSError("read failed")
        return real(*paths)
    monkeypatch.setattr(cc_ng_organism, "_drain_pending_text_keys", second_read_fails)
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["readback_failed"], out["not_readable"], out["stopped"]) == (1, 0, 1)
    assert [v[0] for v in _ledger(qdir.retry).values()] == ["open"]
    assert not any("damaged" in r.getMessage() for r in caplog.records)
    monkeypatch.undo()
    monkeypatch.setenv("CC_NG_DRAIN_COPY_WINDOW_S", "0.0001")
    nxt = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)     # the frame waits: settled, not repeated
    assert (nxt["settled"], nxt["reoffered"]) == (1, 0)
    assert len(list(ng_tract.TractReader(_read(qdir.main)))) == 1


def test_1302_the_very_frame_left_in_both_files_by_a_kill_is_reported_and_goes_straight_back(env, qdir):
    """Ninth outside review: the daemon was killed after writing a turn to the quarantine and before trimming it from the
    retry tract, so the IDENTICAL frame is in both. The put-back does not offer it (a copy waits), and the drain sends that
    copy straight back (same stamp). So pending_copy is a turn NOT put back: the caller must not call the run complete."""
    a = _frame(env.tmp, "turn a", 1)
    _write(qdir.retry + ".quarantine", [a])
    _write(qdir.retry, [a])
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["pending_copy"], out["reoffered"]) == (1, 0) and _ledger(qdir.retry) == {}
    cache = {}
    s = cc_ng_organism.prepare_ingest_tract(qdir.retry, cache, 4, quarantine_base=qdir.retry)
    assert s["prepared"] == 0 and s["quarantined_skipped"] == 1     # the drain will not attempt it: it is a copy


def _sframe(tmp, text, n, source):
    p = _safe(tmp / ("s%d.tract" % n))
    if os.path.exists(p):
        os.remove(p)
    ng_tract.deposit_experience(raw=text.encode(), source=source, tract_paths=[p])
    return _read(p)


def test_1302_a_came_back_text_is_offered_from_the_frame_set_aside_after_the_offer(env, qdir):
    import time as _t
    first = _sframe(env.tmp, "same words", 1, "cc_gateway.user")
    _t.sleep(0.05)
    offered_at = _t.time()
    _t.sleep(0.05)
    later = _sframe(env.tmp, "same words", 2, "cc_gateway.self")
    _write(qdir.retry + ".quarantine", [first, later])
    json.dump({cc_ng_organism._drain_frame_key(first): ["done", offered_at]},
              open(qdir.retry + ".quarantine.reoffered", "w"))
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["came_back"]) == (1, 1)
    assert [(e.content, e.source) for e in ng_tract.TractReader(_read(qdir.main))] == [("same words", "cc_gateway.self")]


def test_1302_two_runs_at_once_deposit_each_turn_once(env, qdir):
    import threading
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn %d" % i, i) for i in range(6)])
    outs = []
    ts = [threading.Thread(target=lambda: outs.append(cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)))
          for _ in range(4)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert sum(o["reoffered"] for o in outs) == 6
    assert sorted(e.content for e in ng_tract.TractReader(_read(qdir.main))) == ["turn %d" % i for i in range(6)]


def test_1302_reoffer_skips_what_the_mind_already_holds_and_older_turns(env, qdir):
    a, b = _frame(env.tmp, "known turn", 1), _frame(env.tmp, "unknown turn", 2)
    _write(qdir.retry + ".quarantine", [a, b])
    known = {cc_ng_organism._drain_text_key("known turn")}
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: k in known)
    assert out["already_in_mind"] == 1 and out["reoffered"] == 1
    assert [e.content for e in ng_tract.TractReader(_read(qdir.main))] == ["unknown turn"]
    far = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, since_ts=4e9)
    assert far["reoffered"] == 0 and far["skipped_older"] == 2


def test_1302_reoffer_with_no_quarantine_file_does_nothing(env):
    out = cc_ng_organism.cc_drain_reoffer_quarantined(str(env.tmp / "none.tract"), _safe(env.tmp / "main.tract"))
    assert out["reoffered"] == 0 and out["failed"] == 0 and out["stopped"] == 0


# ---- fifth review: the list is keyed by the stored frame and file order, never by a clock
def test_1302_a_forced_reoffer_of_a_lost_turn_uses_the_frame_that_was_offered(env, qdir):
    first, later = _sframe(env.tmp, "same words", 1, "cc_gateway.user"), _sframe(env.tmp, "same words", 2, "cc_gateway.self")
    _write(qdir.retry + ".quarantine", [first, later])
    assert cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)["reoffered"] == 1
    os.remove(qdir.main)                                    # it landed, then was lost before the mind saved
    go = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main, already_known=lambda k: False,
                                                     reoffer_done_if_absent=True)
    assert go["reoffered"] == 1
    assert [(e.content, e.source) for e in ng_tract.TractReader(_read(qdir.main))] == [("same words", "cc_gateway.self")]


def test_1302_a_clock_set_back_does_not_make_an_offered_frame_look_newly_set_aside(env, qdir, monkeypatch):
    import time as _t
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    real = _t.time
    monkeypatch.setattr(cc_ng_organism.time, "time", lambda: real() - 86400.0)     # the clock went back a day
    assert cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)["reoffered"] == 1
    os.remove(qdir.main)                                                            # the daemon landed it
    again = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (again["reoffered"], again["already_reoffered"]) == (0, 1) and _read(qdir.main) == b""


def test_1302_the_quarantine_is_read_only_once_the_lock_is_held(env, qdir, monkeypatch):
    a = _frame(env.tmp, "turn a", 1)
    _write(qdir.retry + ".quarantine", [a])
    import fcntl
    real_flock = fcntl.flock
    later = _sframe(env.tmp, "turn a", 2, "cc_gateway.self")

    def flock_then_append(fd, op):
        real_flock(fd, op)
        with open(qdir.retry + ".quarantine", "ab") as f:    # the daemon sets a newer frame aside as we wait
            f.write(later)
    monkeypatch.setattr(fcntl, "flock", flock_then_append)
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert out["reoffered"] == 1
    assert [e.source for e in ng_tract.TractReader(_read(qdir.main))] == ["cc_gateway.self"]


def test_1302_a_list_of_any_other_shape_stops_the_run(env, qdir, caplog):
    _write(qdir.retry + ".quarantine", [_frame(env.tmp, "turn a", 1)])
    json.dump({cc_ng_organism._drain_text_key("turn a"): [1.0, "open"]}, open(qdir.retry + ".quarantine.reoffered", "w"))
    caplog.set_level(logging.ERROR, logger="cc_ng_organism")
    out = cc_ng_organism.cc_drain_reoffer_quarantined(qdir.retry, qdir.main)
    assert (out["reoffered"], out["stopped"]) == (0, 1) and _read(qdir.main) == b""
    assert any("STOPPED" in r.getMessage() for r in caplog.records)
