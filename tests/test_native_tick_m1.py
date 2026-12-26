# ---- Changelog ----
# [2026-12-25 15:40] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25) -- case (2) with the count on states the draw
#   What: the native count now DRAWS a cell's places among partners of one step (law ruling 12b; arrival design s13;
#     landed 12-25, Josh: "Land it"); the pre-port engine gave them in the store's order, so the eight count-on
#     cases could not be byte-equal to it any more. A third deliberate difference, levelled like the other two:
#     the count-on comparison with the pre-port engine is made with the feed stating NO steps, which the count
#     places in the given order (its own declared path, counted feeds_without_steps) -- every byte must still be
#     equal. New case (2b): with the steps stated the draw IS made (same_step_draws > 0), the run is the same
#     twice byte for byte, and it is NOT the given-order run (so (2) and (2b) are not one test said twice).
#   Why: the comparison is not loosened: what is levelled is one named rule, and its effect is asserted beside it.
# [2026-11-16] DudeMan CC — second review (Grok 4.7, on ng-tract-rs 89f3ab4 / NG 08167ff), two test minors: case (7)
#   now requires an open receiver prediction to MISS (the book's outcomes), not only to leave the table; case (9)
#   counts the native calls of each run (sys.setprofile), so the Rust path is shown to have been taken.
# [2026-11-14 evening] DudeMan CC — case (9): the surprise window handed over inside Rust (PredictionBook.
#   surprise_window_to) ends byte-equal to the list path (window_ids -> cofire_tally_set_window).
# [2026-11-14] DudeMan CC — #1221 review minors (plan §6f): case (8) the novel-event log's append through the view keeps
#   the engine's 1000 -> 500 cap; the restore (the setter) keeps whatever the file held.
# [2026-11-13] DudeMan CC (Claude Fable 5.2, laptop) -- native tick piece 1 (punch #1221): the engine against itself
#   before the port.
# What: the engine on this branch (predictions, confirmations and misses in ng_tract.PredictionBook) beside the engine
#       at ec3c1f5 (the same passes in Python), loaded from git: twin runs, final checkpoints byte for byte.
# Why:  plan docs/superpowers/plans/2026-11-13-native-tick-m1-prediction-miss-path.md §3 and §7.
# How:  the oracle is `git show ec3c1f5:neuro_foundation.py` (tests.test_hyperedge_store_h2._load). Two differences are
#       deliberate and are levelled here so that everything else must be equal: (1) a pair of nodes joined by two
#       synapses resolves to the lowest row (the oracle's walk of a set of ids follows the process's str hash order:
#       punch #1223), so the oracle gets the same rule; (2) #1222's three extra keys on an open receiver prediction are
#       switched off for the byte comparison and tested on their own below.
#       [2026-11-13, first version] before the engine was edited this file ran the book through a shim that replaced
#       two methods of an unedited twin (15 cases byte-identical); the engine edit replaced the shim.
# -------------------
import os
import random
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import neuro_foundation as NF  # noqa: E402
from tests import test_hyperedge_store_h2 as H2   # noqa: E402
from tests import test_sleep_p1 as P1              # noqa: E402
from tests import test_sprout_1050 as T1050        # noqa: E402
from tests import test_stability_s as S            # noqa: E402
from tests import test_stability_s18 as S18        # noqa: E402

HAVE_BOOK = hasattr(NF.ng_tract, "PredictionBook")
pytestmark = pytest.mark.skipif(not HAVE_BOOK, reason="installed ng_tract has no PredictionBook")

PREPORT_REV = os.environ.get("NG_NATIVE_TICK_M1_PREPORT_REV", "ec3c1f5")
PRE = H2._load(PREPORT_REV, "nf_native_tick_m1_preport") if HAVE_BOOK else None


def _find_first(self, pre_id, post_id):
    sid = self.synapses.find_first(pre_id, post_id)
    return self.synapses.get(sid) if sid is not None else None


@pytest.fixture(autouse=True)
def _levelled(monkeypatch):
    if PRE is not None:
        monkeypatch.setattr(PRE.Graph, "_find_synapse", _find_first)
    monkeypatch.setattr(NF.Graph, "_PB_SAVE_RECEIVER_PART", False)


def _restore(mod, b):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.msgpack")
        with open(p, "wb") as f:
            f.write(b)
        g = mod.Graph(native_node_store=True)
        g.restore(p)
        return g


# ---------------------------------------------------------------------------
# (1) receiver on (S18), with and without the corrected DiffPC (S19)
# ---------------------------------------------------------------------------

@S18.needs_recv
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("s19", [False, True])
def test_receiver_whole_run_equals_the_preport_engine(seed, s19):
    start = H2.built(seed)
    t = S.Pair(S18.restore_as(PRE, "native", start), S18.restore_as(NF, "native", start), seed)
    extra = {"diffpc_receiver_enabled": True} if s19 else {}
    t.op("keys", lambda g: g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON, **extra)))
    S.drive(t, random.Random(seed), 25, sleep_every=True)
    g = t.b.g
    assert g._recv_stats["registered"] > 0
    assert g._total_predictions_confirmed + g._total_predictions_errors > 0          # not vacuous
    assert S18._state_rows(t.a.g) == S18._state_rows(t.b.g)
    assert S18.ckpt(t.a.g) == S18.ckpt(t.b.g)


# ---------------------------------------------------------------------------
# (2) source-side with the co-firing tally (the live daemon's path), with and without listeners
# ---------------------------------------------------------------------------

def _run(mod, start, act, seed, cfg, heard):
    g = _restore(mod, start)
    g.config.update(cfg)
    log = T1050._heard(g) if heard else []
    out = P1.seeded(seed, lambda rng: act(g, rng), uuid_stream=1)
    return P1.ckpt_bytes(g), out, log, g


@T1050.needs_window
@pytest.mark.parametrize("seed", P1.SEEDS)
@pytest.mark.parametrize("heard", [False, True])
@pytest.mark.parametrize("tally", [True, False])
def test_source_side_whole_run_equals_the_preport_engine(monkeypatch, seed, heard, tally):
    start = P1.built_bytes(seed)
    cfg = dict(T1050.DISUSE, prediction_threshold=0.5)   # the workload's weights predict (default bar 3.0)
    if tally:
        cfg.update(T1050.TALLY)
        # (3) [2026-12-25] law ruling 12b: the native count draws a cell's places among partners of ONE step; the
        # pre-port engine gave them in the store's order. Levelled: the feed states no steps, and the count then
        # places in the given order (counted). The draw itself is case (2b) below.
        monkeypatch.setattr(NF, "_cofire_tally_takes_steps", lambda _s: False)
    act = T1050.tally_workload(30) if tally else _plain_workload(30)
    a, (la, _), ea, ga = _run(PRE, start, act, seed, cfg, heard)
    b, (lb, _), eb, gb = _run(NF, start, act, seed, cfg, heard)
    assert gb._total_predictions_errors == ga._total_predictions_errors > 0          # misses really happened
    assert ea == eb and (len(ea) > 0) == heard                                       # every event, with its ids
    assert ga._novel_sequence_log == list(gb._novel_sequence_log)
    P1.compare(la, lb, [], [], a, b)
    if tally and hasattr(gb.synapses, "cofire_tally_draw_seed"):
        st = gb.synapses.provisional_stats()
        assert st["feeds_without_steps"] > 0 and st["same_step_draws"] == 0          # levelled: no draw was made


# (2b) [2026-12-25] the count on, the steps stated: the draw (law ruling 12b)
@T1050.needs_window
@pytest.mark.parametrize("seed", P1.SEEDS)
@pytest.mark.parametrize("heard", [False, True])
def test_source_side_with_the_count_on_the_places_are_drawn_and_the_run_is_the_same_twice(monkeypatch, seed, heard):
    if not hasattr(NF.ng_tract.SynapseStore, "cofire_tally_draw_seed"):
        pytest.skip("ng_tract whose count places in the store's order (no draw)")
    start = P1.built_bytes(seed)
    cfg = dict(T1050.DISUSE, prediction_threshold=0.5)
    cfg.update(T1050.TALLY)
    act = T1050.tally_workload(30)
    a, (la, _), ea, ga = _run(NF, start, act, seed, cfg, heard)
    b, (lb, _), eb, gb = _run(NF, start, act, seed, cfg, heard)
    st = gb.synapses.provisional_stats()
    assert st["same_step_draws"] > 0 and st["feeds_without_steps"] == 0              # the draw was really made
    assert ea == eb
    P1.compare(la, lb, [], [], a, b)                                                 # and is the same twice
    monkeypatch.setattr(NF, "_cofire_tally_takes_steps", lambda _s: False)
    c, (lc, _), _ec, _gc = _run(NF, start, act, seed, cfg, heard)
    assert (la, a) != (lc, c)                                                        # not the given-order run


def _plain_workload(rounds):
    """The #1050 workload without its tally reads (the no-tally path wires every node of the fired window)."""
    def act(g, rng):
        log = []
        hot = sorted(rng.sample(list(g.nodes), 10))
        for k in range(rounds):
            if k % 6 < 2:
                for nid in (hot[:5] if k % 6 == 0 else hot[5:]):
                    if nid in g.nodes:
                        g.stimulate(nid, 2.5)
            for nid in rng.sample(list(g.nodes), min(6, len(g.nodes))):
                g.stimulate(nid, rng.uniform(0.5, 3.0))
            r = g.step()
            log.append((list(r.fired_node_ids), r.synapses_pruned, r.synapses_sprouted))
            log.append(P1.syn_state(g))
            ids = rng.sample(list(g.nodes), min(6, len(g.nodes)))
            p = g.prime_and_propagate(ids, [1.5] * len(ids), steps=3, write_mode=True)
            log.append(P1.fe(p.fired_entries))
            if k % 7 == 3 and len(g.nodes) > 20:
                g.remove_node(rng.choice(sorted(g.nodes)))
            if k % 5 == 4:
                g.inject_reward(0.2)
        log.append(sorted((s.pre_node_id, s.post_node_id, sid) for sid, s in g.synapses.items()))
        return log, []
    return act


# ---------------------------------------------------------------------------
# (3) a save in mid-flight restores into the same run
# ---------------------------------------------------------------------------

@S18.needs_recv
@pytest.mark.parametrize("seed", [0, 1])
def test_restore_mid_flight_equals_the_preport_engine(seed):
    start = H2.built(seed)
    t = S.Pair(S18.restore_as(PRE, "native", start), S18.restore_as(NF, "native", start), seed)
    t.op("keys", lambda g: g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON)))
    S.drive(t, random.Random(seed), 12)
    mid_a, mid_b = S18.ckpt(t.a.g), S18.ckpt(t.b.g)
    assert mid_a == mid_b            # [2026-11-14] open predictions at the midpoint depend on the hash seed: not required
    t2 = S.Pair(S18.restore_as(PRE, "native", mid_a), S18.restore_as(NF, "native", mid_b), seed + 50)
    t2.op("keys", lambda g: g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON)))
    S.drive(t2, random.Random(seed + 50), 12, sleep_every=True)
    assert S18.ckpt(t2.a.g) == S18.ckpt(t2.b.g)
    assert t2.b.g._total_predictions_made > 0                                        # not vacuous


# ---------------------------------------------------------------------------
# (4) #1222: an open receiver prediction survives a save / restore as a receiver prediction
# ---------------------------------------------------------------------------

@S18.needs_recv
def test_receiver_prediction_keeps_its_receiver_part_across_a_restore(monkeypatch):
    monkeypatch.setattr(NF.Graph, "_PB_SAVE_RECEIVER_PART", True)
    start = H2.built(0)
    g = S18.restore_as(NF, "native", start)
    g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    rng = random.Random(3)
    for _ in range(12):
        for nid in rng.sample(list(g.nodes.keys()), 8):
            g.stimulate(nid, 2.5)
        g.step()
        if any(p.contributors for p in g.active_predictions.values()):
            break
    before = {pid: p for pid, p in g.active_predictions.items() if p.contributors}
    assert before, "the run produced no open receiver prediction"
    g2 = S18.restore_as(NF, "native", S18.ckpt(g))
    after = dict(g2.active_predictions.items())
    for pid, p in before.items():
        q = after[pid]
        assert q.contributors == p.contributors and q.contributors_raw == p.contributors_raw
        assert (q.drive, q.rho, q.source_node_id, q.strength, q.confidence) == \
               (p.drive, p.rho, p.source_node_id, p.strength, p.confidence)
    S18.restore_as(PRE, "native", S18.ckpt(g))            # the older loader still reads the file


# ---------------------------------------------------------------------------
# (5) the registration calls: merge and the pending index follow the engine's own arithmetic
# ---------------------------------------------------------------------------

def test_receiver_merge_and_pending_index_follow_the_engine():
    g = NF.Graph()
    b = NF.ng_tract.PredictionBook()
    P = NF.Prediction
    p1 = P(target_node_id="T", strength=0.4, confidence=0.5, created_at=1, expires_at=11, drive=0.3, rho=0.2)
    syns1 = {"s1": ("a", 0.25), "s2": ("b", 0.5)}
    g._receiver_set_contributors(p1, syns1)
    src = b.insert("p1", None, "T", 0.4, 0.5, 1, 11, 0, None, 0.0, ([(k, v[0], v[1]) for k, v in syns1.items()], 0.3, 0.2))
    assert src == p1.source_node_id and b.contributors("p1") == p1.contributors
    b.insert("p0", "x", "U", 0.1, 0.1, 1, 11)                       # a source-side prediction: not pending
    b.insert("p2", None, "T", 0.2, 0.2, 1, 11, 0, None, 0.0, ([("s9", "z", 1.0)], 0.1, 0.1))
    assert b.receiver_pending() == [("T", "p2")]                    # the LAST receiver prediction on a target
    new = {"s2": ("b", 0.75), "s3": ("c", 0.9)}
    merged = dict(p1.contributors_raw)
    merged.update(new)
    g._receiver_set_contributors(p1, merged)
    p1.strength, p1.confidence = max(p1.strength, 0.3), max(p1.confidence, 0.9)
    assert b.receiver_merge("p1", [(k, v[0], v[1]) for k, v in new.items()], 0.3, 0.9)
    (ids, nums, rest) = b.get("p1")
    assert ids == ("p1", p1.source_node_id, "T") and nums[:2] == (p1.strength, p1.confidence)
    assert b.contributors("p1") == p1.contributors and rest[2:] == (True, 0.3, 0.2)
    assert not b.receiver_merge("p0", [], 1.0, 1.0) and not b.receiver_merge("nope", [], 1.0, 1.0)
    assert b.targets() == ["T", "U", "T"] and b.targets(True) == ["T", "T"] and len(b) == 3


# ---------------------------------------------------------------------------
# (6) [2026-11-14] the host readers' queries equal the loops they replaced
# ---------------------------------------------------------------------------

@S18.needs_recv
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_host_reader_queries_equal_the_python_loops(seed):
    g = S18.restore_as(NF, "native", H2.built(seed))
    g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    rng = random.Random(seed)
    seen = 0
    for _ in range(14):
        for nid in rng.sample(list(g.nodes.keys()), 8):
            g.stimulate(nid, 2.5)
        g.step()
        preds = list(g.active_predictions.values())
        seen += len(preds)
        confs = sorted({p.confidence for p in preds})
        for thr in [0.0, 0.6] + confs[:2] + confs[-1:]:
            for n in (1, 3, 1000):
                want = sorted((p for p in preds if p.confidence > thr), key=lambda p: p.confidence, reverse=True)[:n]
                got = g._pb.top_by_confidence(n, thr)
                assert [r[0][0] for r in got] == [p.prediction_id for p in want]
                assert [NF._pb_prediction(g._pb, r).source_node_id for r in got] == [p.source_node_id for p in want]
        for nid in {p.target_node_id for p in preds} | {"nobody"}:
            t = 0.0
            for p in preds:
                if p.target_node_id == nid:
                    t += p.confidence
            assert g._pb.confidence_on(nid) == t
        fired = [nid for nid, spikes in g._recent_spikes.items() if spikes and spikes[-1] == g.timestep]
        assert g._pb.spikes_last_append_at(int(g.timestep)) == fired
    assert seen > 0


# ---------------------------------------------------------------------------
# (7) [2026-11-14] review (Grok 4.7): a restored receiver prediction MISSES as a receiver prediction
# ---------------------------------------------------------------------------

@S18.needs_recv
@pytest.mark.parametrize("seed", [0, 1])
def test_a_restored_receiver_prediction_misses_as_one(monkeypatch, seed):
    """Saved with its receiver part (#1222), restored, then left to expire: at least one of the open receiver
    predictions must MISS (read from the book's outcomes), two restores of the file must end equal, and the same file
    without the receiver part, where the same predictions miss as source-side ones, must end somewhere else."""
    monkeypatch.setattr(NF.Graph, "_PB_SAVE_RECEIVER_PART", True)
    g = S18.restore_as(NF, "native", H2.built(seed))
    g.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    rng = random.Random(seed + 7)
    for _ in range(14):
        for nid in rng.sample(list(g.nodes.keys()), 8):
            g.stimulate(nid, 2.5)
        g.step()
        if sum(1 for p in g.active_predictions.values() if p.contributors) >= 2:
            break
    open_recv = [pid for pid, p in g.active_predictions.items() if p.contributors]
    assert open_recv, "the run produced no open receiver prediction"
    g2 = S18.restore_as(NF, "native", S18.ckpt(g))
    g2.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    g1 = S18.restore_as(NF, "native", S18.ckpt(g))          # the same file again: restore is deterministic
    g1.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    errs0 = g2._total_predictions_errors
    quiet = lambda gg: P1.seeded(seed, lambda rng: [gg.step() for _ in range(int(gg.config["prediction_window"]) + 3)],
                                 uuid_stream=1)
    quiet(g2)
    quiet(g1)
    assert not set(open_recv) & set(g2.active_predictions.keys())            # they resolved
    # [2026-11-16] review (Grok 4.7): resolved is not missed. The outcome record says which way each one went.
    missed = lambda gg: {it[0][0][0] for it in gg._pb.outcome_items() if not it[1]} & set(open_recv)
    missed2 = missed(g2)
    assert missed2, "none of the open receiver predictions missed: the miss path was not run"
    assert missed(g1) == missed2
    assert g2._total_predictions_errors > errs0
    assert S18.ckpt(g1) == S18.ckpt(g2)
    # the same file read as a file without the receiver part ends somewhere else: the part is what made the difference
    monkeypatch.setattr(NF.Graph, "_PB_SAVE_RECEIVER_PART", False)
    old_shape = S18.ckpt(g)
    monkeypatch.setattr(NF.Graph, "_PB_SAVE_RECEIVER_PART", True)
    g3 = S18.restore_as(NF, "native", old_shape)
    g3.config.update(dict(S18.ARM, **S18.RPE, **S18.ON))
    assert not any(p.contributors for p in g3.active_predictions.values())
    quiet(g3)
    assert missed(g3) & missed2, "without the receiver part none of the same predictions missed"
    assert S18.ckpt(g3) != S18.ckpt(g2)


def test_novel_log_append_through_the_view_keeps_the_cap():
    """(8) Review minor: `_novel_sequence_log.append` is capped as the engine's own log is; the setter is not."""
    import neuro_foundation as nf
    g = nf.Graph()
    ev = lambda i: {"source": "s", "firing_nodes": ["a"], "n_firing": 1, "timestep": i}
    for i in range(1000):
        g._novel_sequence_log.append(ev(i))
    assert len(g._novel_sequence_log) == 1000
    g._novel_sequence_log.append(ev(1000))
    assert len(g._novel_sequence_log) == 500
    assert [e["timestep"] for e in g._novel_sequence_log] == list(range(501, 1001))
    g._novel_sequence_log = [ev(i) for i in range(1200)]
    assert len(g._novel_sequence_log) == 1200


@T1050.needs_window
@pytest.mark.parametrize("seed", [0, 1])
def test_surprise_window_inside_rust_equals_the_list_path(monkeypatch, seed):
    """(9) _cleanup_predictions' two ways of setting the #1212 surprise window give the same run."""
    assert hasattr(NF.ng_tract.PredictionBook(), "surprise_window_to") if hasattr(NF, "ng_tract") else True
    start = P1.built_bytes(seed)
    cfg = dict(T1050.DISUSE, prediction_threshold=0.5)
    cfg.update(T1050.TALLY)
    act = T1050.tally_workload(30)
    # [2026-11-16] review (Grok 4.7): which path a run took is counted, not assumed. sys.setprofile reports every
    # call into a native method by name, so an engine whose guard never took the Rust path fails here.
    import sys
    native_calls = {"surprise_window_to": 0, "window_ids": 0}

    def prof(frame, event, arg):
        if event == "c_call" and getattr(arg, "__name__", None) in native_calls:
            native_calls[arg.__name__] += 1
    sys.setprofile(prof)
    try:
        a, (la, _), _, ga = _run(NF, start, act, seed, cfg, False)      # the store's own bound method: inside Rust
    finally:
        sys.setprofile(None)
    assert native_calls["surprise_window_to"] > 0 and native_calls["window_ids"] == 0, native_calls
    native_calls.update(surprise_window_to=0, window_ids=0)
    orig, calls = NF._cofire_surprise_native, []

    def listed(store):
        pair = orig(store)
        if pair is None:
            return None

        def set_window(ids):
            calls.append(len(ids))
            return pair[0](ids)
        return (set_window, pair[1])
    monkeypatch.setattr(NF, "_cofire_surprise_native", listed)           # a wrapped function: the list path
    sys.setprofile(prof)
    try:
        b, (lb, _), _, gb = _run(NF, start, act, seed, cfg, False)
    finally:
        sys.setprofile(None)
    assert native_calls["surprise_window_to"] == 0 and native_calls["window_ids"] == len(calls) > 0, native_calls
    assert calls and ga._total_predictions_errors == gb._total_predictions_errors > 0
    P1.compare(la, lb, [], [], a, b)
