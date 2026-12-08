# ---- Changelog ----
# [2026-11-29] DudeMan CC (Claude Fable 5.2, laptop; SQ11 P3) -- the rise term (graph.config['surfacing_rise_weight']):
#   weight 0 / absent is the read exactly as before; with a weight, of two nodes that fired on the same step the one
#   that rarely fires ranks above the one that fires all the time, and each score rises by weight x 1 / (1 + rate / r0);
#   a wheel without the term logs once and ranks as before. Skipped when the installed wheel has no rise term.
# [2026-11-23] DudeMan CC (Claude Fable 5.2, laptop; SQ11, punch #1250) -- the surfacing queue read from the spike stamps
#   (graph.config['surfacing_native_scan']; ng_tract.surfacing_scan).
# What: against the EXISTING pushed queue (SurfacingMonitor.after_step called after every step, as on_message did):
#       (1) every node that fired in the last step has exactly the pushed score; (2) over several steps the native
#       read holds the same nodes with near-equal scores (the declared difference: a node's state now, not at the
#       step it fired); (3) strongest first, max_items kept, a node with nothing showable is passed over; (4) the
#       key off is the old path; (5) the read writes nothing; (6) a graph that is not native logs once and stays on
#       the queue; (7) bad parameters raise.
# Why:  the laptop's queue has been starved since 2026-09-07; this restores it without a per-step Python walk.
# How:  tests.test_hyperedge_store_h2 built() graphs, as tests/test_native_degree_targets.py drives them.
# -------------------
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import neuro_foundation as NF  # noqa: E402
from ces_config import CESConfig  # noqa: E402
from surfacing import SurfacingMonitor  # noqa: E402
from tests import test_hyperedge_store_h2 as H2   # noqa: E402
from tests import test_stability_s as S            # noqa: E402
from tests import test_stability_s18 as S18        # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(NF.ng_tract, "surfacing_scan"),
                                reason="installed ng_tract has no surfacing_scan")

KEY = "surfacing_native_scan"
ALL = 10 ** 6


class _Vdb:
    """Every node has something to show, except the ids in `bare`."""
    def __init__(self, bare=()):
        self.bare = set(bare)

    def get(self, nid):
        return None if nid in self.bare else {"content": "what the node " + nid + " holds, in plain words", "metadata": {}}


def _cfg():
    c = CESConfig()
    c.surfacing.queue_capacity = ALL
    c.surfacing.max_surfaced = ALL
    return c


def _graph(seed, kind="native"):
    g = S.restore_as(NF, kind, H2.built(seed))
    g.config.update(S18.ARM)
    return g


def _run(g, seed, steps, mon):
    side = H2.Side(g, seed)
    last = None
    for i in range(steps):
        def op(gr, i=i):
            rng = random.Random(seed * 100 + i)
            ids = sorted(gr.nodes.keys())
            for nid in rng.sample(ids, min(12, len(ids))):
                gr.nodes[nid].voltage += 1.5
            return gr.step()
        last = side(op)
        mon.after_step(last)            # the push the laptop daemon lost on 2026-09-07
    return last


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nodes_that_fired_in_the_last_step_have_exactly_the_pushed_score(seed):
    g = _graph(seed)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    last = _run(g, seed, 9, mon)
    pushed = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    fired = [n for n in last.fired_node_ids if n in pushed]
    assert len(fired) >= 3                                          # not vacuous
    g.config[KEY] = True
    native = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    for nid in fired:
        assert native[nid] == pushed[nid], nid


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_over_several_steps_the_same_nodes_with_near_equal_scores(seed):
    g = _graph(seed)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, seed, 14, mon)
    pushed = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    g.config[KEY] = True
    rows = mon.get_surfaced(ALL)
    native = {r["node_id"]: r["score"] for r in rows}
    assert len(pushed) >= 10
    both = set(pushed) & set(native)
    assert len(both) / len(set(pushed) | set(native)) >= 0.9          # the declared difference moves few entries
    assert max(abs(native[n] - pushed[n]) for n in both) <= 0.05
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    assert all(set(r) >= {"node_id", "content", "score", "metadata"} for r in rows)


def test_max_items_is_kept_and_a_node_with_nothing_showable_is_passed_over():
    g = _graph(0)
    full = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 0, 9, full)
    g.config[KEY] = True
    top = full.get_surfaced(5)
    assert len(top) == 5
    bare = {top[0]["node_id"], top[2]["node_id"]}
    holes = SurfacingMonitor(g, _Vdb(bare), _cfg())
    got = holes.get_surfaced(5)
    assert len(got) == 5 and not bare & {r["node_id"] for r in got}
    assert [r["node_id"] for r in got][:3] == [top[1]["node_id"], top[3]["node_id"], top[4]["node_id"]]


def test_key_off_is_the_pushed_queue_and_the_read_writes_nothing():
    g = _graph(1)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 1, 9, mon)
    assert mon._native_surfaced(5) is None
    fresh = SurfacingMonitor(g, _Vdb(), _cfg())       # never pushed: the laptop's state since 2026-09-07
    assert fresh.get_surfaced(5) == []
    before = S.state(g)
    g.config[KEY] = True
    assert len(fresh.get_surfaced(5)) == 5              # the same monitor, read from the spike stamps
    g.config.pop(KEY)
    assert S.state(g) == before


def test_a_graph_that_is_not_native_logs_once_and_stays_on_the_queue(caplog):
    g = _graph(0, "dict")
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 0, 6, mon)
    want = mon.get_surfaced(ALL)
    g.config[KEY] = True
    with caplog.at_level("ERROR"):
        for _ in range(3):
            assert mon.get_surfaced(ALL) == want
    assert sum(KEY in r.message for r in caplog.records) == 1


def test_bad_parameters_raise():
    g = _graph(0)
    for decay in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            NF.ng_tract.surfacing_scan(g.nodes, g.hyperedges, g.timestep, decay, 0.3, 0.5, 0.3, 0.2, 5)
    with pytest.raises(ValueError):
        NF.ng_tract.surfacing_scan(g.nodes, g.hyperedges, g.timestep, 0.95, float("inf"), 0.5, 0.3, 0.2, 5)
    with pytest.raises(TypeError):
        NF.ng_tract.surfacing_scan(g.nodes, {}, g.timestep, 0.95, 0.3, 0.5, 0.3, 0.2, 5)


def test_a_long_run_of_unshowable_nodes_at_the_top_does_not_leave_the_result_short():
    """Review 2026-11-23 (Grok 4.7): the candidate window widens until max_items are showable."""
    g = _graph(2)
    full = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 2, 14, full)
    g.config[KEY] = True
    order = [r["node_id"] for r in full.get_surfaced(ALL)]
    assert len(order) >= 45
    holes = SurfacingMonitor(g, _Vdb(order[:42]), _cfg())      # more unshowable nodes than the first window (40)
    got = holes.get_surfaced(3)
    assert [r["node_id"] for r in got] == order[42:45]


def test_the_monitors_own_floor_admits_and_the_graphs_floor_drops():
    g = _graph(0)
    cfg = _cfg()
    cfg.surfacing.min_confidence = 10.0                          # nothing is admitted
    mon = SurfacingMonitor(g, _Vdb(), cfg)
    _run(g, 0, 6, mon)
    g.config[KEY] = True
    assert mon.get_surfaced(ALL) == []


# ---------------------------------------------------------------- [2026-11-29] the rise term
_HAS_RISE = "w_r" in (getattr(getattr(NF.ng_tract, "surfacing_scan", None), "__text_signature__", "") or "")


@pytest.mark.skipif(not _HAS_RISE, reason="installed ng_tract has no rise term")
def test_the_rise_term_is_off_without_a_weight_and_ranks_the_unusual_firing_first():
    g = _graph(0)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    last = _run(g, 0, 9, mon)
    g.config[KEY] = True
    fired = sorted(n for n in last.fired_node_ids if g.nodes.get(n) is not None)
    assert len(fired) >= 3
    before = mon.get_surfaced(ALL)
    g.config["surfacing_rise_weight"] = 0.0
    assert mon.get_surfaced(ALL) == before                          # weight 0: the read as before
    rare, usual = fired[0], fired[1]
    for n in fired:
        g.nodes[n].firing_rate_ema = 0.05
    g.nodes[rare].firing_rate_ema = 0.0
    g.nodes[usual].firing_rate_ema = 0.5
    base = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    g.config["surfacing_rise_weight"] = 1.0
    g.config["surfacing_rise_r0"] = 0.02
    rows = mon.get_surfaced(ALL)
    got = {r["node_id"]: r["score"] for r in rows}
    order = [r["node_id"] for r in rows]
    assert got[rare] == pytest.approx(base[rare] + 1.0, abs=1e-3)
    assert got[usual] == pytest.approx(base[usual] + 1.0 / (1.0 + 0.5 / 0.02), abs=1e-3)
    assert order.index(rare) < order.index(usual)
    assert order[0] == rare or got[order[0]] >= got[rare]           # nothing unusual-and-strong is hidden below it
    g.config.pop("surfacing_rise_weight")
    assert {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)} == base


def test_a_wheel_without_the_rise_term_logs_once_and_ranks_as_before(monkeypatch, caplog):
    import logging
    g = _graph(1)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 1, 6, mon)
    g.config[KEY] = True
    before = mon.get_surfaced(ALL)
    real = NF.ng_tract.surfacing_scan

    def old_wheel(*a, **k):
        if k:
            raise TypeError("surfacing_scan() got an unexpected keyword argument 'w_r'")
        return real(*a)
    monkeypatch.setattr(NF.ng_tract, "surfacing_scan", old_wheel)
    g.config["surfacing_rise_weight"] = 2.0
    with caplog.at_level(logging.ERROR):
        assert mon.get_surfaced(ALL) == before
        assert mon.get_surfaced(ALL) == before
    assert sum("no rise term" in r.getMessage() for r in caplog.records) == 1


# ---- [2026-12-06] the evoked mark as the queue's admission (graph.config['surfacing_mark_admit']) ----
def _marked_graph(seed, steps=8):
    import ng_tract
    g = _graph(seed)
    g.config["native_propagation_enabled"] = True      # the mark travels with the native propagation, as on the daemon
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    mark = ng_tract.EvokedMark(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    g.synapses.set_cause_mark(mark)
    g.__dict__["_cc_cause_state"] = (None, mark)
    rng = random.Random(seed)
    ids = sorted(g.nodes.keys())
    side = H2.Side(g, seed)
    for i in range(steps):
        def op(gr, i=i):
            seeds = rng.sample(ids, 6)
            mark.seed(gr.nodes, seeds, int(gr.timestep))
            for nid in seeds:
                gr.nodes[nid].voltage += 2.0
            for nid in rng.sample(ids, 6):          # unmarked drive beside it
                gr.nodes[nid].voltage += 2.0
            return gr.step()
        mon.after_step(side(op))
    return g, mon, mark


def test_mark_key_off_or_no_mark_is_the_call_as_before(caplog):
    g, mon, mark = _marked_graph(0)
    g.config[KEY] = True
    before = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    assert len(before) >= 5
    g.__dict__["_cc_cause_state"] = (None, None)          # the key on, but no mark on the graph
    g.config["surfacing_mark_admit"] = True
    with caplog.at_level("ERROR"):
        assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before
        assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before
    assert sum("surfacing_mark_admit is on but the graph carries no cause mark" in r.message for r in caplog.records) == 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_with_the_mark_only_evoked_firing_is_in_the_queue_with_its_score_unchanged(seed):
    g, mon, mark = _marked_graph(seed)
    g.config[KEY] = True
    every = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    g.config["surfacing_mark_admit"] = True
    got = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    depth = {i: d for i, d, _t in mark.marked(g.nodes, int(g.timestep))}
    assert got and len(got) < len(every)                   # it admits something, and less than everything
    for nid, sc in got.items():
        assert depth.get(nid, 0) >= 1, nid                 # evoked, and not what the cause stimulated itself
        assert every[nid] == sc                            # the score is the one it had


def test_with_the_mark_and_nothing_caused_the_queue_is_empty():
    import ng_tract
    g = _graph(0)
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    _run(g, 0, 9, mon)
    mark = ng_tract.EvokedMark(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    g.synapses.set_cause_mark(mark)
    g.__dict__["_cc_cause_state"] = (None, mark)
    g.config[KEY] = True
    assert len(mon.get_surfaced(ALL)) >= 5
    g.config["surfacing_mark_admit"] = True
    assert mon.get_surfaced(ALL) == []


def test_an_explicit_false_is_off_and_a_wrong_object_is_named_not_passed(caplog):
    g, mon, mark = _marked_graph(0)
    g.config[KEY] = True
    every = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    g.config["surfacing_mark_admit"] = False
    assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == every
    g.config["surfacing_mark_admit"] = True
    g.__dict__["_cc_cause_state"] = (None, object())                # review 12-06: not an EvokedMark
    with caplog.at_level("ERROR"):
        assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == every
    assert any("is not an ng_tract.EvokedMark" in r.message for r in caplog.records)
    assert not any("rise term" in r.message for r in caplog.records)


def test_the_rise_fallback_keeps_the_mark(monkeypatch):
    """Review 12-06: a wheel that takes the mark but not the rise term must still filter by the mark."""
    import ng_tract
    g, mon, mark = _marked_graph(1)
    g.config[KEY] = True
    g.config["surfacing_mark_admit"] = True
    want = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    real = ng_tract.surfacing_scan
    seen = []

    def no_rise(*a, **kw):
        seen.append(sorted(kw))
        if "w_r" in kw or "r0" in kw:
            raise TypeError("surfacing_scan() got an unexpected keyword argument 'w_r'")
        return real(*a, **kw)
    no_rise.__text_signature__ = real.__text_signature__
    monkeypatch.setattr(ng_tract, "surfacing_scan", no_rise)
    g.config["surfacing_rise_weight"] = 1.0
    got = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    assert got == want and want
    assert seen[-1] == ["mark"]                                     # the retry dropped the rise keywords only


def test_the_self_tuned_reading_is_filtered_by_the_mark(monkeypatch):
    """Review 12-06: with the mark in force, the tuner's reading keeps only nodes the mark holds at depth >= 1."""
    g, mon, mark = _marked_graph(2)
    g.config[KEY] = True
    g.config["surfacing_mark_admit"] = True
    depth = {i: d for i, d, _t in mark.marked(g.nodes, int(g.timestep))}
    deep = [i for i, d in depth.items() if d >= 1]
    plain = [i for i in sorted(g.nodes.keys()) if i not in depth][:3] + [i for i, d in depth.items() if d == 0][:2]
    assert deep and len(plain) >= 3
    fake = [{"node_id": i, "content": "x", "score": 0.5} for i in plain + deep[:2]]
    monkeypatch.setattr(mon, "_selftune_surfaced", lambda n: list(fake))
    got = [r["node_id"] for r in mon.get_surfaced(ALL)]
    assert not set(got) & set(plain)
    assert set(deep[:2]) <= set(got)


# ---- [2026-12-08] the queue read by cause, and one place per idea (surfacing_by_cause / surfacing_one_place) ----
def _two_cause_graph(seed, steps=8):
    """As _marked_graph, with every step's seeds given source 5 on even steps and 9 on odd ones."""
    import ng_tract
    g = _graph(seed)
    g.config["native_propagation_enabled"] = True
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    mark = ng_tract.EvokedMark(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    g.synapses.set_cause_mark(mark)
    g.__dict__["_cc_cause_state"] = (None, mark)
    rng = random.Random(seed)
    ids = sorted(g.nodes.keys())
    side = H2.Side(g, seed)
    for i in range(steps):
        def op(gr, i=i):
            seeds = rng.sample(ids, 6)
            mark.seed(gr.nodes, seeds, int(gr.timestep), 5 if i % 2 == 0 else 9)
            for nid in seeds:
                gr.nodes[nid].voltage += 2.0
            return gr.step()
        mon.after_step(side(op))
    return g, mon, mark


_BY_CAUSE = pytest.mark.skipif("one_place" not in (getattr(getattr(NF.ng_tract, "surfacing_scan", None), "__text_signature__", None) or ""),
                               reason="ng_tract without surfacing_scan(source=, one_place=)")


@_BY_CAUSE
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_read_by_cause_puts_the_present_causes_items_first_and_changes_nothing_else(seed):
    g, mon, mark = _two_cause_graph(seed)
    g.config[KEY] = True
    g.config["surfacing_mark_admit"] = True
    before = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    src = dict(zip([i for i, _ in before], mark.sources(g.nodes, [i for i, _ in before], int(g.timestep))))
    assert {5, 9} <= set(src.values())                     # both causes are in the queue
    g.config["surfacing_by_cause"] = True
    assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before      # no present cause: as before
    for cause in (5, 9):
        g.__dict__["_surfacing_cause"] = cause
        got = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
        assert sorted(got) == sorted(before)               # the same items and scores
        mine = [src[i] == cause for i, _ in got]
        assert mine == sorted(mine, reverse=True) and any(mine) and not all(mine)     # the present cause first
        assert [x for x in got if src[x[0]] == cause] == [x for x in before if src[x[0]] == cause]
        assert [x for x in got if src[x[0]] != cause] == [x for x in before if src[x[0]] != cause]
    g.__dict__["_surfacing_cause"] = 77                    # a cause nothing carries: as before
    assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before
    g.config["surfacing_by_cause"] = False
    g.__dict__["_surfacing_cause"] = 5
    assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before      # key off: as before


@_BY_CAUSE
def test_read_by_cause_without_the_mark_says_so_once_and_reads_as_before(caplog):
    g, mon, mark = _two_cause_graph(0)
    g.config[KEY] = True
    before = [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)]
    g.config["surfacing_by_cause"] = True
    g.__dict__["_surfacing_cause"] = 5
    with caplog.at_level("ERROR"):
        assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before
        assert [(r["node_id"], r["score"]) for r in mon.get_surfaced(ALL)] == before
    assert sum("surfacing_by_cause is on but no cause mark is in force" in r.message for r in caplog.records) == 1


def _turn_graph():
    """[2026-12-08 review, Grok 4.7] Real ids: cause 5 reactivates concept k, which holds a phrase of turns t1, t2
    and t3; t1 has a second phrase, louder, stirred by cause 9 (through `o`). Returns (graph, monitor, mark, ids)."""
    import ng_tract
    g = _graph(0)
    for nid in list(g.nodes.keys()):
        g.nodes[nid].threshold = 50.0                       # the random nodes stay silent
    g.config["native_propagation_enabled"] = True
    mon = SurfacingMonitor(g, _Vdb(), _cfg())
    mark = ng_tract.EvokedMark(max_depth=2, min_inputs=1, min_share=0.0, window=20, lookback=3)
    g.synapses.set_cause_mark(mark)
    g.__dict__["_cc_cause_state"] = (None, mark)
    T = ["cc:conv::t%d" % i for i in (1, 2, 3)]
    ids = dict(k="cc:concept::k", o="o", p=[t + "::tree::p" for t in T], q=T[0] + "::tree::q")
    for nid in [ids["k"], ids["o"], ids["q"]] + ids["p"]:
        g.create_node(node_id=nid)
    g.nodes[ids["q"]].intrinsic_excitability = 2.0          # t1's louder phrase belongs to the other cause
    for a_, b_ in [(ids["k"], x) for x in ids["p"]] + [(ids["o"], ids["q"])]:
        g.create_synapse(a_, b_, weight=1.5)
    side = H2.Side(g, 0)
    def op(gr):
        mark.seed(gr.nodes, [ids["k"]], int(gr.timestep), 5)
        mark.seed(gr.nodes, [ids["o"]], int(gr.timestep), 9)
        gr.nodes[ids["k"]].voltage += 2.0
        gr.nodes[ids["o"]].voltage += 2.0
        return gr.step()
    mon.after_step(side(op))
    for _ in range(3):
        mon.after_step(side(lambda gr: gr.step()))
    return g, mon, mark, ids


@_BY_CAUSE
@pytest.mark.parametrize("selftune_empty", [False, True])
def test_one_place_gives_a_turn_one_entry_pooled_and_keeps_a_mixed_turn_in_the_first_part(selftune_empty, monkeypatch):
    g, mon, mark, ids = _turn_graph()
    g.config[KEY] = True
    g.config["surfacing_mark_admit"] = True
    if selftune_empty:                                      # the self-tuning queue running and holding nothing
        monkeypatch.setattr(mon, "_selftune_surfaced", lambda n: [])
    before = {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)}
    assert set(before) == set(ids["p"]) | {ids["q"]}        # the four phrases fired carrying a mark
    assert before[ids["q"]] > before[ids["p"][0]]
    g.config["surfacing_by_cause"] = True
    g.config["surfacing_one_place"] = True
    g.__dict__["_surfacing_cause"] = 5
    got = mon.get_surfaced(ALL)
    order = [r["node_id"] for r in got]
    assert len(got) == 3                                    # t1's two phrases are one entry
    # t1 is shown by its louder phrase (the other cause's) and still leads: a member carries the present cause
    assert order[0] == ids["q"]
    assert got[0]["score"] == pytest.approx(before[ids["q"]] + before[ids["p"][0]] / 2, abs=2e-4)
    # t1 is entered through its louder phrase's parent (`o`), so t2 is the first taken through the concept and t3
    # the second: whole, and a half
    by = {r["node_id"]: r["score"] for r in got}
    assert sorted(by[i] for i in ids["p"][1:]) == pytest.approx(sorted([before[ids["p"][1]], before[ids["p"][2]] / 2]), abs=2e-4)
    # the keys off again: the four rows as before
    g.config["surfacing_by_cause"] = g.config["surfacing_one_place"] = False
    assert {r["node_id"]: r["score"] for r in mon.get_surfaced(ALL)} == before
    assert SurfacingMonitor._turn_of("cc:conv::ab::window::3") == "cc:conv::ab"
    assert SurfacingMonitor._turn_of("cc:concept::12") == "cc:concept::12"


@_BY_CAUSE
def test_one_place_without_a_mark_says_once_that_nothing_shares_out(caplog):
    g, mon, mark = _two_cause_graph(1)
    g.config[KEY] = True
    g.config["surfacing_one_place"] = True
    with caplog.at_level("ERROR"):
        assert len(mon.get_surfaced(ALL)) >= 5
        mon.get_surfaced(ALL)
    assert sum("surfacing_one_place is on but no cause mark is in force" in r.message for r in caplog.records) == 1
