# ---- Changelog ----
# [2026-12-12] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: Graph._sprout_tally_sleep_retract with config sprout_tally_sleep_keep: the sleep settles the sprouting tally
#       (scores x keep, drop under the floor) instead of emptying it; native only (raises without the native call).
# Why:  docs superpowers/specs/2026-12-12-two-corrections-to-the-pending-pair-count.md (Josh 2026-12-12).
# How:  the helpers of test_sprout_1050 (graph, cofire, DISUSE); the key absent is that suite's own coverage.
# -------------------
import logging
import math

import pytest

import neuro_foundation as NF
from tests.test_sprout_1050 import DISUSE, NATIVE, cofire, graph, tstate

SCALE = NATIVE and hasattr(NF.ng_tract.SynapseStore, "cofire_tally_scale")
needs_scale = pytest.mark.skipif(not SCALE, reason="installed ng_tract has no cofire_tally_scale")


def anchor(g, *ids):
    """Give each node a strong link to a spare node, so this toy graph's sleep does not collect it as an orphan."""
    for i in ids:
        g.create_synapse(i, "n11", weight=0.9)


def slots(g):
    return {o: [x for x in tbl if x] for o, tbl in g.cofire_tally_state() if any(tbl)}


@needs_scale
@pytest.mark.parametrize("sleep_cfg", [DISUSE, {"structural_plasticity_in_sleep": True}], ids=["disuse", "p1"])
def test_sleep_keeps_recent_pairs_at_the_factor_and_reports_it(sleep_cfg, caplog):
    g = graph(sprout_tally_sleep_keep=0.5, **sleep_cfg)
    anchor(g, "n00", "n01", "n02")
    cofire(g, ["n01", "n02"], ["n00"], t=100)
    with caplog.at_level(logging.INFO, logger=NF.logger.name):
        rec = g.sleep_cycle()
    assert rec["tally_retracted"] == 0
    assert slots(g) == {"n00": [("n01", 0.5, 100), ("n02", 0.5, 100)]} or \
        slots(g) == {"n00": [("n02", 0.5, 100), ("n01", 0.5, 100)]}
    st = g._sprout_tally_stats_dict()
    assert st["kept_in_sleep"] == 2 and st["retracted_in_sleep"] == 0
    assert any("sprout tally: sleep kept 2 held slots at 0.500, dropped 0" in r.getMessage() for r in caplog.records)


@needs_scale
def test_sleep_drops_what_has_faded_under_the_floor():
    g = graph(sprout_tally_sleep_keep=0.5, **DISUSE)          # horizon 40: floor exp(-1), 0.5 * exp(-dt/40)
    anchor(g, "n00", "n01", "n02", "n03")
    cofire(g, ["n01"], ["n00"], t=100)                        # at t=130: 0.5 * exp(-0.75) = 0.236 < 0.368 -> dropped
    cofire(g, ["n03"], ["n02"], t=128)                        # at t=130: 0.5 * exp(-0.05) = 0.476 -> kept
    g.timestep = 130
    rec = g.sleep_cycle()
    assert rec["tally_retracted"] == 1
    assert slots(g) == {"n02": [("n03", 0.5, 128)]}
    st = g._sprout_tally_stats_dict()
    assert st["kept_in_sleep"] == 1 and st["retracted_in_sleep"] == 1


@needs_scale
def test_a_pair_met_again_after_the_sleep_counts_a_new_occasion_and_can_cross():
    g = graph(sprout_tally_sleep_keep=0.9, sprout_tally_theta=2.5, **DISUSE)
    cofire(g, ["n01"], ["n00"], t=100)
    cofire(g, ["n01"], ["n00"], t=110)                        # 1 * exp(-10/40) + 1 = 1.779
    g.timestep = 112
    g._sprout_tally_sleep_retract()                           # x 0.9 = 1.601, last meeting still 110 (the settling
    #                                                           alone: this toy graph's full sleep removes its
    #                                                           unlinked nodes, and a pair of removed nodes is blocked)
    (_, score, last), = slots(g)["n00"]
    assert last == 110 and score == pytest.approx(0.9 * (math.exp(-10 / 40) + 1))
    made = cofire(g, ["n01"], ["n00"], t=118)                 # 8 steps after 110: a new occasion; 1.601*0.819+1 = 2.31
    assert slots(g)["n00"][0][2] == 118
    made = cofire(g, ["n01"], ["n00"], t=126)                 # 2.31 * 0.819 + 1 = 2.89 >= 2.5
    assert [(s.pre_node_id, s.post_node_id) for s in g.synapses.values()] == [("n01", "n00")]


@needs_scale
def test_a_pair_naming_a_removed_node_is_dropped_at_the_sleep():
    g = graph(sprout_tally_sleep_keep=0.5, **DISUSE)
    anchor(g, "n00", "n01")                                   # n02 has no link: this sleep collects it
    cofire(g, ["n01", "n02"], ["n00"], t=100)
    rec = g.sleep_cycle()
    assert "n02" not in g.nodes and "n01" in g.nodes
    assert rec["tally_retracted"] == 1
    assert slots(g) == {"n00": [("n01", 0.5, 100)]}


def test_key_set_without_the_native_store_raises_and_never_empties(monkeypatch):
    g = graph(sprout_tally_sleep_keep=0.5, **DISUSE)
    cofire(g, ["n01", "n02"], ["n00"], t=100)
    before = tstate(g)
    monkeypatch.setattr(NF, "_cofire_tally_native", lambda store: None)
    with pytest.raises(RuntimeError, match="cofire_tally_scale"):
        g._sprout_tally_sleep_retract()
    monkeypatch.undo()
    assert tstate(g) == before


@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.5, True, "0.5", float("nan")])
def test_a_bad_keep_value_raises_and_touches_nothing(bad):
    g = graph(sprout_tally_sleep_keep=bad, **DISUSE)
    cofire(g, ["n01"], ["n00"], t=100)
    before = tstate(g)
    with pytest.raises(ValueError, match="sprout_tally_sleep_keep"):
        g._sprout_tally_sleep_retract()
    assert tstate(g) == before


def test_key_absent_empties_as_before():
    g = graph(**DISUSE)
    assert "sprout_tally_sleep_keep" not in NF.DEFAULT_CONFIG
    cofire(g, ["n01", "n02"], ["n00"], t=100)
    assert g.sleep_cycle()["tally_retracted"] == 2
    assert slots(g) == {}
    assert "kept_in_sleep" not in g._sprout_tally_stats_dict()


@needs_scale
def test_sleep_observe_leaves_the_live_tally_alone_with_the_key_set():
    g = graph(sprout_tally_sleep_keep=0.5, **DISUSE)
    cofire(g, ["n01", "n02"], ["n00"], t=100)
    before, stats = tstate(g), dict(g._sprout_tally_stats_dict())
    g.sleep_observe(sleeps=1)
    assert tstate(g) == before
    assert g._sprout_tally_stats_dict() == stats              # the preview writes nothing into the live counters
