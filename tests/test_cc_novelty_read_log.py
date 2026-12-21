# ---- Changelog ----
# [2026-12-21 11:06] DudeMan CC (Claude Fable 5.2, laptop; SQ11; outside review of the log-only lines): the line says predictions, not links.
# [2026-12-20] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: tests for cc_novelty_read_log (observation line for the novelty reading).
# Why:  alertness design 2026-12-20 s3 step 1: read before any input is switched.
# How:  a bare object stands in for the graph's four counters; no graph, no store.
# -------------------
import logging
import types

import cc_ng_organism as org


def _g(gc=0, gs=0, lc=0, le=0):
    return types.SimpleNamespace(_total_confirmed=gc, _total_surprised=gs, _total_predictions_confirmed=lc,
                                 _total_predictions_errors=le)


def test_the_first_call_is_a_baseline_and_logs_nothing(caplog):
    st = {}
    with caplog.at_level(logging.INFO, logger=org.logger.name):
        assert org.cc_novelty_read_log(st, _g(1, 2, 3, 4), 0.5) is None
    assert st["nv_obs"] == (1, 2, 3, 4) and not [r for r in caplog.records if "novelty read" in r.getMessage()]


def test_it_reports_both_ratios_with_their_counts_and_leaves_the_readers_keys_alone(caplog):
    st = {"novelty_ema": 0.5, "last_confirmed": 9, "last_surprised": 9}
    org.cc_novelty_read_log(st, _g(0, 0, 10, 10), 0.5)
    with caplog.at_level(logging.INFO, logger=org.logger.name):
        out = org.cc_novelty_read_log(st, _g(0, 0, 13, 19), 0.5)        # no group outcome; 3 link hits, 9 misses
    assert out["group_outcomes"] == 0 and out["group_ratio"] is None
    assert out["all_outcomes"] == 12 and out["all_ratio"] == 0.75
    msg = [r.getMessage() for r in caplog.records if "novelty read" in r.getMessage()]
    assert msg == ["novelty read: given=0.500 groups n=0 ratio=- | groups+predictions n=12 ratio=0.750 (predictions hit=3 miss=9)"]
    assert (st["novelty_ema"], st["last_confirmed"], st["last_surprised"]) == (0.5, 9, 9)


def test_group_outcomes_count_in_both(caplog):
    st = {}
    org.cc_novelty_read_log(st, _g(), 0.5)
    out = org.cc_novelty_read_log(st, _g(3, 1, 4, 0), 0.4)
    assert out["group_ratio"] == 0.25 and out["all_ratio"] == 0.125 and out["given"] == 0.4


def test_counters_that_went_back_start_again_and_a_broken_graph_never_raises(caplog):
    st = {}
    org.cc_novelty_read_log(st, _g(5, 5, 5, 5), 0.5)
    assert org.cc_novelty_read_log(st, _g(0, 0, 0, 0), 0.5) is None and st["nv_obs"] == (0, 0, 0, 0)
    with caplog.at_level(logging.WARNING, logger=org.logger.name):
        assert org.cc_novelty_read_log(None, _g(), 0.5) is None
    assert any("novelty read line failed" in r.getMessage() for r in caplog.records)
