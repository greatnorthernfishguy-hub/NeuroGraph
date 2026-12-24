# ---- Changelog ----
# [2026-12-22 13:45] DudeMan CC (Claude Fable 5.2, laptop; SQ11; punch #1145) -- CREATE.
# What: on a small real mind where ONE node is brought to fire every tenth step and nothing else fires: with
#       homeostat_every_step the node's rate average settles near its true rate (0.1) and a silent node's stays 0;
#       with it off (the code as it was) the same node reads near 1.0, because only firing steps were counted. The
#       counters say how many silent steps were regulated or passed over. The timing rule is not run on a silent step.
# Why:  #1145: the regulator's clock was the firing step. Josh 2026-12-22: deal with it now.
# How:  the node's charge is set past its firing point before the step; wiring and thresholds are
#       held out of the way so the read is of the average alone. Run on Python stores and on the native stores.
# -------------------
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import neuro_foundation as NF  # noqa: E402

PERIOD, STEPS = 10, 1500


def _run(every_step, native):
    cfg = {"orphan_node_grace_period": 10 ** 9, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9,
           "inactivity_threshold": 10 ** 9, "learning_rate": 0.0, "weight_threshold": 0.0,
           "zero_fire_breaker_steps": 10 ** 9, "zero_fire_alert_steps": 10 ** 9}
    if every_step is not None:
        cfg["homeostat_every_step"] = every_step
    g = NF.Graph(cfg, native_node_store=True, native_hyperedge_store=True) if native else NF.Graph(cfg)
    g.create_node("a")
    g.create_node("quiet")
    hr = next(r for r in g._plasticity_rules if isinstance(r, NF.HomeostaticRule))
    hr.threshold_rate = 0.0          # the read is of the average; the threshold is held where it is
    fires = 0
    for i in range(STEPS):
        if i % PERIOD == 0:
            n = g.nodes["a"]
            n.voltage = 1.6 * float(n.threshold)
        r = g.step()
        fires += 1 if "a" in r.fired_node_ids else 0
    return g, fires


@pytest.mark.parametrize("native", [False, True])
def test_a_silent_step_counts_as_a_step(native):
    g, fires = _run(True, native)
    assert fires == STEPS // PERIOD, "the rig: the node fires once every tenth step and nothing else does"
    rate = float(g.nodes["a"].firing_rate_ema)
    assert 0.05 < rate < 0.16, rate                     # its true rate is 0.1 (the average rides around it)
    assert float(g.nodes["quiet"].firing_rate_ema) == 0.0
    clock = g.homeostat_clock()
    assert clock == {"every_step": True, "silent_steps_regulated": STEPS - fires, "silent_steps_skipped": 0}


@pytest.mark.parametrize("native", [False, True])
def test_off_is_the_code_as_it_was(native):
    for setting in (None, False):
        g, fires = _run(setting, native)
        rate = float(g.nodes["a"].firing_rate_ema)
        assert rate > 0.7, rate                         # only its own firing steps were counted: near 1.0
        clock = g.homeostat_clock()
        assert clock == {"every_step": False, "silent_steps_regulated": 0, "silent_steps_skipped": STEPS - fires}


def test_only_the_regulator_runs_on_a_silent_step():
    g, _ = _run(True, False)
    seen = []

    class _Spy(NF.PlasticityRule):
        def apply(self, graph, fired_node_ids, timestep):
            seen.append(list(fired_node_ids))

    g.set_plasticity_rules(list(g._plasticity_rules) + [_Spy()])
    before = g.homeostat_clock()["silent_steps_regulated"]
    for _ in range(5):
        g.step()
    assert g.homeostat_clock()["silent_steps_regulated"] > before
    assert all(seen_ids for seen_ids in seen), "a rule other than the regulator is never run with nothing fired"
