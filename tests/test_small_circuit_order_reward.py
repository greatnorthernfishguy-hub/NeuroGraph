# ---- Changelog ----
# [2026-12-20 23:53] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: a small-circuit experiment, kept as tests: what a REWARD does to the link between two nodes that fire in order
#       (a, then b one step later), on a mind of a few nodes with the real native stores and the real step. These pin
#       what IS today; the three named KNOWN_STATE are not endorsements (punch #1306).
# Why:  outside look 2026-12-20 (docs reports/2026-12-20-outside-look-neurograph-as-a-mind.md), order step 2: "one
#       complete small learning circuit" shown in a small experiment before any whole night; its claims B1 (a reward
#       reaches a link by either endpoint), B3 (the learning rate is applied twice) and "no time filter".
# How:  six nodes, links at 0.3. Homeostatic scaling is set out of reach, because the rig fires b by stimulation and
#       scaling would then lower every input of b alike (measured: 0.300 to 0.224 in 30 occasions, a link from a
#       silent node the same), which is the rig and not the rule under test.
# -------------------
import logging

import pytest

from neuro_foundation import Graph

PERIOD = 20


def _mind(extra=None):
    cfg = {"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9}
    cfg.update(extra or {})
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    if not getattr(g, "_native_nodes", False):
        pytest.skip("this build does not run the native stores")
    for n in ("a", "b", "z", "c", "d", "anchor"):
        g.create_node(node_id=n)
    ids = {}
    for pre, post in (("a", "b"), ("b", "a"), ("a", "z"), ("c", "d")):
        ids[pre + ">" + post] = g.create_synapse(pre, post, weight=0.3, delay=1).synapse_id
    for n in ("a", "b", "z", "c", "d"):
        g.create_synapse("anchor", n, weight=0.05, delay=1)
    return g, ids


def _fire(g, n):
    nd = g.nodes.get(n)
    g.stimulate(n, (nd.threshold * 1.05 / g.config["decay_rate"] - nd.voltage) / max(nd.intrinsic_excitability, 1e-6))


def _run(occasions=30, reward=None, scope=None, reward_at=3, extra=None):
    logging.disable(logging.WARNING)
    try:
        g, ids = _mind(extra)
        for t in range(occasions * PERIOD):
            ph = t % PERIOD
            if ph == 0:
                _fire(g, "a"); _fire(g, "c")
            if ph == 1:
                _fire(g, "b"); _fire(g, "d")
            g.step()
            if reward is not None and ph == reward_at:
                g.inject_reward(reward, scope=set(scope) if scope else None)
        return {k: g.synapses.get(v).weight for k, v in ids.items()}
    finally:
        logging.disable(logging.NOTSET)


def test_without_reward_a_three_factor_mind_changes_no_weight():
    w = _run()
    assert w == pytest.approx({"a>b": 0.3, "b>a": 0.3, "a>z": 0.3, "c>d": 0.3}, abs=1e-6)


def test_the_plain_rule_gives_the_pair_a_direction():
    w = _run(extra={"three_factor_enabled": False})
    assert w["a>b"] > 0.34 and w["b>a"] < 0.05


def test_a_reward_gives_the_pair_a_direction_and_leaves_an_unnamed_pair_alone():
    w = _run(reward=1.0, scope=("a", "b"))
    assert w["a>b"] > 0.3 > w["b>a"]
    assert w["c>d"] == pytest.approx(0.3, abs=1e-6)
    assert w["a>z"] == pytest.approx(0.3, abs=1e-6)      # z never fired: no trace, so nothing to commit


def test_KNOWN_STATE_thirty_full_rewards_move_the_forward_link_by_less_than_a_hundredth():
    """The pairing's change is multiplied by the learning rate when it joins the trace, and the reward multiplies the
    trace by the learning rate again: the committed change is on the order of the rate squared. The plain rule moves
    the same link about seven times as far over the same pairings with no reward at all."""
    rewarded = _run(reward=1.0, scope=("a", "b"))["a>b"] - 0.3
    plain = _run(extra={"three_factor_enabled": False})["a>b"] - 0.3
    assert 0.0 < rewarded < 0.01
    assert plain > 5 * rewarded


def test_KNOWN_STATE_a_reward_twelve_steps_later_commits_as_much_as_one_two_steps_later():
    soon = _run(reward=1.0, scope=("a", "b"), reward_at=3)["a>b"]
    late = _run(reward=1.0, scope=("a", "b"), reward_at=15)["a>b"]
    assert late == pytest.approx(soon, abs=1e-3)


def test_KNOWN_STATE_a_reward_naming_one_end_of_a_link_reaches_it():
    w = _run(reward=1.0, scope=("d",))                   # only d is named; c>d has c at the other end
    assert w["c>d"] > 0.3
    assert w["a>b"] == pytest.approx(0.3, abs=1e-6)
