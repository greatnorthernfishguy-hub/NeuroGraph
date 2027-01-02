"""stop_cc_modules: the hosted organs' own stop, within one share of the host's time (brief conduit1229 addendum 18 B).

# ---- Changelog ----
# [2026-12-30 05:25] DudeMan CC (laptop; addendum 21 point 8) -- save only, for the organ that lends the Tonic its body
# [2026-12-30 02:14] DudeMan CC (laptop; addendum 20 point 7) -- "ended" only when the organ says so; each stopped once; none begun without time
# [2026-12-29 22:48] DudeMan CC (laptop) -- created
# What: each organ's stop() is called; one that hangs, one that raises and one without a stop cost neither the others nor the deadline.
# Why:  the instances were retained for a shutdown nobody called.
# How:  made-up organs in the module's own registry of instances.
# -------------------
"""
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cc_ng_organism as org  # noqa: E402


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    monkeypatch.setattr(org, "_cc_module_instances", {})


def test_every_organ_is_stopped_and_let_go():
    done = []
    for m in ("a", "b"):
        org._cc_module_instances[m] = SimpleNamespace(stop=lambda m=m: done.append(m))
    assert org.stop_cc_modules(5.0) == {"a": "ended", "b": "ended"} and sorted(done) == ["a", "b"] and org._cc_module_instances == {}


def test_one_that_hangs_one_that_raises_and_one_without_a_stop_cost_nobody_else(caplog):
    done, go = [], threading.Event()

    def boom():
        raise RuntimeError("no")
    org._cc_module_instances.update(hangs=SimpleNamespace(stop=lambda: go.wait(30)), raises=SimpleNamespace(stop=boom), none=SimpleNamespace(),
                                    good=SimpleNamespace(stop=lambda: done.append(1)))
    t0 = time.monotonic()
    with caplog.at_level(logging.ERROR):
        got = org.stop_cc_modules(0.5)
    took = time.monotonic() - t0
    go.set()
    assert 0.4 < took < 2.0, "back by its deadline"
    assert got["good"] == "ended" and done == [1] and got["none"] == "has no stop"
    assert got["raises"] == "failed: RuntimeError: no" and got["hangs"].startswith("still running")
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2 and any("hangs" in e for e in errors) and any("raises" in e for e in errors)


def test_an_organ_that_calls_it_shutdown_is_stopped_too():
    done = []
    org._cc_module_instances["immunis"] = SimpleNamespace(shutdown=lambda: done.append(1))
    assert org.stop_cc_modules(5.0) == {"immunis": "ended"} and done == [1]


def test_an_organ_that_says_it_has_not_ended_is_not_called_ended(caplog):
    org._cc_module_instances["elmer"] = SimpleNamespace(stop=lambda: False)
    with caplog.at_level(logging.ERROR):
        assert org.stop_cc_modules(5.0)["elmer"].startswith("NOT ended")
    assert "elmer: NOT ended" in caplog.text


def test_each_is_stopped_once_and_without_time_none_is_begun():
    calls, go = [], threading.Event()
    org._cc_module_instances["a"] = SimpleNamespace(stop=lambda: (calls.append(1), go.wait(30)))
    assert org.stop_cc_modules(0.0) == {"a": "no time"} and calls == []
    org.stop_cc_modules(0.2)
    assert org.stop_cc_modules(0.2) == {} and calls == [1]
    go.set()


def test_save_only_reaches_the_organ_that_knows_it_and_the_others_stop_as_always():
    got = []

    class Elmer:
        def stop(self, tear_down=True):
            got.append(("elmer", tear_down))
            return tear_down
    for only in (True, False):
        org._cc_module_instances.update(elmer=Elmer(), other=SimpleNamespace(stop=lambda: got.append(("other", None))))
        out = org.stop_cc_modules(5.0, only)
        assert out["other"] == "ended" and out["elmer"].startswith("NOT ended") == only
    assert sorted(got, key=str) == sorted([("elmer", False), ("other", None), ("elmer", True), ("other", None)], key=str)


def test_nothing_hosted_is_nothing_to_do():
    assert org.stop_cc_modules(1.0) == {}


def test_the_pulses_end_first_and_the_organs_stay_hosted():
    """[2027-01-02] stop_cc_pulses: what the host asks before it saves."""
    done, go = [], threading.Event()
    org._cc_module_instances.update(
        a=SimpleNamespace(stop_pulse=lambda s: done.append(s) or True), slow=SimpleNamespace(stop_pulse=lambda s: False),
        hangs=SimpleNamespace(stop_pulse=lambda s: go.wait(30)), breaks=SimpleNamespace(stop_pulse=lambda s: 1 / 0), none=SimpleNamespace())
    t0 = time.monotonic()
    got = org.stop_cc_pulses(0.3)
    took = time.monotonic() - t0
    go.set()
    assert took < 1.5 and done == [0.3] and len(org._cc_module_instances) == 5, "nothing is let go: the stop comes later"
    assert got == {"a": "", "slow": "its pulse did not end within 0.3 s", "hangs": "its pulse did not end within 0.3 s",
                   "breaks": "ZeroDivisionError: division by zero", "none": "it has no stop_pulse"}
