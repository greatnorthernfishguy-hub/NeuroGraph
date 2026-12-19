# ---- Changelog ----
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; SQ11 stack landing) -- CREATE
# What: the notes a surfacing read leaves for its own merge are per thread; a failed question to the mark is counted
#       and logged at WARNING.
# Why:  outside review 12-19 (concurrent Stop / prompt reads shared the notes; the failures were DEBUG only).
# How:  the real SurfacingMonitor class, made without its constructor (the properties and the helper need no graph).
# -------------------
import logging
import threading

from surfacing import SurfacingMonitor


def _bare():
    return object.__new__(SurfacingMonitor)


def test_the_notes_are_per_thread():
    m = _bare()
    m._mark_in_force, m._cause_in_force, m._one_place_in_force = "MARK", 7, True
    seen = {}
    gate, done = threading.Event(), threading.Event()

    def other():
        seen["start"] = (m._mark_in_force, m._cause_in_force, m._one_place_in_force)
        m._mark_in_force, m._cause_in_force, m._one_place_in_force = None, None, False
        done.set()
        gate.wait(5)

    t = threading.Thread(target=other)
    t.start()
    assert done.wait(5)
    # another read reset ITS notes; this thread's stand
    assert (m._mark_in_force, m._cause_in_force, m._one_place_in_force) == ("MARK", 7, True)
    assert seen["start"] == (None, None, False)      # a thread that has set nothing reads the defaults
    gate.set()
    t.join(5)


def test_a_failed_question_to_the_mark_is_counted_and_said(caplog):
    m = _bare()
    with caplog.at_level(logging.WARNING, logger="neurograph.ces.surfacing"):
        for _ in range(100):
            m._mark_ask_failed("depths", RuntimeError("busy"))
    assert m.mark_ask_failed == 100
    said = [r for r in caplog.records if "could not be asked" in r.getMessage()]
    assert len(said) == 2 and all(r.levelno == logging.WARNING for r in said)   # the first and the 100th


def test_a_read_that_returns_early_leaves_no_note_from_the_read_before():
    """[2026-12-19 second review] the three notes are cleared at the start of every native read, so an early return
    (the key off, no native store) cannot hand the merge an earlier read's mark."""
    import types
    m = _bare()
    m._graph = types.SimpleNamespace(config={})          # surfacing_native_scan off: the read returns at once
    m._mark_in_force, m._cause_in_force, m._one_place_in_force = "OLD MARK", 7, True
    assert m._native_surfaced(5) is None
    assert (m._mark_in_force, m._cause_in_force, m._one_place_in_force) == (None, None, False)
