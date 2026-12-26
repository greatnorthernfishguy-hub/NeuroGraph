# ---- Changelog ----
# [2026-12-25 23:16] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: a current in flight is ONE entry that
#   carries its own cause (the re-form after the landing's third outside REJECT, part B)
# What: on the real native stores and the normal step: a current DUE on a step where a value is held aside, or
#       where the cause mark is busy, lands on time WITH its cause and the step stays native; the passes have no
#       decline left for those reasons; one removed sender whose currents straddle a save is ONE input after the
#       restore; a save holds the currents in flight in ONE section ("in_flight") and a restore never doubles
#       them; a checkpoint from before this change (a "delay_buffer" and nothing else) is read, its currents
#       uncaused; one of the candidate's own (a "delay_buffer" and a cause record's flight) gives its currents from
#       the delay_buffer alone, the flight's tags dropped and counted.
# Why:  Josh 12-25 on the third REJECT: "Reform. Brain-like and not database shaped."; law review 19 and 19b
#       (~/.cache/he-store/land1225/reform_brief.md, part B and the addendum); self-tuner outcome design
#       section 32; round 3 findings 2 and 3.
# [2026-12-26 00:08] the mark-busy case rewritten (brief addendum 3, law review 19c): the pending note is withdrawn.
#       A delivery that cannot take the mark raises before anything is moved, counted; a status read takes the step
#       lock with a bounded wait and touches no mark while another thread holds it.
# How:  every case is compared with the same mind run on without the disturbance. Each was run first on the
#       round-3 heads (wheel 7eaf9bf, engine 8f8dc58); what each did there is in the design page, section 32.
# -------------------
import msgpack
import pytest

import cc_ng_organism as org
import ng_tract
from neuro_foundation import Graph, CheckpointMode

import test_cause_record_saved as R

DECLINES_GONE = ("deliver_step:overflow_value", "deliver_step:cause_mark_busy", "propagate_step:overflow_value")


def _b(rows):
    """What b carries and when it last fired, step by step."""
    return [(r[0], r[1][1], r[2][1], r[4]) for r in rows]


def _control(monkeypatch, n=9):
    ctl = R._mind(monkeypatch)
    R._fire_a(ctl, "turn-1")
    want = R._run_on(ctl, n)
    src = org._cc_source_id("turn-1")
    due = next(i for i, r in enumerate(want) if r[1][1] == src and r[2][1] == 1)
    return want, due


@pytest.mark.parametrize("when", ["the step a fires", "a step between", "the step it is due", "every step"])
def test_a_value_held_aside_never_takes_a_step_from_the_native_passes_or_a_cause_from_a_current(monkeypatch, when):
    """[round 3, finding 3] A current DUE on a declined native delivery step lost its cause: Python applied the
    current, the tag stayed in the native queue, the next accepted delivery dropped it as stale. The native
    delivery and the native sending no longer decline (law review 19, as fire() stopped)."""
    want, due = _control(monkeypatch)
    g = R._mind(monkeypatch)

    def moved(*a, **k):
        raise AssertionError("the queue was moved to Python on a native store")

    held = {"the step a fires": [-1], "a step between": [1], "the step it is due": [due],
            "every step": list(range(-1, 9))}[when]
    assert 1 < due, "the rig: a step must lie between the firing and the landing"
    if -1 in held:
        g.nodes["c"].intrinsic_excitability = 1     # an int: held aside, on a node that has nothing to do with it
    monkeypatch.setattr(g, "_delay_to_python", moved)
    R._fire_a(g, "turn-1")
    got = []
    for i in range(9):
        g.nodes["c"].intrinsic_excitability = 1 if i in held else 1.0
        got += R._run_on(g, 1)
        assert g.__dict__.get("_prop_is_native"), "step %d left the native passes" % i
    assert _b(got) == _b(want)


def test_the_native_passes_have_no_decline_left_for_a_held_value_or_a_busy_mark():
    d = ng_tract.native_declines()
    assert [k for k in DECLINES_GONE if k in d] == []


def _two_hops(monkeypatch):
    """a sends to b (two steps) and b to c (one step), each strong enough to fire its receiver at once."""
    R._env(monkeypatch, False)
    g = Graph(config=dict(R.CFG), native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "b", "c", "anchor"):
        g.create_node(node_id=nid)
    g.create_synapse("a", "b", weight=3.0 * float(g.nodes["b"].threshold), delay=2)
    g.create_synapse("b", "c", weight=3.0 * float(g.nodes["c"].threshold), delay=1)
    g.create_synapse("anchor", "a", weight=0.05, delay=1)
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    return g


def _hops(g, steps):
    """Step on; for b and c: every (cause, depth) either carried on a step it fired."""
    m = org.cc_cause_mark(g)
    seen = {"b": [], "c": []}
    for _ in range(steps):
        fired = g.step().fired_node_ids or []
        t = int(g.timestep)
        for nid in ("b", "c"):
            if nid in fired:
                seen[nid].append((m.sources(g.nodes, [nid], t)[0], m.depths(g.nodes, [nid], t)[0]))
    return seen


def test_no_current_lands_without_its_cause_when_the_mark_is_held_from_outside_the_step(monkeypatch):
    """[brief addendum 3, law review 19c; the outside look's caution] A delayed input that lands and at once fires
    its receiver sends on in the SAME step, and each spike takes its cause from the mark. So a delivery that
    cannot take the mark must not deliver: it raises before anything is moved (a broken contract, counted), and
    nothing reaches b or c without its cause. The "voltage now, note later" form let the second hop go out
    without it."""
    src = org._cc_source_id("turn-1")
    ctl = _two_hops(monkeypatch)
    R._fire_a(ctl, "turn-1")
    want = _hops(ctl, 6)
    assert want == {"b": [(src, 1)], "c": [(src, 2)]}, "the rig: both hops carry the cause when nothing interferes"

    g = _two_hops(monkeypatch)
    R._fire_a(g, "turn-1")
    g.step()                                   # b's input is due on the next step
    m = org.cc_cause_mark(g)
    err = []

    class StepsWhileRead(list):
        """The mark reads its ids while it is held: a step taken from inside that read cannot take it."""
        def __iter__(self):
            if not err:
                err.append(None)
                try:
                    g.step()
                except BaseException as exc:  # noqa: BLE001
                    err.append(exc)
            return list.__iter__(self)

    assert m.seed(g.nodes, StepsWhileRead(["anchor"]), int(g.timestep), org._cc_source_id("turn-2"), 1, 1) == 1
    assert len(err) == 2 and isinstance(err[1], RuntimeError) and "cause mark" in str(err[1]), err
    assert g.synapses.delivery_stats()["mark_busy_raised"] == 1
    assert "mark_busy_notes" not in g.synapses.delivery_stats()
    seen = _hops(g, 6)
    # whatever fired afterwards carried the cause at its own depth; nothing fired bare
    assert all(x == (src, 1) for x in seen["b"]) and all(x == (src, 2) for x in seen["c"]), seen
    assert g.__dict__.get("_prop_is_native")
    # and the mind goes on: the next stimulation reaches both hops with its cause
    src3 = org._cc_source_id("turn-3")
    R._fire_a(g, "turn-3")
    assert _hops(g, 6) == {"b": [(src3, 1)], "c": [(src3, 2)]}


def test_a_status_read_touches_no_mark_while_another_thread_holds_the_step_lock(monkeypatch):
    """[brief addendum 3] What made the mark busy was a reader OUTSIDE the step. Every such reader takes the
    step lock with a bounded wait; when the lock is busy the read is skipped and counted. The reader yields,
    never the step."""
    import threading
    g = R._mind(monkeypatch)
    real = org.cc_cause_mark(g)
    calls = []

    class Spy:
        def __getattr__(self, name):
            calls.append(name)
            return getattr(real, name)

    st = g.__dict__["_cc_cause_state"]
    g.__dict__["_cc_cause_state"] = (st[0], Spy())
    held, release = threading.Event(), threading.Event()

    def holder():
        with g._step_lock:
            held.set()
            release.wait(10)

    th = threading.Thread(target=holder)
    th.start()
    assert held.wait(10)
    try:
        out = org.cc_cause_stats(g, lock_wait_s=0.05)
    finally:
        release.set()
        th.join()
    assert calls == [], calls
    assert out["mark_reads_skipped_step_lock_busy"] == 1 and out["mark_read_skipped_now"] is True
    # what only the mark can say is left out of a skipped read, not answered "no"
    assert not {"door_record", "act_record", "act_events_held", "cause_travels_with_the_spike",
                "mark_through_groups"} & set(out) and out["mark_installed"] is True
    out = org.cc_cause_stats(g, lock_wait_s=0.05)
    assert calls and out["mark_read_skipped_now"] is False and out["mark_reads_skipped_step_lock_busy"] == 1
    assert out["door_record"] is True


def _one_sender(monkeypatch, without_a=False):
    """a sends to b over a link two steps long, too weak to fire b at one landing; two landings fire it."""
    R._env(monkeypatch)
    monkeypatch.setenv("CC_NG_HOMEO_CAUSE_LOOKBACK", "10")
    g = Graph(config=dict(R.CFG), native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "b", "c", "anchor"):
        g.create_node(node_id=nid)
    g.create_synapse("a", "b", weight=0.6 * float(g.nodes["b"].threshold), delay=2)
    g.create_synapse("anchor", "c", weight=0.05, delay=1)
    if without_a:
        g.remove_node("a")
    return g


@pytest.mark.parametrize("saved", [False, True])
def test_one_removed_sender_whose_currents_straddle_a_save_is_one_input_after_the_restore(monkeypatch, tmp_path, saved):
    """[round 3, finding 2] The landed record and the currents in flight numbered the senders they could not name
    each for itself: one removed sender came back as two, and its two currents were summed as two inputs. b is a
    seed of its own cause; ONE input of 0.6 of its threshold does not fire it alone, so its firing is its own
    stimulation's. Two inputs would, and the firing was given to the removed sender's cause."""
    mine, other = org._cc_source_id("turn-b"), org._cc_source_id("turn-a")
    g = _one_sender(monkeypatch)
    assert org.cc_enable_cause(g) is True
    g.step()
    g.step()
    assert org.cc_cause_seed(g, ["b"], [0.01], source="turn-b", door="edge", hand="nudge") == 1
    for k in range(2):
        cur = 2.0 * float(g.nodes["a"].threshold)
        assert org.cc_cause_seed(g, ["a"], [cur], source="turn-a", door="edge", hand="nudge") == 1
        g.stimulate("a", cur)
        g.step()                                    # a fires; four steps on, again
        if k == 0:
            for _ in range(3):
                g.step()
    g.remove_node("a")                              # its first current has landed, its second is on its way
    if saved:
        path = str(tmp_path / "m.msgpack")
        g.checkpoint(path, CheckpointMode.FULL)
        h = _one_sender(monkeypatch, without_a=True)
        assert org.cc_enable_cause(h) is True
        h.restore(path)
        assert org.cc_enable_cause(h) is True
        g = h
    drove = []
    for _ in range(4):
        g.step()
        drove.append(org.cc_cause_mark(g).driven(g.nodes, ["b"])[0])
    assert mine in drove and other not in drove, (drove, mine, other)


def _flying(monkeypatch):
    g = R._mind(monkeypatch)
    R._fire_a(g, "turn-1")
    R._run_on(g, 2)                                 # a's current is on its way
    return g


def _file(g, tmp_path, name="m.msgpack"):
    path = str(tmp_path / name)
    g.checkpoint(path, CheckpointMode.FULL)
    with open(path, "rb") as f:
        return path, msgpack.unpackb(f.read(), raw=False, strict_map_key=False)


def _write(path, data):
    with open(path, "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))


def _back(monkeypatch, path):
    h = R._bare()
    assert org.cc_enable_cause(h) is True
    h.restore(path)
    assert org.cc_enable_cause(h) is True
    return h


def _in_flight(g):
    """Every current on its way, wherever it waits (the store's queue; a restored old "delay_buffer" waits on the
    Python side until the first step takes it over)."""
    rows = list(g.synapses.delay_export()) + list(g._delay_buffer.items())
    return sorted((int(t), str(n), float(c)) for t, row in rows for n, c in row)


def test_a_save_holds_the_currents_in_flight_in_one_section_and_a_restore_does_not_double_them(monkeypatch, tmp_path):
    """[law review 19, part B condition 3] The currents in flight were saved twice ("delay_buffer", and the cause
    record's flight for the caused ones) and both were restored."""
    g = _flying(monkeypatch)
    before = _in_flight(g)
    assert len(before) == 1, "the rig: one current in flight"
    path, data = _file(g, tmp_path)
    assert not data.get("delay_buffer"), "a native store's save writes the currents in flight in one section only"
    assert sum(len(row[1]) for row in data["in_flight"]) == 1
    assert not (data.get("cause_record") or {}).get("flight")
    h = _back(monkeypatch, path)
    assert _in_flight(h) == before
    assert h.__dict__.get("_delay_buffer") == {}
    ctl = _flying(monkeypatch)
    assert R._run_on(h, 6) == R._run_on(ctl, 6)     # one current lands, with its cause, at its step


def test_the_incremental_save_and_the_full_save_write_the_same_currents_in_flight(monkeypatch):
    """[the re-form's outside review, finding 9] A current still waiting on the Python side (an old checkpoint's,
    not yet taken over by a step) was written by the full save into "in_flight" and left out by the incremental
    one: two writers of one fact. Both saves call one writer."""
    g = _flying(monkeypatch)
    other = sorted(str(n) for n in g.nodes)[-1]
    g._delay_buffer[int(g.timestep) + 3] = [(other, 0.25)]
    assert len(_in_flight(g)) == 2, "the rig: one current in the store's queue, one on the Python side"
    full = g.capture_checkpoint(CheckpointMode.FULL, detach=True)
    inc = g.capture_checkpoint(CheckpointMode.INCREMENTAL, detach=True)
    assert not full.get("delay_buffer")
    flat = lambda rows: sorted((int(t), str(e[0]), float(e[1]), e[2], e[3]) for t, es in rows for e in es)  # noqa: E731
    assert [(t, n, c) for t, n, c, _, _ in flat(full["in_flight"])] == _in_flight(g)
    assert flat(inc["in_flight"]) == flat(full["in_flight"])
    assert inc["in_flight"] == full["in_flight"], "one writer: the same rows in the same order"


def test_a_delay_buffer_beside_the_one_section_is_ignored_and_counted(monkeypatch, tmp_path):
    g = _flying(monkeypatch)
    before = _in_flight(g)
    path, data = _file(g, tmp_path)
    assert "in_flight" in data
    data["delay_buffer"] = {str(before[0][0]): [[before[0][1], before[0][2]]]}
    _write(path, data)
    h = _back(monkeypatch, path)
    assert _in_flight(h) == before
    assert h.__dict__.get("_delay_buffer_ignored_at_restore") == 1
    ctl = _flying(monkeypatch)
    assert R._run_on(h, 6) == R._run_on(ctl, 6)


def _old_shape(data, before, keep_flight):
    """The checkpoint as it was written before this change, made from a new one."""
    rec = data.get("cause_record")
    rows = data.pop("in_flight", None)
    if rows is None:                                # written by the code before this change: already that shape
        rows = (rec or {}).get("flight") or []
    data["delay_buffer"] = {}
    for t, n, c in before:
        data["delay_buffer"].setdefault(str(t), []).append([n, c])
    if keep_flight:
        assert rec is not None, "the rig: the mark holds a's seed"
        rec["flight"] = [[int(t), [[str(e[0]), float(e[1]), e[2]] for e in row]] for t, row in rows]
        assert any(e[2] for _, row in rec["flight"] for e in row), "the rig: the current in flight carries a cause"
    elif rec is not None:
        rec["flight"] = []
    return data


@pytest.mark.parametrize("era", ["before this change", "the candidate's own"])
def test_a_checkpoint_of_the_old_shape_gives_its_currents_from_the_delay_buffer_alone_uncaused(monkeypatch, tmp_path, era):
    """[law review 19b] No "in_flight": the old "delay_buffer" is read, as uncaused entries. With a cause record's
    flight beside it (the candidate's own saves): the currents from the delay_buffer only; the flight's tags are
    dropped and counted, never paired with the currents by matching."""
    src = org._cc_source_id("turn-1")
    g = _flying(monkeypatch)
    before = _in_flight(g)
    path, data = _file(g, tmp_path)
    _write(path, _old_shape(data, before, keep_flight=(era != "before this change")))
    h = _back(monkeypatch, path)
    assert _in_flight(h) == before                  # once
    got = R._run_on(h, 6)
    ctl = _flying(monkeypatch)
    want = R._run_on(ctl, 6)
    assert [r[4] for r in got] == [r[4] for r in want]              # b fires at the same step
    assert all(r[1][1] != src for r in got)                         # and carries no cause from the current
    assert h.__dict__.get("_flight_tags_dropped_at_restore", 0) == (1 if era != "before this change" else 0)
