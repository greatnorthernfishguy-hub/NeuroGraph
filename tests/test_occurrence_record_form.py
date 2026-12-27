# ---- Changelog ----
# [2026-12-26 23:51] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 19) -- the bit is a fact of the present firing: test 4's last clause is
#   inverted, and three cases (a thread-driven firing fed by a meeting; a chosen landing with no occurrence; the saves).
# [2026-12-26 21:58] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 6, brief addendum 17) -- a saved mark keeps no stimulations: the ring's events hold them.
# [2026-12-26 18:55] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5 finding 1) -- a saved mark's ninth member is
#   the stimulations a firing can still answer, each [step, cause, door, occurrence]: read so here.
# [2026-12-26 17:36] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5 finding 3) -- the seventh case: the number goes into the hand-over's own receipt
# [2026-12-26 15:16] DudeMan CC (Claude Fable 5.2, laptop; the re-form) -- a case for when the save says the line's counter: not in
#   a mind that never took an arrival, still there when every record has gone. Fails on engine 53f49f2 (key always).
# [2026-12-26 13:33] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addendum 8 step 5: the findings marked)
# What: three direct cases, each the outside reviewer's own: finding 2 (the mark replaced between the pieces of one
#       hand-over: it begins once), finding 6 (an occurrence that begins while nothing is shown is held by nobody),
#       finding 3's second half (a cue is the occurrence it was shown for, not a later hand-over of its cause) and
#       its first half (a firing one of two open occurrences of a cause drove is that one's part alone).
# Why:  the model test (case 1) failed on the parent for the number's identity and never reached these; a finding is
#       marked closed by a test that failed on the parent for the finding's own reason.
# How:  seen failing on the parent (wheel 894f5dd, engine 63c40f6: "began 2 times"; "(1, 1)"; no score for the cell)
#       and passing on the build (wheel 59f92e4). The first half of 3 on the parent: the cell's count (2, 2).
# [2026-12-26 13:04] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addenda 6 to 8: the new form of the arrival part)
# What: a seventh case (the host is given the number of its cue's own hand-over and the showing names it:
#       cc_arrive, cc_cue_occurrence, note_shown(cue_occurrence=)); the rig switches the regulator's cause ledger on
#       again after a restore, as the host does (a restore makes the node store anew and the line holds every
#       piece without the ledger: the random lives then ended with pieces waiting).
# Why:  design s32 A3 ("arrive_hand returns the number to the host; the host hands it with the showing").
# How:  the organism rig of test_cause_record_saved for the seventh case.
# [2026-12-26 09:38] DudeMan CC (Claude Fable 5.2, laptop; the re-form, the form of the brief's addenda 6 to 8) -- CREATE
# What: the six tests owed BEFORE the arrival part's new form is built (self-tuner outcome design, section 32, A5):
#       1 the model-based invariant test over random sequences of hand-over, release, a piece that marks nothing, the
#         mark replaced, a hold, the line off and on, a save, an in-place restore, a cold restore;
#       2 the generated round-trip test over combinations of held state, in place and cold;
#       3 identity across a cold restore (a waiting piece and a landed event of one occurrence say one number);
#       4 provenance from ONE input (a relay marked by a prompt and fired by a re-lived input; two occurrences on one
#         cell; the next hop keeps the bit; one occurrence driving a cell twice sets none);
#       5 ends out of order (a long early occurrence open while later ones end; each record let go by itself);
#       6 the door at the second hop (REFA_1226: 643 of 935 parts turned away as "door not recorded").
# Why:  brief addendum 8 (~/.cache/he-store/land1225/reform_brief.md): "the five tests of addendum 7, written first and
#       each seen failing on the parent heads for its own reason. Add a sixth from REFA_1226". The form: one record of
#       an occurrence on the arrival line (number, cause, channel, begun, ended and how), owned and saved by the line,
#       dropped once ended and unheld; every firing carries the provenance of its strongest marked input (cause, door,
#       occurrence, one bit); the self-tuner reads both, keeps no copy, and holds an occurrence while it reads it.
# How:  the shown-mind rig of test_surfacing_selftune with the arrival line in force. The tests read what exists on the
#       parent wheel too wherever the fact can be seen there (the line's rows, a checkpoint's rows, the tuner's
#       status and scores), so that on the parent each fails on the fact itself. Two things have no reader on the
#       parent and fail there on its absence: what ONE firing carries (EvokedMark.provenance: test 4's last three
#       cases), and a release that breaks off (no way to break a release from Python: that op of test 1 is a Rust
#       unit test beside the line, `line_end_tests`).
# -------------------
import inspect
import itertools
import random

import msgpack
import pytest

import neuro_foundation as NF
import test_surfacing_selftune as T

PROMPT = 1          # the channel field: the prompt hook gave this text
LIFE = 69           # a response by the default mark: (depth 2 + 1) x (window 20 + look-back 3) engine steps
EDGE, THREAD, RELIVED = 1, 2, 3


def _line_mind():
    g, mark, mon = T._shown_mind()
    g.nodes.set_cause_ledger(True)
    g.synapses.arrive_set_on(True)
    return g, mark, mon


def _cold(path):
    """A mind made new from a checkpoint: the restore comes first, with no cause mark in force; then the first mark
    attaches (the record that waited for one is put back), then the tuner."""
    g = T._graph()
    g.restore(path)
    mark = T._marked(g)
    mon = T._mon(g)
    g.nodes.set_cause_ledger(True)      # as _line_mind: the line releases nothing without the regulator's ledger
    return g, mark, mon


def _hand(g, pieces, cause, channel=PROMPT, strength=1.6, hand=1):
    """ONE hand-over to the line. Returns the occurrence number the line gave it (0: nothing was taken)."""
    ps = [[(nid, strength * (float(g.nodes[nid].threshold) if nid in g.nodes else 1.0)) for nid in piece]
          for piece in pieces]
    before = [r[6] for r in g.synapses.arrive_export()]
    got = g.synapses.arrive_hand(ps, cause, 1, hand, 0.0, channel)
    rows = g.synapses.arrive_export()
    if (got[0] if isinstance(got, tuple) else got) == 0:
        return 0
    assert len(rows) == len(before) + 1 and rows[-1][0] == cause
    if isinstance(got, tuple):
        assert got[1] == rows[-1][6]        # the number the host is handed is the record's own
    return rows[-1][6]


def _arr(mon):
    """The tuner's counts of arrivals. A tuner that has not been through a step yet (a mind just made from a
    checkpoint) has begun, read and settled nothing."""
    out = (mon.tuning_stats() or {}).get("outcome")
    if not out:
        return {"begun": 0, "open": 0, "settled": 0}
    return out["arrivals"]


def _saved(path):
    with open(path, "rb") as f:
        return msgpack.unpackb(f.read(), raw=False, strict_map_key=False)


def _scores(mon):
    return {s["node_id"]: s for s in mon.engagement_scores()}


# ---------------------------------------------------------------------------------------------------------------
# 1. the model-based invariant test
# ---------------------------------------------------------------------------------------------------------------

class _OneNumber:
    """Every holder of an occurrence says the same number: one hand-over (here: one cause, each hand-over is given a
    cause of its own) has ONE number for as long as anything names it, and a number is never another hand-over's."""

    def __init__(self):
        self.cause_of = {}
        self.number_of = {}

    def says(self, number, cause, where):
        if not number:
            return
        assert self.cause_of.setdefault(number, cause) == cause, \
            "%s: occurrence %d names cause %d; it was cause %d's" % (where, number, cause, self.cause_of[number])
        assert self.number_of.setdefault(cause, number) == number, \
            "%s: cause %d's hand-over is occurrence %d; it was %d" % (where, cause, number, self.number_of[cause])

    def read_line(self, g, where):
        rows = g.synapses.arrive_export()
        for r in rows:
            assert r[6] > 0, "%s: a record on the line with no number" % where
            self.says(r[6], r[0], where + ", the line")
        assert len({r[6] for r in rows}) == len(rows), "%s: two records on the line share a number" % where
        return rows

    def read_save(self, path, where):
        data = _saved(path)
        for r in data.get("arrival_line") or []:
            if len(r) > 6:
                self.says(r[6], r[0], where + ", the saved line")
        mark = (data.get("cause_record") or {}).get("mark") or []
        for e in (mark[6] if len(mark) > 6 else []):
            if len(e) > 5:
                self.says(e[5], e[1], where + ", a saved landing")
        for s in (mark[2] if len(mark) > 2 else []):
            if len(s) > 9:
                self.says(s[9], s[5], where + ", a saved mark's drive")
        for la in (mark[5] if len(mark) > 5 else []):
            if len(la) > 11:
                self.says(la[11], la[7], where + ", a saved landed current")
        for tick in data.get("in_flight") or []:
            for e in tick[1]:
                if e[3] is not None and len(e[3]) > 7:
                    self.says(e[3][7], e[3][3], where + ", a saved current in flight")
        return data


@pytest.mark.parametrize("seed", range(8))
def test_over_random_lives_an_occurrence_begins_once_is_held_while_read_and_keeps_its_number(seed, tmp_path):
    """Section 32, A5 test 1. Held after EVERY operation:
    - every holder of an occurrence says the same number, and a number is never given to a second hand-over;
    - the tuner begins no more arrivals than hand-overs that could begin one (one hand-over cannot begin twice);
    - what the tuner holds is on the line: a record is dropped only when it has ended and nothing holds it;
    - a load releases every hold;
    and at the end, with the line running and nothing more handed over: the line is empty and nothing is held."""
    rnd = random.Random(1226 + seed)
    g, mark, mon = _line_mind()
    one = _OneNumber()
    path = str(tmp_path / "m.msgpack")
    saved = False
    cause = 1000
    can_begin = 0           # hand-overs on this mind that carry the channel and have a piece that marks a cell
    held_depth = 0
    cells = ["n%02d" % i for i in range(3, 10)]

    def check(where):
        rows = one.read_line(g, where)
        a = _arr(mon)
        assert a["begun"] <= can_begin, "%s: %d arrivals begun from %d hand-overs" % (where, a["begun"], can_begin)
        with_channel = sum(1 for r in rows if r[5] == PROMPT)
        assert a["open"] <= with_channel, \
            "%s: the tuner reads %d occurrences and the line holds %d records that can be read" % (where, a["open"], with_channel)
        for r in rows:
            if not r[4]:                                   # no piece left: it is here only because it is held
                assert r[5] == PROMPT and len(r) > 9 and r[9] is not None, "%s: a record with no piece left and no end" % where
        return rows, a

    for k in range(45):
        op = rnd.choice(["hand", "hand", "hand", "plain", "step", "step", "step", "idle", "mark", "hold", "off",
                         "save", "in place", "cold", "show"])
        where = "seed %d, op %d (%s)" % (seed, k, op)
        if op in ("hand", "plain"):
            cause += 1
            pieces = []
            for _ in range(rnd.randint(1, 4)):
                pieces.append(rnd.choice([[rnd.choice(cells)], [rnd.choice(cells)], [], ["no_such_cell"]]))
            if not any(p and p != ["no_such_cell"] for p in pieces):
                pieces.append([rnd.choice(cells)])
            channel = PROMPT if op == "hand" else 0
            number = _hand(g, pieces, cause, channel=channel)
            if number and channel == PROMPT:
                can_begin += 1
        elif op == "step":
            T._steps(g, rnd.randint(1, 3))
        elif op == "idle":
            T._steps(g, LIFE + 12)
        elif op == "mark":
            mark = NF.ng_tract.EvokedMark()
            g.synapses.set_cause_mark(mark)
        elif op == "hold":
            if held_depth:
                g.synapses.arrive_hold(False)
                held_depth -= 1
            else:
                g.synapses.arrive_hold(True)
                held_depth += 1
        elif op == "off":
            g.synapses.arrive_set_on(not g.synapses.arrive_is_on())
        elif op == "show":
            mon.note_shown([rnd.choice(cells)], learn=False)
        elif op == "save":
            g.checkpoint(path)
            one.read_save(path, where)
            saved = True
            at_save = (dict(one.cause_of), dict(one.number_of))
        elif op in ("in place", "cold") and saved:
            if op == "in place":
                g.restore(path)
            else:
                g, mark, mon = _cold(path)
                can_begin = 0
                # a mind made new from the save never knew what the old mind handed over after it
                one.cause_of, one.number_of = dict(at_save[0]), dict(at_save[1])
            held_depth = 0
            while g.synapses.arrive_holding():
                g.synapses.arrive_hold(False)
            g.synapses.arrive_set_on(True)
            g.nodes.set_cause_ledger(True)      # a restore makes the node store anew: the host switches it on again
            rows = one.read_line(g, where)
            # a record that came back not yet begun can begin, once, on this mind
            can_begin += sum(1 for r in rows if r[5] == PROMPT and not r[7])
            assert _arr(mon)["open"] == 0, "%s: a hold outlived the load" % where
        check(where)

    while g.synapses.arrive_holding():
        g.synapses.arrive_hold(False)
    g.synapses.arrive_set_on(True)
    T._steps(g, 2 * (LIFE + 20))
    rows, a = check("seed %d, the end" % seed)
    assert rows == [] and a["open"] == 0, "seed %d: at rest the line holds %d records and the tuner %d" % (seed, len(rows), a["open"])


# ---------------------------------------------------------------------------------------------------------------
# 2. the generated round-trip test
# ---------------------------------------------------------------------------------------------------------------

def _what_a_save_holds(data):
    """The rows of a checkpoint that name an occurrence, as they must come back: the line's waiting records (the
    handed-over clock time apart: a restore sets it to its own clock), the landings on the mark's record, the marks,
    the landed currents, the currents in flight."""
    line = [r[:3] + r[4:] for r in (data.get("arrival_line") or []) if r[4]]
    mark = (data.get("cause_record") or {}).get("mark") or []
    part = lambda i: sorted(mark[i], key=repr) if len(mark) > i else []     # noqa: E731
    return {"line": line, "landings": part(6), "marks": part(2), "landed": part(5),
            "in_flight": data.get("in_flight") or []}


@pytest.mark.parametrize("landed,channel,second,flight,mode", list(itertools.product(
    (0, 1, 3), (PROMPT, 0), (False, True), (False, True), ("in place", "cold"))))
def test_what_a_save_holds_of_an_occurrence_comes_back_as_it_was(landed, channel, second, flight, mode, tmp_path):
    """Section 32, A5 test 2. Over every combination of: how many of an occurrence's three pieces had landed at the
    save (none: waiting; one: begun; all: ended, its response still being read); with the channel or without; a
    second occurrence of another cause overlapping it or not; a current in flight carrying it or not; restored in
    place or into a new mind. A save taken right after the restore holds the same rows, the numbers unchanged, and
    the next hand-over is given a number no saved record has."""
    g, mark, mon = _line_mind()
    if flight:
        g.create_synapse("n06", "n09", weight=2.0, delay=3)        # what n06 sends is still on its way at the save
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    first = _hand(g, [["n06"], ["n07"], ["n05"]], 800, channel=channel)
    other = _hand(g, [["n08"], [], ["n04"]], 801) if second else 0
    T._steps(g, landed)
    a, b = str(tmp_path / "a.msgpack"), str(tmp_path / "b.msgpack")
    g.checkpoint(a)
    was = _what_a_save_holds(_saved(a))
    numbers = [r[5] for r in was["line"]]                       # (the clock time was taken out: one place earlier)
    if landed < 3:
        assert first in numbers
    if mode == "in place":
        T._steps(g, 2)                                          # the mind goes on, then goes back
        g.restore(a)
    else:
        g, mark, mon = _cold(a)
    g.checkpoint(b)
    now = _what_a_save_holds(_saved(b))
    for key in ("line", "landings", "marks", "landed", "in_flight"):
        assert now[key] == was[key], "%s: the saved %s did not come back as saved" % (mode, key)
    again = _hand(g, [["n03"]], 802)
    assert again > max([first, other] + numbers), "a hand-over after the restore was given a number already given"


# ---------------------------------------------------------------------------------------------------------------
# 3. identity across a cold restore
# ---------------------------------------------------------------------------------------------------------------

def test_a_waiting_piece_and_a_landed_event_of_one_occurrence_say_one_number_after_a_cold_restore(tmp_path):
    """Section 32, A5 test 3 (outside review of the re-form, finding 5: the line's record came back as occurrence 1
    and its landing as occurrence 2). No occurrence is renumbered: after the restore, and after the first mark
    attaches, the record on the line and the landing on the mark's record say the number the line gave."""
    g, mark, mon = _line_mind()
    g.step()
    _hand(g, [["n08"]], 810)                                    # an earlier one, so the number asked about is not 1
    T._steps(g, 2)
    number = _hand(g, [["n06"], ["n07"], ["n05"]], 811)
    g.step()                                                    # its first piece has landed; two wait
    a, b = str(tmp_path / "a.msgpack"), str(tmp_path / "b.msgpack")
    g.checkpoint(a)
    g2, mark2, mon2 = _cold(a)
    row = [r for r in g2.synapses.arrive_export() if r[0] == 811]
    assert len(row) == 1 and row[0][6] == number
    g2.checkpoint(b)
    data = _saved(b)
    landings = [e for e in data["cause_record"]["mark"][6] if e[1] == 811]
    assert len(landings) == 1 and landings[0][5] == number, \
        "the landing says occurrence %s and the line's record %d" % (landings[0][5:6], number)
    assert [r[6] for r in data["arrival_line"] if r[0] == 811] == [number]
    g2.step()                                                   # the next piece lands under the same number
    g2.checkpoint(b)
    assert sorted(e[5] for e in _saved(b)["cause_record"]["mark"][6] if e[1] == 811) == [number, number]


# ---------------------------------------------------------------------------------------------------------------
# 4. provenance from one input
# ---------------------------------------------------------------------------------------------------------------

def test_a_relay_marked_by_a_prompt_and_fired_by_a_relived_input_passes_on_the_relived_door(tmp_path):
    """Section 32, A5 test 4, first case (outside review of the re-form, finding 1). A prompt's piece reaches a relay
    without firing it: the relay carries the prompt's mark. Replay then re-lives the same turn cause upstream and
    fires the relay. What the relay sends is what DROVE that firing (the re-lived door, no occurrence), not the door
    of the mark it holds: the watched cell it fires is no part of the prompt's response."""
    g, mark, mon = _line_mind()
    g.create_synapse("n02", "n01", weight=2.0, delay=1)
    g.create_synapse("n01", "n05", weight=2.0, delay=1)
    assert mon.note_shown(["n05", "n09"], learn=False) == 2
    g.step()
    thr = float(g.nodes["n01"].threshold)
    quiet = [[("n01", 0.3 * thr)]] + [[] for _ in range(14)] + [[("n09", 1.6 * float(g.nodes["n09"].threshold))]]
    got = g.synapses.arrive_hand(quiet, 960, 1, 1, 0.0, PROMPT)
    assert (got[0] if isinstance(got, tuple) else got) == 2
    fired = set(g.step().fired_node_ids)
    assert "n01" not in fired                                   # marked by the prompt, and quiet
    T._steps(g, 5)                                              # past the look-back of its own stimulation
    assert mark.seed(g.nodes, ["n02"], g.timestep, 960, RELIVED, 0) == 1
    T._warm(g, "n02", 1.60)
    fired = set()
    for _ in range(4):
        fired |= set(g.step().fired_node_ids)
    assert {"n02", "n01", "n05"} <= fired                       # re-lived, through the relay, onto the watched cell
    T._steps(g, LIFE + 60)
    a = _arr(mon)
    assert (a["begun"], a["settled"]) == (1, 1)
    by = _scores(mon)
    assert (by["n09"]["arrivals"], by["n09"]["taken_part"]) == (1, 1)     # the prompt's own last piece is its response
    assert (by["n05"]["arrivals"], by["n05"]["taken_part"]) == (1, 0), \
        "a firing replay drove through a relay was scored as the prompt's response"


def _provenance(mark, g, nid):
    read = getattr(mark, "provenance", None)
    assert read is not None, "the mark does not say what a firing carries (cause, door, occurrence, the bit)"
    return read(g.nodes, [nid])[0]


def test_two_occurrences_on_one_cell_give_the_strongest_ones_tuple_with_the_bit_and_the_next_hop_carries_none():
    """Section 32, A5 test 4, the other three cases. The tuple of a firing is its strongest marked input's, whole;
    the bit says more than one distinct occurrence was among the inputs weighed FOR THAT FIRING, and is sent on to
    nobody (addendum 19: before, the next hop kept it); one occurrence reaching a cell by two inputs sets none."""
    g, mark, mon = _line_mind()
    g.create_synapse("n01", "n05", weight=2.0, delay=1)
    g.create_synapse("n02", "n05", weight=1.0, delay=1)
    g.create_synapse("n05", "n07", weight=2.0, delay=1)
    g.create_synapse("n03", "n08", weight=2.0, delay=1)
    g.create_synapse("n04", "n08", weight=1.0, delay=1)
    g.step()
    one = _hand(g, [["n01"]], 970)
    two = _hand(g, [["n02"]], 971)
    same = _hand(g, [["n03", "n04"]], 972)
    assert len({one, two, same}) == 3
    fired = set()
    for _ in range(4):
        fired |= set(g.step().fired_node_ids)
    assert {"n01", "n02", "n03", "n04", "n05", "n07", "n08"} <= fired
    assert _provenance(mark, g, "n01") == (970, EDGE, one, False)            # a seeded cell: its own seed's
    assert _provenance(mark, g, "n05") == (970, EDGE, one, True)             # the strongest input's, and the bit
    assert _provenance(mark, g, "n07") == (970, EDGE, one, False)            # one occurrence reached it: no bit
    assert _provenance(mark, g, "n08") == (972, EDGE, same, False)           # one occurrence, twice: no bit


# ---------------------------------------------------------------------------------------------------------------
# 5. ends out of order
# ---------------------------------------------------------------------------------------------------------------

def test_a_long_early_occurrence_stays_open_while_later_ones_end_and_each_record_is_let_go_by_itself():
    """Section 32, A5 test 5. The line keeps an ended record for as long as the tuner holds it and drops it then, each
    by itself: no span, no cursor. A record that ended before an older one is let go before it."""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    long_one = _hand(g, [["n06"]] + [[] for _ in range(3 * LIFE)] + [["n07"]], 980)
    g.step()
    numbers = lambda: [r[6] for r in g.synapses.arrive_export()]            # noqa: E731
    first = _hand(g, [["n05"]], 981)
    g.step()                                                    # its only piece went: it has ended
    assert numbers() == [long_one, first], "a record was let go while its response was being read"
    T._steps(g, LIFE + 10)
    a = _arr(mon)
    assert (a["settled"], a["open"]) == (1, 1) and numbers() == [long_one]
    assert mon.note_shown(["n04"], learn=False) == 1
    g.step()
    second = _hand(g, [["n04"]], 982)
    g.step()
    assert numbers() == [long_one, second]
    T._steps(g, LIFE + 10)
    a = _arr(mon)
    assert (a["settled"], a["open"]) == (2, 1) and numbers() == [long_one]
    T._steps(g, 3 * LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["settled"], a["open"]) == (3, 3, 0) and numbers() == []


# ---------------------------------------------------------------------------------------------------------------
# 6. the door at the second hop
# ---------------------------------------------------------------------------------------------------------------

def test_a_part_driven_through_a_cell_that_holds_an_older_causes_mark_is_counted_by_the_door_its_input_carried():
    """Section 32, A5 test 6 (REFA_1226: 643 of 935 parts were turned away as "door not recorded"). A relay holds
    the mark of an OLDER cause (the thread's). A prompt then drives it, and it fires a watched cell. The door of the
    prompt's cause travels with what the relay sends, so the watched cell's part is the prompt's, by its door."""
    g, mark, mon = _line_mind()
    g.create_synapse("n02", "n01", weight=2.0, delay=1)
    g.create_synapse("n01", "n05", weight=2.0, delay=1)
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    assert mark.seed(g.nodes, ["n01"], g.timestep, 900, THREAD, 0) == 1     # the older cause's mark, no firing
    T._steps(g, 5)                                              # past the look-back of that stimulation
    _hand(g, [["n02"]] + [[] for _ in range(6)] + [["n09"]], 950)
    fired = set()
    for _ in range(4):
        fired |= set(g.step().fired_node_ids)
    assert {"n02", "n01", "n05"} <= fired
    T._steps(g, LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["settled"]) == (1, 1)
    by = _scores(mon)
    assert (by["n05"]["arrivals"], by["n05"]["taken_part"]) == (1, 1), \
        "the part was turned away: parts by door %r" % (a.get("parts_other_door"),)


# 7. the host is handed the number of its cue's own hand-over (section 32, A3: "arrive_hand returns the number to
#    the host; the host hands it with the showing")
def test_the_host_is_given_the_number_of_its_cues_own_hand_over_and_the_showing_names_it(monkeypatch):
    """The engine's one caller of the line (cc_arrive) is answered (pieces, the occurrence). It returns the pieces and
    puts the number in the receipt THAT hand-over was made with, and keeps it nowhere else: each hand-over of one text
    has its own number in its own receipt. Without a channel there is no arrival and no number."""
    import cc_ng_organism as org
    import test_cause_record_saved as R
    g = R._mind(monkeypatch, line=True)
    text, other = "what the prompt said", "a text no hook gave"
    name = org.cc_turn_id_of_text(text)
    pieces = [[(n, 1.6 * float(g.nodes[n].threshold))] for n in ("a", "c")]
    first, second, none = {}, {}, {}
    assert org.cc_arrive(g, pieces, source=name, door="edge", hand="nudge", channel="prompt", receipt=first) == 2
    row = g.synapses.arrive_export()[-1]
    assert first == {"occurrence": row[6]} and row[0] == org.cc_cue_cause(text) and row[5] == PROMPT
    assert org.cc_arrive(g, [[("b", 1.0)]], source=org.cc_turn_id_of_text(other), door="edge", hand="nudge",
                         receipt=none) == 1
    assert none == {}
    assert org.cc_arrive(g, pieces, source=name, door="edge", hand="nudge", channel="prompt", receipt=second) == 2
    again = second["occurrence"]
    assert again > first["occurrence"] == row[6] and again == g.synapses.arrive_export()[-1][6]
    assert not hasattr(org, "cc_cue_occurrence") and "_cc_cue_occurrence" not in g.__dict__
    # and the monitor hands the number to the wheel's watch: a cue with its occurrence is kept, one without is counted
    mon = T._mon(g)
    g.step()
    assert mon.note_shown(["b"], learn=False, cue_source=org.cc_cue_cause(text), cue_occurrence=again) == 1
    a = _arr(mon)
    assert a["cues_no_occurrence"] == 0
    assert mon.note_shown(["c"], learn=False, cue_source=org.cc_cue_cause(other)) == 1
    assert _arr(mon)["cues_no_occurrence"] == 1


# ---------------------------------------------------------------------------------------------------------------
# the outside reviewer's own cases for findings 2, 6 and 3 (second half), by themselves
# ---------------------------------------------------------------------------------------------------------------

def test_a_hand_over_whose_mark_is_replaced_between_its_pieces_begins_once():
    """Outside review of the re-form, finding 2, the reviewer's own case. A prompt of several pieces has begun and its
    response is being read; the mark is replaced between two of its pieces (the change of reader makes that reading
    void) and the hand-over's last piece is released afterwards. It is ONE hand-over: it began once. (Before: the
    void arrival was settled out of the tuner's list, and the last piece of the same record opened a second one.)"""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _hand(g, [["n06"], [], [], [], [], [], ["n07"]], 990)
    T._steps(g, 3)
    assert _arr(mon)["begun"] == 1
    g.synapses.set_cause_mark(NF.ng_tract.EvokedMark())         # another reader, between two pieces of the hand-over
    T._steps(g, LIFE + 40)                                      # its last piece is released; everything is read out
    a = _arr(mon)
    assert (a["begun"], a["open"]) == (1, 0), "one hand-over began %d times" % a["begun"]


def test_an_occurrence_that_begins_while_nothing_is_shown_is_held_by_nobody():
    """Outside review of the re-form, finding 6. Nothing is being shown (no watch is open) and a prompt arrives. The
    tuner takes no hold of it: nothing is begun on its side, nothing stays open, and the line lets the record go at
    its end. (Before: an arrival was opened with no watch to read it for, and nothing ever closed it for that.)"""
    g, mark, mon = _line_mind()
    g.step()
    assert _hand(g, [["n06"]], 991) > 0
    T._steps(g, 3)
    a = _arr(mon)
    assert (a["begun"], a["open"]) == (0, 0), "an arrival nobody watches was opened: %r" % ((a["begun"], a["open"]),)
    assert g.synapses.arrive_export() == []


def test_a_cue_is_the_occurrence_it_was_shown_for_and_not_a_later_hand_over_of_its_cause():
    """Outside review of the re-form, finding 3, second half. Two hand-overs under ONE cause are open together. A
    cell is shown FOR the first (its cue is that occurrence, by number) and then takes part in the second. The first
    is on neither of its counts; the second is an arrival like any other for it, and its part is counted. (Before: a
    cue was a cause, so "which occurrence" was worked out again: the newest of the cause when the cue was told, and
    every later one of that cause while the watch stood.)"""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n04"], learn=False) == 1             # something is being shown when the first begins
    g.step()
    first = _hand(g, [["n06"], [], [], [], [], [], ["n07"]], 993)
    T._steps(g, 2)
    kw = {"cue_occurrence": first} if "cue_occurrence" in inspect.signature(mon.note_shown).parameters else {}
    assert mon.note_shown(["n05"], learn=False, cue_source=993, **kw) == 1
    g.step()
    second = _hand(g, [["n05"]], 993)                         # the same cause handed over again: another occurrence
    assert second != first
    fired = set()
    for _ in range(3):
        fired |= set(g.step().fired_node_ids)
    assert "n05" in fired
    T._steps(g, LIFE + 40)
    s = _scores(mon).get("n05") or {}
    assert (s.get("arrivals"), s.get("taken_part")) == (1, 1), "n05's count: %r" % ((s.get("arrivals"), s.get("taken_part")),)


def test_a_firing_one_of_two_open_occurrences_of_a_cause_drove_is_that_ones_part_alone():
    """Outside review of the re-form, finding 3, first half. Two hand-overs under ONE cause are open together and a
    shown cell fires once, driven by the first one's own piece. It existed for both and took part in ONE. (Before: a
    part was (cell, cause, door), and the occurrence was worked out again from cause and step, so the firing counted
    for every open occurrence of that cause.)"""
    g, mark, mon = _line_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _hand(g, [["n06"], [], [], [], ["n05"]], 994)             # its last piece lands on the shown cell
    g.step()
    _hand(g, [["n07"]], 994)                                  # the same cause again: begun before that piece lands
    fired = set()
    for _ in range(6):
        fired |= set(g.step().fired_node_ids)
    assert "n05" in fired
    T._steps(g, LIFE + 40)
    a = _arr(mon)
    assert (a["begun"], a["settled"]) == (2, 2)
    s = _scores(mon).get("n05") or {}
    assert (s.get("arrivals"), s.get("taken_part")) == (2, 1), "n05's count: %r" % ((s.get("arrivals"), s.get("taken_part")),)


def test_the_save_says_the_lines_counter_only_once_it_has_given_a_number(tmp_path):
    """A mind that never took an arrival saves the key set it always did. One that did keeps saying the counter after
    its last record has gone, so a restored mind never gives a number again."""
    g, mark, mon = _line_mind()
    g.step()
    path = str(tmp_path / "never.msgpack")
    g.checkpoint(path)
    assert "arrival_occurrences" not in _saved(path)
    number = _hand(g, [["n06"]], 995)
    T._steps(g, 3)
    assert number > 0 and g.synapses.arrive_export() == []       # its record has gone
    path = str(tmp_path / "once.msgpack")
    g.checkpoint(path)
    assert _saved(path)["arrival_occurrences"] == number
    g2, _, _ = _cold(path)
    assert _hand(g2, [["n06"]], 996) > number


# ---------------------------------------------------------------------------------------------------------------
# the bit is a fact of the PRESENT firing (brief addendum 19)
# ---------------------------------------------------------------------------------------------------------------

def _meeting(g):
    """n01 and n02, each under its own hand-over, fire n05 together."""
    g.create_synapse("n01", "n05", weight=2.0, delay=1)
    g.create_synapse("n02", "n05", weight=1.0, delay=1)
    g.step()
    return _hand(g, [["n01"]], 975), _hand(g, [["n02"]], 976)


def test_a_thread_driven_firing_fed_by_a_cell_where_two_occurrences_met_carries_no_bit():
    """n05's firing is of two occurrences. It feeds n07, weakly, and the mind's own thread stimulates n07 and fires it: a
    firing with no occurrence. It says nothing of a meeting, nor does the cell it fires. (On the copy of the live mind the
    thread's own round kept the bit for good.)"""
    g, mark, mon = _line_mind()
    g.create_synapse("n05", "n07", weight=0.3, delay=1)
    g.create_synapse("n07", "n08", weight=2.0, delay=1)
    one, _two = _meeting(g)
    for _ in range(4):
        if "n05" in g.step().fired_node_ids:
            break
    assert _provenance(mark, g, "n05") == (975, EDGE, one, True)
    assert mark.seed(g.nodes, ["n07"], g.timestep, 1, THREAD, 0) == 1
    T._warm(g, "n07", 1.6)
    fired = set()
    for _ in range(3):
        fired |= set(g.step().fired_node_ids)
    assert {"n07", "n08"} <= fired
    assert _provenance(mark, g, "n07") == (1, THREAD, 0, False)
    assert _provenance(mark, g, "n08") == (1, THREAD, 0, False)


def test_a_firing_whose_chosen_landing_has_no_occurrence_carries_no_bit_whatever_the_weaker_ones_carry():
    g, mark, mon = _line_mind()
    g.create_synapse("n03", "n05", weight=1.2, delay=1)
    g.create_synapse("n01", "n05", weight=0.3, delay=1)
    g.create_synapse("n02", "n05", weight=0.3, delay=1)
    g.step()
    _hand(g, [["n01"]], 977)
    _hand(g, [["n02"]], 978)
    assert mark.seed(g.nodes, ["n03"], g.timestep, 1, THREAD, 0) == 1
    T._warm(g, "n03", 1.6)
    fired = set()
    for _ in range(3):
        fired |= set(g.step().fired_node_ids)
    assert {"n01", "n02", "n03", "n05"} <= fired
    assert _provenance(mark, g, "n05") == (1, THREAD, 0, False)


def test_no_save_says_the_bit_of_a_current_and_one_that_does_is_read_without_it_and_counted(tmp_path):
    """A current in flight and a landed one say which cause, door and occurrence sent them, and no bit. A save of before,
    which ends each with one, comes back with every bit ignored, counted."""
    g, mark, mon = _line_mind()
    g.create_synapse("n05", "n07", weight=2.0, delay=6)
    one, _two = _meeting(g)
    for _ in range(4):
        if "n05" in g.step().fired_node_ids:
            break
    assert _provenance(mark, g, "n05")[3] is True
    path = str(tmp_path / "now.msgpack")
    g.checkpoint(path)
    data = _saved(path)
    landed = data["cause_record"]["mark"][5]
    tags = [e[3] for _, row in data["in_flight"] for e in row if e[3] is not None]
    assert landed and tags and {len(r) for r in landed} == {12} and {len(t) for t in tags} == {8}
    for r in landed + tags:
        r.append(True)
    old = str(tmp_path / "before.msgpack")
    with open(old, "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    g2, mark2, _ = _cold(old)
    assert g2.synapses.lived_stats()[16] == len(landed) + len(tags)
    fired = False
    for _ in range(8):
        fired |= "n07" in g2.step().fired_node_ids
    assert fired and _provenance(mark2, g2, "n07") == (975, EDGE, one, False)
