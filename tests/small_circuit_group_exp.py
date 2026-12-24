"""Outside look 12-24 (third answer): can an EXISTING group recognise B with X selectively, before C occurs?
A hand-made group over B and X only (never C): this shows CAPACITY, not that the mind would form it.
Three kinds of experience, shuffled, rest 30: A then B; (B with X) then C; X alone. Plain timing rule, ties on,
fade 3000, regulator held, incoming budget as given.
Arms: none = no group; plain = the group, its follow rule as live (the original, which cannot be met);
      occ = the group with the by-occasions follow rule (CC_NG_HE_FOLLOW=1's setting, built 12-07, never run).
Usage: group_exp.py <arm> <budget> <repeats> <x_alone per cycle> <seed>"""
import sys, logging, random
sys.path.insert(0, "tests")
import small_circuit_transfer as rig
logging.disable(logging.WARNING)
arm, budget, reps, xn, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
REST = 30
import os
if arm in ("occ", "occ2", "occ2g", "occg"):      # the engine's own switch (it re-applies the store's setting from this each step)
    os.environ["CC_NG_HE_FOLLOW"] = "1" if arm in ("occ", "occg") else "2"
if arm.endswith("g"):           # the cause mark passes through groups (live since 12-19)
    os.environ["CC_NG_CAUSE_GROUPS"] = "1"
rig.HOLD[0] = True
EX = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5, "three_factor_enabled": False,
      "sprout_tally_horizon_steps": 3000.0, "strength_budget_enabled": True, "strength_budget_in": budget,
      "strength_budget_out": None, "strength_budget_interval": 1}
POPS = ("A", "B", "X", "C")


def stepped(g, log, kind, t_rel):
    r = g.step()
    f = set(getattr(r, "fired_node_ids", None) or [])
    hes = set(getattr(r, "fired_hyperedge_ids", None) or [])
    log.append((kind, t_rel, {p: sum(1 for n in rig.ids(p) if n in f) for p in POPS}, len(hes)))
    return r


def lived():
    random.seed(seed)
    rig.causes_on()
    g = rig.bare(EX)
    rig.hold_regulator(g)
    hid = None
    if arm != "none":
        he = g.create_hyperedge(set(rig.ids("B")) | set(rig.ids("X")))
        hid = he.hyperedge_id
    log = []
    for _ in range(5):
        g.step()
    cyc = [(("A",), ("B",), "e1"), (("B", "X"), ("C",), "e2")] + [(("X",), (), "e3")] * xn
    k = 0
    for _ in range(reps):
        cyc = list(cyc)
        random.shuffle(cyc)
        for first, then, name in cyc:
            c = "cc:conv::%s_%d" % (name, k); k += 1
            rig.give(g, first, c)
            for t in range(2):
                stepped(g, log, name, t)
            if then:
                rig.give(g, then, c)
            for t in range(REST + 1):
                stepped(g, log, name, 2 + t)
    return g, hid, log


def probe(g, cue, steps=12, settle=30):
    for _ in range(settle):
        g.step()
    cells = {p: set() for p in POPS}
    he_at, c_at = None, None
    for t in range(steps):
        if t == 0:
            rig.give(g, cue, "cc:conv::probe")
        r = g.step()
        f = set(getattr(r, "fired_node_ids", None) or [])
        for p in POPS:
            cells[p] |= {n for n in rig.ids(p) if n in f}
        if (getattr(r, "fired_hyperedge_ids", None) or []) and he_at is None:
            he_at = t
        if cells["C"] and c_at is None:
            c_at = t
    return {p: len(v) for p, v in cells.items()}, he_at, c_at


g, hid, log = lived()
print("=== arm %s, budget %s, %d repeats, X alone %d a cycle, seed %d" % (arm, budget, reps, xn, seed))
if hid is not None:
    # in the living: on how many experiences of each kind did the group fire, and at which step of the experience
    for kind in ("e1", "e2", "e3"):
        rows = [r for r in log if r[0] == kind]
        n_exp = sum(1 for r in rows if r[1] == 0)
        fired_at = sorted({r[1] for r in rows if r[3]})
        n_fire = sum(1 for r in rows if r[3])
        c_first = sorted({r[1] for r in rows if r[2]["C"]})[:1]
        print("    living %s: %d experiences, group firings %d at step(s) %s; C first fires at step %s"
              % (kind, n_exp, n_fire, fired_at[:4], c_first))
    he = g.hyperedges.get(hid)
    mw = dict(he.member_weights)
    print("    member weights: B %.2f to %.2f, X %.2f to %.2f | members %d | targets %s"
          % (min(mw[n] for n in rig.ids("B")), max(mw[n] for n in rig.ids("B")),
             min(mw[n] for n in rig.ids("X")), max(mw[n] for n in rig.ids("X")), len(mw),
             sorted(he.output_targets)))
    fc = getattr(g.hyperedges, "follow_counts", None)
    print("    follow rule in force: %s | occasions counted, targets learned, tables, counts held: %s"
          % (g.hyperedges.follow_occasions(), fc() if fc else None))
ok = True
want = {"A with X": (5, 5), "A alone": (5, 0), "X alone": (0, 0), "B alone": (None, 0), "B with X": (None, 5)}
for name, cue in (("A with X", ("A", "X")), ("A alone", ("A",)), ("X alone", ("X",)), ("B alone", ("B",)),
                  ("B with X", ("B", "X"))):
    h, _, _ = lived()
    n, he_at, c_at = probe(h, cue)
    wb, wc = want[name]
    good = (wb is None or n["B"] == wb) and n["C"] == wc
    ok = ok and good
    print("    probe %-9s cells fired B %d C %d | group fired at step %s, C first at step %s | %s"
          % (name, n["B"], n["C"], he_at, c_at, "as it should" if good else "WRONG"))
print("    RESULT arm %s budget %s reps %d xn %d seed %d: %s" % (arm, budget, reps, xn, seed, "ALL FIVE" if ok else "not all"))
