"""A group that has learned C: does its target stay while the world keeps confirming, and is it let go when the
world stops? Hand-made group over B and X (capacity only). By-occasions follow rule (CC_NG_HE_FOLLOW=1).
Usage: group_rev.py <unlearn 0|1> <budget> <seed>"""
import sys, logging, random, os
sys.path.insert(0, "tests")
os.environ["CC_NG_HE_FOLLOW"] = "1"
import small_circuit_transfer as rig
logging.disable(logging.WARNING)
unlearn, budget, seed = sys.argv[1] == "1", float(sys.argv[2]), int(sys.argv[3])
REST = 30
rig.HOLD[0] = True
EX = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5, "three_factor_enabled": False,
      "sprout_tally_horizon_steps": 3000.0, "strength_budget_enabled": True, "strength_budget_in": budget,
      "strength_budget_out": None, "strength_budget_interval": 1}
if unlearn:
    EX.update({"he_target_unlearn_enabled": True, "he_target_unlearn_d": 0.02, "he_target_unlearn_p": 0.05,
               "he_target_unlearn_floor": 0.1})
POPS = ("A", "B", "X", "C")
random.seed(seed)
rig.causes_on()
g = rig.bare(EX)
rig.hold_regulator(g)
he = g.create_hyperedge(set(rig.ids("B")) | set(rig.ids("X")))
hid = he.hyperedge_id
for _ in range(5):
    g.step()
K = [0]


def cycles(n, c_follows, sleep_every=8):
    c_at = []
    for i in range(n):
        cyc = [(("A",), ("B",), "e1"), (("B", "X"), ("C",) if c_follows else (), "e2"), (("X",), (), "e3")]
        random.shuffle(cyc)
        for first, then, name in cyc:
            c = "cc:conv::%s_%d" % (name, K[0]); K[0] += 1
            rig.give(g, first, c)
            fired_c = {}
            for t in range(2):
                r = g.step()
                k = sum(1 for x in rig.ids("C") if x in set(r.fired_node_ids or []))
                if k: fired_c[t] = k
            if then:
                rig.give(g, then, c)
            for t in range(REST + 1):
                r = g.step()
                k = sum(1 for x in rig.ids("C") if x in set(r.fired_node_ids or []))
                if k: fired_c[2 + t] = k
            if name == "e2":
                c_at.append(tuple(sorted(fired_c.items())))
        if (i + 1) % sleep_every == 0:
            g.sleep_cycle()
    return c_at


def state(label, c_at):
    h = g.hyperedges.get(hid)
    tw = getattr(h, "output_target_weights", None)
    try:
        tw = {k: round(float(v), 2) for k, v in dict(tw).items()} if tw else tw
    except Exception:
        tw = repr(tw)[:80]
    import collections
    pat = collections.Counter(c_at).most_common(3)
    print("  %-34s targets %d, weights %s | in B-with-X experiences, C cells fired at (step, cells): %s"
          % (label, len(h.output_targets), tw, pat))


def probe(cue):
    import copy
    # the probe must not change the mind under study: fire, read 12 steps, and say that it did live it
    for _ in range(30):
        g.step()
    cells = set(); gf = False
    for t in range(12):
        if t == 0:
            rig.give(g, cue, "cc:conv::probe%d" % K[0]); K[0] += 1
        r = g.step()
        cells |= {x for x in rig.ids("C") if x in set(r.fired_node_ids or [])}
        gf = gf or bool(r.fired_hyperedge_ids)
    return len(cells), gf


print("=== unlearn %s, budget %s, seed %d" % (unlearn, budget, seed))
state("learned (16 cycles, C follows)", cycles(16, True))
state("48 more cycles, C still follows", cycles(48, True))
print("  probe B with X -> C cells %d (group fired %s)" % probe(("B", "X")))
state("32 cycles, C NO LONGER follows", cycles(32, False))
print("  probe B with X -> C cells %d (group fired %s)" % probe(("B", "X")))
state("32 more cycles, C still absent", cycles(32, False))
print("  probe B with X -> C cells %d (group fired %s)" % probe(("B", "X")))
state("16 cycles, C follows again", cycles(16, True))
print("  probe B with X -> C cells %d (group fired %s); B alone -> %d; X alone -> %d"
      % (probe(("B", "X")) + (probe(("B",))[0], probe(("X",))[0])))
