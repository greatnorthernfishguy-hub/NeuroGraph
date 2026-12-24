# ---- Changelog ----
# [2026-12-23 22:55] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: the hop-by-hop read of the learned arm of tests/small_circuit_transfer.py: when a link is born, whether it
#       strengthens, the forecasts and rewards counted, the cells' firing point, and the charge reached in the probe.
# Why:  the outside look's Addendum 4: "If the wired case works and this fails, locate the first missing event."
# How:  a script; prints only. Run from the worktree root with every CC_* variable cleared.
# -------------------
import sys, logging, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import small_circuit_transfer as T
logging.disable(logging.WARNING)
for sched, rest in (("blocked", 8), ("mixed", 8), ("mixed", 3)):
    for reps in (8, 64):
        g = T.learned(reps, rest, sched)
        st = g._sprout_tally_stats_dict()
        tel = g.get_telemetry()
        rs = g._receiver_stats()
        s = None
        for a in T.ids("A"):
            for b in T.ids("B"):
                s = s or g._find_synapse(a, b)
        tr = None if s is None else {k: round(float(getattr(s, k)), 4) for k in ("weight", "eligibility_trace", "peak_weight") if hasattr(s, k)}
        print("%-7s rest %d reps %2d | bar %3d made %3d cap-stopped %3d | forecasts registered %d, link predictions made %d confirmed %d missed %d, rewards %d | one A>B link %s"
              % (sched, rest, reps, st["crossings"], st["sprouted"], st["blocked_cap"], rs.get("registered", 0),
                 tel.total_predictions_made, tel.total_predictions_confirmed, tel.total_predictions_errors,
                 tel.total_rewards_injected, tr))
        if reps in (8, 64):
            print("        grown:", T.grown(g))
            print("        B cells firing point %s readiness %s" % (sorted(round(g.nodes.get(n).threshold, 2) for n in T.ids("B")), sorted(round(g.nodes.get(n).intrinsic_excitability, 2) for n in T.ids("B"))))
            for _ in range(60): g.step()
            for name, sup in (("A with X", ("A", "X")), ("A alone", ("A",))):
                if name != "A with X":
                    g = T.learned(reps, rest, sched)
                    for _ in range(60): g.step()
                rows = []
                for t in range(10):
                    if t == 0:
                        for p in sup:
                            for n in T.ids(p): T.fire(g, n)
                    # charge read BEFORE the step's reset is not available; read the peak after each step
                    res = g.step()
                    f = set(res.fired_node_ids or [])
                    rows.append("t%d B%d/%.2f C%d/%.2f" % (t, sum(n in f for n in T.ids("B")),
                        max(g.nodes.get(n).voltage / g.nodes.get(n).threshold for n in T.ids("B")),
                        sum(n in f for n in T.ids("C")),
                        max(g.nodes.get(n).voltage / g.nodes.get(n).threshold for n in T.ids("C"))))
                print("        probe %-9s %s" % (name, "  ".join(rows)))
