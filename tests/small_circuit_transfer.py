# ---- Changelog ----
# [2026-12-23 22:55] DudeMan CC -- the LEARNED arm added (no wiring given; the two experiences are lived under the
#       daemon's own growth and plasticity settings; each probe runs on a separate identical mind).
#       Run: tests/small_circuit_transfer.py learned blocked|mixed <rests> <repeats>;
#       hop-by-hop read: tests/small_circuit_transfer_read.py. Results: docs dev-log 2026-12-08 file, entry 12-23 22:55.
# [2026-12-23 22:49] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: the native transfer experiment, WIRED arm. Four small populations on the real native stores and the normal
#       step: A (warming snow), B (water), X (a freezing surface), C (ice forming). Wiring given by hand: A -> B, and
#       B with X -> C by convergence (each alone is not enough). Probe: A and X are supplied, B and C never are.
#       Question: does B come up by itself, and does C follow? Every hop is read: firing, charge, registered forecast.
# Why:  the outside look's Addendum 4 (docs reports/2026-12-20-outside-look-neurograph-as-a-mind.md, section B):
#       "Give the native engine two experiences that never contained the answer together. See whether it can use one
#       to finish the other." Josh 12-23: the ice-melt, and "there is a metric butt ton of chronological and time
#       based functionality built natively into the SNN." A wired success shows capacity only; the learned arm follows.
# How:  a script, not a test file yet: it prints what happened hop by hop and each control. No recall sweep, no
#       anticipation list, no vector store: stimulation of A and X only. Run with every CC_* variable cleared.
# -------------------
import logging
import sys

from neuro_foundation import Graph

N = 5                      # cells in each population
POPS = ("A", "B", "X", "C")


def ids(p):
    return [f"{p}{i}" for i in range(N)]


def mind(w_ab, w_bc, w_xc, d_ab=2, d_bc=2, d_xc=4, extra=None, cut=()):
    cfg = {"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9}
    cfg.update(extra or {})
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    if not getattr(g, "_native_nodes", False):
        sys.exit("this build does not run the native stores")
    for p in POPS:
        for n in ids(p):
            g.create_node(node_id=n)
    g.create_node(node_id="anchor")
    for p in POPS:                                   # every cell has one weak link, as in the other small rigs
        for n in ids(p):
            g.create_synapse("anchor", n, weight=0.05, delay=1)
    if "A>B" not in cut:
        for a in ids("A"):
            for b in ids("B"):
                g.create_synapse(a, b, weight=w_ab, delay=d_ab)
    if "B>C" not in cut:
        for b in ids("B"):
            for c in ids("C"):
                g.create_synapse(b, c, weight=w_bc, delay=d_bc)
    if "X>C" not in cut:
        for x in ids("X"):
            for c in ids("C"):
                g.create_synapse(x, c, weight=w_xc, delay=d_xc)
    return g


def fire(g, n):
    nd = g.nodes.get(n)
    g.stimulate(n, (nd.threshold * 1.05 / g.config["decay_rate"] - nd.voltage) / max(nd.intrinsic_excitability, 1e-6))


def probe(g, supply, steps=14, quiet=5, show=True):
    """Supply the named populations once (at the first probe step), run the clock, read every step."""
    for _ in range(quiet):
        g.step()
    rows = []
    for t in range(steps):
        if t == 0:
            for p in supply:
                for n in ids(p):
                    fire(g, n)
        res = g.step()
        fired = set(getattr(res, "fired_node_ids", None) or [])
        row = {"t": t}
        for p in POPS:
            row[p] = sum(1 for n in ids(p) if n in fired)
            row[p + "v"] = max(g.nodes.get(n).voltage / g.nodes.get(n).threshold for n in ids(p))
        row["pred"] = len(getattr(g, "active_predictions", None) or ())
        rows.append(row)
    if show:
        for r in rows:
            print("   t=%2d  fired A %d B %d X %d C %d | charge/firing point  B %.2f  C %.2f | open forecasts %d"
                  % (r["t"], r["A"], r["B"], r["X"], r["C"], r["Bv"], r["Cv"], r["pred"]))
    return {p: sum(r[p] for r in rows) for p in POPS}, {p: next((r["t"] for r in rows if r[p]), None) for p in POPS}


def run(name, supply, show=False, **kw):
    logging.disable(logging.WARNING)
    try:
        g = mind(**kw)
        tot, first = probe(g, supply, show=show)
    finally:
        logging.disable(logging.NOTSET)
    print("%-34s supplied %-4s | B fired %d (first t=%s) | C fired %d (first t=%s)"
          % (name, "+".join(supply), tot["B"], first["B"], tot["C"], first["C"]))
    return tot, first


# ---- the LEARNED arm: no wiring given; the two experiences are lived, the native rules grow what they grow ----
# The growth and plasticity settings are the daemon's own (cc-ng-daemon.py CC_SNN_CONFIG, read 12-23) with the
# switches the copy run had on: the pending-pair count fed natively, receiver prediction, three-factor learning.
# Held out of reach, and said so: scaling and pruning (a rig that fires by hand is worn down by them; working map).
COPY = {"learning_rate": 0.03, "tau_plus": 10.0, "tau_minus": 10.0, "A_plus": 1.2, "A_minus": 1.4,
        "decay_rate": 0.97, "default_threshold": 0.85, "refractory_period": 2, "max_weight": 5.0,
        "co_activation_window": 5, "initial_sprouting_weight": 0.1, "sprout_degree_cap": 100,
        "sprout_tally_enabled": True, "sprout_tally_slots": 8, "sprout_tally_theta": 4.0,
        "sprout_tally_horizon_steps": 50.0, "native_sprout_feed_enabled": True,
        "prediction_threshold": 3.0, "prediction_pre_charge_factor": 0.3, "prediction_window": 10,
        "prediction_chain_decay": 0.7, "prediction_max_chain_depth": 3, "prediction_confirm_bonus": 0.01,
        "prediction_error_penalty": 0.02, "three_factor_enabled": True, "prediction_receiver_enabled": True,
        "reward_rpe_enabled": True, "reward_rpe_tau": 2000.0,
        # [2026-12-23 23:59] the live reward switches I had not carried in (a setting not carried into a rig is OFF
        # in it): per-source reward, the symmetric floor, the receiver's cap factor (the live daemon's environment)
        "reward_rpe_per_source_enabled": True, "reward_rpe_source_tau": 20.0,
        "reward_floor_symmetric_enabled": True, "prediction_receiver_cap_factor": 2.0}


def bare(extra=None):
    cfg = dict(COPY)
    cfg.update({"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9,
                "inactivity_threshold": 10 ** 9})   # else the unused anchor links die at 1,000 steps and the cells go
    cfg.update(extra or {})
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for p in POPS:
        for n in ids(p):
            g.create_node(node_id=n)
    g.create_node(node_id="anchor")
    for p in POPS:
        for n in ids(p):
            g.create_synapse("anchor", n, weight=0.05, delay=1)
    return g


def live(g, first, then, lag=2, rest=8):
    """One experience: `first` populations arrive together, `then` arrives `lag` steps later, then `rest` quiet steps."""
    for t in range(lag + 1 + rest):
        if t == 0:
            for p in first:
                for n in ids(p):
                    fire(g, n)
        if t == lag:
            for p in then:
                for n in ids(p):
                    fire(g, n)
        g.step()


def links(g, a, b):
    out = []
    for x in ids(a):
        for y in ids(b):
            s = g._find_synapse(x, y)
            if s is not None:
                out.append((round(float(s.weight), 3), int(s.delay)))
    return out


def grown(g):
    txt = []
    for a in POPS:
        for b in POPS:
            if a == b:
                continue
            L = links(g, a, b)
            if L:
                ws = sorted(w for w, _ in L)
                txt.append("%s>%s %d (weight %.3f to %.3f, delays %s)"
                           % (a, b, len(L), ws[0], ws[-1], sorted(set(d for _, d in L))))
    return "; ".join(txt) or "none"


def learned(repeats, rest, schedule, seed=7, extra=None, lag=2):
    """A fresh mind lives the two experiences `repeats` times each, then is probed. Returns the trained mind."""
    import random
    random.seed(seed)
    g = bare(extra)
    for _ in range(5):
        g.step()
    e1 = (("A",), ("B",))
    e2 = (("B", "X"), ("C",))
    order = [e1] * repeats + [e2] * repeats if schedule == "blocked" else [e1, e2] * repeats
    for first, then in order:
        live(g, first, then, lag=lag, rest=rest)
    return g


def learned_report(repeats, rest, schedule, extra=None):
    logging.disable(logging.WARNING)
    try:
        res = {}
        for name, supply in (("A with X", ("A", "X")), ("A alone", ("A",)), ("X alone", ("X",))):
            g = learned(repeats, rest, schedule, extra=extra)      # a separate identical copy for each probe
            if name == "A with X":
                st = dict(g._sprout_tally_stats_dict())
                wiring = grown(g)
            for _ in range(60):                                    # let the lived traces settle before the probe
                g.step()
            res[name] = probe(g, supply, show=False)
    finally:
        logging.disable(logging.NOTSET)
    print("%-11s repeats %2d rest %2d | count calls %d, reached the bar %d, links made %d, stopped (cap %d, existing %d)"
          % (schedule, repeats, rest, st["calls"], st["crossings"], st["sprouted"], st["blocked_cap"],
             st["blocked_existing"]))
    print("      grown: %s" % wiring)
    for name in ("A with X", "A alone", "X alone"):
        tot, first = res[name]
        print("      probe %-9s B fired %d (first t=%s) | C fired %d (first t=%s)"
              % (name, tot["B"], first["B"], tot["C"], first["C"]))


# ---- ONE experience (outside look Addendum 5; act design 3.2 row 1): after A-then-B lived ONCE, does A returning
# alone re-stir B, and only B? Read as the most charge any cell of a population holds over the probe, as a share of
# its firing point, and as firings. Controls: the order reversed (B alone must not re-stir A); an unrelated cue (U,
# lived once with V) must not re-stir B; and Z, which fired the same two steps before B but in ANOTHER experience
# across a boundary (`gap` quiet steps apart), must not re-stir B.
POPS1 = ("A", "B", "U", "V", "Z")


def bare1(extra=None):
    cfg = dict(COPY)
    cfg.update({"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9,
                "inactivity_threshold": 10 ** 9})
    cfg.update(extra or {})
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for p in POPS1:
        for n in ids(p):
            g.create_node(node_id=n)
    g.create_node(node_id="anchor")
    for p in POPS1:
        for n in ids(p):
            g.create_synapse("anchor", n, weight=0.05, delay=1)
    return g


def give(g, pops, cause=None):
    """The world supplies these populations now. With `cause`, as ONE experience: each cell is seeded under that
    cause (the organism's own cc_cause_seed, as a deposit's reactivation is), then stimulated."""
    for p in pops:
        for n in ids(p):
            nd = g.nodes.get(n)
            cur = (nd.threshold * 1.05 / g.config["decay_rate"] - nd.voltage) / max(nd.intrinsic_excitability, 1e-6)
            cur = max(cur, 1e-6)   # a cell already charged past its firing point is still supplied (and still seeded)
            if cause is not None:
                import cc_ng_organism as org
                if org.cc_cause_seed(g, [n], [cur], source=cause) != 1:
                    sys.exit("the cause mark did not take a seed: the rig is not as it says")
            g.stimulate(n, cur)


def causes_on():
    """Experiences are told apart by the mind's own cause mark, and growth follows cause (the built rule)."""
    import os
    os.environ.update({"CC_NG_HOMEO_CAUSE": "1", "CC_NG_GROWTH_CAUSE": "1"})


def lived_once(extra=None, repeats=1, spacing=22, seed=7, cause=False, reverse=False):
    """One experience, `repeats` times, `spacing` steps apart: A, then B two steps later (reverse: B, then A).
    Z fires at the SAME step as A (so the same two steps before B) but as another experience: with cause=True under
    another cause. U then V is an unrelated experience in between."""
    import random
    random.seed(seed)
    if cause:
        causes_on()
    g = bare1(extra)
    for _ in range(5):
        g.step()
    for k in range(repeats):
        first, then = ("B", "A") if reverse else ("A", "B")
        give(g, (first,), "cc:conv::ab%d" % k if cause else None)
        give(g, ("Z",), "cc:conv::z%d" % k if cause else None)
        g.step(); g.step()
        give(g, (then,), "cc:conv::ab%d" % k if cause else None)
        for _ in range(spacing // 2):
            g.step()
        give(g, ("U",), "cc:conv::uv%d" % k if cause else None)
        g.step(); g.step()
        give(g, ("V",), "cc:conv::uv%d" % k if cause else None)
        for _ in range(spacing // 2):
            g.step()
    return g


def stir(g, cue, read, steps=10, settle=30):
    """Fire `cue` once after `settle` quiet steps. Returns (most charge any `read` cell reached, the mean over the
    population of each cell's own most, both as a share of its firing point; how many `read` firings)."""
    for _ in range(settle):
        g.step()
    top = {n: 0.0 for n in ids(read)}
    n_fired = 0
    for t in range(steps):
        if t == 0 and cue is not None:
            give(g, (cue,))
        res = g.step()
        f = set(getattr(res, "fired_node_ids", None) or [])
        n_fired += sum(1 for n in ids(read) if n in f)
        for n in ids(read):
            top[n] = max(top[n], g.nodes.get(n).voltage / g.nodes.get(n).threshold)
    return round(max(top.values()), 3), round(sum(top.values()) / len(top), 3), n_fired


CASES = (("A alone -> B", "A", "B", False), ("nothing cued -> B", None, "B", False),
         ("order reversed at the probe: B alone -> A", "B", "A", False),
         ("order reversed in the living (B then A): A alone -> B", "A", "B", True),
         ("unrelated cue: U alone -> B", "U", "B", False),
         ("the unrelated cue's own partner: U alone -> V", "U", "V", False),
         ("another experience at A's own timing: Z alone -> B", "Z", "B", False))


def one_experience(extra=None, repeats=1, spacing=22, cause=False, show=True):
    logging.disable(logging.WARNING)
    try:
        out, wiring, stats = {}, "", {}
        for name, cue, read, rev in CASES:
            g = lived_once(extra, repeats=repeats, spacing=spacing, cause=cause, reverse=rev)
            if name.startswith("A alone"):
                wiring = ", ".join("%s>%s %d" % (a, b, len(links(g, a, b))) for a in POPS1 for b in POPS1
                                   if a != b and links(g, a, b)) or "none"
                stats = dict(g._sprout_tally_stats_dict())
            out[name] = stir(g, cue, read)
    finally:
        logging.disable(logging.NOTSET)
    if show:
        print("lived %d time(s), %d steps apart, experiences told apart by cause: %s | links: %s"
              % (repeats, spacing, "yes" if cause else "no", wiring))
        print("      count: %s" % ", ".join("%s %s" % (k, v) for k, v in sorted(stats.items()) if v))
        for k, (top, mean, n) in out.items():
            print("      %-58s most %.3f, population mean %.3f of firing point; fired %d" % (k, top, mean, n))
    return out, wiring, stats


# ---- [2026-12-23 23:55] sleep settles the ties (act design 3.2 row 2; the outside look: "verify that an unrepeated
# association disappears at sleep while an established one survives"). A then B is lived ONCE, early; U then V is
# lived `uv` times, the last just before the sleep. The sleep is the engine's own settling of the pending-pair count
# (_sprout_tally_sleep_retract, what a sleep calls). Read: links before and after, and a lone cue after.
def sleep_settles(extra=None, uv=3, wait=0, second_after=None, show=True):
    import random
    random.seed(7)
    logging.disable(logging.WARNING)
    try:
        causes_on()
        g = bare1(extra)
        for _ in range(5):
            g.step()
        give(g, ("A",), "cc:conv::ab")
        g.step(); g.step()
        give(g, ("B",), "cc:conv::ab")
        for _ in range(12):
            g.step()
        for k in range(uv):
            give(g, ("U",), "cc:conv::uv%d" % k)
            g.step(); g.step()
            give(g, ("V",), "cc:conv::uv%d" % k)
            for _ in range(12):
                g.step()
        for _ in range(wait):
            g.step()
        n = lambda: (len(links(g, "A", "B")), len(links(g, "U", "V")))
        rows = [("before the sleep", n(), dict(g.first_contact_status()))]
        g._sprout_tally_sleep_retract()
        rows.append(("after the sleep", n(), dict(g.first_contact_status())))
        if second_after is not None:
            for _ in range(second_after):
                g.step()
            g._sprout_tally_sleep_retract()
            rows.append(("after a second sleep %d steps on" % second_after, n(), dict(g.first_contact_status())))
        st = dict(g._sprout_tally_stats_dict())
        ab = stir(g, "A", "B")
        uvr = stir(g, "U", "V")
    finally:
        logging.disable(logging.NOTSET)
    if show:
        print("A then B lived once; U then V lived %d time(s); %d steps to the sleep" % (uv, wait))
        for name, (a, u), ts in rows:
            print("      %-38s links A>B %2d, U>V %2d | provisional links %s (with a place %s), made ordinary at the bar %s"
                  % (name, a, u, ts.get("provisional_links"), ts.get("provisional_with_place"), ts.get("promoted_at_bar")))
        print("      count: %s" % ", ".join("%s %s" % (k, v) for k, v in sorted(st.items()) if v))
        print("      A alone -> B: most %.3f, mean %.3f, fired %d | U alone -> V: most %.3f, mean %.3f, fired %d"
              % (ab + uvr))
    return rows, st, ab, uvr


# ---- [2026-12-23 23:50] the transfer experiment with the tie at first contact on: the two experiences lived UNDER
# THEIR OWN CAUSES (A then B; B with X then C), then the probes, each on a freshly lived mind. Reads the next hop:
# does B FIRE from A alone, and C from A with X, B and C never supplied.
HOLD = [False]   # [2026-12-23 23:55] the outside look: "Hold threshold adaptation fixed in the diagnostic rig"


def hold_regulator(g):
    """Every cell's firing point and excitability are put back after each step: the rig's own schedule (how often it
    fires a cell by hand) then cannot move them, and two learning rules are compared at identical firing points."""
    orig = g.step
    cells = [n for p in POPS for n in ids(p)]
    thr = float(g.config["default_threshold"])

    def step():
        r = orig()
        for n in cells:
            nd = g.nodes.get(n)
            nd.threshold = thr
            nd.intrinsic_excitability = 1.0
        return r
    g.step = step


def lived_two(extra, repeats, rest=8, schedule="mixed", seed=7, lag=2):
    import random
    random.seed(seed)
    causes_on()
    g = bare(extra)
    if HOLD[0]:
        hold_regulator(g)
    for _ in range(5):
        g.step()
    e1, e2 = (("A",), ("B",), "e1"), (("B", "X"), ("C",), "e2")
    order = [e1] * repeats + [e2] * repeats if schedule == "blocked" else [e1, e2] * repeats
    for k, (first, then, name) in enumerate(order):
        c = "cc:conv::%s_%d" % (name, k)
        give(g, first, c)
        for _ in range(lag):
            g.step()
        give(g, then, c)
        for _ in range(rest + 1):
            g.step()
    return g


def probe_two(g, cue, steps=12, settle=30):
    for _ in range(settle):
        g.step()
    top = {p: 0.0 for p in ("B", "C")}
    n = {p: 0 for p in ("B", "C")}
    first = {p: None for p in ("B", "C")}
    for t in range(steps):
        if t == 0:
            give(g, cue, "cc:conv::probe")
        res = g.step()
        f = set(getattr(res, "fired_node_ids", None) or [])
        for p in ("B", "C"):
            k = sum(1 for x in ids(p) if x in f)
            n[p] += k
            if k and first[p] is None:
                first[p] = t
            top[p] = max(top[p], sum(g.nodes.get(x).voltage / g.nodes.get(x).threshold for x in ids(p)) / N)
    return {p: (n[p], first[p], round(top[p], 3)) for p in ("B", "C")}


def tied_report(repeats, rest=8, schedule="mixed", extra=None, seed=7):
    logging.disable(logging.WARNING)
    try:
        ex = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5}
        ex.update(extra or {})
        g = lived_two(ex, repeats, rest, schedule, seed=seed)
        wiring, st = grown(g), dict(g._sprout_tally_stats_dict())
        ts = dict(g.first_contact_status())
        thr = {p: round(sum(g.nodes.get(x).threshold for x in ids(p)) / N, 3) for p in ("B", "C")}
        out = {}
        for name, cue in (("A with X", ("A", "X")), ("A alone", ("A",)), ("X alone", ("X",)), ("B alone", ("B",)),
                          ("B with X", ("B", "X"))):
            out[name] = probe_two(lived_two(ex, repeats, rest, schedule, seed=seed), cue)
    finally:
        logging.disable(logging.NOTSET)
    print("each experience lived %d time(s), %s, %d steps of rest | firing point B %.3f, C %.3f" % (repeats, schedule, rest, thr["B"], thr["C"]))
    print("      links: %s" % wiring)
    print("      count: %s | provisional links %s, made ordinary at the bar %s"
          % (", ".join("%s %s" % (k, v) for k, v in sorted(st.items()) if v), ts.get("provisional_links"), ts.get("promoted_at_bar")))
    for name, r in out.items():
        print("      %-10s B fired %2d (first at step %s), mean charge %.3f | C fired %2d (first at step %s), mean charge %.3f"
              % (name, r["B"][0], r["B"][1], r["B"][2], r["C"][0], r["C"][1], r["C"][2]))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "once":
        ex = {}
        for a in sys.argv[2:]:
            k, v = a.split("=")
            ex[k] = {"True": True, "False": False}[v] if v in ("True", "False") else float(v)
        for cz in (False, True):
            for reps, sp in ((1, 22), (4, 22), (8, 12)):
                one_experience(ex, repeats=reps, spacing=sp, cause=cz)
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "tied":
        sched = sys.argv[2] if len(sys.argv) > 2 else "mixed"
        reps = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "4", "16"])]
        ex = {}
        for a in sys.argv[4:]:
            if a == "hold":
                HOLD[0] = True
                continue
            k, v = a.split("=")
            ex[k] = {"True": True, "False": False}[v] if v in ("True", "False") else float(v)
        for n_ in reps:
            tied_report(n_, schedule=sched, extra=ex)
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "sleep":
        ex = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5}
        for a in sys.argv[2:]:
            k, v = a.split("=")
            ex[k] = {"True": True, "False": False}[v] if v in ("True", "False") else float(v)
        sleep_settles(ex, uv=1)
        sleep_settles(ex, uv=3)
        sleep_settles(ex, uv=3, wait=200)
        sleep_settles(ex, uv=8, second_after=300)
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "learned":
        sched = sys.argv[2] if len(sys.argv) > 2 else "blocked"
        rests = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["8"])]
        reps = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["1", "4", "8", "16"])]
        for r in rests:
            for n in reps:
                learned_report(n, r, sched)
        sys.exit(0)
    W = dict(w_ab=float(sys.argv[1]) if len(sys.argv) > 1 else 0.3,
             w_bc=float(sys.argv[2]) if len(sys.argv) > 2 else 0.12,
             w_xc=float(sys.argv[3]) if len(sys.argv) > 3 else 0.12)
    extra = {}
    for a in sys.argv[4:]:
        k, v = a.split("=")
        extra[k] = {"True": True, "False": False}.get(v, v) if v in ("True", "False") else float(v)
    print("weights", W, "extra", extra)
    run("THE PROBE: A with X", ("A", "X"), show=True, extra=extra, **W)
    run("control: A alone", ("A",), extra=extra, **W)
    run("control: X alone", ("X",), extra=extra, **W)
    run("control: B with X (both given)", ("B", "X"), extra=extra, **W)
    run("control: B alone (given)", ("B",), extra=extra, **W)
    run("cut A>B, A with X", ("A", "X"), extra=extra, cut=("A>B",), **W)
    run("cut B>C, A with X", ("A", "X"), extra=extra, cut=("B>C",), **W)
    run("cut X>C, A with X", ("A", "X"), extra=extra, cut=("X>C",), **W)
