# ---- Changelog ----
# [2026-12-26 13:04] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addenda 6 to 8: the new form of the arrival part)
# What: the rig reads the pair the line answers and gives the showing the occurrence of its cue.
# Why:  design s32 Part A. The rig's later stimulation of the cue's cause is seeded by hand and carries no
#       occurrence: under the new form it is no part of the cue's arrival (its numbers are not re-read here).
# How:  two lines.
# [2026-12-26] DudeMan CC (the re-form, brief addenda 2 and 3) -- an outside experience arrives by ONE hand-over to the
# What: mind's arrival line on the prompt's channel (the rig SAID the arrival to the store with NodeStore.sf_arrival,
#       which is deleted, and seeded the mark beside it). The Tonic's stimulation is seeded as before: no arrival.
# Why:  an arrival begins where an occurrence lands (self-tuner outcome design section 32); nothing says it.
# How:  the line is switched on in the rig (with the regulator's cause ledger, which it needs).
# [2026-12-22 16:03] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; law review #20575) -- a late score goes to ITS showing
# What: a watch that met an arrival it took no part in is now scored when that response is over (up to 69 steps
#       after its trace ran out), which is inside the NEXT period. The rig threw such a score away at the next
#       period's first drain or gave it to the next showing. Scores drained in the first 26 steps of a period now
#       go to the showing before (a new watch cannot be scored before step 32 of its own period); settle() runs
#       the last responses out at the end of a rig.
# Why:  the rerun on the repaired wheel read "scored 0" for the relevant nodes in the bursty case: the rig, not the rule.
# [2026-12-22 15:08] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308) -- the rerun on the BUILT arrival outcome
# What: (1) the rig says each outside experience's arrival to the store (NodeStore.sf_arrival, the function the
#       door calls) when its cause is first laid: the cue, the consequence, the unrelated event. The Tonic is not an
#       arrival. (2) a sixth watched node TB, held by the Tonic AND tied to the consequence. (3) two more
#       environments: "bursty" (one period in four carries a burst of four arrivals, the other three none: the
#       quiet stretch) and "together" (the Tonic and the consequence reach TB in the SAME step: the mark gives one
#       answer). (4) the wheel's column is now the arrival outcome; the table also shows how many showings were
#       scored and the usual rate the wheel used.
# Why:  design docs superpowers/specs/2026-12-21-self-tuner-outcome-design.md s12: the conditions the law review
#       (#20553) put on the build: uneven, bursty arrivals and a quiet stretch; a node reached by both; the hub.
# How:  the same script; the arrival is said with the mark's own cause number (the door's function hashes a turn
#       id to such a number; that step is tested in tests/test_surfacing_selftune.py, not here).
# [2026-12-22] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: a small built mind that compares candidate OUTCOME signals for the surfacing self-tuner on one record of real
#       native steps. Five shown nodes with known roles; later experiences with known relations; each outcome
#       definition is computed beside the same firing record, and the candidate wheel's own tuner scores are read too.
# Why:  outside look 2026-12-22 (docs dev-log 2026-12-08_growth1..., entry 12-22 11:25): six code reviews rejected
#       ever finer attribution of "which cause drove this firing" before anyone had shown that attribution is the
#       information the tuner needs. "A small table showing the five experimental representations, their genuinely
#       independent subsequent observations, their ordinary firing rates, their qualifying-contact rates and the
#       scores assigned by each candidate outcome." Design: docs superpowers/specs/2026-12-21-self-tuner-outcome-design.md.
# How:  run as a script (not collected by pytest): python3 tests/small_circuit_outcome_signals.py [--json PATH].
#       It changes nothing in the engine and reads only its own small mind. The roles:
#         R_old  an older node tied to a consequence that follows the cue        (should score above zero)
#         R_new  the same, created and tied just before the trials               (should score above zero)
#         U      as active as R_old, tied to events unrelated to the cue         (should score about zero)
#         H      a hub every experience reaches                                  (should score about zero)
#         S      fired again only by the cue's own re-processing and the Tonic   (should not score above zero)
#       Three environments: "cued" (the consequence follows each showing), "reversed" (the same mind afterwards, the
#       consequence no longer follows), "shuffled" (a fresh mind, every later experience at a random time).
# -------------------
import json
import logging
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import neuro_foundation as NF  # noqa: E402
from ces_config import CESConfig  # noqa: E402
from surfacing import SurfacingMonitor  # noqa: E402

WATCHED = ("R_old", "R_new", "U", "H", "S", "TB")
PERIOD, WINDOW, WARM, TRIALS = 80, 30, 12, 40
TRACE_SUM = sum(1.0 - k / float(WINDOW) for k in range(1, WINDOW + 1))
TONIC = 1


class _Vdb:
    def get(self, nid):
        return {"content": "what the node " + nid + " holds", "metadata": {}}


class Rig:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        g = NF.Graph({"native_propagation_enabled": True, "orphan_node_grace_period": 10 ** 9, "grace_period": 10 ** 9,
                      "surfacing_selftune": True,
                      # the wiring is held as built: this compares outcome signals, not learning. (Left on, scaling
                      # and the timing rule wore the rig's links down in a few hundred steps and pruned cue -> S.)
                      "scaling_interval": 10 ** 9, "inactivity_threshold": 10 ** 9, "learning_rate": 0.0,
                      "weight_threshold": 0.0}, native_node_store=True, native_hyperedge_store=True)
        self.g = g
        for n in ("R_old", "U", "H", "S", "TB", "cue", "conseq", "unrel", "tonic"):
            g.create_node(n)
        self.links = {"cue": ["S", "H"], "conseq": ["R_old", "H", "TB"], "unrel": ["U", "H"],
                      "tonic": ["S", "H", "TB"]}
        for src, tos in self.links.items():
            for to in tos:
                g.create_synapse(src, to, weight=2.0, delay=1)
        self.mark = NF.ng_tract.EvokedMark()
        g.synapses.set_cause_mark(self.mark)
        g.nodes.set_cause_ledger(True)                  # [2026-12-26] the arrival line releases nothing without it
        g.synapses.arrive_set_on(True)
        self.mon = SurfacingMonitor(g, _Vdb(), CESConfig())
        self.fired = []                 # fired[i] = set of node ids that fired in step i
        self.events = []                # (step, kind, cause): the kind's own node is brought up to fire in that step
        self.plan = {}                  # step -> [(kind, cause)]
        self.trials = []                # dicts: env, show (step index before which the showing was made), cue, ema, tuner
        self.n_cause = {"cue": 1000, "conseq": 20000, "unrel": 40000}
        self.said = set()               # causes whose arrival was said
        self.arrivals_taken = 0

    def learn_new(self):
        """R_new is deposited now and tied to the consequence (a newly learned relevant experience)."""
        self.g.create_node("R_new")
        self.g.create_synapse("conseq", "R_new", weight=2.0, delay=1)
        self.links["conseq"].append("R_new")

    def at(self, step, kind, cause=None):
        if cause is None:
            if kind == "tonic":
                cause = TONIC
            else:
                self.n_cause[kind] += 1
                cause = self.n_cause[kind]
        self.plan.setdefault(step, []).append((kind, cause))
        return cause

    def step(self):
        i = len(self.fired)
        for kind, cause in self.plan.pop(i, ()):
            node = self.g.nodes[kind]
            if kind != "tonic" and cause not in self.said:      # an outside experience arrives: ONE hand-over to the line
                self.said.add(cause)
                # [2026-12-26] the line lays the mark itself when the piece lands (this step), and the arrival
                # begins there; the current is next to nothing (the rig fires the node itself, below)
                # [2026-12-26, the new form] the line answers (pieces, the occurrence): the number is kept by
                # cause, for the showing whose cue it is
                took, occ = self.g.synapses.arrive_hand([[(kind, 1e-6)]], cause, 1, 1, 0.0, 1)
                if took == 1:
                    self.arrivals_taken += 1
                    self.__dict__.setdefault("occ_of", {})[cause] = occ
            else:
                self.mark.seed(self.g.nodes, [kind], self.g.timestep, cause)
            node.voltage = 1.60 * node.threshold
            self.events.append((i, kind, cause))
        self.fired.append(set(self.g.step().fired_node_ids))

    def late(self):
        """Scores of the showing BEFORE: its watches waited for the responses they met to end."""
        got = {s["node_id"]: s for s in self.mon.engagement_scores(drain=True) if s["source"] == "shown"}
        if got and self.trials:
            for nid, sc in got.items():
                assert nid not in self.trials[-1]["tuner"], (nid, len(self.trials))
                self.trials[-1]["tuner"][nid] = sc
            self.late_scores = getattr(self, "late_scores", 0) + len(got)

    def settle(self):
        for _ in range(120):
            self.step()
        self.late()

    def period(self, env):
        """One period of PERIOD steps. env None = warm-up (no cue, no showing)."""
        t0 = len(self.fired)
        r = self.rng
        if env != "bursty":
            self.at(t0 + r.randrange(PERIOD), "unrel")
        if env is None:
            self.at(t0 + r.randrange(PERIOD), "conseq")
            self.at(t0 + r.randrange(PERIOD), "tonic")
            for k in range(PERIOD):
                if k == 26:
                    self.late()
                self.step()
            return
        cue = self.at(t0, "cue")
        if env == "shuffled":
            for _ in range(2):
                self.at(t0 + 3 + r.randrange(PERIOD - 3), "cue", cue)
                self.at(t0 + 3 + r.randrange(PERIOD - 3), "tonic")
            self.at(t0 + 3 + r.randrange(PERIOD - 3), "conseq")
        elif env == "bursty":
            self.at(t0 + 6, "cue", cue)
            self.at(t0 + 12, "cue", cue)
            self.at(t0 + 8, "tonic")
            self.at(t0 + 16, "tonic")
            self.n_burst = getattr(self, "n_burst", 0) + 1
            if self.n_burst % 4 == 1:                   # one period in four: a burst of four arrivals in six steps
                self.at(t0 + 9, "unrel")
                self.at(t0 + 10, "conseq")
                self.at(t0 + 12, "unrel")
                self.at(t0 + 14, "conseq")
        elif env == "together":
            self.at(t0 + 6, "cue", cue)
            self.at(t0 + 12, "cue", cue)
            self.at(t0 + 10, "tonic")                   # the Tonic and the consequence land on TB in the same step
            self.at(t0 + 10, "conseq")
        else:
            self.at(t0 + 6, "cue", cue)                 # the cue's own delayed processing
            self.at(t0 + 12, "cue", cue)
            self.at(t0 + 8, "tonic")                    # the Tonic goes on with what was shown
            self.at(t0 + 16, "tonic")
            self.at(t0 + 10 if env == "cued" else t0 + 3 + r.randrange(PERIOD - 3), "conseq")
        self.step()
        self.step()
        self.late()
        show = len(self.fired)
        ema = {n: float(self.g.nodes[n].firing_rate_ema) for n in WATCHED}
        added = self.mon.note_shown(list(WATCHED), learn=False, cue_source=cue,
                                    cue_occurrence=self.__dict__.get("occ_of", {}).get(cue))
        for k in range(PERIOD - 2):
            if k == 24:
                self.late()
            self.step()
        tuner = {s["node_id"]: s for s in self.mon.engagement_scores(drain=True) if s["source"] == "shown"}
        self.trials.append({"env": env, "show": show, "cue": cue, "ema": ema, "tuner": tuner, "added": added})

    # ---- the record, read back ----
    def contacts(self):
        """node -> step -> [(kind, cause)]: positive current of that cause landed on the node in that step."""
        out = {n: {} for n in WATCHED}
        for step, kind, cause in self.events:
            if kind not in self.fired[step]:
                continue
            for to in self.links[kind]:
                if to in out:
                    out[to].setdefault(step + 1, []).append((kind, cause))
        return out


def outcomes(rig, env):
    con = rig.contacts()
    laid = {}                                           # cause -> first step it was laid
    for step, kind, cause in rig.events:
        laid.setdefault(cause, step)
    res = {n: {k: [] for k in ("d1", "d2", "d3a", "d3b", "d4", "fires", "q_contact", "ind", "usual")} for n in WATCHED}
    for tr in rig.trials:
        if tr["env"] != env:
            continue
        s = tr["show"]
        for n in WATCHED:
            # the node's firings before the showing, by kind (its usual rates, known at the showing)
            prev_fire, n_all, n_contact, n_ind = None, 0, 0, 0
            for t in range(s):
                if n in rig.fired[t]:
                    lo = -1 if prev_fire is None else prev_fire
                    kinds = {k for u in range(lo + 1, t + 1) for k, _ in con[n].get(u, ())}
                    n_all += 1
                    n_contact += bool(kinds - {"cue"})
                    n_ind += bool(kinds & {"conseq", "unrel"})
                    prev_fire = t
            g_all = g3 = g4 = 0.0
            fires = q = ind = 0
            for k in range(1, WINDOW + 1):
                t = s + k - 1
                if t >= len(rig.fired) or n not in rig.fired[t]:
                    continue
                w = 1.0 - k / float(WINDOW)
                lo = -1 if prev_fire is None else prev_fire
                got = [c for u in range(lo + 1, t + 1) for c in con[n].get(u, ())]
                later = [c for c in got if c[1] != tr["cue"] and (c[0] == "tonic" or laid[c[1]] >= s)
                         and _laid_after(rig, c, s)]
                indep = [c for c in later if c[0] in ("conseq", "unrel")]
                fires += 1
                g_all += 1.0
                if later:
                    g3 += w
                    q += 1
                if indep:
                    g4 += w
                    ind += 1
                prev_fire = t
            r = res[n]
            r["fires"].append(fires)
            r["q_contact"].append(q)
            r["ind"].append(ind)
            r["d1"].append(g_all - WINDOW * tr["ema"][n])
            r["d2"].append(tr["tuner"][n]["excess"] if n in tr["tuner"] else None)
            r["usual"].append(tr["tuner"][n].get("usual_rate_per_arrival") if n in tr["tuner"] else None)
            r["d3a"].append(g3 - TRACE_SUM * tr["ema"][n])
            r["d3b"].append(g3 - TRACE_SUM * (n_contact / float(s)))
            r["d4"].append(g4 - TRACE_SUM * (n_ind / float(s)))
    return res


def _laid_after(rig, c, s):
    """Was this laying of the cause made at or after the showing? The Tonic's number is one for all time, so its
    laying is found by step; every other cause here is laid once or (the cue) excluded already."""
    kind, cause = c
    if kind != "tonic":
        return True
    return any(k == "tonic" and st >= s for st, k, _ in rig.events)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else float("nan")


def run(seed=11):
    logging.disable(logging.WARNING)
    a = Rig(seed)
    for _ in range(WARM):
        a.period(None)
    a.learn_new()
    for _ in range(3):
        a.period(None)
    for _ in range(TRIALS):
        a.period("cued")
    for _ in range(TRIALS):
        a.period("reversed")
    b = Rig(seed + 1)
    for _ in range(WARM):
        b.period(None)
    b.learn_new()
    for _ in range(3):
        b.period(None)
    for _ in range(TRIALS):
        b.period("shuffled")
    c = Rig(seed + 2)
    for _ in range(WARM):
        c.period(None)
    c.learn_new()
    for _ in range(3):
        c.period(None)
    for _ in range(TRIALS):
        c.period("bursty")
    d = Rig(seed + 3)
    for _ in range(WARM):
        d.period(None)
    d.learn_new()
    for _ in range(3):
        d.period(None)
    for _ in range(TRIALS):
        d.period("together")
    for rig in (a, b, c, d):
        rig.settle()
    logging.disable(logging.NOTSET)
    out = {"cued": outcomes(a, "cued"), "reversed": outcomes(a, "reversed"), "shuffled": outcomes(b, "shuffled"),
           "bursty": outcomes(c, "bursty"), "together": outcomes(d, "together")}
    stats = {"a": a.mon.tuning_stats(), "b": b.mon.tuning_stats(), "c": c.mon.tuning_stats(), "d": d.mon.tuning_stats()}
    rates = {}
    for name, rig in (("a", a), ("b", b), ("c", c), ("d", d)):
        n_steps = len(rig.fired)
        rates[name] = {n: sum(n in f for f in rig.fired) / float(n_steps) for n in WATCHED}
        rates[name]["steps"] = n_steps
        rates[name]["source_fired"] = sum(kind in rig.fired[st] for st, kind, _ in rig.events)
        rates[name]["events"] = len(rig.events)
        rates[name]["reached_and_fired"] = "%d of %d" % (
            sum(to in rig.fired[st + 1] for st, kind, _ in rig.events for to in rig.links[kind] if st + 1 < n_steps),
            sum(len(rig.links[kind]) for st, kind, _ in rig.events if st + 1 < n_steps))
        rates[name]["tuner_scored"] = sum(len(t["tuner"]) for t in rig.trials)
        rates[name]["shown"] = sum(t["added"] for t in rig.trials)
        rates[name]["arrivals_taken"] = rig.arrivals_taken
        fn = getattr(rig.g.nodes, "sf_usual", None)
        if fn is not None:
            rates[name]["usual_now"] = {n: (None if u is None else [u[0], u[1], round(u[2], 4)])
                                        for n, u in zip(WATCHED, fn(list(WATCHED)))}
    return out, rates, stats


COLS = (("d1", "live rule"), ("d2", "WHEEL (arrival rule)"), ("d3a", "later contact, all-firing base"),
        ("d3b", "later contact, own base"), ("d4", "independent arrival, own base"))


def main():
    out, rates, stats = run()
    for env in ("cued", "reversed", "shuffled", "bursty", "together"):
        print("\n== %s: mean over %d showings ==" % (env, TRIALS))
        print("%-6s %6s %8s %8s %7s %6s | %s" % ("node", "fires", "contact", "indep", "scored", "usual",
                                                 " | ".join("%s" % c[1] for c in COLS)))
        for n in WATCHED:
            r = out[env][n]
            print("%-6s %6.2f %8.2f %8.2f %7d %6.3f | %s" % (
                n, mean(r["fires"]), mean(r["q_contact"]), mean(r["ind"]), sum(x is not None for x in r["d2"]),
                mean(r["usual"]), " | ".join("%+.3f" % mean(r[c[0]]) for c in COLS)))
    print("\nrates and checks:", json.dumps(rates, sort_keys=True))
    for name in ("a", "b", "c", "d"):
        st = stats[name] or {}
        print("tuner", name, json.dumps({k: st.get(k) for k in ("total_scored", "watch_dropped", "outcome")}, sort_keys=True, default=str))
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
            json.dump({"out": out, "rates": rates}, f)


if __name__ == "__main__":
    main()
