# ---- Changelog ----
# [2026-12-22 16:07] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; law review #20575) -- CREATE
# What: reads the small outcome rig (small_circuit_outcome_signals.py) and splits, for the hub H and the node TB,
#       every non-cue arrival met inside a showing's window by what the node did: took part at once; took part by
#       a later firing the mark gave to that cause; fired at once and the mark named another cause; did not fire
#       because it had fired 1 or 2 steps before (refractory_period 2); not linked.
# Why:  the law review asked whether the hub's score below zero is refractoriness or the mark's single answer.
# How:  a subclass of the rig that records mark.driven() for each firing; the rig itself is not changed. Run:
#       PYTHONPATH=<wheel>:. python3 tests/small_circuit_hub_split.py  (all CC_* variables cleared). Not a test.
# -------------------
import os
import sys, logging, collections
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import small_circuit_outcome_signals as R

class Rig2(R.Rig):
    def step(self):
        super().step()
        i = len(self.fired) - 1
        d = getattr(self, "drv", None)
        if d is None:
            d = self.drv = {}
        for n in ("H", "TB", "R_old"):
            if n in self.fired[i]:
                d[(n, i)] = self.mark.driven(self.g.nodes, [n])[0]

def split(rig, env, node):
    first = {}
    for step, kind, cause in rig.events:
        first.setdefault(cause, (step, kind))
    c = collections.Counter()
    for tr in rig.trials:
        if tr["env"] != env:
            continue
        s = tr["show"]
        for cause, (step, kind) in first.items():
            if kind not in ("conseq", "unrel") or not (s <= step < s + R.WINDOW):
                continue
            if node not in rig.links[kind]:
                c["not linked to it"] += 1
                continue
            if kind not in rig.fired[step]:
                c["the arrival's own node did not fire"] += 1
                continue
            t = step + 1
            later = [u for u in range(t, min(t + 69, len(rig.fired))) if rig.drv.get((node, u)) == cause]
            if later and later[0] == t:
                c["took part, at once"] += 1
            elif later:
                c["took part, by a LATER firing the mark gave to this cause (+%d steps)" % (later[0] - step)] += 1
            elif node in rig.fired[t]:
                c["fired at once, the mark named another cause"] += 1
            elif any(node in rig.fired[u] for u in (t - 1, t - 2)):
                c["did not fire: it had fired 1 or 2 steps before"] += 1
            else:
                c["did not fire, other"] += 1
    return dict(c)

logging.disable(logging.WARNING)
def build(seed, envs):
    r = Rig2(seed)
    for _ in range(R.WARM): r.period(None)
    r.learn_new()
    for _ in range(3): r.period(None)
    for e in envs:
        for _ in range(R.TRIALS): r.period(e)
    r.settle()
    return r
a = build(11, ("cued",)); c = build(13, ("bursty",)); d = build(14, ("together",))
for name, rig, env in (("cued", a, "cued"), ("bursty", c, "bursty"), ("together", d, "together")):
    for node in ("H", "TB"):
        print(name, node, split(rig, env, node))
print("refractory setting:", {k: v for k, v in a.g.config.items() if "refract" in k})
