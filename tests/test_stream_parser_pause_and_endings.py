# ---- Changelog ----
# [2026-12-29 07:39] DudeMan CC (Claude Opus 5.6, laptop; law review 31, brief addendum 58) -- a hand-over says its own refusal; the host's state is not read; arrive_hand's one caller holds the step lock.
# [2026-12-29 05:11] DudeMan CC (Claude Opus 5.6, laptop; law review 30, brief addendum 56) -- CREATE: what is fed during a pause arrives after it, in order, once.
# -------------------
import threading
import time
import types

import numpy as np
import pytest

from stream_parser import StreamParser


def _until(cond, secs=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond(): return True
        time.sleep(0.01)
    return False


class Graph:
    def __init__(self): self.nodes = {'n': types.SimpleNamespace(threshold=1.0, voltage=0.0)}; self._step_lock = threading.RLock()


def _parser(graph, embed=lambda t: np.ones(4, dtype='float32'), similar=lambda e: [('n', 0.9)], max_queue=8):
    cfg = types.SimpleNamespace(streaming=types.SimpleNamespace(max_queue=max_queue, chunk_mode='words', chunk_size=50, overlap=0, nudge_strength=0.15, nudge_threshold_fraction=0.0,
                                                                similarity_threshold=0.5, top_k=5))
    p = StreamParser(graph, object(), cfg, fallback_embedder=embed); p._chunk_text = lambda t: [t]; p._find_similar = lambda e, exclude=None: similar(e); return p


def _line(graph, got, answer=lambda receipt: 1):
    def hand_over(pieces, source, hand, channel=None, receipt=None): got.append(receipt); return answer(receipt)
    graph.__dict__['_arrive_hand_over'] = hand_over


def test_three_texts_fed_during_a_pause_arrive_after_it_in_order_once():
    g = Graph(); got = []; seen = []; p = _parser(g, embed=lambda t: seen.append(t) or np.ones(4, dtype='float32')); _line(g, got)
    try:
        p.pause(); time.sleep(1.2)                                  # the thread's own wait for an entry has run out
        for t in ('a', 'b', 'c'): assert p.feed(t) is True
        time.sleep(0.4); assert seen == [] and p.get_stats()['queue_depth'] == 3
        p.resume(); assert _until(lambda: len(seen) == 3) and seen == ['a', 'b', 'c']; time.sleep(0.2); assert seen == ['a', 'b', 'c']
    finally: p.stop()


def test_one_taken_as_the_pause_came_goes_back_to_the_head():
    g = Graph(); seen = []; p = _parser(g, embed=lambda t: seen.append(t) or np.ones(4, dtype='float32')); _line(g, [])
    try:
        time.sleep(0.2); p.pause()                                  # the thread is inside its wait for an entry: it takes the next one
        for t in ('a', 'b', 'c'): p.feed(t)
        time.sleep(0.4); assert seen == [] and p.get_stats()['queue_depth'] == 3; p.resume(); assert _until(lambda: len(seen) == 3) and seen == ['a', 'b', 'c']
    finally: p.stop()


def test_a_full_queue_says_so_during_a_pause():
    g = Graph(); p = _parser(g, max_queue=2)
    try: p.pause(); time.sleep(1.2); assert [p.feed(t) for t in 'abc'] == [True, True, False]
    finally: p.stop()


def test_a_paused_parser_can_be_stopped():
    p = _parser(Graph()); p.pause(); time.sleep(0.1); t0 = time.monotonic(); p.stop(); assert time.monotonic() - t0 < 3 and not p._thread.is_alive()


# ==== how a text ended

def _end(p, text='t', **kw):
    r = {}; assert p.feed(text, 's', channel='prompt', receipt=r, **kw) is True; assert _until(lambda: 'ended' in r), r; return r


class Store:
    """The store's counters as arrive_stats gives them; `moves` = the count a refusal moves."""
    def __init__(self): self.n = [0] * 40
    def arrive_stats(self, now): return (list(self.n),)


@pytest.mark.parametrize('moves,said', ((17, 'the line cannot take it'), (7, 'the line cannot take it'), (39, 'the line cannot take it'), (16, 'the line was busy'), (None, 'the line failed')))
def test_a_text_the_line_does_not_take_says_why(moves, said):
    g = Graph(); g.synapses = Store()
    def refuse(receipt):
        if moves is not None: g.synapses.n[moves] += 1
        return 0
    p = _parser(g); _line(g, [], refuse)
    try: r = _end(p); assert r == {'ended': said}
    finally: p.stop()


def test_a_hand_over_that_refuses_before_the_store_says_so_itself():
    g = Graph(); g.synapses = Store(); p = _parser(g); _line(g, [], lambda r: r.update(refused='the line is not in force') or 0)
    try: assert _end(p)['ended'] == 'the line cannot take it'
    finally: p.stop()


def test_what_a_host_keeps_on_the_graph_is_not_read():
    g = Graph(); g.synapses = Store(); g.__dict__['_cc_arrive_state'] = {'in_force': False}; p = _parser(g); _line(g, [], lambda r: 0)
    try: assert _end(p)['ended'] == 'the line failed'       # nobody said why
    finally: p.stop()


def test_the_organisms_hand_over_says_what_it_refuses_itself(monkeypatch):
    import cc_ng_organism as org
    g = Graph(); monkeypatch.setattr(org, 'cc_cause_mark', lambda graph: None); g.__dict__['_cc_arrive_state'] = {'in_force': False, 'refused': None}
    r = {}; assert org.cc_arrive(g, [[('n', 1.0)]], channel='prompt', receipt=r) == 0 and r == {'refused': 'the line is not in force'}
    g.__dict__['_cc_arrive_state'] = {'in_force': True}; r = {}
    assert org.cc_arrive(g, [[('n', 0.0)]], channel='prompt', receipt=r) == 0 and r == {'refused': 'no piece with a current'}
    assert org.cc_arrive(g, [[('n', 0.0)]], channel='prompt') == 0


def test_every_hand_over_to_the_store_runs_under_the_step_lock(monkeypatch):
    """The parser's counts, before and after, name this text's refusal alone only so. Asked of the one caller of arrive_hand there is."""
    import cc_ng_organism as org, pathlib, re, threading
    root = pathlib.Path(org.__file__).parent
    calls = [(f.name, l.strip()) for f in root.glob('*.py') for l in f.read_text(encoding='utf-8').splitlines() if re.search(r'\.arrive_hand\(', l) and not l.lstrip().startswith('#')]
    assert calls and {f for f, _ in calls} == {'cc_ng_organism.py'}
    g = Graph(); lock = threading.RLock(); g._step_lock = lock; free = []
    class Hand(Store):
        def arrive_hand(self, *a):
            t = threading.Thread(target=lambda: free.append(lock.acquire(blocking=False))); t.start(); t.join(); return (1, 5)
    g.synapses = Hand(); monkeypatch.setattr(org, 'cc_cause_mark', lambda graph: types.SimpleNamespace(channel_stats=1)); g.__dict__['_cc_arrive_state'] = {'in_force': True}
    r = {}; assert org.cc_arrive(g, [[('n', 1.0)]], source='s', channel='prompt', receipt=r) == 1 and r == {'occurrence': 5} and free == [False]


def test_the_other_endings():
    from stream_parser import ENDINGS
    g = Graph(); state = {'vec': np.ones(4, dtype='float32'), 'near': [('n', 0.9)], 'do': lambda r: r.update(occurrence=7) or 1}
    def embed(t):
        if isinstance(state['vec'], Exception): raise state['vec']
        return state['vec']
    p = _parser(g, embed=embed, similar=lambda e: state['near']); _line(g, [], lambda r: state['do'](r)); seen = set()
    def say(want, **change):
        old = dict(state); state.update(change); r = _end(p); state.update(old); assert r['ended'] == want, (want, r); seen.add(want); return r
    try:
        assert say('handed over')['occurrence'] == 7
        say('nothing recognised', near=[]); say('not embedded', vec=None); say('not embedded', vec=RuntimeError('down'))     # an embedder that is down is not a mind that knows nothing
        def bang(r): raise RuntimeError('line')
        say('the line failed', do=bang)
        p._find_similar = lambda e, exclude=None: 1 / 0; assert _end(p)['ended'] == 'failed'; seen.add('failed'); p._find_similar = lambda e, exclude=None: state['near']
        del g.__dict__['_arrive_hand_over']; p._apply = lambda similar: None
        say('laid directly'); say('nothing recognised', near=[]); say('not embedded', vec=None)
    finally: p.stop()
    assert seen | {'the line cannot take it', 'the line was busy'} == set(ENDINGS)


def test_one_unread_chunk_beside_others_that_touch_nothing_is_not_nothing():
    g = Graph(); p = _parser(g, embed=lambda t: None if t == 'b' else np.ones(4, dtype='float32'), similar=lambda e: []); p._chunk_text = lambda t: list(t); _line(g, [])
    try: assert _end(p, 'abc')['ended'] == 'not embedded' and _end(p, 'ac')['ended'] == 'nothing recognised'
    finally: p.stop()


def test_every_text_gets_its_own_ending_and_a_text_without_a_receipt_is_as_before():
    g = Graph(); got = []; p = _parser(g, similar=lambda e: [('n', 0.9)]); _line(g, got)
    try: a, b = {}, {}; p.feed('a', 's', channel='prompt', receipt=a); p.feed('x'); p.feed('b', 's', channel='prompt', receipt=b); assert _until(lambda: 'ended' in b) and a['ended'] == b['ended'] == 'handed over' and len(got) == 3
    finally: p.stop()
