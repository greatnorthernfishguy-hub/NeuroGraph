"""Real CC application functions extracted via AST; no NG constructors/models."""
# ---- Changelog ----
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; stack landing #1295) -- the dual-pass test's namespace also carries
#   `_cc_line_checked` and `_cc_line_count` (the input lines' value check and counter, read by the deposit path since the
#   12-13 input lines work even when no line is passed). Harness-only; NO assertion changed.
# [2026-11-16] DudeMan CC (Claude Fable 5.2, laptop; NG suite repair #761) -- the `functions()` namespace also carries
#   `VDB_META_SLIM=False` (the module-level switch's default, off = the unchanged deposit this harness tests). Commit 6fa8ba0
#   ("#1216 S1: CC_NG_VDB_META_SLIM (default off = unchanged) ...") made _cc_deposit_memory_node read that module constant,
#   which an AST extract of FUNCTIONS cannot carry (NameError -> swallowed as 'recall insert failed' -> 4 tests). Harness-only;
#   NO assertion changed. test_dual_pass_outcome_and_embedding_outside_lock also extracts the real `_cc_concepts_runnable`:
#   commit 182caba (2026-11-10, "Grok review fixes ...: concepts need the native index") made run_conversational_dual_pass ask
#   that helper instead of cc_concepts_enabled() directly; it returns False off the namespace's cc_concepts_enabled=lambda: False
#   before touching anything else, so concepts stay off exactly as the 2026-10-31 entry below intends.
# [2026-10-31] DudeMan CC (Claude Opus 5.5, laptop; #1203 stage 1) -- the `functions()` namespace also carries
#   `cc_concepts_enabled=lambda: False` (the dual pass reads the CC_NG_CONCEPTS switch through it). Harness-only.
# [2026-10-23 night] Claude Code (Opus 5.5, laptop) — #1173; harness-only, NO assertion changed
# What: the `functions()` namespace gains `cc_bind_reinforce_enabled=lambda: False`: _cc_bind_conversational_topology now reads
#       its CC_NG_BIND_REINFORCE_EXISTING switch through that module-level helper, which an AST extract of selected functions
#       does not carry (NameError -> the dual pass failed in test_dual_pass_outcome_and_embedding_outside_lock[False-False]).
#       Off = the bind's previous behaviour, which is what this harness tests.
# [2026-10-02] Claude Sonnet 5.5 (Z12 build worker, lane sweep-probation-p552, NG-3c / round 2) — Exec P563 (the window logic is canonical); harness-only, NO assertion changed
# What: the NG-3 / NG-3b additions to this harness are SUPERSEDED and removed: `functions()` again always extracts only `_cc_mutation_lock`, and its namespace drops `threading`,
#       `_PROBATION_HEARTBEAT`, `_PROBATION_HEARTBEAT_LOCK` and `_CC_PROBATION_STEP_WINDOW` (none of those exist in the organism any more). The one new namespace entry is
#       `PROBATION_UNADVANCED_CREATION_MODES=('ingested',)`, the constant `probation_population` reads (an AST extract of FUNCTIONS cannot carry a module-level constant), and
#       the probation test extracts `functions('probation_population','cc_update_probation')`.
# Why: the deposit and the advancer reach the canonical window helpers through getattr; this file's Graph double has none (and no `timestep`), so they are skipped and
#       graduation still needs no clock: the test and its `not hasattr(g,'timestep')` assertion are UNTOUCHED and pass.
# [2026-10-02] Claude Sonnet 5.5 (Z12 build worker, lane sweep-probation-p552, NG-3b / round 2) — Chief-003 Addendum 2
# What: harness-only; NO assertion changed. The bare namespace built by `functions()` gains ONE more module-level constant, `_CC_PROBATION_STEP_WINDOW=4`
#       (beside `_CC_CONV_PROBATION_PERIOD=4`): the deposit and the step-window tick now read the dedicated step-window knob, and an AST extract of
#       FUNCTIONS cannot carry a module-level constant.
# Why: the step window's size is its own knob (CC_PROBATION_STEP_WINDOW), no longer the graduation period.
# [2026-10-02] Claude Sonnet 5.5 (Z12 build worker, lane sweep-probation-p552, NG-3 / round 2) — Josh's ruling (Exec P550 / P552; Exec P561; Exec P562 Addendum 1)
# What: harness-only; NO assertion changed or weakened. (1) test_probation_keeps_existing_clock_semantics: `functions('probation_advances',
#       'cc_update_probation')` -> `functions('probation_population','fair_chance_window_open','cc_update_probation')` (the round-1 predicate was
#       renamed with no alias). (2) This harness AST-extracts ONLY named functions into a bare namespace, so the bare namespace now also needs what
#       cc_update_probation / _cc_deposit_memory_node call and read: `functions()` ALWAYS extracts `_probation_finite_number`, `_probation_clock`,
#       `_probation_heartbeat_stamp`, `_probation_heartbeat_fresh`, `_probation_step_window_tick` beside `_cc_mutation_lock`, and its namespace gains
#       the module-level names those use that an AST extract of FUNCTIONS cannot carry: `threading`, `_PROBATION_HEARTBEAT` (a fresh unarmed dict per
#       call) and `_PROBATION_HEARTBEAT_LOCK` (a fresh lock). `time` and `logger` were already provided.
# Why: P561 P1 + P2 (the step-keyed window and the completion heartbeat live in the organism). The Graph double in this file has no `timestep`:
#       cc_update_probation reads it with getattr and skips the step block, so graduation still does not need or advance the clock, which is
#       exactly what this test asserts and still passes UNCHANGED.
# How: see What. The test and the assertion `not hasattr(g,'timestep')` are untouched.
# [2026-10-02] Claude Sonnet 5.5 (Z12 build worker, lane sweep-probation-p552, NG-1) — Josh's ruling (Exec P550 / P552, P556)
# What: test_probation_keeps_existing_clock_semantics extracts the real `probation_advances` together with
#       `cc_update_probation`. No assertion changed or weakened.
# Why:  cc_update_probation's inline `creation_mode == "ingested"` skip is now `probation_advances(node)`
#       (the one definition the orphan sweep also reads; CC-CALLOSUM-TRUTH §8.13). This harness AST-extracts
#       ONLY the named functions into a bare namespace, so the new dependency must be extracted with it
#       (observed pre-fix: NameError: name 'probation_advances' is not defined).
# How:  functions('cc_update_probation') -> functions('probation_advances', 'cc_update_probation').
# [2026-09-26] openrouter/deepseek/deepseek-v4.1-flash (OpenCode harness on T3 Code), lane z2-dualpass-reconcile-20260926 — P264(2) land corrections
# What: (a) records the Addendum-1 deletion of the merge-orphan
#       `if extract_failed: raise RuntimeError(...)` stub lines (commit 3670dba);
#       (b) drops the stale 2026-09-22 B9 entry, whose RuntimeError mock was
#       replaced by DualPassIncompleteError (see the Z11 entry below).
# Why:  Z11 P187 review of 3670dba (notes 1-2): changelog must not claim
#       behavior the file no longer has.
# How:  Changelog-only; no test code changed.
# [2026-09-26] Z11 zone-manager build dispatch — stale test correction
# What: test_dual_pass_outcome_and_embedding_outside_lock third parametrize
#       case now raises DualPassIncompleteError instead of returning
#       extraction_failed=True, matching the R3 atomicity contract in
#       ng_embed.dual_record_outcome.
# Why:  Exec Packet 264 D-3 removed the dead extraction_failed dict check from
#       run_conversational_dual_pass; real code raises before any forest write.
#       The (False,True) case was asserting removed behavior.
# How:  Import DualPassIncompleteError from ng_embed; rename param to
#       raise_dual_pass_incomplete; raise on True; keep fail_insert coverage.
# [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — lane B merge
# What: test_probation_and_kiss_keep_existing_clock_semantics became
#       test_probation_keeps_existing_clock_semantics (fixture starts at
#       probation_remaining=1). The removed half exercised
#       _cc_kiss_reinforce_node, a symbol lane B deletes; the graduation
#       and no-clock (not hasattr(g, 'timestep')) assertions are unchanged.
# Why:  Executive Packet 153(3)(a) / 153(4) Q2 remove the vdb Delta Gate
#       outright; 077 review (returns/z2-laneB-kiss-gate-removal-review-001.md,
#       note 1) asked for this header at merge.
# How:  Test edit only; cc_update_probation still has live coverage in
#       tests/test_cc_dual_pass.py.
# -------------------
import ast
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from ng_embed import DualPassIncompleteError

SOURCE = Path(__file__).parents[1] / 'cc_ng_organism.py'

def functions(*names):
    tree = ast.parse(SOURCE.read_text())
    wanted = {'_cc_mutation_lock', *names}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    ns = dict(logger=logging.getLogger('test'), time=time, Optional=object,
              _CC_CONV_THRESHOLD_BOOST=2, _CC_CONV_NOVELTY_DAMPENING=.5,
              _CC_CONV_PROBATION_PERIOD=4, _CC_CONV_PROBATION_REQUIRE_SPIKE=False,
              _CC_CONV_SYNAPSE_DELAY_MAX=3,
              _cc_embed_to_poincare_dir=lambda x:x, _cc_has_ever_fired=lambda n:False,
              cc_anticipate=lambda *a:None,
              PROBATION_UNADVANCED_CREATION_MODES=('ingested',),
              # [2026-10-23 night] #1173: the bind reads its LAW 5 switch through this helper (default off = the old adds)
              cc_bind_reinforce_enabled=lambda: False, cc_concepts_enabled=lambda: False,
              # [2026-11-16] #1216 S1 (6fa8ba0): the deposit reads this module constant (default off = the full metadata)
              VDB_META_SLIM=False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])),str(SOURCE),'exec'),ns)
    return ns

class Graph:
    def __init__(self):
        self._step_lock=threading.RLock()
        self.nodes={}
        self.config={}
    def create_node(self,node_id,metadata):
        assert self._step_lock._is_owned()
        n=SimpleNamespace(metadata=metadata)
        self.nodes[node_id]=n
        return n
    def create_synapse(self,*a,**k):
        assert self._step_lock._is_owned()
    def create_hyperedge(self,*a,**k):
        assert self._step_lock._is_owned()

class VDB:
    def __init__(self,g,fail=False):self.g,self.fail=g,fail
    def insert(self,**kw):
        assert self.g._step_lock._is_owned()
        if self.fail:raise OSError('insert failed')

@pytest.fixture
def packer(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,'neuro_foundation',SimpleNamespace(pack_poincare_dir=lambda x:b'packed'))

def test_deposit_and_vector_share_lock(packer):
    ns=functions('_cc_deposit_memory_node')
    g=Graph()
    ns['_cc_deposit_memory_node'](g,VDB(g),'a',[1],'text',{})
    assert g.nodes['a'].metadata['probation_remaining']==4
    assert not g._step_lock._is_owned()

def test_partial_insert_failure_propagates(packer):
    ns=functions('_cc_deposit_memory_node')
    g=Graph()
    with pytest.raises(OSError,match='insert failed'):
        ns['_cc_deposit_memory_node'](g,VDB(g,True),'a',[1],'text',{})
    assert 'a' in g.nodes # retained partial application; no fabricated rollback
    assert not g._step_lock._is_owned()

@pytest.mark.parametrize('fail_insert,raise_dual_pass_incomplete',[(False,False),(True,False),(False,True)])
def test_dual_pass_outcome_and_embedding_outside_lock(packer,monkeypatch,fail_insert,raise_dual_pass_incomplete):
    import sys
    # [2026-12-23 01:20] DudeMan CC (SQ11; suite repair before the tuner set lands; test only, see dev-log 12-23): two names the lifted functions call
    # that an AST extract does not carry: cc_turn_id_of_text (95c31d1, 12-21) and _drain_landed_note (ce7f608, 12-20)
    ns=functions('_cc_deposit_memory_node','_CCConversationalDualPassEco','run_conversational_dual_pass','_cc_bind_conversational_topology','_cc_concepts_runnable','cc_turn_id_of_text')
    ns['_drain_landed_note']=lambda *a,**k:None
    ns['_cc_concept_passes_floor']=lambda c:True
    ns['_cc_line_checked']=lambda line:line   # [2026-12-19] the input lines' value check (stack landing); no line is passed here
    ns['_cc_line_count']=lambda key,n=1:None   # [2026-12-19] the deposit counts 'turns_without_line' after the write (stack landing)
    g=Graph()
    class Embed:
        def dual_record_outcome(self,ecosystem,embedding,target_id,metadata,**kw):
            assert not g._step_lock._is_owned()
            ecosystem.record_outcome(embedding,target_id,True,metadata=metadata)
            assert not g._step_lock._is_owned() # tree extraction/model phase
            if raise_dual_pass_incomplete:
                raise DualPassIncompleteError("simulated pass-2 extraction failure")
            return {'tree_ids':[],'extraction_failed':False}
    monkeypatch.setitem(sys.modules,'ng_embed',SimpleNamespace(NGEmbed=SimpleNamespace(get_instance=lambda:Embed())))
    assert ns['run_conversational_dual_pass'](g,VDB(g,fail_insert),'text',[1],{}) is (not fail_insert and not raise_dual_pass_incomplete)

def test_probation_keeps_existing_clock_semantics():
    ns=functions('probation_population','cc_update_probation')
    g=Graph()
    class Metadata(dict):
        def __setitem__(self,k,v):
            assert g._step_lock._is_owned()
            super().__setitem__(k,v)
    g.nodes['a']=SimpleNamespace(metadata=Metadata(probation_remaining=1,probation_total=4),threshold=3,intrinsic_excitability=.5)
    assert ns['cc_update_probation'](g)==['a']
    assert g.nodes['a'].metadata['graduated'] is True
    assert not hasattr(g,'timestep') # probation graduation does not require/advance graph clock

def test_geometry_embedding_outside_lock_and_stale_result_discarded(packer,monkeypatch):
    import sys
    ns=functions('cc_stamp_missing_geometry')
    g=Graph()
    n=SimpleNamespace(metadata={'_forest_content':'original'})
    g.nodes['a']=n
    def embed(text):
        assert not g._step_lock._is_owned()
        with g._step_lock:n.metadata['_forest_content']='changed'
        return [1]
    monkeypatch.setitem(sys.modules,'ng_embed',SimpleNamespace(embed=embed))
    assert ns['cc_stamp_missing_geometry'](g)==0
    assert 'poincare_dir' not in n.metadata

def test_deposit_waits_for_capture_lock(packer):
    ns=functions('_cc_deposit_memory_node')
    g=Graph(); started=threading.Event(); done=threading.Event()
    def apply():
        started.set()
        ns['_cc_deposit_memory_node'](g,VDB(g),'a',[1],'text',{})
        done.set()
    with g._step_lock:
        t=threading.Thread(target=apply); t.start()
        assert started.wait(1)
        assert not done.wait(.03)
        assert not g.nodes
    t.join(2)
    assert done.is_set()

@pytest.mark.parametrize('tree_failure',[False,True])
def test_canonical_ngembed_does_not_swallow_deposit_exception(tree_failure):
    """Execute actual vendored dual-pass method, without constructing its embedder."""
    tree=ast.parse((SOURCE.parent/'ng_embed.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NGEmbed')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='dual_record_outcome')
    ns={}
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),method],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),'ng_embed.py','exec'),ns)
    class Eco:
        def record_outcome_broadcast(self,*a,metadata=None,**kw):
            if not tree_failure or (metadata or {}).get('_tree_concept'):
                raise OSError('vector insertion failed')
            return {'deposited':True}
    fake=SimpleNamespace(_extract_concepts=lambda text:['concept'],embed_batch=lambda concepts:[[1]])
    with pytest.raises(OSError,match='vector insertion failed'):
        ns['dual_record_outcome'](fake,Eco(),'text',[1],'target',True,metadata={})
