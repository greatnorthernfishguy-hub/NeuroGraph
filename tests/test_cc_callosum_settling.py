# ---- Changelog ----
# [2026-12-27] DudeMan CC (Claude Opus 5.6, laptop; brief addendum 26) -- was test_cc_drain_pacing_seam.py, which ran the daemon's paced drain of
#   the mind's own experience. That pacing is gone; what stays is the corpus callosum's: the signatures, how the merge reads
#   CC_NG_IDLE_STEPS, and the real settling function on a real Graph (complete, held by its guard, failed). The drain on a real mind:
#   test_experience_drain_no_settling.py. The merge's own guard: test_cc_merge_whole_graph_guard.py.
# -------------------
"""The corpus callosum's settling: its contract, unchanged."""
import ast
import inspect
import os
import sys
import threading
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_WORKTREE))

import cc_ng_organism as org  # noqa: E402
import cc_topology_merge  # noqa: E402
from neuro_foundation import Graph  # noqa: E402


def test_signatures_of_the_two_functions_the_merge_settles_with():
    assert list(inspect.signature(cc_topology_merge._unbound_nodes).parameters) == ['graph', 'node_ids']
    # The positional (graph, idle_steps) contract is fixed. #905 (Exec P490) adds KEYWORD-ONLY guard=/progress= to the same function
    # (so this must hold both before and after it merges); anything else is a signature drift.
    params = inspect.signature(org._cc_callosum_consolidate).parameters
    assert list(params)[:2] == ['graph', 'idle_steps']
    extra = {n: p for n, p in params.items() if n not in ('graph', 'idle_steps')}
    assert set(extra) <= {'guard', 'progress'} and all(p.kind is p.KEYWORD_ONLY for p in extra.values()), list(params)


@pytest.mark.parametrize('env_value,expected', [(None, 250), ('300', 300), ('0', 0), ('-5', 0), ('abc', ValueError)])
def test_merge_idle_steps_expression_is_what_the_table_documents(monkeypatch, env_value, expected):
    """The MERGE half of the documented CC_NG_IDLE_STEPS table (the daemon half is in the docs repo's
    the daemon's read of it is gone, 2026-12-27): unset -> 250, a positive int -> itself, <= 0 -> 0 (no consolidation),
    non-integer -> ValueError. The source line is pinned by AST so a change to it fails here, then the table is evaluated."""
    tree = ast.parse(Path(cc_topology_merge.__file__).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'merge_cc_topology')
    assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'idle_steps' for t in n.targets)
        and 'CC_NG_IDLE_STEPS' in ast.unparse(n.value)]
    assert len(assigns) == 1
    expr = ast.unparse(assigns[0].value)
    assert expr == "max(0, int(os.environ.get('CC_NG_IDLE_STEPS', '250')))", expr
    if env_value is None:
        monkeypatch.delenv('CC_NG_IDLE_STEPS', raising=False)
    else:
        monkeypatch.setenv('CC_NG_IDLE_STEPS', env_value)
    if expected is ValueError:
        with pytest.raises(ValueError):
            eval(expr, {'os': os, 'max': max, 'int': int})
    else:
        assert eval(expr, {'os': os, 'max': max, 'int': int}) == expected


def test_real_consolidate_contract_complete_held_failed_and_unchanged_default(monkeypatch):
    """The real _cc_callosum_consolidate on a real Graph: a complete pass, a pass HELD at a slice boundary by the guard
    (done/remaining tell how far, nothing aged past it), a RAISING guard (fail closed: held AND failed), and the positional
    default call behaving exactly as before."""
    monkeypatch.setenv('CC_CALLOSUM_LOCK_SLICE_STEPS', '25')
    g = Graph()
    g._concurrent_lock = threading.RLock()
    prog = {}
    assert org._cc_callosum_consolidate(g, 100, guard=lambda: set(), progress=prog) is True
    assert prog == {'done': 100, 'remaining': 0, 'held': False, 'failed': False} and g.timestep == 100
    calls = {'n': 0}

    def blocks_on_third():
        calls['n'] += 1
        return {'x'} if calls['n'] >= 3 else set()
    prog = {}
    assert org._cc_callosum_consolidate(g, 100, guard=blocks_on_third, progress=prog) is False
    assert prog == {'done': 50, 'remaining': 50, 'held': True, 'failed': False} and g.timestep == 150

    def raising():
        raise RuntimeError('boom')
    prog = {}
    assert org._cc_callosum_consolidate(g, 100, guard=raising, progress=prog) is False
    assert prog['held'] is True and prog['failed'] is True and prog['done'] == 0 and g.timestep == 150
    assert org._cc_callosum_consolidate(g, 30) is True and g.timestep == 180      # the positional call: unchanged
