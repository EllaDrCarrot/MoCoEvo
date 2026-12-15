"""Compile a fixed scoring backbone plus a bounded correction over near-tied actions."""
import ast
from copy import deepcopy
import json
from pathlib import Path

ANCHOR_PREFIX = '_tr_anchor_'
PROPOSAL_PREFIX = '_tr_proposal_'


def editable_repair_source(code):
    if any(n.startswith(PROPOSAL_PREFIX) for n in _bindings(ast.parse(code))):
        return proposal_source(code)
    return ('def score_candidates(state, item, candidates, goal):\n'
            '    # No local repair is active yet.\n'
            '    return [0.0 for candidate in candidates]\n')


def _bindings(tree):
    names = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend(a.asname or a.name.split('.')[0] for a in node.names)
    return names


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping
    def visit_Name(self, node):
        node.id = self.mapping.get(node.id, node.id)
        return node
    def visit_arg(self, node):
        node.arg = self.mapping.get(node.arg, node.arg)
        return node
    def visit_FunctionDef(self, node):
        node.name = self.mapping.get(node.name, node.name)
        return self.generic_visit(node)
    def visit_alias(self, node):
        original = node.asname or node.name.split('.')[0]
        node.asname = self.mapping.get(original, original)
        # Preserve the import spelling for ordinary unaliased imports on extraction.
        if node.asname == node.name:
            node.asname = None
        return node


def proposal_source(code):
    """Recover the editable proposal from a compiled scorer, without nesting backbones."""
    tree = ast.parse(code)
    names = [n for n in _bindings(tree) if n.startswith(PROPOSAL_PREFIX)]
    if not names:
        return code
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(PROPOSAL_PREFIX):
            kept.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            aliases = [a for a in node.names if (a.asname or a.name.split('.')[0]).startswith(PROPOSAL_PREFIX)]
            if aliases:
                clone = deepcopy(node);clone.names = aliases;kept.append(clone)
    result = _Rename({n: n[len(PROPOSAL_PREFIX):] for n in names}).visit(ast.Module(body=kept, type_ignores=[]))
    return ast.unparse(ast.fix_missing_locations(result)) + '\n'


def compose_local_scorer(anchor_code, proposed_code, *, strength=.2, radius=.12):
    """Both modules remain plain AST-checked source; no per-instance IDs or future items."""
    bodies = []
    for code, prefix in ((anchor_code, ANCHOR_PREFIX), (proposal_source(proposed_code), PROPOSAL_PREFIX)):
        tree = ast.parse(code)
        renamed = _Rename({n: prefix+n for n in _bindings(tree)}).visit(tree)
        bodies.extend(n for n in renamed.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)))
    compiled = ast.unparse(ast.fix_missing_locations(ast.Module(body=bodies, type_ignores=[])))
    wrapper = f'''
import math as _tr_math

def default_params():
    return {{"repair_strength": {float(strength)!r}, "trust_radius": {float(radius)!r}}}

def score_candidates(state, item, candidates, goal):
    base = _tr_anchor_score_candidates(state, item, candidates, goal)
    if len(base) != len(candidates) or any(not _tr_math.isfinite(v) for v in base):
        raise ValueError("Invalid fixed-backbone output")
    if len(base) < 2:
        return base
    params = default_params()
    strength = max(0.0, min(0.5, params["repair_strength"]))
    radius = max(0.0, min(0.35, params["trust_radius"]))
    best = max(base)
    scale = max(0.000001, best - min(base))
    eligible = [i for i, value in enumerate(base) if best - value <= radius * scale + 0.000000000001]
    if strength == 0.0 or len(eligible) < 2:
        return base
    proposal = _tr_proposal_score_candidates(state, item, candidates, goal)
    if len(proposal) != len(base) or any(not _tr_math.isfinite(v) for v in proposal):
        raise ValueError("Invalid local-proposal output")
    lo = min(proposal[i] for i in eligible)
    span = max(proposal[i] for i in eligible) - lo
    if span <= 0.000000000001:
        return base
    revised = list(base)
    for i in eligible:
        revised[i] += strength * scale * (proposal[i] - lo) / span
    return revised
'''
    return '"""Stage-2 fixed backbone with local trust-region correction."""\n' + compiled + '\n' + wrapper


def ordinary_recovery_evidence(results, events, base_ids, id_map, limit=2, max_drop=.002):
    """Show the first action divergence on previously regressed ordinary instances.

    Episode losses are observed associations, not claimed single-action causal gains.
    This reads development trajectories only, never evaluates new policies.
    """
    from .refinement import ground_witness
    anchor = results.get('000_initial')
    if anchor is None:
        return []
    source = next((e for e in reversed(events) if e.get('node') in results and
                   e.get('refinement_groups', {}).get('base_delta') is not None and
                   e['refinement_groups']['base_delta'] < -max_drop and e.get('outcome') == 'tree_node'), None)
    if source is None:
        return []
    changed = results[source['node']]
    anchor_cases = {c['metrics']['instance_id']: c for c in anchor.cases}
    changed_cases = {c['metrics']['instance_id']: c for c in changed.cases}
    ids = sorted(set(base_ids), key=lambda i: changed_cases[i]['metrics']['objective'] - anchor_cases[i]['metrics']['objective'])
    def traces(case, result):
        if case.get('traces'):
            return case['traces']
        root = Path(next(iter(result.programs.values()))).parent.parent
        path = root / 'cases' / case['case_id'] / 'traces/dev_episode.jsonl'
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []
    records = []
    for iid in ids:
        a, c = anchor_cases[iid], changed_cases[iid]
        delta = c['metrics']['objective'] - a['metrics']['objective']
        if delta >= -1e-9:
            continue
        for before, after in zip(traces(a, anchor), traces(c, changed)):
            ba, ca = before.get('selected'), after.get('selected')
            if ba and ca and all(ba.get(k) == ca.get(k) for k in ('position', 'oriented_size')):
                continue
            if not ba or not ca or before.get('state_before') != after.get('state_before'):
                break
            ce = {'case_id': id_map.get(iid, c['case_id']), 'state_aligned': True,
                  'step_index': after['step_index'], 'target_action': ca, 'reference_action': ba,
                  'source_node': source['node'], 'ordinary_episode_delta': delta,
                  'current_item': after.get('item'), 'kind': 'preserve_original_decision'}
            grounded = ground_witness(ce, after, max_boxes=12)
            if grounded.get('repair_context'):
                grounded['repair_context']['gain_provenance'] = 'Observed full-episode regression of a previous edit; first divergent action is diagnostic, not a verified single-action cause.'
                records.append(grounded)
            break
        if len(records) >= limit:
            break
    return records
