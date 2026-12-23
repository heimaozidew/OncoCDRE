from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Optional

from . import config
from .loader import Case


def mine_type_templates(cases: list) -> dict:

    templates: dict = defaultdict(set)
    for case in cases:
        idx = case.entity_index()
        for cr in case.cross_relations:
            h, t = idx.get(cr.head_key), idx.get(cr.tail_key)
            if h and t:
                templates[cr.type].add((h.type, t.type))
    return {k: set(v) for k, v in templates.items()}


def family_b_type_pairs(templates: dict) -> set:

    pairs = set()
    for rel in config.FAMILY_B:
        for (a, b) in templates.get(rel, ()):
            pairs.add((a, b))
            pairs.add((b, a))
    return pairs


def _cross_segment_mentions(case: Case) -> list:

    out = []
    for sd in case.sub_documents:
        for e in sd.entities:
            out.append(e)
    return out


def heuristic_coref(case: Case) -> dict:

    mapping = {}
    for e in case.all_entities():
        mapping[e.key] = f"{e.type}|{config.normalize_text(e.text)}"
    return mapping


def gen_family_a(case: Case) -> set:

    by_canon = defaultdict(list)
    for e in _cross_segment_mentions(case):
        if e.canonical_id:
            by_canon[e.canonical_id].append(e)
    cands = set()
    for _, ments in by_canon.items():
        for a, b in combinations(ments, 2):
            if a.doc_id != b.doc_id:
                cands.add(frozenset((a.key, b.key)))
    return cands


def gen_family_b(case: Case, type_pairs: set,
                 max_seg_dist: Optional[int] = None,
                 require_driver: bool = False,
                 driver_types: set = config.DRIVER_TYPES) -> set:

    order = {sd.doc_id: sd.order_index for sd in case.sub_documents}
    ments = _cross_segment_mentions(case)
    cands = set()
    for a, b in combinations(ments, 2):
        if a.doc_id == b.doc_id:
            continue
        if a.canonical_id and a.canonical_id == b.canonical_id:
            continue
        if (a.type, b.type) not in type_pairs:
            continue
        if max_seg_dist is not None and \
                abs(order[a.doc_id] - order[b.doc_id]) > max_seg_dist:
            continue
        if require_driver and not (a.type in driver_types or b.type in driver_types):
            continue
        cands.add(frozenset((a.key, b.key)))
    return cands


def gen_candidates(case: Case, type_pairs: set,
                   max_seg_dist: Optional[int] = None,
                   require_driver: bool = False) -> dict:

    a = gen_family_a(case)
    b = gen_family_b(case, type_pairs, max_seg_dist=max_seg_dist,
                     require_driver=require_driver)
    return {"A": a, "B": b, "union": a | b}


def gold_pairs(case: Case) -> set:

    out = set()
    for cr in case.cross_relations:
        if cr.head_key[0] != cr.tail_key[0]:
            out.add(frozenset((cr.head_key, cr.tail_key)))
    return out


def dense_cross_pair_count(case: Case) -> int:

    by_seg = defaultdict(int)
    for sd in case.sub_documents:
        by_seg[sd.doc_id] = len(sd.entities)
    counts = list(by_seg.values())
    total = 0
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            total += counts[i] * counts[j]
    return total


def evaluate_candidates(cases: list, type_pairs: set,
                        max_seg_dist: Optional[int] = None,
                        require_driver: bool = False) -> dict:

    n_gold = n_cov_A = n_cov_B = n_cov_union = 0
    n_dense = n_candA = n_candB = n_candU = 0
    for case in cases:
        gp = gold_pairs(case)
        c = gen_candidates(case, type_pairs, max_seg_dist=max_seg_dist,
                           require_driver=require_driver)
        n_gold += len(gp)
        n_cov_A += len(gp & c["A"])
        n_cov_B += len(gp & c["B"])
        n_cov_union += len(gp & c["union"])
        n_dense += dense_cross_pair_count(case)
        n_candA += len(c["A"])
        n_candB += len(c["B"])
        n_candU += len(c["union"])

    def pct(x, y):
        return 100.0 * x / y if y else 0.0

    return {
        "gold_cross_pairs": n_gold,
        "recall_familyA": pct(n_cov_A, n_gold),
        "recall_familyB": pct(n_cov_B, n_gold),
        "recall_union": pct(n_cov_union, n_gold),
        "dense_pairs": n_dense,
        "cand_A": n_candA, "cand_B": n_candB, "cand_union": n_candU,
        "prune_ratio_union_pct": pct(n_candU, n_dense),
        "positive_density_dense_pct": pct(n_gold, n_dense),
        "positive_density_union_pct": pct(n_cov_union, n_candU),
    }
