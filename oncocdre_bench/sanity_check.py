from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from . import candidates, config, graph, metrics
from .loader import load_split, reback_span, to_stage2_instance


def _hr(title):
    print(f"\n{'=' * 4} {title} {'=' * 4}")


def check_loader(cases, data_root, split):
    _hr(f"1. LOADER ({split})")
    n_cases = len(cases)
    n_ent = sum(len(c.all_entities()) for c in cases)
    n_intra = sum(len(sd.intra_relations) for c in cases for sd in c.sub_documents)
    n_cross = sum(len(c.cross_relations) for c in cases)
    print(f"  cases={n_cases}  entities={n_ent}  intra={n_intra}  cross={n_cross}")
    stats_path = os.path.join(data_root, "stats.json")
    if os.path.exists(stats_path):
        st = json.load(open(stats_path))["splits"].get(split, {})
        exp_cases = st.get("cases")
        exp_cross = st.get("cross_relations_total")
        ok = (exp_cases in (None, n_cases)) and (exp_cross in (None, n_cross))
        print(f"  stats.json: cases={exp_cases} cross={exp_cross}  "
              f"-> {'MATCH' if ok else 'MISMATCH!'}")
    return n_cross


def check_span_reback(cases):
    _hr("2. SPAN REBACK")
    tot = verb = multi = 0
    doc_text = {}
    for c in cases:
        for sd in c.sub_documents:
            doc_text[sd.doc_id] = sd.text
    for c in cases:
        for e in c.all_entities():
            tot += 1
            spans = reback_span(e, doc_text[e.doc_id], policy="all")
            if spans:
                verb += 1
                if len(spans) > 1:
                    multi += 1
    print(f"  entities={tot}  verbatim={100*verb/tot:.1f}%  "
          f"multi-occurrence={100*multi/tot:.1f}%   (expect ~96.6% / ~8.7%)")


def check_candidates(cases, train_cases):
    _hr("3. CANDIDATE GEN + RECALL/DENSITY")
    templates = candidates.mine_type_templates(train_cases)
    n_templates = sum(len(v) for v in templates.values())
    type_pairs = candidates.family_b_type_pairs(templates)
    print(f"  legal (rel,htype,ttype) triples mined on train: {n_templates}")
    print(f"  Family-B unordered type-pairs: {len(type_pairs)}")
    print(f"  {'Family-B filter':<28} {'recall A':>8} {'recall B':>8} "
          f"{'recall ∪':>8} {'cand ∪':>10} {'pos dens ∪':>11}")
    ops = [
        ("type-only (no prune)",      dict(max_seg_dist=None, require_driver=False)),
        ("type + segdist<=3",         dict(max_seg_dist=3,    require_driver=False)),
        ("type + segdist<=2",         dict(max_seg_dist=2,    require_driver=False)),
        ("type + segdist<=2 + driver",dict(max_seg_dist=2,    require_driver=True)),
        ("type + segdist<=1 + driver",dict(max_seg_dist=1,    require_driver=True)),
    ]
    for name, kw in ops:
        r = candidates.evaluate_candidates(cases, type_pairs, **kw)
        print(f"  {name:<28} {r['recall_familyA']:>7.1f}% {r['recall_familyB']:>7.1f}% "
              f"{r['recall_union']:>7.1f}% {r['cand_union']:>10,} "
              f"{r['positive_density_union_pct']:>10.1f}%")
    base = candidates.evaluate_candidates(cases, type_pairs)
    print(f"  (dense cross-pair space = {base['dense_pairs']:,}; "
          f"Family-A cands fixed = {base['cand_A']:,})")


def check_graph(cases):
    _hr("4. PATIENT GRAPH")
    sample = max(cases, key=lambda c: len(c.cross_relations))
    g = graph.build_patient_graph(sample, add_seg_backbone=False)
    print(f"  case {g['case_id']}: nodes={g['meta']['n_nodes']} "
          f"edges={g['meta']['n_edges']} segs={g['meta']['n_segments']}")
    print(f"  edge types: {g['meta']['edge_types']}")

    tot_n = tot_e = 0
    for c in cases:
        gg = graph.build_patient_graph(c)
        tot_n += gg["meta"]["n_nodes"]
        tot_e += gg["meta"]["n_edges"]
    print(f"  split totals: nodes={tot_n:,} edges={tot_e:,} "
          f"(avg {tot_n/len(cases):.1f} nodes/case)")


def check_metrics(cases):
    _hr("5. METRICS SELF-TEST")

    inst = [to_stage2_instance(c) for c in cases[:50]]
    gold = set()
    for it in inst:
        for cr in it["gold_cross_relations"]:
            gold.add((cr["type"], cr["head"], cr["tail"]))
    perfect = metrics.relation_prf(gold, gold, config.CROSS_RELATIONS)
    dropped = set(list(gold)[:-1]) if len(gold) > 1 else gold
    degraded = metrics.relation_prf(gold, dropped, config.CROSS_RELATIONS)
    print(f"  cross-RE gold-vs-gold  micro-F1={perfect['micro']['F1']:.4f} (expect 1.0)")
    print(f"  cross-RE drop-1-pred   micro-F1={degraded['micro']['F1']:.4f} (expect <1.0)")


    ents = [{"type": e.type, "text": e.text, "canonical_id": e.canonical_id}
            for c in cases[:50] for e in c.all_entities()]
    ner = metrics.ner_prf(ents, ents, mode="relaxed")
    print(f"  NER relaxed gold-vs-gold F1={ner['F1']:.4f} (expect 1.0)")


    c0 = cases[0]
    gc = {e.key: e.canonical_id for e in c0.all_entities() if e.canonical_id}
    bc = metrics.bcubed_coref(gc, gc)
    print(f"  coref B-cubed gold-vs-gold F1={bc['F1']:.4f} (expect 1.0, "
          f"n_mentions={bc['n_mentions']})")


    grels = [{"type": cr["type"], "head": cr["head"], "tail": cr["tail"],
              "temporal_direction": cr["temporal_direction"]}
             for it in inst for cr in it["gold_cross_relations"]]
    da = metrics.direction_accuracy(grels, grels)
    print(f"  direction acc gold-vs-gold={da['accuracy']:.4f} (expect 1.0, "
          f"n={da['n_matched']})")


def check_family_split(cases):
    _hr("6. FAMILY A/B SAME-CANONICAL SPLIT")
    same = Counter()
    tot = Counter()
    for c in cases:
        idx = c.entity_index()
        for cr in c.cross_relations:
            h, t = idx.get(cr.head_key), idx.get(cr.tail_key)
            tot[cr.type] += 1
            if h and t and h.canonical_id and h.canonical_id == t.canonical_id:
                same[cr.type] += 1
    for fam, types in (("A", config.FAMILY_A), ("B", config.FAMILY_B)):
        print(f"  Family {fam}:")
        for t in types:
            n = tot[t]
            pct = 100 * same[t] / n if n else 0.0
            print(f"    {t:18s} same-canon {pct:5.1f}%  (n={n})")


def main():
    ap = argparse.ArgumentParser(description="OncoCDRE Phase-0 sanity check.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT,
                    help="dataset root (default: packaged ../data/oncocdre_crossdoc)")
    ap.add_argument("--split", default="test", choices=config.SPLITS,
                    help="split to inspect (default: test)")
    ap.add_argument("--train-split", default="train",
                    help="split used to mine templates + Ign facts")
    args = ap.parse_args()

    print(f"data_root = {os.path.abspath(args.data_root)}")
    cases = load_split(args.split, args.data_root)
    train_cases = load_split(args.train_split, args.data_root)

    check_loader(cases, args.data_root, args.split)
    check_span_reback(cases)
    check_candidates(cases, train_cases)
    check_graph(cases)
    check_metrics(cases)
    check_family_split(cases)
    print("\nPhase-0 sanity check complete.")


if __name__ == "__main__":
    main()
