from __future__ import annotations

from collections import Counter, defaultdict

from . import config


def prf(n_correct: int, n_pred: int, n_gold: int) -> dict:
    p = n_correct / n_pred if n_pred else 0.0
    r = n_correct / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"P": p, "R": r, "F1": f, "n_correct": n_correct,
            "n_pred": n_pred, "n_gold": n_gold}


def _multiset_overlap(gold: Counter, pred: Counter) -> int:
    return sum((gold & pred).values())


def entity_signature(entity_dict: dict, mode: str = "relaxed") -> tuple:

    if mode == "relaxed":
        return (entity_dict["type"], config.normalize_text(entity_dict["text"]))
    if mode == "canonical":
        return (entity_dict["type"], entity_dict.get("canonical_id"))
    if mode == "span":
        return (entity_dict["type"], entity_dict.get("span"))
    raise ValueError(f"unknown entity-match mode: {mode}")


def ner_prf(gold_entities: list, pred_entities: list, mode: str = "relaxed") -> dict:

    g = Counter(entity_signature(e, mode) for e in gold_entities)
    p = Counter(entity_signature(e, mode) for e in pred_entities)
    return prf(_multiset_overlap(g, p), sum(p.values()), sum(g.values()))


def relation_prf(gold: set, pred: set, all_types: list) -> dict:

    correct = gold & pred
    micro = prf(len(correct), len(pred), len(gold))

    per_type = {}
    g_by = defaultdict(set)
    p_by = defaultdict(set)
    for r in gold:
        g_by[r[0]].add(r)
    for r in pred:
        p_by[r[0]].add(r)
    f1s = []
    for t in all_types:
        c = len(g_by[t] & p_by[t])
        per_type[t] = prf(c, len(p_by[t]), len(g_by[t]))
        f1s.append(per_type[t]["F1"])
    macro = sum(f1s) / len(f1s) if f1s else 0.0

    return {"micro": micro, "macro_F1": macro, "per_type": per_type}


def cross_relation_tuples(cross_rels: list, key_fn=lambda k: k) -> set:

    out = set()
    for cr in cross_rels:
        out.add((cr["type"], key_fn(cr["head"]), key_fn(cr["tail"])))
    return out


def intra_relation_tuples(intra_rels: list) -> set:

    return {(r["type"], r["doc_id"], r["head_id"], r["tail_id"]) for r in intra_rels}


def build_train_fact_set(train_cases) -> set:

    facts = set()
    for case in train_cases:
        idx = case.entity_index()
        for cr in case.cross_relations:
            h, t = idx.get(cr.head_key), idx.get(cr.tail_key)
            hc = h.canonical_id if h else cr.head_canon
            tc = t.canonical_id if t else cr.tail_canon
            facts.add((hc, cr.type, tc))
    return facts


def ign_relation_prf(gold: set, pred: set, all_types: list,
                     train_facts: set, fact_of) -> dict:

    g = {r for r in gold if fact_of(r) not in train_facts}
    p = {r for r in pred if fact_of(r) not in train_facts}
    return relation_prf(g, p, all_types)


def direction_accuracy(gold_rels: list, pred_rels: list) -> dict:

    gold_dir = {(r["type"], r["head"], r["tail"]): r.get("temporal_direction")
                for r in gold_rels}
    n, correct = 0, 0
    for r in pred_rels:
        k = (r["type"], r["head"], r["tail"])
        if k in gold_dir:
            n += 1
            if r.get("temporal_direction") == gold_dir[k]:
                correct += 1
    return {"accuracy": correct / n if n else 0.0, "n_matched": n}


def _tok(s: str) -> Counter:
    return Counter(config.normalize_text(s or "").split())


def evidence_token_f1(gold_rels: list, pred_rels: list) -> dict:

    gold_ev = {(r["type"], r["head"], r["tail"]): r.get("evidence")
               for r in gold_rels}
    f1s = []
    for r in pred_rels:
        k = (r["type"], r["head"], r["tail"])
        if k not in gold_ev:
            continue
        g, p = _tok(gold_ev[k]), _tok(r.get("evidence"))
        inter = sum((g & p).values())
        prec = inter / sum(p.values()) if sum(p.values()) else 0.0
        rec = inter / sum(g.values()) if sum(g.values()) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return {"evidence_token_F1": sum(f1s) / len(f1s) if f1s else 0.0,
            "n_matched": len(f1s)}


def bcubed_coref(gold_clusters: dict, pred_clusters: dict) -> dict:

    gold_by = defaultdict(set)
    pred_by = defaultdict(set)
    for m, c in gold_clusters.items():
        gold_by[c].add(m)
    for m, c in pred_clusters.items():
        pred_by[c].add(m)

    mentions = list(gold_clusters.keys())
    prec_sum = rec_sum = 0.0
    for m in mentions:
        gset = gold_by[gold_clusters[m]]
        pset = pred_by[pred_clusters[m]] if m in pred_clusters else {m}
        inter = len(gset & pset)
        prec_sum += inter / len(pset) if pset else 0.0
        rec_sum += inter / len(gset) if gset else 0.0
    n = len(mentions)
    P = prec_sum / n if n else 0.0
    R = rec_sum / n if n else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return {"P": P, "R": R, "F1": F, "n_mentions": n}
