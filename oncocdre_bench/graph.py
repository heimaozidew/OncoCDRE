from __future__ import annotations

from collections import defaultdict

from . import config
from .loader import Case


def build_patient_graph(case: Case, add_seg_backbone: bool = False) -> dict:

    doc_order = {sd.doc_id: sd.order_index for sd in case.sub_documents}
    nodes, node_index = [], {}
    for sd in case.sub_documents:
        for e in sd.entities:
            node_index[e.key] = len(nodes)
            nodes.append({
                "key": e.key, "doc_id": e.doc_id, "entity_id": e.id,
                "type": e.type, "canonical_id": e.canonical_id,
                "temporal_state": e.temporal_state,
                "order_index": sd.order_index, "text": e.text,
            })

    edges = []


    for sd in case.sub_documents:
        for r in sd.intra_relations:
            h, t = (sd.doc_id, r.head_id), (sd.doc_id, r.tail_id)
            if h in node_index and t in node_index:
                edges.append({"src": node_index[h], "dst": node_index[t],
                              "etype": f"intra:{r.type}"})


    by_canon = defaultdict(list)
    for n in nodes:
        if n["canonical_id"]:
            by_canon[n["canonical_id"]].append(n)
    for _, group in by_canon.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                ia, ib = node_index[a["key"]], node_index[b["key"]]
                edges.append({"src": ia, "dst": ib, "etype": "coref"})
                edges.append({"src": ib, "dst": ia, "etype": "coref"})

                if a["order_index"] < b["order_index"]:
                    edges.append({"src": ia, "dst": ib, "etype": "temporal_next"})
                elif b["order_index"] < a["order_index"]:
                    edges.append({"src": ib, "dst": ia, "etype": "temporal_next"})


    if add_seg_backbone:
        by_seg = defaultdict(list)
        for n in nodes:
            by_seg[n["order_index"]].append(node_index[n["key"]])
        orders = sorted(by_seg)
        for k in range(len(orders) - 1):
            for u in by_seg[orders[k]]:
                for v in by_seg[orders[k + 1]]:
                    edges.append({"src": u, "dst": v, "etype": "seg_seq"})

    etypes = sorted({e["etype"] for e in edges})
    return {
        "case_id": case.case_id,
        "nodes": nodes,
        "node_index": node_index,
        "edges": edges,
        "meta": {
            "n_nodes": len(nodes), "n_edges": len(edges),
            "edge_types": etypes, "n_segments": len(case.sub_documents),
        },
    }


def direction_label(graph: dict, head_key: tuple, tail_key: tuple) -> str:

    ni = graph["node_index"]
    if head_key not in ni or tail_key not in ni:
        return "unknown"
    ho = graph["nodes"][ni[head_key]]["order_index"]
    to = graph["nodes"][ni[tail_key]]["order_index"]
    if ho < to:
        return "forward"
    if ho > to:
        return "backward"
    return "same_segment"
