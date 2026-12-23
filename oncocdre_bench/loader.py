from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from . import config


@dataclass
class Entity:
    id: str
    type: str
    text: str
    canonical_id: Optional[str]
    temporal_state: Optional[str]
    attributes: Optional[dict]
    doc_id: str

    @property
    def key(self) -> tuple:

        return (self.doc_id, self.id)


@dataclass
class IntraRelation:
    id: str
    type: str
    head_id: str
    tail_id: str
    doc_id: str


@dataclass
class CrossRelation:
    id: str
    type: str
    head_key: tuple
    tail_key: tuple
    head_canon: Optional[str]
    tail_canon: Optional[str]
    temporal_direction: Optional[str]
    evidence: Optional[str]


@dataclass
class SubDocument:
    doc_id: str
    stage: Optional[str]
    time_marker: Optional[str]
    text: str
    entities: list
    intra_relations: list
    order_index: int

    def entity_by_id(self, eid: str) -> Optional[Entity]:
        for e in self.entities:
            if e.id == eid:
                return e
        return None


@dataclass
class Case:
    case_id: str
    sub_documents: list
    cross_relations: list
    metadata: dict = field(default_factory=dict)


    def all_entities(self) -> list:
        return [e for sd in self.sub_documents for e in sd.entities]

    def entity_index(self) -> dict:

        return {e.key: e for e in self.all_entities()}

    def doc_index(self) -> dict:
        return {sd.doc_id: sd for sd in self.sub_documents}

    def order_of(self, doc_id: str) -> int:
        return self.doc_index()[doc_id].order_index


def _parse_case(d: dict) -> Case:
    subs = []
    for i, sd in enumerate(d["sub_documents"]):
        doc_id = sd["doc_id"]
        ents = [
            Entity(
                id=e["id"], type=e["type"], text=e["text"],
                canonical_id=e.get("canonical_id"),
                temporal_state=e.get("temporal_state"),
                attributes=e.get("attributes"),
                doc_id=doc_id,
            )
            for e in sd.get("entities", [])
        ]
        rels = [
            IntraRelation(id=r["id"], type=r["type"],
                          head_id=r["head_id"], tail_id=r["tail_id"], doc_id=doc_id)
            for r in sd.get("intra_relations", [])
        ]
        subs.append(SubDocument(
            doc_id=doc_id, stage=sd.get("stage"), time_marker=sd.get("time_marker"),
            text=sd.get("text", ""), entities=ents, intra_relations=rels, order_index=i,
        ))
    crs = []
    for cr in d.get("cross_doc_relations", []):
        if cr["type"] not in config.CROSS_RELATIONS:
            continue
        h, t = cr["head"], cr["tail"]
        crs.append(CrossRelation(
            id=cr.get("id", ""), type=cr["type"],
            head_key=(h["doc_id"], h["entity_id"]),
            tail_key=(t["doc_id"], t["entity_id"]),
            head_canon=h.get("canonical_id"), tail_canon=t.get("canonical_id"),
            temporal_direction=cr.get("temporal_direction"),
            evidence=cr.get("evidence"),
        ))
    return Case(case_id=d["case_id"], sub_documents=subs,
                cross_relations=crs, metadata=d.get("metadata", {}))


def load_case(path: str) -> Case:
    with open(path, "r", encoding="utf-8") as f:
        return _parse_case(json.load(f))


def load_split(split: str, data_root: str = config.DEFAULT_DATA_ROOT) -> list:

    manifest = os.path.join(data_root, "splits", f"{split}.txt")
    split_dir = os.path.join(data_root, split)
    names = []
    if os.path.exists(manifest):
        with open(manifest, "r", encoding="utf-8") as f:
            names = [ln.strip() for ln in f if ln.strip()]
    else:
        names = sorted(os.listdir(split_dir))
    cases = []
    for n in names:
        if not n.endswith(".json"):
            n = n + ".json"
        cases.append(load_case(os.path.join(split_dir, n)))
    return cases


def reback_span(entity: Entity, text: str, policy: str = "first") -> Optional[tuple]:

    needle = entity.text
    if not needle:
        return None
    if policy == "all":
        spans, start = [], text.find(needle)
        while start != -1:
            spans.append((start, start + len(needle)))
            start = text.find(needle, start + 1)
        return spans or None
    start = text.find(needle)
    return (start, start + len(needle)) if start != -1 else None


def to_stage1_instances(case: Case) -> list:

    out = []
    for sd in case.sub_documents:
        out.append({
            "doc_id": sd.doc_id,
            "text": sd.text,
            "entities": [{"id": e.id, "type": e.type, "text": e.text} for e in sd.entities],
            "gold_intra_relations": [
                {"type": r.type, "head_id": r.head_id, "tail_id": r.tail_id}
                for r in sd.intra_relations
            ],
        })
    return out


def to_stage2_instance(case: Case, intra_graph: Optional[list] = None) -> dict:

    if intra_graph is None:
        intra_graph = [
            {"doc_id": r.doc_id, "type": r.type, "head_id": r.head_id, "tail_id": r.tail_id}
            for sd in case.sub_documents for r in sd.intra_relations
        ]
    return {
        "case_id": case.case_id,
        "sub_documents": [
            {
                "doc_id": sd.doc_id, "stage": sd.stage, "time_marker": sd.time_marker,
                "order_index": sd.order_index, "text": sd.text,
                "entities": [
                    {"id": e.id, "type": e.type, "text": e.text, "canonical_id": e.canonical_id}
                    for e in sd.entities
                ],
            }
            for sd in case.sub_documents
        ],
        "intra_graph": intra_graph,
        "gold_cross_relations": [
            {
                "type": cr.type, "head": cr.head_key, "tail": cr.tail_key,
                "temporal_direction": cr.temporal_direction, "evidence": cr.evidence,
            }
            for cr in case.cross_relations
        ],
    }
