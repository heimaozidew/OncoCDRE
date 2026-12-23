from __future__ import annotations

import os
import re


ENTITY_TYPES = [
    "Finding", "Procedure", "Anatomy", "Disease", "Drug", "Symptom", "Treatment",
    "LabTest", "Lesion", "Assessment", "BloodIndex", "TumorMarker", "VitalSign",
    "FuncScore",
]


INTRA_RELATIONS = [
    "Reveals", "LocatedIn", "TreatedWith", "DiagnosedBy", "HasSymptom",
    "TestResult", "Causes", "AbnormalValue", "Indicates",
]


CROSS_RELATIONS = [
    "TreatmentResponse", "Stable", "SideEffect", "Improves",
    "Metastasis", "Progresses", "Recurred", "Resolved",
]


FAMILY_A = ["Stable", "Improves", "Progresses", "Resolved", "Recurred"]


FAMILY_B = ["TreatmentResponse", "SideEffect", "Metastasis"]

NONE_LABEL = "NoRelation"


DRIVER_TYPES = {"Drug", "Treatment", "Procedure", "Disease", "Lesion", "TumorMarker"}


SPLITS = ["train", "dev", "test"]


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = os.path.normpath(
    os.path.join(_PKG_DIR, os.pardir, "data", "oncocdre_crossdoc")
)


_WS = re.compile(r"\s+")
_PUNCT_EDGE = re.compile(r"^[\s\.,;:'\"()\[\]]+|[\s\.,;:'\"()\[\]]+$")


def normalize_text(s: str) -> str:

    s = s.lower()
    s = _WS.sub(" ", s).strip()
    s = _PUNCT_EDGE.sub("", s)
    return s
