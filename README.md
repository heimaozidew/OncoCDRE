# OncoCDRE

**OncoCDRE: A Benchmark for Cross-Document Relation Extraction along Oncology Patient Timelines**

[English](README.md) | [简体中文](README_zh.md)

---

## Overview

**OncoCDRE** is a benchmark dataset and evaluation suite for **within-document** and **cross-document relation extraction** along longitudinal oncology patient timelines. Constructed from publicly available open-access [MultiCaRe](https://doi.org/10.1016/j.dib.2023.110008) PubMed Central case reports (no restricted EHRs), each patient case is organized into chronologically ordered subdocuments representing visits or examinations and annotated via a two-stage workflow combining initial large language model labeling with item-level medical expert review and correction.

Key features:
- **14 medical entity types**: `Finding`, `Procedure`, `Anatomy`, `Drug`, `Disease`, `Symptom`, `Treatment`, `LabTest`, `Lesion`, `Assessment`, `BloodIndex`, `TumorMarker`, `VitalSign`, `FuncScore`.
- **9 within-document relation types**: `Reveals`, `TreatedWith`, `LocatedIn`, `DiagnosedBy`, `HasSymptom`, `TestResult`, `Causes`, `Indicates`, `AbnormalValue`.
- **8 cross-document relation types** across two families:
  - **Family A (same clinical object state evolution)**: `Stable`, `Improves`, `Progresses`, `Resolved`, `Recurred`.
  - **Family B (causal/event links between distinct objects)**: `TreatmentResponse`, `SideEffect`, `Metastasis`.
- **Two evaluation settings**:
  1. **Gold-entity setting**: relation extraction within and across documents given gold entities and clinical object links.
  2. **End-to-end setting**: entity recognition, cross-document object linking ($B^3$ $F_1$), and within-/cross-document relation extraction from raw clinical text.

---

## Dataset Statistics

Cases are split at the source PubMed Central article level (approx. 8:1:1) to prevent article-level leakage.

| Split | Cases | PMC Articles | Subdocuments | Entity Mentions | Within-Doc Relations | Cross-Doc Relations |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,986 | 1,899 | 9,094 | 133,750 | 54,789 | 12,046 |
| Dev | 251 | 251 | 1,162 | 17,269 | 6,980 | 1,567 |
| Test | 256 | 256 | 1,191 | 17,354 | 7,118 | 1,636 |
| **Total** | **2,493** | **2,406** | **11,447** | **168,373** | **68,887** | **15,249** |

---

## Repository Structure

```text
OncoCDRE/
├── README.md
├── README_zh.md
├── .gitignore
├── data/
│   └── oncocdre_crossdoc.zip       # Compressed dataset (extracts to train/dev/test/splits: 2,493 cases)
├── oncocdre_bench/                 # Core benchmark toolkit & modular pipeline
│   ├── config.py                   # Schema definitions and normalization rules
│   ├── loader.py                   # Dataset loader
│   ├── metrics.py                  # Relaxed text-matching F1 and B^3 evaluation
│   ├── candidates.py               # Cross-document candidate pair generation
│   ├── graph.py                    # Patient-timeline graph construction
│   ├── sanity_check.py             # Dataset integrity verification
│   ├── stage1_atlop.py             # Within-document ATLOP baseline
│   ├── stage1_atgl.py              # Within-document ATGL baseline
│   ├── atgloss.py                  # Adaptive-Threshold Global Loss
│   ├── stage2_kg.py                # Patient-timeline graph baseline & R-GCN
│   ├── stage2_path.py              # CodRED-style paired subdocument baseline
│   ├── stage_b_ner_span.py         # Span-based entity recognizer
│   ├── stage_b_ner_plmarker.py     # PL-Marker entity recognizer
│   └── stage_b_coref.py            # Deterministic heuristic object linker
└── baselines/                      # Standalone baseline implementations
    ├── DocuNet/                    # Within-document DocuNet
    ├── DATTF/                      # Within-document DATTF
    ├── AMTL/                       # Within-document AMTL
    ├── ATLOP-longformer/           # Cross-document Longformer encoding
    ├── ATLOP-concat/               # Cross-document naive concatenation
    └── Doc-SPN/                    # Joint end-to-end set-prediction model
```

---

## Data Format

Each case in `data/oncocdre_crossdoc/{train,dev,test}/<case_id>.json` follows a unified JSON structure:

```json
{
  "case_id": "PMC10016350_01",
  "sub_documents": [
    {
      "doc_id": "D1",
      "stage": "initial_diagnosis",
      "time_marker": "day 1",
      "text": "...",
      "entities": [
        {
          "id": "E1",
          "canonical_id": "C1",
          "type": "Disease",
          "text": "lung adenocarcinoma"
        }
      ],
      "intra_relations": [
        {
          "id": "R1",
          "type": "HasSymptom",
          "head_id": "E1",
          "tail_id": "E2"
        }
      ]
    }
  ],
  "cross_doc_relations": [
    {
      "id": "CR1",
      "type": "TreatmentResponse",
      "head": { "doc_id": "D1", "entity_id": "E4", "canonical_id": "C4", "text": "..." },
      "tail": { "doc_id": "D2", "entity_id": "E9", "canonical_id": "C9", "text": "..." }
    }
  ],
  "metadata": {}
}
```

---

## Quick Start

### 1. Environment

- Python 3.10+
- PyTorch 2.x (CUDA)
- `transformers`, `numpy`, `scipy`, `scikit-learn`

### 2. Unzip Dataset & Sanity Check

```bash
unzip data/oncocdre_crossdoc.zip -d data/
python -m oncocdre_bench.sanity_check --data-root data/oncocdre_crossdoc
```

### 3. Training Core Baselines

```bash
# Within-document RE (ATLOP)
python -m oncocdre_bench.stage1_atlop \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66

# Cross-document RE (Patient-Timeline Graph R-GCN)
python -m oncocdre_bench.stage2_kg \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66

# End-to-end NER (Span-based)
python -m oncocdre_bench.stage_b_ner_span \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66
```


## Data Source & Attribution

All source clinical narratives in OncoCDRE are derived from the publicly available open-access **MultiCaRe** dataset of PubMed Central case reports:
- M. A. Nievas Offidani and C. A. Delrieux, *"Dataset of clinical cases, images, image labels and captions from open access case reports from PubMed Central (1990–2023)"*, *Data in Brief*, vol. 52, 110008, 2024.

Users should comply with the respective open-access Creative Commons licenses of the underlying PubMed Central articles.

---
