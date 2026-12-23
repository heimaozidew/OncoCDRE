# OncoCDRE

**OncoCDRE：面向肿瘤患者时间轴的跨文档关系抽取基准**

[English](README.md) | [简体中文](README_zh.md)

---

## 项目简介

**OncoCDRE** 是一个面向肿瘤患者纵向诊疗时间轴的**文档内与跨文档关系抽取**基准数据集与评测工具包。数据源自公开可获取的 [MultiCaRe](https://doi.org/10.1016/j.dib.2023.110008)（PubMed Central 开放获取临床病例报告，不含任何受限电子病历）。每例患者病程按就诊或检查时间顺序切分为多个子文档，采用“大模型初标 + 医学专家逐条复核校正”的两阶段流程完成高质量标注。

核心特性：
- **14 类医学实体**：`Finding`、`Procedure`、`Anatomy`、`Drug`、`Disease`、`Symptom`、`Treatment`、`LabTest`、`Lesion`、`Assessment`、`BloodIndex`、`TumorMarker`、`VitalSign`、`FuncScore`。
- **9 类文档内关系**：`Reveals`、`TreatedWith`、`LocatedIn`、`DiagnosedBy`、`HasSymptom`、`TestResult`、`Causes`、`Indicates`、`AbnormalValue`。
- **8 类跨文档关系**（分为两大族）：
  - **Family A（同一临床对象随时间的状态演化）**：`Stable`、`Improves`、`Progresses`、`Resolved`、`Recurred`。
  - **Family B（不同临床对象之间的因果/事件关联）**：`TreatmentResponse`、`SideEffect`、`Metastasis`。
- **两类评测设定**：
  1. **Gold 实体设定**：给定标准实体及对象链接，评测文档内与跨文档关系预测能力。
  2. **端到端设定**：仅输入原始临床文本，完整评测实体识别、跨文档对象链接（$B^3$ $F_1$）以及文档内/跨文档关系抽取，并支持上游误差传播分析。

---

## 数据集统计

数据集按来源 PubMed Central 文章粒度划分（约 8:1:1），避免同源文章跨集合泄漏。

| 划分 | 病例数 | PMC 文章数 | 子文档数 | 实体提及数 | 文档内关系数 | 跨文档关系数 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,986 | 1,899 | 9,094 | 133,750 | 54,789 | 12,046 |
| Dev | 251 | 251 | 1,162 | 17,269 | 6,980 | 1,567 |
| Test | 256 | 256 | 1,191 | 17,354 | 7,118 | 1,636 |
| **总计** | **2,493** | **2,406** | **11,447** | **168,373** | **68,887** | **15,249** |

---

## 仓库目录结构

```text
OncoCDRE/
├── README.md
├── README_zh.md
├── .gitignore
├── data/
│   └── oncocdre_crossdoc/
│       ├── train/                  # 1,986 个训练集病例 JSON
│       ├── dev/                    # 251 个验证集病例 JSON
│       ├── test/                   # 256 个测试集病例 JSON
│       └── splits/                 # train.txt, dev.txt, test.txt 划分清单
├── oncocdre_bench/                 # 核心基准评测框架与模块化主管道
│   ├── config.py                   # 标注体系定义与文本归一化规则
│   ├── loader.py                   # 数据集加载器
│   ├── metrics.py                  # 宽松文本匹配 F1 与 B^3 评测指标
│   ├── candidates.py               # 跨文档候选实体对生成
│   ├── graph.py                    # 患者时间轴图构造
│   ├── sanity_check.py             # 数据集完整性校验
│   ├── stage1_atlop.py             # 文档内 ATLOP 基线
│   ├── stage1_atgl.py              # 文档内 ATGL 基线
│   ├── atgloss.py                  # Adaptive-Threshold Global Loss 实现
│   ├── stage2_kg.py                # 患者时间轴图基线与 R-GCN
│   ├── stage2_path.py              # CodRED 风格子文档对基线
│   ├── stage_b_ner_span.py         # 跨度式实体识别器
│   ├── stage_b_ner_plmarker.py     # PL-Marker 实体识别器
│   └── stage_b_coref.py            # 确定性启发式对象链接器
└── baselines/                      # 独立外部对比基线代码
    ├── DocuNet/                    # 文档内 DocuNet
    ├── DATTF/                      # 文档内 DATTF
    ├── AMTL/                       # 文档内 AMTL
    ├── ATLOP-longformer/           # 跨文档 Longformer 长文本编码
    ├── ATLOP-concat/               # 跨文档朴素拼接基线
    └── Doc-SPN/                    # 端到端联合集合预测模型
```

---

## 数据格式说明

每个病例存储为 `data/oncocdre_crossdoc/{train,dev,test}/<case_id>.json`，统一格式如下：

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

## 快速开始

### 1. 环境依赖

- Python 3.10+
- PyTorch 2.x（CUDA）
- `transformers`、`numpy`、`scipy`、`scikit-learn`

### 2. 解压数据集并校验完整性

```bash
unzip data/oncocdre_crossdoc.zip -d data/
python -m oncocdre_bench.sanity_check --data-root data/oncocdre_crossdoc
```

### 3. 运行核心基线

```bash
# 文档内关系抽取（ATLOP）
python -m oncocdre_bench.stage1_atlop \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66

# 跨文档关系抽取（患者时间轴图 R-GCN）
python -m oncocdre_bench.stage2_kg \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66

# 端到端实体识别（Span-based NER）
python -m oncocdre_bench.stage_b_ner_span \
  --data-root data/oncocdre_crossdoc \
  --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
  --seed 66
```

---

## 主要实验结果（测试集，5 组随机种子均值 ± 标准差）

### 文档内关系抽取（Gold 实体）
| 基线方法 | Micro $F_1$ | Macro $F_1$ |
|---|---:|---:|
| DocuNet | 64.49 ± 0.35 | 56.33 ± 0.53 |
| ATLOP | 61.57 ± 0.52 | 52.99 ± 0.81 |
| ATGL | 61.07 ± 0.40 | 52.92 ± 0.53 |
| DATTF | 61.06 ± 0.51 | 53.74 ± 0.99 |
| AMTL | 58.21 ± 0.80 | 50.11 ± 1.02 |

### 跨文档关系抽取（Gold 实体与对象链接）
| 方法 | 建模表示 | Micro $F_1$ | Macro $F_1$ |
|---|---|---:|---:|
| Text pairs (CodRED-style) | 文本对 | 34.20 ± 0.50 | 36.14 ± 0.94 |
| Patient timeline graph (R-GCN) | 图表示 | 31.80 ± 1.38 | 33.85 ± 1.64 |
| Patient timeline graph (baseline) | 图表示 | 30.54 ± 1.60 | 32.09 ± 2.07 |
| Longformer | 长文本 | 17.30 ± 1.49 | 15.02 ± 1.15 |
| Naive concatenation | 朴素拼接 | 14.57 ± 4.81 | 12.48 ± 5.95 |

### 端到端关系抽取（Micro $F_1$）
| 方法 | 范式 | All (17) | Within (9) | Across (8) |
|---|---|---:|---:|---:|
| Span-based NER + ATLOP + Heuristic Linking + R-GCN | 模块化管道 | 26.75 ± 0.16 | 28.99 ± 0.18 | 11.92 ± 0.58 |
| Doc-SPN | 联合端到端 | 18.17 ± 0.57 | 20.57 ± 0.67 | 2.52 ± 0.52 |

---

## 数据来源与使用说明

OncoCDRE 的全部原始临床病例文本均整理自公开开放获取的 **MultiCaRe**（PubMed Central）病例报告数据集：
- M. A. Nievas Offidani & C. A. Delrieux, *"Dataset of clinical cases, images, image labels and captions from open access case reports from PubMed Central (1990–2023)"*, *Data in Brief*, vol. 52, 110008, 2024.

使用本数据集时请遵守对应 PubMed Central 开放获取论文的知识共享许可协议（Creative Commons License）。

---

## 引用格式

如果本数据集或基准代码对您的研究有帮助，欢迎引用我们的论文：

```bibtex
@article{wei2026oncocdre,
  title   = {OncoCDRE: A Benchmark for Cross-Document Relation Extraction along Oncology Patient Timelines},
  author  = {Wei, Fuyuan and Yang, Zhixue and Gao, Jie and Yang, Wenzhong and Jia, Liruizhi and Sun, Jie},
  year    = {2026}
}
```
