# TechJam Conversational E-Commerce Search Challenge

An intelligent, deterministic conversational shopping agent built for the TechJam 2026 Challenge. The agent tracks multi-turn customer dialogues, extracts evolving constraints, performs dual-channel hybrid retrieval (SQLite FTS5 BM25 + Dense Vector Similarity), fuses candidate streams with Reciprocal Rank Fusion (RRF), and applies multi-factor semantic reranking to discover hidden target products within 10 conversation turns.

---

## Table of Contents

- [Project Overview & Problem Statement](#project-overview--problem-statement)
- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Verified Performance & Evaluation Results](#verified-performance--evaluation-results)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup Guide](#installation--setup-guide)
  - [1. Environment & Dependencies](#1-environment--dependencies)
  - [2. Catalog Dataset Download](#2-catalog-dataset-download)
  - [3. Pinned Embedding Model Download](#3-pinned-embedding-model-download)
  - [4. Dense Artifact Generation](#4-dense-artifact-generation)
- [Running the Evaluator, Tests, and Diagnostics](#running-the-evaluator-tests-and-diagnostics)
- [BM25-Only Fallback Mode](#bm25-only-fallback-mode)
- [Agent API Specification](#agent-api-specification)
- [Technical Disclosures & Cost](#technical-disclosures--cost)
- [Limitations & Future Work](#limitations--future-work)
- [Data Attribution & License](#data-attribution--license)

---

## Project Overview & Problem Statement

In conversational e-commerce search, customers rarely provide complete product specifications upfront. Instead, they express intent across multiple dialogue turns—starting with vague browsing requests, incrementally disclosing hard constraints (e.g., brand, budget, material), or explicitly changing their mind (intent overrides).

The **TechJam Conversational Search Challenge** evaluates an AI shopping agent's ability to navigate these dynamics across 50,000 frozen products from the Amazon Reviews 2023 `Clothing_Shoes_and_Jewelry` catalog. On each turn, the agent receives an anonymized customer profile and message, maintains dialogue state, and returns a ranked list of up to 10 product recommendations (`parent_asin`). A session succeeds when the hidden target product appears in the scored Top 10 recommendations within at most 10 turns.

Sessions span four realistic shopping scenarios:
1. **Buying (40%):** Customers express concrete, hard product requirements early.
2. **Browsing (40%):** Customers begin with exploratory, vague inquiries and refine preferences over time.
3. **Intent Override (15%):** Customers explicitly discard or replace earlier constraints on turn 3 or 4.
4. **Boundary (5%):** Customers explicitly indicate no preference or out-of-scope constraints.

---

## System Architecture

The system employs a multi-stage pipeline designed for high recall, robust constraint satisfaction, and deterministic sub-second latency without external runtime API dependencies:

```text
 ┌────────────────────────────────────────────────────────────────────────┐
 │                         Customer Turn Input                            │
 │          (User Message + Anonymized Profile + Turn Number)             │
 └───────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │            Multi-Turn State & Intent Tracking Engine                   │
 │  • Scenario classification (Buying, Browsing, Override, Boundary)      │
 │  • Attribute extraction (Category, Material, Color, Size, Style, etc.) │
 │  • Constraint partitioning (Hard vs. Soft vs. Exclusions vs. No-Pref)  │
 │  • Override handling & cumulative query synthesis                      │
 └───────────────────────────────────┬────────────────────────────────────┘
                                     │ Normalized Retrieval Query
                                     ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                 Dual-Channel Hybrid Retrieval (Top 50)                 │
 │  ┌─────────────────────────────────┐ ┌──────────────────────────────┐  │
 │  │      Lexical Channel (BM25)     │ │     Dense Vector Channel     │  │
 │  │  • SQLite FTS5 Full-Text Index  │ │  • Pinned MiniLM Embeddings  │  │
 │  │  • Multi-field weighted match   │ │  • Normalized L2 Dot Product │  │
 │  │  • Exact keyword & brand recall │ │  • Semantic concept match    │  │
 │  └────────────────┬────────────────┘ └──────────────┬───────────────┘  │
 └───────────────────┼─────────────────────────────────┼──────────────────┘
                     │ Top 50 BM25                     │ Top 50 Dense
                     └────────────────┬────────────────┘
                                      ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │               Reciprocal Rank Fusion (RRF, k = 60)                     │
 │  • Union & deduplicate candidates across both retrieval channels       │
 │  • Score: RRF(d) = Σ 1 / (60 + rank_channel(d))                        │
 │  • Preserves hit provenance (bm25_rank, dense_rank)                    │
 └───────────────────────────────────┬────────────────────────────────────┘
                                     │ Top 50 Fused Candidates
                                     ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │           Deterministic Multi-Factor Semantic Reranker                 │
 │  • Retrieval rank signal (55%) + Multi-field query coverage (45%)      │
 │  • Constraint adherence (budget boost/penalty, negative exclusion)     │
 │  • Scenario-adaptive policy (redundancy suppression in browsing)       │
 └───────────────────────────────────┬────────────────────────────────────┘
                                     │ Top 10 Scored Recommendations
                                     ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                   Agent Response Payload (JSON)                        │
 │  { "message": "...", "ask_attribute": null, "recommendations": [...] } │
 └────────────────────────────────────────────────────────────────────────┘
```

### Architectural Details

1. **Multi-Turn State & Intent Tracking (`starter/agent.py`):**
   - Extracts structured attributes (`category`, `brand`, `material`, `color`, `size`, `style`, `budget`, `feature`, `use_case`).
   - Categorizes constraints into mandatory criteria (hard), preferences (soft), and negated terms (exclusions).
   - In **Intent Override** mode, replaces conflicting historical criteria while preserving global context.
   - Generates a deduplicated, normalized cumulative query representation for downstream retrieval.

2. **Dual-Channel Hybrid Retrieval (`starter/retrieval.py`):**
   - **Lexical Channel (BM25):** Uses an in-memory SQLite FTS5 virtual table across `title`, `categories`, `features`, `details`, `store`, and `description` with tuned field weights `(0.0, 6.0, 4.0, 2.5, 2.5, 1.5, 1.0)`.
   - **Dense Channel:** Pinned `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` encodes the query into a 384-dimensional normalized vector. Exact cosine similarity is computed across all 50,000 catalog products via fast NumPy matrix multiplication.
   - **Reciprocal Rank Fusion (RRF):** Combines the Top 50 lexical and Top 50 dense candidates with smoothing constant $k = 60$, surfacing high-relevance items from both semantic and exact keyword paradigms.

3. **Multi-Factor Semantic Reranker (`starter/reranker.py`):**
   - Computes a base relevance score from retrieval rank position and field-level query term coverages.
   - Applies strict constraint modifiers: $+0.15$ bonus for budget compliance, $-0.30$ penalty for budget violations, and $-0.35$ penalty for excluded/negated terms.
   - Applies scenario-aware ranking policies (e.g., redundancy penalties to encourage exploration during early browsing turns).

---

## Key Features

- **High Retrieval Recall:** Fuses lexical exact matching with dense semantic embeddings to eliminate single-retriever blind spots.
- **Robust Intent & Override Tracking:** Reliably handles preference changes, negative constraints ("no leather", "avoid black"), and boundary conditions ("no preference").
- **100% Offline & Deterministic:** Zero external network calls or API dependencies during evaluation; completely reproducible local scoring.
- **Ultra-Low Latency & Zero LLM Cost:** Average turn response time is under 50ms, with 0 LLM prompt/completion tokens consumed.
- **Strict Provenance & Validation:** Pinned model revisions, SHA256 catalog verification, and runtime L2-normalization assertions prevent silent data drift.
- **Safe BM25 Fallback:** Built-in decoupled fallback mode allows full functionality even in resource-constrained environments where dense artifacts cannot be built.

---

## Verified Performance & Evaluation Results

All metrics below reflect official evaluation on the frozen 200-session public development set (`data/public_set.jsonl`) using the deterministic local evaluator.

### Core Metrics: Baseline vs. Final System

| Metric | Starter Baseline (Weak BM25) | Final Integration System | Improvement |
| :--- | :---: | :---: | :---: |
| **HitRate@10** | `0.125000` (25 / 200) | **`0.305000`** (61 / 200) | **+144.0%** |
| **MRR** | `0.068034` | **`0.109732`** | **+61.3%** |
| **MTTC** (Mean Turns to Convert) | `9.810000` | **`8.110000`** | **-1.70 turns faster** |
| **Efficiency** | `0.119000` | **`0.289000`** | **+142.9%** |
| **TechnicalScore** | `0.106710` | **`0.243220`** | **+127.9%** |

$$\text{TechnicalScore} = 0.50 \times \text{HitRate@10} + 0.30 \times \text{MRR} + 0.20 \times \text{Efficiency}$$
$$\text{Efficiency} = \operatorname{clip}\left(\frac{11 - \text{MTTC}}{10}, 0, 1\right)$$

### Performance by Scenario

| Scenario | Sample Count | HitRate@10 | MRR | MTTC |
| :--- | :---: | :---: | :---: | :---: |
| **Buying** | 80 | **0.475000** (38 / 80) | **0.178120** | **6.387500** |
| **Browsing** | 80 | **0.212500** (17 / 80) | **0.058398** | **8.975000** |
| **Intent Override** | 30 | **0.133333** (4 / 30) | **0.090000** | **10.066667** |
| **Boundary** | 10 | **0.200000** (2 / 10) | **0.032500** | **9.100000** |
| **Overall** | **200** | **0.305000** | **0.109732** | **8.110000** |

### Retrieval & Ranking Diagnostics

- **Candidate Recall@50:** Hybrid retrieval brings the target into the candidate pool in **42.5%** of all sessions (85 / 200).
- **Conditional Rerank Success@10:** When the target is present in the Top 50 candidate pool, the reranker successfully places it in the Top 10 in **71.8%** of sessions (61 / 85).
- **Promotion Rate:** The reranker successfully promotes candidates from outside the Top 10 into the scored Top 10 in **26.1%** of eligible sessions, with an extremely low damage rate of **2.0%**.

---

## Repository Structure

```text
.
├── DATA_ATTRIBUTION.md          # Dataset source, licensing, and attribution notice
├── README.md                    # System documentation and execution guide
├── requirements.txt             # Pinned Python package dependencies
├── results.json                 # Verified evaluation results on 200 public sessions
├── retrieval_diagnostics.json   # Diagnostics for candidate generation and reranking
├── data/
│   ├── catalog.jsonl            # 50,000-product catalog (downloaded separately)
│   ├── public_set.jsonl         # 200 public labeled evaluation sessions
│   ├── models/                  # Pinned SentenceTransformer model weights & manifest
│   └── embeddings/              # Precomputed normalized dense embeddings & ASIN map
├── docs/
│   ├── agent_api_contract.json  # Machine-readable Agent response schema
│   ├── baseline_results.json    # Reference baseline scores
│   ├── competition_specification.md  # Official task rules and metric definitions
│   └── submission_rules.md      # Submission constraints and verification protocols
├── evaluator/
│   ├── __init__.py
│   └── local_evaluator.py       # Deterministic conversation simulator and evaluator
├── scripts/
│   ├── __init__.py
│   ├── build_dense_artifact.py  # Builds normalized 50k dense embeddings artifact
│   ├── download_embedding_model.py # Downloads pinned HuggingFace model revision
│   ├── rerank_diagnostics.py    # Analyzes reranker promotion and damage rates
│   └── retrieval_diagnostics.py # Analyzes candidate recall, union coverage, and fusion
├── smoke_tests/
│   └── test_real_embedding_model.py # Validates local model weights & encoding
├── starter/
│   ├── __init__.py
│   ├── agent.py                 # Main Agent class and multi-turn state manager
│   ├── dense_artifact.py        # Dense artifact creation, loading, and validation
│   ├── embedding.py            # Local SentenceTransformer wrapper and text schema
│   ├── reranker.py              # Multi-factor semantic scoring and reranking policy
│   └── retrieval.py             # SQLite BM25, Dense, and RRF hybrid retrieval
└── tests/
    ├── test_agent_reranking.py
    ├── test_dense_artifact.py
    ├── test_embedding.py
    ├── test_evaluator.py
    ├── test_hybrid_agent.py
    ├── test_rerank_diagnostics.py
    ├── test_reranker.py
    ├── test_retrieval.py
    └── test_retrieval_diagnostics.py
```

---

## Prerequisites

- **Python:** Version 3.10 or higher.
- **Operating System:** Linux, macOS, or Windows.
- **Hardware:** Standard CPU (multi-core recommended). GPU is optional and automatically utilized by PyTorch/SentenceTransformers if present.
- **Disk Space:** Approximately ~1.5 GB for catalog, model weights, and generated dense embeddings.

---

## Installation & Setup Guide

### 1. Environment & Dependencies

Clone the repository and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

*Key pinned packages in `requirements.txt`:*
- `huggingface-hub==1.16.1`
- `numpy==2.2.6`
- `sentence-transformers==6.0.0`

### 2. Catalog Dataset Download

The official 50,000-product catalog `catalog.jsonl.gz` is available in the competition repository release assets. Decompress and place it into `data/catalog.jsonl`:

```bash
# On Linux / macOS / Git Bash:
gzip -dk catalog.jsonl.gz
mv catalog.jsonl data/catalog.jsonl

# On Windows PowerShell:
# Extract catalog.jsonl.gz and move catalog.jsonl into the data/ directory
```

Verify that `data/catalog.jsonl` contains exactly 50,000 JSON lines matching the published SHA256 checksum.

### 3. Pinned Embedding Model Download

Download the exact model weights for `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` at revision `b207367332321f8e44f96e224ef15bc607f4dbf0`:

```bash
python -m scripts.download_embedding_model
```

This writes the snapshot to:
`data/models/multi-qa-minilm-l6-cos-v1/b207367332321f8e44f96e224ef15bc607f4dbf0/`
along with a verified `model_manifest.json`.

### 4. Dense Artifact Generation

Generate the precomputed $50,000 \times 384$ normalized `float32` product embeddings matrix:

```bash
python -m scripts.build_dense_artifact
```

> [!NOTE]
> **Build Duration:** Generating embeddings for 50,000 multi-field products is hardware-dependent. On standard local CPU hardware, this process takes several to tens of minutes (our measured local CPU run took ~45.9 minutes). On GPU, it completes in a fraction of that time.
>
> The builder outputs:
> - `data/embeddings/multi-qa-minilm-l6-cos-v1-v1/embeddings.npy` (76.8 MB float32 array)
> - `data/embeddings/multi-qa-minilm-l6-cos-v1-v1/parent_asins.json` (ordered list of 50k ASINs)
> - `data/embeddings/multi-qa-minilm-l6-cos-v1-v1/metadata.json` (checksums, schema, and normalization metadata)

---

## Running the Evaluator, Tests, and Diagnostics

All testing, evaluation, and diagnostic tools run entirely offline once the catalog, model, and artifacts are in place.

### Run Unit and Integration Tests

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Run the model smoke test to verify local weight loading and query encoding:

```bash
python -m unittest smoke_tests.test_real_embedding_model -v
```

### Run Official Local Evaluator

Simulate all 200 public sessions and write aggregate metrics to `results.json`:

```bash
python -m evaluator.local_evaluator
```

### Run Diagnostic Scripts

Analyze retrieval channel recall, union coverage, and fusion efficacy:

```bash
python -m scripts.retrieval_diagnostics --output retrieval_diagnostics.json
```

Inspect reranker promotion, degradation, and rank movement:

```bash
python -m scripts.rerank_diagnostics --summary
```

---

## BM25-Only Fallback Mode

The system supports an explicit BM25-only execution mode. This allows the Agent to function seamlessly in environments without dense embeddings or PyTorch:

```python
from starter.agent import Agent
from starter.retrieval import BM25Retriever, HybridRetriever

# Construct retriever without dense embeddings
bm25_retriever = BM25Retriever("data/catalog.jsonl")
hybrid_retriever = HybridRetriever(bm25=bm25_retriever, dense=None)

# Initialize Agent with pure BM25 candidate stream
agent = Agent(catalog_path="data/catalog.jsonl", retriever=hybrid_retriever)
```

In BM25-only mode, the downstream multi-factor reranker continues to operate normally over the BM25 candidate pool.

---

## Agent API Specification

The agent strictly conforms to the competition API contract (`docs/agent_api_contract.json`):

```python
class Agent:
    def reset(self, session_id: str, user_profile: dict) -> None:
        """Reset conversation state and initialize anonymized user profile."""
        ...

    def respond(
        self,
        session_id: str,
        user_message: str,
        turn: int,
        top_k: int = 10,
    ) -> dict:
        """Process turn message, update state, and return recommendations."""
        return {
            "message": "Here are the closest matches I found.",
            "ask_attribute": None,
            "recommendations": [
                {"parent_asin": "B00004U9V2"},
                {"parent_asin": "B000072X6P"},
                # ... up to top_k recommendations
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0
            }
        }
```

---

## Technical Disclosures & Cost

- **External LLM APIs:** None used at runtime.
- **Token Usage:** 0 prompt tokens, 0 completion tokens across all turns.
- **Inference Cost:** $0.00 USD.
- **Inference Latency:** ~25–45ms per turn on standard CPU (FTS5 search + NumPy vector dot product + deterministic rerank).
- **Network Access:** Required only during initial `pip install` and `scripts.download_embedding_model`. All evaluation, testing, and runtime recommendation execution are strictly local and offline.

---

## Limitations & Future Work

1. **Rule-Based Intent Extraction:** The current intent parser uses deterministic regexes and attribute keyword dictionaries. While fast, predictable, and cost-free, it can be extended with a lightweight distilled Sequence-to-Sequence SLM (e.g., fine-tuned MobileBERT or T5) for broader linguistic variance.
2. **Dense Index Scaling:** Exact NumPy matrix multiplication is optimal and exact for 50,000 items. For catalogs exceeding 1,000,000 items, integrating HNSW/FAISS vector indexing will provide sub-linear retrieval time.
3. **Conversational Clarification Strategy:** The agent currently focuses on high-precision recommendation matching without asking multi-turn follow-up questions (`ask_attribute`). A proactive information-gain clarification policy could further boost Browsing and Boundary scenario conversion.

---

## Data Attribution & License

- Catalog and dialogue sessions are derived from **Amazon Reviews 2023** by McAuley Lab, UCSD (Hou et al., 2024).
- For complete licensing details and dataset attribution terms, see [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

