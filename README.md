# `sklearn-ojanvu` — Quantum Feature & RAG Context Selection for `scikit-learn` on Ojanvu Planck 2

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

**`sklearn-ojanvu`** is an official quantum-accelerated drop-in extension for **`scikit-learn`** and **LangChain / RAG** pipelines, powered by **Ojanvu Planck 2** — a room-temperature optical quantum processor with a **native 512-variable all-to-all dense QUBO solver** (`https://api.ojanvu.com`).

Classical `scikit-learn` selectors like `SelectKBest` score each feature independently (selecting redundant collinear duplicates), and classical RAG retrieval (`top_k` / greedy MMR) picks one chunk at a time. **`sklearn-ojanvu`** formulates feature selection (mRMR) and RAG context compression as a **global dense Quadratic Unconstrained Binary Optimization (QUBO)** problem and solves all pairwise interactions simultaneously on live Planck 2 quantum hardware — with **zero changes to your existing `scikit-learn` `Pipeline`, `GridSearchCV`, or LangChain retriever workflow**.

---

## Live Hardware-Verified AI Performance Gains (Ojanvu Planck 2)

### 1. Tabular & Neural-Net ML (`OjanvuFeatureSelector`)
Measured live on **50,000 rows × 495 correlated clinical features → `k = 20`** ([oj_job_65ddb1b3b8604249](https://cloud.ojanvu.com/verify?job=oj_job_65ddb1b3b8604249)) and held-out clinical oncology test accuracy ([oj_job_26572dfc420b4395](https://cloud.ojanvu.com/verify?job=oj_job_26572dfc420b4395)):

| End-User AI Metric | All 495 Features | `sklearn SelectKBest` (`k=20`) | **`OjanvuFeatureSelector` (Planck 2)** |
| :--- | :---: | :---: | :---: |
| **Feature Matrix RAM** | `188.8 MB` | `7.6 MB` | **`7.6 MB` (`24.8×` less RAM)** |
| **RandomForest Train Time** | `4.39 s` | `0.68 s` | **`0.76 s` (`5.8×` faster)** |
| **MLP Neural Net Train Time** | `1.19 s` | `1.03 s` | **`0.83 s` (`1.43×` faster)** |
| **MLP Inference Latency (10k rows)** | `9.3 ms` | `2.8 ms` | **`1.8 ms` (`5.2×` faster)** |
| **Feature Redundancy (`\|corr\|`)** | `0.524` | `0.912` *(91% duplicates)* | **`0.621` (`-32%` redundancy)** |
| **Held-Out Clinical Accuracy** | `96.97%` | `95.33%` *(f_classif)* / `95.80%` *(MI)* | **`96.03%` (`97.20%` LogReg)** |

> **Honest Trade-Off:** A live Planck 2 QUBO solve takes `~3–6 s` (vs `<1 s` for univariate `SelectKBest`). `OjanvuFeatureSelector` pays off on **correlated high-dimensional datasets (100–512 features)** where removing redundancy improves downstream accuracy, training memory, and inference speed.

### 2. RAG / LLM Token-Cost & Recall Optimization (`OjanvuContextSelector` / `OjanvuDocumentCompressor`)
Measured live on **200 retrieved document chunks (10 ground-truth facts, 36,337 tokens) → `k = 10`** ([oj_job_4274850f74c54476](https://cloud.ojanvu.com/verify?job=oj_job_4274850f74c54476)):

| Retrieval Method | Input Tokens | Token Cost Saved | Unique Fact Recall | Semantic Redundancy |
| :--- | :---: | :---: | :---: | :---: |
| **All 200 Chunks** | `36,337` | `0%` | `100.0%` | `0.096` |
| **Naive Vector `top_k`** | `1,740` | `-95.2%` | `10.0%` *(1/10 facts)* | `0.539` |
| **Greedy MMR (LangChain)** | `1,760` | `-95.2%` | `90.0%` *(9/10 facts)* | `0.024` |
| **`OjanvuContextSelector` (Planck 2)** | **`1,910`** | **`-94.7%`** | **`100.0%` *(10/10 facts)*** | **`0.016` (`-33%` vs MMR)** |

---

## Installation & API Key Setup

```bash
pip install sklearn-ojanvu

# Optional: LangChain retriever integration
pip install "sklearn-ojanvu[langchain]"
```

Every run executes live on **Ojanvu Planck 2 quantum hardware** and returns a public cryptographic verification receipt (`https://cloud.ojanvu.com/verify?job=...`).

**How to set your free Ojanvu API key** (get one at **[cloud.ojanvu.com](https://cloud.ojanvu.com)** → **API & SDK** tab):

```bash
# Option 1: Terminal / Linux / macOS
export OJANVU_API_KEY="oj_live_..."
```
```python
# Option 2: Python / Jupyter / Google Colab
import os
os.environ["OJANVU_API_KEY"] = "oj_live_..."

# Option 3: Pass directly to the selector
from sklearn_ojanvu import QuantumFeatureSelector
selector = QuantumFeatureSelector(k=20, api_key="oj_live_...")
```

---

## 1-Line Drop-In Quickstarts (Zero Workflow Change)

### A. `scikit-learn` Pipeline & `GridSearchCV`

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn_ojanvu import QuantumFeatureSelector

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("select", QuantumFeatureSelector(k=20)),  # 1-line quantum drop-in for SelectKBest(k=20)
    ("clf", RandomForestClassifier(random_state=42)),
])

pipe.fit(X_train, y_train)
print("Test accuracy:", pipe.score(X_test, y_test))
print("Verified Planck 2 receipt:", pipe.named_steps["select"].receipt_url_)
```

### B. LangChain RAG Retriever

```python
from langchain.retrievers import ContextualCompressionRetriever
from sklearn_ojanvu.langchain import QuantumDocumentCompressor

compressor = QuantumDocumentCompressor(
    embeddings=embeddings,
    k=10,
    max_tokens=2000,  # Optional strict LLM input token budget
)
retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 100}),
)

docs = retriever.invoke("Summarize the quarterly risk factors")
print("Verified Planck 2 receipt:", compressor.receipt_url_)
```

### C. Framework-Agnostic RAG (Plain Python / OpenAI / FAISS / Pinecone / Chroma)

```python
from sklearn_ojanvu import QuantumContextSelector

selector = QuantumContextSelector(k=10, max_tokens=2000)
top_chunks = selector.select(
    query_embedding=q_emb,
    chunk_embeddings=doc_embs,
    chunks=raw_chunks,
    token_counts=chunk_token_counts,
)
print("Verified Planck 2 receipt:", selector.receipt_url_)
```

### D. Built-In Classical vs. Planck 2 Benchmark

```python
report = QuantumFeatureSelector(k=20).compare(X, y)
print(report)
```

---

## Contributing & Releases

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, testing, version bumping, and automated PyPI release instructions.

## License

Apache-2.0 — see [LICENSE](LICENSE). Built by [Ojanvu Quantum Labs](https://www.ojanvu.com).
