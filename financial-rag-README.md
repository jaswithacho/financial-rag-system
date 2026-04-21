# 📊 Financial RAG System

> A production-grade Retrieval-Augmented Generation pipeline over SEC filings and earnings transcripts — delivering precise, grounded answers from 50K+ financial documents.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Meta-orange?style=flat-square)
![OpenAI](https://img.shields.io/badge/GPT--4--turbo-OpenAI-black?style=flat-square)
![RAGAS](https://img.shields.io/badge/Evaluated-RAGAS-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 🚀 Results

| Metric | Baseline (Keyword) | This System |
|---|---|---|
| Retrieval Precision | ~45% | **~85%** (+40%) |
| Answer Faithfulness (RAGAS) | — | **0.91** |
| Context Recall (RAGAS) | — | **0.87** |
| Analyst Response Time | baseline | **-35% faster** |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    INGESTION LAYER                       │
│   SEC EDGAR API ──► PDF Parser ──► Chunker ──► Embedder │
└────────────────────────┬────────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │   VECTOR STORE      │
              │  FAISS + BM25 Index │
              └──────────┬──────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                   RETRIEVAL LAYER                        │
│   Query ──► Hybrid Search ──► Cross-Encoder Reranking   │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  GENERATION LAYER                        │
│   Context ──► GPT-4-turbo ──► Grounded Answer           │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  EVALUATION LAYER                        │
│   RAGAS: Faithfulness · Context Recall · Answer Quality  │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
financial-rag-system/
├── src/
│   ├── ingestion/
│   │   ├── sec_loader.py        # SEC EDGAR API fetcher
│   │   ├── pdf_parser.py        # PDF text extraction
│   │   └── chunker.py           # Semantic chunking strategies
│   ├── retrieval/
│   │   ├── embedder.py          # Embedding generation
│   │   ├── faiss_store.py       # FAISS vector store
│   │   ├── bm25_store.py        # BM25 sparse retrieval
│   │   └── hybrid_retriever.py  # Hybrid search + reranking
│   ├── generation/
│   │   ├── prompt_templates.py  # Few-shot, CoT prompts
│   │   └── rag_chain.py         # End-to-end RAG chain
│   └── evaluation/
│       └── ragas_eval.py        # RAGAS evaluation pipeline
├── notebooks/
│   └── demo.ipynb               # End-to-end walkthrough
├── tests/
│   └── test_retrieval.py
├── data/sample/                 # Sample SEC filings for demo
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone & install

```bash
git clone https://github.com/jaswitha-narukulla/financial-rag-system.git
cd financial-rag-system
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Add your API keys to .env
```

### 3. Ingest documents

```bash
python -m src.ingestion.sec_loader --ticker AAPL --filing-type 10-K --years 3
```

### 4. Run the RAG system

```bash
python -m src.generation.rag_chain --query "What were Apple's key risk factors in 2023?"
```

### 5. Evaluate with RAGAS

```bash
python -m src.evaluation.ragas_eval
```

---

## 💡 Key Features

- **Hybrid Retrieval** — FAISS dense search + BM25 sparse search, combined with Reciprocal Rank Fusion
- **Cross-Encoder Reranking** — `ms-marco-MiniLM` reranker improves top-k precision significantly
- **Semantic Chunking** — Adaptive chunking based on sentence boundaries, not fixed token windows
- **Grounded Generation** — GPT-4-turbo with source citation enforcement via prompt engineering
- **RAGAS Evaluation** — Automated faithfulness, context recall, and answer relevance scoring
- **SEC EDGAR Integration** — Live document fetching from SEC EDGAR full-text search API

---

## 🔑 Environment Variables

```env
OPENAI_API_KEY=your_openai_key
SEC_USER_AGENT=Your Name your@email.com
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K_RETRIEVAL=10
TOP_K_RERANK=4
```

---

## 📓 Notebook Demo

See [`notebooks/demo.ipynb`](notebooks/demo.ipynb) for a full end-to-end walkthrough using Apple's 10-K filing.

---

## 🧪 Evaluation Results

Run on 50 financial QA pairs from Apple, Microsoft, and JPMorgan 10-K filings:

```
Faithfulness:        0.91
Answer Relevance:    0.88
Context Recall:      0.87
Context Precision:   0.84
```

---

## 🛠 Tech Stack

`Python` · `LangChain` · `FAISS` · `BM25` · `OpenAI GPT-4-turbo` · `HuggingFace` · `RAGAS` · `FastAPI` · `SEC EDGAR API`

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

*Built by [Jaswitha Chowdary](https://linkedin.com/in/jaswitha-narukulla) · AI Engineer @ JPMorgan Chase*
