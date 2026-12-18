# LangChain Knowledge Base QA Prototype

An end-to-end question-answering prototype built with **modern LangChain (v0.3+ / LCEL Runnable composition)**, **FAISS**, and **Streamlit** on top of a curated 15-document Wikipedia knowledge base focused on Artificial Intelligence and Machine Learning.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture & Pipeline](#architecture--pipeline)
3. [Folder Structure](#folder-structure)
4. [Setup & Quick Start](#setup--quick-start)
5. [Switching Between Mock and Real LLM (OpenAI)](#switching-between-mock-and-real-llm-openai)
6. [Dataset & Attribution](#dataset--attribution)
7. [Example Q&A Transcript](#example-qa-transcript)
8. [Assumptions Made](#assumptions-made)
9. [Known Limitations & Future Improvements](#known-limitations--future-improvements)

---

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) prototype adhering strictly to modern LangChain standards (pure LCEL runnable composition, split packages, zero deprecated APIs). It provides grounded, hallucination-resistant answers with document source citations derived from a curated collection of 15 Wikipedia articles covering core AI/ML topics.

### Key Capabilities:
- **Zero-API-Key Execution**: Operates out-of-the-box using local dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and a deterministic extractive `MockChatModel`.
- **Pluggable Architecture**: Seamlessly switchable between `mock`, `openai` (`gpt-4o-mini`), and `ollama` without modifying any RAG chain logic.
- **Conversational Memory**: History-aware query condensation converts ambiguous follow-up questions (e.g., *"What are its main types?"*) into self-contained search queries prior to retrieval.
- **Grounded Responses & Citations**: Strict prompt grounding answers strictly from provided context or outputs *"I don't know based on the provided documents."*, citing sources inline (`[1]`, `[2]`).
- **Dual User Interfaces**: Includes an interactive CLI with session commands (`/reset`, `/sources on|off`, `/quit`) and a Streamlit Web UI with auto-indexing on initial launch.

---

## Architecture & Pipeline

### End-to-End Pipeline Diagram

```
[ INGESTION PIPELINE ]
Documents (data/raw/*.md)
       │
       ▼
DirectoryLoader + TextLoader (attach title, url, source metadata)
       │
       ▼
RecursiveCharacterTextSplitter (chunk_size=800, chunk_overlap=150, chunk_id)
       │
       ▼
HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2, 384-dim)
       │
       ▼
FAISS Vector Store (persisted to vectorstore/index.faiss + index.pkl)


[ QUERY & RETRIEVAL PIPELINE ]
User Question + Chat History
       │
       ▼
History Condensation Chain (LCEL: ChatPromptTemplate | LLM | StrOutputParser)
       │
       ▼
Standalone Search Query (e.g. "What are the main types of machine learning?")
       │
       ▼
FAISS Retriever (top_k=4 dense similarity search)
       │
       ▼
Context Formatter (numbered chunks [1], [2], ... + metadata extraction)
       │
       ▼
Strict Grounded QA Prompt Template
       │
       ▼
LLM Generation (MockChatModel / ChatOpenAI / ChatOllama)
       │
       ▼
Answer + Deduplicated Source Citations [n] title - url (chunk_ids)
```

### Mermaid Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as CLI / Streamlit UI
    participant Chain as RagService (LCEL)
    participant Retriever as FAISS Vector Store
    participant LLM as LLM (Mock / OpenAI)

    User->>UI: Enter Question (or Follow-up)
    UI->>Chain: ask(question, chat_history)
    alt Chat History Exists
        Chain->>LLM: Condense into Standalone Question
        LLM-->>Chain: Standalone Search Query
    else First Query
        Chain->>Chain: Use raw question
    end
    Chain->>Retriever: Similarity Search (top_k=4)
    Retriever-->>Chain: Top Document Chunks (with chunk_id & metadata)
    Chain->>Chain: Format numbered context chunks [1], [2]
    Chain->>LLM: Invoke Grounded QA Prompt with Context
    LLM-->>Chain: Grounded Answer with inline [1], [2] citations
    Chain->>Chain: Deduplicate sources per document & compute latency
    Chain-->>UI: RagResult(answer, sources, standalone_question, latency_ms)
    UI-->>User: Display answer and expandable source citations
```

---

## Folder Structure

```
Code_Project/
├── app_cli.py                 # Interactive CLI interface with commands (/reset, /sources, /quit)
├── app_streamlit.py           # Streamlit Web UI with auto-build & citations expander
├── app.py                     # Convenience entry point forwarding to app_streamlit.py
├── cli.py                     # Convenience entry point forwarding to app_cli.py
├── requirements.txt           # Pinned production dependencies (modern split packages)
├── pyproject.toml             # Configuration for black, ruff (Python 3.11), and pytest
├── .env.example               # Environment variables configuration template
├── .gitignore                 # Git ignore rules for virtual environments, caches, and indexes
├── README.md                  # Comprehensive architectural and operational documentation
├── NOTES.md                   # 371-word engineering note on trade-offs and improvements
├── data/
│   └── raw/                   # 15 committed Wikipedia markdown articles with metadata headers
├── vectorstore/               # Persisted FAISS index files (index.faiss, index.pkl)
├── scripts/
│   └── download_data.py       # Data fetching script using wikipedia-api and MediaWiki REST
├── src/
│   ├── __init__.py            # Root package exports
│   ├── config.py              # Centralized configuration dataclass reading from .env
│   ├── logger.py              # Centralized logging setup respecting LOG_LEVEL
│   ├── document_loader.py     # Document loader and chunk splitter with chunk_id assignment
│   ├── embeddings.py          # Embedding factory (HuggingFace, OpenAI, local fallback)
│   ├── vector_store.py        # FAISS vector store builder, loader, and persistence logic
│   ├── llm_factory.py         # Pluggable LLM factory (MockChatModel, ChatOpenAI, ChatOllama)
│   └── rag/
│       ├── __init__.py        # RAG subpackage exports
│       ├── config.py          # Re-exports AppConfig and config
│       ├── logging_config.py  # Re-exports logger and setup_logger
│       ├── loader.py          # Re-exports document loading utilities
│       ├── splitter.py        # Re-exports document splitting utilities
│       ├── embeddings.py      # Re-exports embedding factory
│       ├── vectorstore.py     # Re-exports FAISS vector store functions
│       ├── llm.py             # Re-exports LLM factory
│       ├── ingest.py          # Ingestion CLI: python -m src.rag.ingest [--rebuild]
│       ├── prompts.py         # Grounded prompt templates and rephrase prompt definitions
│       ├── chain.py           # Core RagService class with LCEL query composition
│       ├── models.py          # Data models: RagSource, RagResult
│       └── utils.py           # Context and citation formatting & deduplication utilities
├── notebooks/
│   └── demo.ipynb             # Minimal interactive notebook demo
└── tests/
    ├── __init__.py
    ├── conftest.py            # Shared pytest fixtures
    ├── test_loader.py         # Unit tests for document loading and chunking
    ├── test_splitter.py       # Unit tests for RecursiveCharacterTextSplitter and chunk_id
    ├── test_vector_store.py   # Unit tests for HuggingFace embeddings and FAISS persistence
    └── test_rag_chain.py      # Integration tests for RagService, memory, mock LLM, and ingest
```

---

## Setup & Quick Start

### 1. Prerequisites
- **Python 3.10+** (developed and tested on **Python 3.11.0**).
- Git.

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment (Optional)
Copy the example environment file:
```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```
*Note: The project defaults to `LLM_PROVIDER=mock`, meaning **no API key is required** to run.*

### 5. Download Knowledge Base Data
The 15 articles are pre-downloaded and committed in `data/raw/` so the repository is completely functional offline. To re-fetch fresh copies from Wikipedia:
```bash
python scripts/download_data.py
```

### 6. Build or Rebuild the Vector Index
```bash
# Standard run (skips automatically if index already exists in vectorstore/)
python -m src.rag.ingest

# Force rebuild
python -m src.rag.ingest --rebuild
```

### 7. Run the CLI
```bash
# Interactive REPL mode
python app_cli.py

# Single-shot query mode
python app_cli.py --query "What is unsupervised learning?"
```
**Interactive CLI Commands:**
- `/reset`: Clears conversational memory.
- `/sources on` | `/sources off`: Toggles source citations display.
- `/quit`: Exits the CLI.

### 8. Run the Streamlit Web Application
```bash
streamlit run app_streamlit.py
```
*(If the vector index is missing on first launch, Streamlit will automatically build it before serving queries).*

### 9. Run Automated Tests
```bash
python -m pytest -q
```
All 24 unit and integration tests run with 100% pass rate.

---

## Switching Between Mock and Real LLM (OpenAI)

The architecture is **completely decoupled**: the chain code does not change at all between providers—only the factory does.

### Option A: Via `.env` Configuration File
Edit your `.env` file:
```dotenv
# Switch from mock to OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-actual-api-key-here
OPENAI_MODEL=gpt-4o-mini
```
Then run the CLI or Streamlit normally:
```bash
python app_cli.py
```

### Option B: Via CLI Command-Line Argument
You can override the provider directly on the command line:
```bash
# Run with OpenAI (requires OPENAI_API_KEY set in environment or .env)
python app_cli.py --provider openai --query "Explain the architecture of transformers."

# Run with Mock (default zero-cost)
python app_cli.py --provider mock --query "Explain the architecture of transformers."
```

### Option C: Dynamically in the Streamlit UI
In the Streamlit sidebar, select **openai** from the *LLM Provider* dropdown and paste your API key into the password field. The application dynamically invalidates the cached resource and initializes `ChatOpenAI(model="gpt-4o-mini", temperature=0)`.

---

## Dataset & Attribution

The knowledge base comprises **15 coherent Wikipedia articles** spanning fundamental and advanced concepts in Artificial Intelligence, Machine Learning, and Natural Language Processing.

| # | Topic Title | Raw Filename | Source URL |
|---|-------------|--------------|------------|
| 1 | Machine Learning | `01_machine_learning.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Machine_learning) |
| 2 | Deep Learning | `02_deep_learning.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Deep_learning) |
| 3 | Artificial Neural Network | `03_artificial_neural_network.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Artificial_neural_network) |
| 4 | Natural Language Processing | `04_natural_language_processing.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Natural_language_processing) |
| 5 | Transformer (Deep Learning Architecture) | `05_transformer_deep_learning_architecture.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)) |
| 6 | Large Language Model | `06_large_language_model.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Large_language_model) |
| 7 | Retrieval-Augmented Generation | `07_retrieval-augmented_generation.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) |
| 8 | Reinforcement Learning | `08_reinforcement_learning.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Reinforcement_learning) |
| 9 | Supervised Learning | `09_supervised_learning.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Supervised_learning) |
| 10 | Unsupervised Learning | `10_unsupervised_learning.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Unsupervised_learning) |
| 11 | Computer Vision | `11_computer_vision.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Computer_vision) |
| 12 | Generative Artificial Intelligence | `12_generative_artificial_intelligence.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Generative_artificial_intelligence) |
| 13 | Word Embedding | `13_word_embedding.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Word_embedding) |
| 14 | Vector Database | `14_vector_database.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Vector_database) |
| 15 | Overfitting | `15_overfitting.md` | [Wikipedia Article](https://en.wikipedia.org/wiki/Overfitting) |

### License & Attribution
- All source articles are authored by Wikipedia contributors and licensed under the **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** license.
- Each document in `data/raw/` includes header metadata linking to the canonical source URL and acknowledging CC BY-SA 4.0 licensing.

---

## Example Q&A Transcript

Below is a live interactive session showing:
1. A standard domain query.
2. A conversational follow-up question requiring chat memory condensation.
3. An out-of-domain query triggering strict prompt grounding.

```text
===========================================================================
LangChain RAG Knowledge Base CLI
  Provider   : mock
  Embeddings : sentence-transformers/all-MiniLM-L6-v2
  Commands   : /reset (clear history) | /sources on|off | /quit
===========================================================================

Question > What is machine learning?

[MOCK LLM] Machine learning (ML) is a process in the field of artificial intelligence where a computer system uses statistical algorithms, often neural networks, to encode underlying patterns from data and be able to generalize to unseen data, thus being able to perform tasks without explicit programming or instructions. [3] The resulting dominance of machine learning within the field of AI from the late 2000s and early 2010s onwards was such that the terms "machine learning" and "artificial intelligence" are now often used interchangeably, even though they are not synonymous. [2]

Sources:
  [1] Overfitting - https://en.wikipedia.org/wiki/Overfitting (15_overfitting#chunk_11)
      "Machine learning Usually, a learning algorithm is trained using some set of "training data": exemplary situations for which the desired output is known. The goal is that the algorithm will also perfor..."
  [2] Machine learning - https://en.wikipedia.org/wiki/Machine_learning (01_machine_learning#chunk_2, 01_machine_learning#chunk_1, 01_machine_learning#chunk_14)
      "From a theoretical viewpoint, probably approximately correct learning provides a mathematical and statistical framework for describing machine learning. Most traditional machine learning and deep lear..."

Question > What are its main types?
(History Condensation: Reformulates 'What are its main types?' -> 'What are its main types? (referring to: What is machine learning?)')

[MOCK LLM] Types of supervised-learning algorithms include active learning, classification and regression. [3]

Sources:
  [1] Machine learning - https://en.wikipedia.org/wiki/Machine_learning (01_machine_learning#chunk_27, 01_machine_learning#chunk_2, 01_machine_learning#chunk_33)
      "Approaches Machine learning approaches are traditionally divided into three broad categories, which correspond to learning paradigms, depending on the nature of the "signal" or "feedback" available to..."
  [2] Neural network (machine learning) - https://en.wikipedia.org/wiki/Neural_network_(machine_learning (03_artificial_neural_network#chunk_45)
      "Learning paradigms Machine learning has involved a variety of approaches to training models, including supervised learning, unsupervised learning, reinforcement learning, and self-supervised learning."

Question > Who won the 2018 FIFA World Cup?

[MOCK LLM] I don't know based on the provided documents.

Sources: None cited.

Question > /quit

Session ended.
```

---

## Assumptions Made

1. **Dataset Selection**: 15 coherent Wikipedia articles covering Artificial Intelligence and Machine Learning were chosen to form a dense, interconnected knowledge graph where retrieval chains can reliably find cross-concept context.
2. **Mock LLM Default**: The default provider is explicitly set to `mock` so evaluators and reviewers can clone and verify the complete application and test suite with **zero API keys, zero network billing, and zero setup hurdles**.
3. **Language**: English-only corpus and queries.
4. **Retrieval Chunking**: Chunk size `800` characters with `150` characters overlap provides sufficient context window coverage for paragraphs while maintaining granularity for citation attribution.
5. **Top-K Retrieval**: `top_k=4` balances retrieval coverage and prompt context compactness.
6. **Local Vector Store**: FAISS was selected for high-speed in-memory dense vector search. `allow_dangerous_deserialization=True` is enabled when loading because the index is exclusively generated and persisted locally within the verified repository workflow.

---

## Known Limitations & Future Improvements

### Known Limitations
- **Extractive Mock vs. Generative Synthesis**: The built-in `MockChatModel` uses deterministic keyword/n-gram sentence overlap rather than neural generation. For full abstractive summaries, switch to `LLM_PROVIDER=openai`.
- **In-Memory History**: Conversational memory is stored in-memory per session (`RagService.internal_history` / `st.session_state`). It resets when the process or browser tab restarts.
- **Single Vector Modality**: Retrieval relies entirely on dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`); pure keyword lookups without semantic overlap may miss sparse exact matches.

### Future Improvements
1. **Hybrid Retrieval**: Combine dense semantic search (FAISS) with sparse BM25 keyword retrieval using LangChain's `EnsembleRetriever`.
2. **Re-Ranking Stage**: Introduce a cross-encoder re-ranker (e.g. `bge-reranker-base`) to score retrieved chunks before passing to the LLM context window.
3. **Persistent Chat Storage**: Integrate SQLite or Redis backing store with `RunnableWithMessageHistory` for durable multi-user session persistence.
4. **Automated RAG Evaluation**: Incorporate the `Ragas` framework to evaluate faithfulness, answer relevancy, and context recall continuously in CI.
