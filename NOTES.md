# Engineering Notes: Approach, Trade-Offs, and Future Improvements

## 1. Approach & Key Design Choices
This project implements an end-to-end question-answering prototype using modern LangChain (v0.3+ / pure LCEL Runnable composition) over 15 curated Wikipedia articles on AI and Machine Learning. The ingestion pipeline extracts articles with CC BY-SA 4.0 attribution, loads them via `DirectoryLoader` with `TextLoader`, splits text using `RecursiveCharacterTextSplitter` into ~800-character chunks with `chunk_id` metadata, and indexes them into an embedded FAISS vector store persisted in `vectorstore/`.

Embeddings default to free, local HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`) to eliminate external API requirements. Retrieval utilizes history-aware query condensation: multi-turn dialogue is rephrased into standalone search queries before dense similarity lookup. Grounded prompt engineering forces answers strictly from context chunks while mapping inline citations (`[1]`, `[2]`). The LLM layer is pluggable via a unified factory defaulting to a deterministic `MockChatModel` that extracts relevant sentences, ensuring reviewers can evaluate the entire pipeline with zero API keys or external billing.

## 2. Trade-Offs
- **Chunk Size vs. Precision**: 800-character chunks preserve contextual completeness for technical explanations, but risk diluting sentence-level similarity compared to smaller 300-character windows.
- **MiniLM vs. Larger Embeddings**: 384-dimensional MiniLM allows fast local CPU inference without GPU acceleration, trading off the nuanced semantic representation of larger models (e.g., text-embedding-3-large).
- **FAISS vs. Managed Vector DB**: Local FAISS offers sub-millisecond in-process search without server overhead, but lacks distributed scale, live concurrent writes, and managed replication found in Pinecone or Qdrant.
- **Extractive Mock vs. Real Generation**: The deterministic mock LLM guarantees zero hallucinations and reliable testing, but sacrifices the grammatical synthesis and fluency of real LLMs like `gpt-4o-mini`.
- **No Reranker**: Directly passing top-4 vector matches minimizes query latency, but may allow lower-scoring semantic chunks into the prompt without cross-encoder validation.

## 3. Future Improvements
Key production upgrades include:
1. **Hybrid Retrieval**: Combining dense FAISS vectors with sparse BM25 keyword search using Reciprocal Rank Fusion.
2. **Reranking**: Integrating a cross-encoder (e.g., FlashRank or BGE-Reranker) to refine top-20 candidates into top-3 precision contexts.
3. **Evaluation**: Automating faithfulness and context-recall benchmarks using RAGAS against a golden Q&A evaluation dataset.
4. **Engineering Enhancements**: Adding token streaming, semantic response caching, heading-aware Markdown chunking, metadata filtering by document, LangSmith tracing, Docker containerization, and automated GitHub Actions CI pipelines.
