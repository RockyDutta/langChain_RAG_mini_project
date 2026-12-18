"""
RAG Chain orchestration module.
Defines RagService with pure LCEL composition for question condensation,
retrieval, and grounded answer generation.
"""

import time
from typing import Any, Dict, List, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from src.config import AppConfig, config
from src.document_loader import load_and_chunk_documents
from src.embeddings import get_embedding_model
from src.llm_factory import get_llm
from src.logger import logger
from src.rag.models import RagResult
from src.rag.prompts import get_qa_prompt, get_rephrase_prompt
from src.rag.utils import format_and_deduplicate_sources, format_context_for_prompt
from src.vector_store import get_or_build_vector_store, load_vector_store

class RagService:
    """Service managing retrieval-augmented generation queries over the knowledge base."""

    def __init__(
        self,
        settings: Optional[AppConfig] = None,
        vector_store: Optional[FAISS] = None
    ) -> None:
        """Initializes the RagService with configuration, vector store, and LCEL chains.

        Args:
            settings: Optional AppConfig instance. Defaults to global config.
            vector_store: Optional pre-loaded FAISS vector store.
        """
        self.settings: AppConfig = settings or config
        self.top_k: int = self.settings.top_k
        self.max_history_turns: int = self.settings.max_history_turns

        # 1. Initialize Embeddings & Vector Store
        self.embedding_model = get_embedding_model(self.settings.embedding_provider)
        if vector_store is not None:
            self.vector_store: FAISS = vector_store
        else:
            loaded_store = load_vector_store(self.settings.vectorstore_dir, self.embedding_model)
            if loaded_store is not None:
                self.vector_store = loaded_store
            else:
                logger.info("Vector index not found on disk. Building from raw documents...")
                chunks = load_and_chunk_documents()
                self.vector_store = get_or_build_vector_store(chunks, self.embedding_model)

        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": self.top_k})

        # 2. Initialize LLM Model
        self.llm = get_llm(self.settings.llm_provider, self.settings.openai_api_key)

        # 3. Build LCEL Runnables
        self._build_lcel_runnables()

        # 4. Internal stateful history
        self.internal_history: List[BaseMessage] = []

    def _build_lcel_runnables(self) -> None:
        """Composes LCEL runnables for query rephrasing and grounded QA."""
        rephrase_prompt = get_rephrase_prompt()
        self.rephrase_chain = rephrase_prompt | self.llm | StrOutputParser()

        qa_prompt = get_qa_prompt()
        self.qa_chain = qa_prompt | self.llm | StrOutputParser()

    def clear_history(self) -> None:
        """Clears conversational memory."""
        self.internal_history.clear()
        logger.info("RagService history cleared.")

    def _convert_history(self, raw_history: Optional[List[Any]]) -> List[BaseMessage]:
        """Converts heterogeneous history formats (dicts, tuples, or BaseMessages) to BaseMessage list."""
        if not raw_history:
            return []
        converted: List[BaseMessage] = []
        for item in raw_history:
            if isinstance(item, BaseMessage):
                converted.append(item)
            elif isinstance(item, tuple) and len(item) == 2:
                role, content = item
                if role in {"human", "user"}:
                    converted.append(HumanMessage(content=content))
                else:
                    converted.append(AIMessage(content=content))
            elif isinstance(item, dict):
                role = item.get("role", "user")
                content = item.get("content", "")
                if role in {"human", "user"}:
                    converted.append(HumanMessage(content=content))
                else:
                    converted.append(AIMessage(content=content))
        max_messages = self.max_history_turns * 2
        return converted[-max_messages:]

    def _condense_question(self, question: str, history: List[BaseMessage]) -> str:
        """Reformulates a follow-up question to standalone form.

        Args:
            question: Current user question.
            history: List of prior messages.

        Returns:
            str: Standalone search query.
        """
        if not history:
            return question

        # Deterministic resolution for MockChatModel
        if getattr(self.llm, "_llm_type", "") == "mock_chat_model":
            pronouns = {"it", "its", "they", "them", "this", "these", "that", "those", "their"}
            words = set(question.lower().split())
            if pronouns.intersection(words):
                last_user_msg = next((m.content for m in reversed(history) if isinstance(m, HumanMessage)), "")
                standalone = f"{question} (referring to: {last_user_msg})"
                logger.info(f"Mock condensed query: '{question}' -> '{standalone}'")
                return standalone
            return question

        try:
            start_t = time.time()
            standalone = self.rephrase_chain.invoke({
                "chat_history": history,
                "input": question
            }).strip()
            elapsed = time.time() - start_t
            logger.info(f"Condensed question in {elapsed:.3f}s: '{question}' -> '{standalone}'")
            return standalone
        except Exception as e:
            logger.warning(f"Question condensation failed ({e}). Using raw query.", exc_info=True)
            return question

    def ask(self, question: str, chat_history: Optional[List[Any]] = None) -> RagResult:
        """Executes full RAG query lifecycle and returns structured RagResult.

        Args:
            question: The user input query.
            chat_history: Optional conversation history. If None, uses internal history.

        Returns:
            RagResult: Structured response containing answer, sources, and telemetry.
        """
        start_time = time.time()

        # Step 1: Input Validation
        cleaned_question = question.strip() if question else ""
        if not cleaned_question:
            return RagResult(
                answer="Question cannot be empty. Please ask a valid question.",
                sources=[],
                standalone_question="",
                latency_ms=0.0
            )

        # Merge supplied history with internal history
        active_history = (
            self._convert_history(chat_history)
            if chat_history is not None
            else self.internal_history[-self.max_history_turns * 2:]
        )

        # Step 2: Condense question
        standalone_q = self._condense_question(cleaned_question, active_history)

        # Step 3: Retrieval
        try:
            retrieval_start = time.time()
            retrieved_docs: List[Document] = self.retriever.invoke(standalone_q)
            retrieval_ms = (time.time() - retrieval_start) * 1000
            logger.info(
                f"Retrieved {len(retrieved_docs)} chunks in {retrieval_ms:.1f}ms for: '{standalone_q}'"
            )
        except Exception as e:
            logger.error(f"Retrieval failure: {e}", exc_info=True)
            latency_ms = (time.time() - start_time) * 1000
            return RagResult(
                answer="An error occurred while retrieving relevant documents from the index.",
                sources=[],
                standalone_question=standalone_q,
                latency_ms=latency_ms
            )

        # Step 4: Format context and deduplicate sources
        context_str = format_context_for_prompt(retrieved_docs)
        sources = format_and_deduplicate_sources(retrieved_docs)

        # Step 5: LLM Generation
        try:
            gen_start = time.time()
            answer_text = self.qa_chain.invoke({
                "context": context_str,
                "chat_history": active_history,
                "input": cleaned_question
            }).strip()
            gen_ms = (time.time() - gen_start) * 1000
            logger.info(f"LLM generation finished in {gen_ms:.1f}ms.")
        except Exception as e:
            logger.error(f"LLM generation error: {e}", exc_info=True)
            answer_text = f"Error generating answer: {str(e)}"

        # Clear sources if the model explicitly declares lack of knowledge
        if "i don't know based on the provided documents" in answer_text.lower():
            sources = []

        # Update internal history
        self.internal_history.append(HumanMessage(content=cleaned_question))
        self.internal_history.append(AIMessage(content=answer_text))

        total_latency_ms = (time.time() - start_time) * 1000

        return RagResult(
            answer=answer_text,
            sources=sources,
            standalone_question=standalone_q,
            latency_ms=total_latency_ms
        )

def build_rag_chain(
    settings: Optional[AppConfig] = None,
    vector_store: Optional[FAISS] = None
) -> RagService:
    """Factory creating an initialized RagService instance.

    Args:
        settings: Application settings. Defaults to config.
        vector_store: Optional pre-loaded FAISS vector store.

    Returns:
        RagService: Configured RAG service.
    """
    return RagService(settings=settings, vector_store=vector_store)
