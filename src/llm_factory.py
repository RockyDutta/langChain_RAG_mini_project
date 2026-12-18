"""
LLM Factory module.
Instantiates MockChatModel (default), ChatOpenAI, or ChatOllama based on configuration.
"""

import re
from typing import Any, Dict, List, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.config import config
from src.logger import logger

class MockChatModel(BaseChatModel):
    """Deterministic fake LLM working with zero API keys.

    Extracts highest-overlap sentences from prompt context, inserts inline
    citations like [1], [2], and prefixes output with '[MOCK LLM]'.
    If context is empty or uninformative, returns:
    'I don't know based on the provided documents.'
    """
    model_name: str = "mock-extractive-model"
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "mock_chat_model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Executes deterministic extractive generation from prompt messages.

        Args:
            messages: List of prompt messages.
            stop: Optional stop sequences.
            run_manager: Optional LangChain callback run manager.

        Returns:
            ChatResult: Generated chat response with AIMessage.
        """
        full_text = ""
        user_query = ""

        for m in messages:
            content = str(m.content)
            full_text += f"\n{content}"
            if isinstance(m, HumanMessage):
                user_query = content

        answer = self._extract_grounded_answer(user_query, full_text)
        generation = ChatGeneration(message=AIMessage(content=answer))
        return ChatResult(generations=[generation])

    def _extract_grounded_answer(self, query: str, full_prompt: str) -> str:
        """Extracts relevant sentences from the context chunks with [1], [2] citations.

        Args:
            query: User's input question.
            full_prompt: Complete prompt text including system context.

        Returns:
            str: Synthesized extractive answer with [MOCK LLM] tag or fallback string.
        """
        cleaned_query = re.sub(
            r"^(?:Question|Human|Standalone Question):\s*", "", query.strip(), flags=re.IGNORECASE
        )
        stop_words = {
            "what", "is", "the", "how", "does", "and", "in", "of", "to", "a",
            "an", "for", "are", "why", "which", "can", "do", "explain", "about",
            "tell", "me", "between", "difference", "with", "from", "by", "on",
            "it", "its", "their", "them", "that", "this", "these", "those",
            "who", "won"
        }
        query_words = set(re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", cleaned_query.lower())) - stop_words

        # Extract Context block from prompt
        context_match = re.search(r"Context:\s*\n(.*)", full_prompt, re.DOTALL | re.IGNORECASE)
        context_body = context_match.group(1).strip() if context_match else full_prompt

        if not context_body.strip() or context_body == "No relevant context found.":
            return "[MOCK LLM] I don't know based on the provided documents."

        # Split into numbered chunk sections (e.g. [1], [2], ...)
        chunk_blocks = re.split(r"(?=\[\d+\])", context_body)
        scored_candidates = []

        for block in chunk_blocks:
            if not block.strip():
                continue

            citation_match = re.match(r"^\[(\d+)\]", block.strip())
            citation_tag = f"[{citation_match.group(1)}]" if citation_match else "[1]"

            body = re.sub(r"^\[\d+\][^\n]*\n", "", block.strip())
            sentences = re.split(r"(?<=[.!?])\s+|\n+", body)

            for s in sentences:
                s_clean = s.strip()
                if (
                    len(s_clean) < 30
                    or s_clean.startswith("#")
                    or s_clean.startswith("Source URL")
                    or s_clean.lower() == cleaned_query.lower()
                    or (cleaned_query.lower() in s_clean.lower() and len(s_clean) < len(cleaned_query) + 15)
                ):
                    continue

                words = set(re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", s_clean.lower()))
                overlap = query_words.intersection(words)
                if overlap:
                    # For queries with 3 or more keywords, require at least 2 matching words
                    # to prevent out-of-domain false positives (e.g. coincidental number matches)
                    if len(query_words) >= 3 and len(overlap) < 2:
                        continue
                    score = len(overlap)
                    for q in query_words:
                        if q in s_clean.lower():
                            score += 1
                    scored_candidates.append((score, s_clean, citation_tag))

        if not scored_candidates:
            return "[MOCK LLM] I don't know based on the provided documents."

        # Rank candidates deterministically by score descending, then by length
        scored_candidates.sort(key=lambda x: (x[0], len(x[1])), reverse=True)

        selected_sentences = []
        seen = set()
        for score, sent, tag in scored_candidates:
            key = sent[:45].lower()
            if key not in seen:
                seen.add(key)
                selected_sentences.append(f"{sent} {tag}")
                if len(selected_sentences) >= 2:
                    break

        if not selected_sentences:
            return "[MOCK LLM] I don't know based on the provided documents."

        return f"[MOCK LLM] {' '.join(selected_sentences)}"

def get_llm(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None
) -> BaseChatModel:
    """Instantiates a LangChain chat model based on provider configuration.

    Args:
        provider: Provider name ('mock', 'openai', or 'ollama'). Defaults to config.llm_provider.
        api_key: Optional OpenAI API key override. Defaults to config.openai_api_key.
        temperature: Sampling temperature. Defaults to config.temperature.

    Returns:
        BaseChatModel: Initialized LangChain BaseChatModel instance.

    Raises:
        ValueError: If OpenAI is requested but OPENAI_API_KEY is not set.
    """
    prov = (provider or config.llm_provider).lower()
    temp = temperature if temperature is not None else config.temperature
    effective_openai_key = api_key or config.openai_api_key

    # 1. Mock LLM (Default)
    if prov in {"mock", "fake", "local"}:
        logger.info("Initializing MockChatModel (deterministic zero-config extractive model)...")
        return MockChatModel(temperature=temp)

    # 2. OpenAI Chat Model
    if prov == "openai":
        if not effective_openai_key:
            error_msg = (
                "OpenAI API key missing. Please set OPENAI_API_KEY in your .env "
                "or switch to LLM_PROVIDER=mock."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        try:
            from langchain_openai import ChatOpenAI
            logger.info(f"Initializing ChatOpenAI ({config.openai_model}, temp={temp})...")
            return ChatOpenAI(
                model=config.openai_model,
                temperature=temp,
                openai_api_key=effective_openai_key
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChatOpenAI: {e}", exc_info=True)
            raise

    # 3. Ollama Chat Model
    if prov == "ollama":
        try:
            from langchain_ollama import ChatOllama
            logger.info(f"Initializing ChatOllama ({config.ollama_model}, temp={temp})...")
            return ChatOllama(
                model=config.ollama_model,
                temperature=temp
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChatOllama: {e}", exc_info=True)
            raise

    logger.warning(f"Unknown LLM provider '{prov}'. Defaulting to MockChatModel.")
    return MockChatModel(temperature=temp)

# Backward-compatible alias
GroundedExtractiveLLM = MockChatModel
