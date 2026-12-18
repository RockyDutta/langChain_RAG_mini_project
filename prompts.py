"""
Prompt templates module for the RAG pipeline.
Defines system prompts for history-aware query condensation and strict context grounding.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

REPHRASE_SYSTEM_PROMPT: str = (
    "Given a chat history and the latest user question which might reference context in the chat history, "
    "formulate a standalone question which can be understood without the chat history. "
    "Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
)

QA_SYSTEM_PROMPT: str = (
    "You are an assistant for question-answering tasks.\n"
    "Answer the question rely strictly and ONLY on the provided Context below.\n"
    "If the context does not contain the answer, say \"I don't know based on the provided documents.\".\n"
    "Cite sources inline like [1], [2] mapping to the retrieved chunks.\n\n"
    "Context:\n{context}"
)

def get_rephrase_prompt() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for question condensation."""
    return ChatPromptTemplate.from_messages([
        ("system", REPHRASE_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

def get_qa_prompt() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for grounded answer generation."""
    return ChatPromptTemplate.from_messages([
        ("system", QA_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])
