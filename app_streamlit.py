"""
Streamlit Web Interface for the RAG Knowledge Base.
Provides an interactive chat interface, session history management,
retrieval source inspectability, and provider configuration controls.
"""

import sys
from pathlib import Path
import streamlit as st

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import config, AppConfig
from src.logger import logger
from src.rag.chain import build_rag_chain, RagService
from src.rag.ingest import run_ingest
from src.document_loader import load_documents

st.set_page_config(
    page_title="Knowledge Base QA - LangChain RAG",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Build index automatically on initial run if not present
index_faiss = config.vectorstore_dir / "index.faiss"
index_pkl = config.vectorstore_dir / "index.pkl"
if not (index_faiss.exists() and index_pkl.exists()):
    with st.spinner("Index not found. Generating FAISS index from data/raw..."):
        run_ingest(rebuild=False)

@st.cache_resource(show_spinner=False)
def get_cached_rag_service(provider: str, top_k: int, api_key: str) -> RagService:
    """Initializes and caches the RagService instance."""
    runtime_settings = AppConfig()
    runtime_settings.llm_provider = provider
    runtime_settings.top_k = top_k
    runtime_settings.openai_api_key = api_key or config.openai_api_key
    return build_rag_chain(settings=runtime_settings)

# Sidebar configuration
with st.sidebar:
    st.title("Configuration")

    provider_label = st.selectbox(
        "LLM Provider",
        options=["mock (Local extractive model, no API keys)", "openai", "ollama"],
        index=0,
        help="Mock runs fully local without network requests or API costs."
    )
    provider = "mock"
    if "openai" in provider_label:
        provider = "openai"
    elif "ollama" in provider_label:
        provider = "ollama"

    api_key_input = ""
    if provider == "openai":
        api_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            value=config.openai_api_key,
            placeholder="sk-...",
            help="Set your OpenAI API key or define it in .env"
        )
        if not api_key_input:
            st.warning("Provide an OpenAI API key or select the mock provider.")

    top_k_input = st.slider("Retrieved Chunks (k)", min_value=1, max_value=8, value=config.top_k)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.cache_resource.clear()
            st.rerun()

    with col2:
        if st.button("Rebuild Index", use_container_width=True):
            with st.spinner("Rebuilding FAISS index from data/raw..."):
                run_ingest(rebuild=True)
                st.cache_resource.clear()
                st.success("Vector index successfully rebuilt.")

    st.markdown("---")
    st.subheader("Indexed Articles (CC BY-SA 4.0)")
    docs = load_documents(config.data_raw_dir)
    st.caption(f"Knowledge Base: {len(docs)} documents")
    with st.expander("View Article Inventory"):
        for d in docs:
            meta = d.metadata or {}
            st.markdown(f"- **[{meta.get('title')}]({meta.get('url')})**  \n  `{meta.get('file_name')}` ({len(d.page_content):,} chars)")

# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main UI
st.title("Artificial Intelligence Knowledge Base QA")
st.markdown(
    "Question answering interface powered by **LangChain (LCEL)**, **FAISS**, and open Wikipedia documentation."
)

example_queries = [
    "What is a transformer in deep learning and how does it work?",
    "What is the difference between supervised and unsupervised learning?",
    "Explain overfitting in machine learning and how to prevent it.",
    "What is a vector database and how is it used in generative AI?"
]

cols = st.columns(len(example_queries))
preset_prompt = None
for i, q in enumerate(example_queries):
    with cols[i]:
        if st.button(q, key=f"ex_{i}", use_container_width=True):
            preset_prompt = q

# Initialize RAG backend
rag_service = None
try:
    with st.spinner("Loading RAG backend..."):
        rag_service = get_cached_rag_service(provider, top_k_input, api_key_input)
except ValueError as ve:
    st.error(f"Configuration Error: {ve}")
except Exception as e:
    st.error(f"Initialization Error: {e}")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander(f"Sources ({len(msg['sources'])} documents)"):
                for s in msg["sources"]:
                    st.markdown(f"""
                    **[{s['id']}] [{s['title']}]({s['url']})**  
                    *File: `{s['file']}` | Chunk IDs: `{s['chunk_id']}`*  
                    > {s['snippet']}
                    """)
        if "latency" in msg:
            st.caption(f"Latency: {msg['latency']:.1f} ms | Provider: {provider}")

# Input prompt handling
user_query = st.chat_input("Ask a question about machine learning, transformers, or neural networks...")
if preset_prompt:
    user_query = preset_prompt

if user_query and rag_service:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages and formulating answer..."):
            result = rag_service.ask(user_query)

            st.markdown(result.answer)

            if result.sources:
                with st.expander(f"Sources ({len(result.sources)} documents)"):
                    for s in result.sources:
                        st.markdown(f"""
                        **[{s['id']}] [{s['title']}]({s['url']})**  
                        *File: `{s['file']}` | Chunk IDs: `{s['chunk_id']}`*  
                        > {s['snippet']}
                        """)

            st.caption(f"Latency: {result.latency_ms:.1f} ms | Provider: {provider}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "latency": result.latency_ms
            })
