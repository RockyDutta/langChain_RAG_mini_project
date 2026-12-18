"""
Command-line interface for the LangChain RAG prototype.
Provides an interactive multi-turn REPL, single-query mode,
and session control commands (/reset, /sources on|off, /quit).
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import config
from src.logger import logger
from src.rag.chain import build_rag_chain

BANNER = """
===========================================================================
LangChain RAG Knowledge Base CLI
  Provider   : {provider}
  Embeddings : {embedding}
  Commands   : /reset (clear history) | /sources on|off | /quit
===========================================================================
"""

def print_sources(sources: list) -> None:
    """Prints retrieved sources in the format: [n] title - url (chunk id).

    Args:
        sources: List of source citation dictionaries.
    """
    if not sources:
        print("\nSources: None cited.\n")
        return

    print("\nSources:")
    for s in sources:
        title = s.get("title", "Document")
        url = s.get("url", "N/A")
        chunk_id = s.get("chunk_id", "chunk")
        snippet = s.get("snippet", "")
        print(f"  [{s.get('id', 1)}] {title} - {url} ({chunk_id})")
        if snippet:
            print(f"      \"{snippet}\"")
    print()

def main() -> None:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="CLI interface for knowledge base question answering"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Execute single query and exit."
    )
    parser.add_argument(
        "--provider", "-p",
        type=str,
        default=config.llm_provider,
        choices=["mock", "openai", "ollama"],
        help=f"LLM Provider (default: {config.llm_provider})"
    )
    args = parser.parse_args()

    if args.provider:
        config.llm_provider = args.provider

    try:
        service = build_rag_chain(settings=config)
    except Exception as e:
        logger.error(f"Failed to initialize RAG service: {e}", exc_info=True)
        print(f"\nError initializing RAG service: {e}")
        return

    print(BANNER.format(
        provider=config.llm_provider,
        embedding=config.embedding_model
    ))

    # Single-query execution
    if args.query:
        print(f"Question: {args.query}\n")
        res = service.ask(args.query)
        print(res.answer)
        print_sources(res.sources)
        return

    # Interactive session loop
    show_sources = True

    while True:
        try:
            user_input = input("Question > ").strip()
            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in {"/quit", "exit", "quit", ":q"}:
                print("\nSession ended.\n")
                break

            if cmd in {"/reset", "reset"}:
                service.clear_history()
                print("Conversation history reset.\n")
                continue

            if cmd.startswith("/sources"):
                parts = cmd.split()
                if len(parts) > 1:
                    state = parts[1].strip()
                    if state == "on":
                        show_sources = True
                        print("Source citations display enabled.\n")
                    elif state == "off":
                        show_sources = False
                        print("Source citations display disabled.\n")
                    else:
                        print("Usage: /sources on | /sources off\n")
                else:
                    show_sources = not show_sources
                    status_str = "enabled" if show_sources else "disabled"
                    print(f"Source citations display {status_str}.\n")
                continue

            res = service.ask(user_input)
            print(f"\n{res.answer}")

            if show_sources:
                print_sources(res.sources)
            else:
                print()

        except (KeyboardInterrupt, EOFError):
            print("\n\nSession terminated.\n")
            break
        except Exception as e:
            logger.error(f"Error processing question: {e}", exc_info=True)
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()
