"""
Data fetching script for 15 curated Wikipedia articles on AI/ML.
Uses wikipedia-api with MediaWiki REST API fallback and custom User-Agent.
"""

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
import wikipediaapi

# Add project root to sys.path
BASE_DIR: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import config
from src.logger import logger

# 15 Curated Wikipedia Topics on AI & Machine Learning
WIKIPEDIA_TOPICS: List[str] = [
    "Machine learning",
    "Deep learning",
    "Artificial neural network",
    "Natural language processing",
    "Transformer (deep learning architecture)",
    "Large language model",
    "Retrieval-augmented generation",
    "Reinforcement learning",
    "Supervised learning",
    "Unsupervised learning",
    "Computer vision",
    "Generative artificial intelligence",
    "Word embedding",
    "Vector database",
    "Overfitting"
]

USER_AGENT: str = "LangChainMiniProjectBot/1.0 (https://github.com/langchain-mini-project; educational-evaluation@example.com)"

def sanitize_filename(title: str) -> str:
    """Sanitizes article title to safe filename format.

    Args:
        title: Raw Wikipedia article title.

    Returns:
        str: Sanitized markdown filename.
    """
    clean = re.sub(r"[^\w\-_]", "_", title.lower())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return f"{clean}.md"

def fetch_with_wikipediaapi(wiki: wikipediaapi.Wikipedia, title: str) -> Optional[Dict[str, str]]:
    """Attempts to fetch page via wikipedia-api library.

    Args:
        wiki: Wikipedia API client instance.
        title: Page title string.

    Returns:
        Optional[Dict[str, str]]: Article dictionary or None if fetch fails.
    """
    try:
        page = wiki.page(title)
        if page.exists():
            return {
                "title": page.title,
                "url": page.fullurl,
                "text": page.text
            }
    except Exception as e:
        logger.warning(f"wikipedia-api failed for '{title}': {e}")
    return None

def fetch_with_mediawiki_rest(title: str) -> Optional[Dict[str, str]]:
    """Fallback fetch via MediaWiki REST API with proper User-Agent.

    Args:
        title: Page title string.

    Returns:
        Optional[Dict[str, str]]: Article dictionary or None if fetch fails.
    """
    try:
        encoded = requests.utils.quote(title.replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        headers = {"User-Agent": USER_AGENT}
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            extract = data.get("extract", "")
            full_url = data.get("content_urls", {}).get("desktop", {}).get(
                "page", f"https://en.wikipedia.org/wiki/{encoded}"
            )
            return {
                "title": data.get("title", title),
                "url": full_url,
                "text": extract
            }
    except Exception as e:
        logger.warning(f"MediaWiki REST fetch failed for '{title}': {e}")
    return None

def download_articles(output_dir: Optional[Path] = None) -> int:
    """Downloads the 15 Wikipedia articles and saves each as Markdown in data/raw/.

    Args:
        output_dir: Target output directory. Defaults to config.data_dir.

    Returns:
        int: Count of successfully saved articles.
    """
    target_dir = output_dir or config.data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading {len(WIKIPEDIA_TOPICS)} Wikipedia articles to {target_dir}...")

    wiki = wikipediaapi.Wikipedia(
        user_agent=USER_AGENT,
        language="en",
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )

    success_count = 0
    for idx, topic in enumerate(WIKIPEDIA_TOPICS, 1):
        filename = f"{idx:02d}_{sanitize_filename(topic)}"
        filepath = target_dir / filename

        logger.info(f"[{idx}/{len(WIKIPEDIA_TOPICS)}] Fetching '{topic}'...")
        article_data = fetch_with_wikipediaapi(wiki, topic)
        if not article_data or len(article_data.get("text", "").strip()) < 100:
            article_data = fetch_with_mediawiki_rest(topic)

        if article_data and article_data.get("text"):
            content = (
                f"# {article_data['title']}\n\n"
                f"**Source URL**: [{article_data['url']}]({article_data['url']})\n"
                f"**Attribution & License**: Wikipedia contributors, licensed under CC BY-SA 4.0\n\n"
                f"---\n\n"
                f"{article_data['text']}\n"
            )
            filepath.write_text(content, encoding="utf-8")
            success_count += 1
            logger.info(f"Saved: {filepath.name} ({len(content)} characters)")
        else:
            logger.error(f"Failed to fetch content for topic: '{topic}'")

        time.sleep(0.3)

    logger.info(f"Successfully downloaded {success_count}/{len(WIKIPEDIA_TOPICS)} articles.")
    return success_count

if __name__ == "__main__":
    download_articles()
