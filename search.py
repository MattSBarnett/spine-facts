import os
import httpx
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


async def web_search(query: str, num_results: int = 3) -> list[dict]:
    """
    Search the web using SearXNG and return raw results.
    """
    logger.info(f"Searching web for: '{query}'")

    params = {
        "q": query,
        "format": "json",
        "language": "en",
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(os.getenv("SEARXNG_URL"), params=params)
        response.raise_for_status()
        data = response.json()

    results = data.get("results", [])[:num_results]
    logger.info(f"Got {len(results)} results from SearXNG")

    for i, r in enumerate(results):
        logger.info(f"  Result {i+1}: {r.get('title')} - {r.get('url')}")

    return results


def format_search_results(results: list[dict]) -> str:
    """
    Format raw SearXNG results into a string for LLM context injection.
    """
    if not results:
        return ""

    parts = []
    for result in results:
        part = f"""Title: {result.get('title', 'No title')}
URL: {result.get('url', '')}
Summary: {result.get('content', 'No content available')}"""
        parts.append(part)

    formatted = "\n\n---\n\n".join(parts)
    logger.info(f"Formatted search context (first 500 chars):\n{formatted[:500]}...")

    return formatted


async def search_and_format(query: str, num_results: int = 3) -> str:
    """
    Convenience function - search and return formatted context in one call.
    """
    results = await web_search(query, num_results)
    return format_search_results(results)
