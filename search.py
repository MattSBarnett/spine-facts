import re
import httpx
import logging
from config import SEARXNG_URL, TRUSTED_SOURCES

logger = logging.getLogger(__name__)


async def web_search(query: str, num_results: int = 5) -> list[dict]:
    """
    Search the web using SearXNG and return raw results.
    Requests more results than needed to allow for trusted source filtering.
    """
    logger.info(f"Searching web for: '{query}'")

    params = {
        "q": query,
        "format": "json",
        "language": "en",
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(SEARXNG_URL, params=params)
        response.raise_for_status()
        data = response.json()

    results = data.get("results", [])
    logger.info(f"Got {len(results)} raw results from SearXNG")

    return results


def filter_trusted_sources(results: list[dict]) -> list[dict]:
    """
    Filter results to prefer trusted sources.
    Falls back to all results if no trusted sources found.
    """
    trusted = [
        r
        for r in results
        if any(domain in r.get("url", "") for domain in TRUSTED_SOURCES)
    ]

    if trusted:
        logger.info(f"Found {len(trusted)} results from trusted sources")
        return trusted

    logger.info("No trusted sources found - falling back to all results")
    return results


async def fetch_page_content(url: str) -> str:
    """
    Fetch the full text content of a page.
    Strips HTML tags and returns plain text up to 5000 characters.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            text = response.text

        # Remove script and style blocks
        text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)

        # Remove remaining HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text).strip()

        logger.info(f"Fetched {len(text)} chars from {url}")
        return text[:5000]

    except Exception as e:
        logger.info(f"Could not fetch page content from {url}: {str(e)}")
        return ""


def format_search_results(parts: list[str]) -> str:
    """
    Join formatted result parts into a single context string.
    """
    if not parts:
        return ""

    formatted = "\n\n---\n\n".join(parts)
    logger.info(f"Formatted search context (first 500 chars):\n{formatted[:500]}...")

    return formatted


async def search_and_format(query: str, num_results: int = 3) -> tuple[str, list[dict]]:
    """
    Search, filter for trusted sources, fetch full page content,
    and return formatted context.
    Returns a tuple of (formatted context string, raw results list).
    """
    results = await web_search(query)
    trusted_results = filter_trusted_sources(results)
    top_results = trusted_results[:num_results]

    parts = []
    for result in top_results:
        url = result.get("url", "")
        title = result.get("title", "No title")

        # Try to fetch full page content
        full_content = await fetch_page_content(url)

        # Fall back to snippet if fetch failed
        content = full_content if full_content else result.get(
            "content", "No content available"
        )

        parts.append(
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Content: {content}"
        )

    formatted = format_search_results(parts)
    return formatted, top_results