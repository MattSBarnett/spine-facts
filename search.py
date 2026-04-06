import logging
from tavily import TavilyClient
from config import TAVILY_API_KEY

logger = logging.getLogger(__name__)

client = TavilyClient(api_key=TAVILY_API_KEY)


async def search_and_format(
    query: str,
    num_results: int = 3,
    include_domains: list[str] = None,
) -> tuple[str, list[dict]]:
    logger.info(f"Searching web for: '{query}'")

    search_params = {
        "query": query,
        "max_results": num_results,
        "search_depth": "advanced",
    }

    if include_domains:
        search_params["include_domains"] = include_domains

    response = client.search(**search_params)

    results = response.get("results", [])
    logger.info(f"Got {len(results)} results from Tavily")

    parts = []
    for result in results:
        url = result.get("url", "")
        title = result.get("title", "No title")
        content = result.get("content", "No content available")

        logger.info(f"  Result: {title} - {url}")

        parts.append(f"Title: {title}\n" f"URL: {url}\n" f"Content: {content}")

    formatted = "\n\n---\n\n".join(parts)
    logger.info(f"Formatted search context (first 500 chars):\n{formatted[:500]}...")

    return formatted, results
