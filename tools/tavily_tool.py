from langchain.tools import tool
from tavily import TavilyClient
import os

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def tavily_search_and_extract(query: str) -> list:
    """
    Searches for financial articles and extracts raw content using Tavily.
    Returns a list of {url, raw_content} dicts.
    """
    response = tavily_client.search(query=query, max_results=5)
    urls = [r["url"] for r in response.get("results", [])]

    extracted = []
    for url in urls:
        data = tavily_client.extract(urls=url, include_images=False).get("results", [])
        if data:
            extracted.append({
                "url": url,
                "raw_content": data[0].get("raw_content", "")
            })
    return extracted
