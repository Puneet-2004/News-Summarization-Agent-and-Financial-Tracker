from tavily import TavilyClient
import time
import json
import re

# Replace this with your actual Tavily API key
TAVILY_API_KEY = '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'

client = TavilyClient(api_key=TAVILY_API_KEY)

def is_article(url: str) -> bool:
    # Very basic filter for article-like URLs with a date pattern
    return bool(re.search(r'/\d{4}/\d{2}/\d{2}/', url))

# TEMP: disable filtering
def get_latest_financial_urls(query: str = "latest financial news", num_results: int = 5) -> list:
    response = client.search(query=query, search_depth="advanced", include_answer=True, max_results=num_results)
    return [r['url'] for r in response.get("results", [])]


def extract_full_article(url: str) -> dict:
    try:
        print(f"[INFO] Extracting → {url}")
        response = client.extract(urls=url, include_images=True, include_html=False)
        results = response.get("results", [])

        if not results:
            print(f"[WARN] Tavily returned no data for: {url}")
            return None

        result = results[0]
        return {
            "url": url,
            "raw_content": result.get("raw_content", "No raw content available."),
            "images": result.get("images", []),
        }

    except Exception as e:
        print(f"[ERROR] Failed to extract {url}: {e}")
        return None

def extract_financial_news_articles():
    urls = get_latest_financial_urls()
    print(f"[INFO] Found {len(urls)} article-like URLs")

    extracted_articles = []
    for url in urls:
        data = extract_full_article(url)
        if data:
            extracted_articles.append(data)
        time.sleep(1)  # polite delay to avoid throttling

    return extracted_articles

def save_articles_to_json(articles: list, file_path="financial_articles.json"):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"[SUCCESS] Saved {len(articles)} articles to {file_path}")

if __name__ == "__main__":
    articles = extract_financial_news_articles()
    save_articles_to_json(articles)
