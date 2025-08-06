from tavily_news_extractor import extract_financial_news_articles
from google import genai
from google.genai.types import GenerateContentConfig, ThinkingConfig
import json
import os

# Initialize Gemini client
gemini_key = "AIzaSyA_RvQA3OyvwyW7UFTSHts9QR2YKgAkZJo"
client = genai.Client(api_key=gemini_key)

import re

def summarize_article(article_text: str, model="gemini-2.5-flash") -> dict:
    prompt = f"""
You are an AI assistant summarizing financial news.
Given the article content, return a JSON object with the following keys:

- "title": a short, attention-grabbing title for the article (max 12 words)
- "description": a concise summary of the article in 1 sentence (max 25 words)

Respond only with the JSON object, like:
{{
  "title": "...",
  "description": "..."
}}

Article:
{article_text}
"""
    response = client.models.generate_content(
        model=model,
        contents=[{"parts": [{"text": prompt}]}],
        config=GenerateContentConfig(
            thinking_config=ThinkingConfig(thinking_budget=256)
        )
    )

    raw_output = response.text.strip()

    # 🔥 Strip ```json or ``` and any whitespace around
    cleaned = re.sub(r"^```json|```$", "", raw_output.strip(), flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        print("[ERROR] Could not parse cleaned Gemini response. Fallback to raw.")
        parsed = {
            "title": "Untitled",
            "description": raw_output
        }

    return parsed


def summarize_all_articles():
    articles = extract_financial_news_articles()
    summaries = []

    for art in articles:
        raw = art.get("raw_content", "")
        if not raw:
            continue

        parsed_summary = summarize_article(raw)

        summaries.append({
            "title": parsed_summary.get("title", "Untitled"),
            "description": parsed_summary.get("description", "No summary available."),
            "url": art.get("url", "")
        })

    return summaries

if __name__ == "__main__":
    result = summarize_all_articles()
    print(json.dumps(result, indent=2, ensure_ascii=False))
