from langchain.tools import tool
from google import genai
import json
import re
import os

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

@tool
def gemini_summarize_article(article_text: str) -> dict:
    """
    Summarizes a financial article into a short title and description.
    Returns a dict with keys: title, description
    """
    prompt = f"""
Return a JSON object with:
- title: short (max 12 words)
- description: summary (1 sentence, max 25 words)

Article:
{article_text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[{"parts": [{"text": prompt}]}]
    )

    raw = response.text.strip()
    cleaned = re.sub(r"^```json|```$", "", raw, flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {"title": "Untitled", "description": raw}

    return parsed
