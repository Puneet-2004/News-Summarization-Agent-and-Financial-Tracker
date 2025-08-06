from tools.tavily_tool import tavily_search_and_extract
from tools.gemini_tool import gemini_summarize_article
from langchain.schema.runnable import RunnableSequence

# Chain logic
def summarize_news_articles(query: str):
    # Search + extract
    articles = tavily_search_and_extract.invoke(query)
    
    summaries = []
    for art in articles:
        summary = gemini_summarize_article.invoke(art["raw_content"])
        summaries.append({
            "url": art["url"],
            "title": summary.get("title"),
            "description": summary.get("description")
        })
    return summaries
