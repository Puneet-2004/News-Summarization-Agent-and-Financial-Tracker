from chains.summarize_chain import summarize_news_articles
import json

if __name__ == "__main__":
    result = summarize_news_articles("latest financial news")
    print(json.dumps(result, indent=2, ensure_ascii=False))
