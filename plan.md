# AI-Powered Financial News Summarizer & Crypto Trading Agent

> **Objective:** Build a Python backend using LangChain that:
>
> 1. Summarizes financial news via Tavily API.
> 2. Fetches and displays real-time & historical crypto prices via CoinGecko.
> 3. Simulates AI-driven crypto trades (dummy) over six months using a price-based strategy.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites & Setup](#prerequisites--setup)
3. [Project Structure](#project-structure)
4. [Configuration & Secrets](#configuration--secrets)
5. [Tool Wrappers (LangChain Integration)](#tool-wrappers-langchain-integration)

   * Tavily Tool
   * CoinGecko Tool
   * Trade Simulator Tool
6. [Agent Design](#agent-design)

   * MultiToolAgent Setup
   * Prompt Engineering
7. [Trading Strategy Module](#trading-strategy-module)
8. [Data Models & Schemas](#data-models--schemas)
9. [Scheduler & Background Tasks](#scheduler--background-tasks)
10. [API Endpoints](#api-endpoints)
11. [Persistence & Logging](#persistence--logging)
12. [Testing & Backtesting](#testing--backtesting)
13. [Deployment Considerations](#deployment-considerations)
14. [Next Steps & Milestones](#next-steps--milestones)

---

## Architecture Overview

```text
+-----------+      +----------------+      +-------------+
|  Client   | <--> |  Python FastAPI | <--> | LangChain   |
+-----------+      +----------------+      +------+------+
                                                  |
                           +----------------------+----------------+
                           |        Tools & Services             |
                           +----------------+---------------------+
                                            |
              +-----------------+-----------+-----------+----------------+
              |                 |                       |                |
       Tavily API      CoinGecko API         Trade Simulator   Scheduler/Cron

```

* **Client**: Any frontend or CLI (e.g., React/Streamlit) consuming JSON.
* **FastAPI**: Exposes REST endpoints for `/news`, `/prices`, `/trades`, `/summary`.
* **LangChain**: Hosts multi-tool agent that orchestrates calls.
* **Tools**: Wrappers around 3rd‑party APIs and internal simulator.
* **Scheduler**: Celery or APScheduler jobs to fetch & process data.

---

## Prerequisites & Setup

1. **Python & Virtualenv**

   * Install Python 3.10+.
   * Create venv: `python -m venv .venv && source .venv/bin/activate`

2. **Dependencies**

   ```bash
   pip install fastapi uvicorn langchain pydantic httpx coin_gecko_api tavily-client
   pip install apscheduler sqlalchemy
   ```

3. **Directory Initialization**

   ```bash
   mkdir ai-trading-agent && cd ai-trading-agent
   touch app.py requirements.txt
   ```

4. **Version Control**

   * Initialize Git: `git init`
   * Add `.gitignore` (venv, data files, secrets)

---

## Project Structure

```bash
ai-trading-agent/
├── agents/
│   └── trading_agent.py           # LangChain multi-tool agent
├── tools/
│   ├── coingecko_tool.py         # Wrapper for CoinGecko API
│   ├── tavily_tool.py            # Wrapper for Tavily news summarization
│   └── simulator_tool.py         # Trade simulator as a LangChain Tool
├── strategies/
│   └── price_based.py            # Price-based buy/sell logic
├── services/
│   └── summarizer.py             # High-level summarization service
├── tasks/
│   └── scheduler.py              # APScheduler jobs
├── api/
│   ├── routes.py                 # FastAPI route definitions
│   └── models.py                 # Pydantic schemas (requests & responses)
├── data/
│   ├── trades_log.json           # Simulated trade history
│   └── price_cache.db            # Optional SQLite cache
├── config/
│   └── settings.py               # Pydantic-based config loader
├── app.py                        # FastAPI app starter
└── requirements.txt
```

---

## Configuration & Secrets

* Use **Pydantic’s BaseSettings** (`config/settings.py`) to load:

  * `TAVILY_API_KEY`
  * `COINGECKO_API_KEY` (if needed)
  * `DATABASE_URL` (if using SQLAlchemy)

```python
# config/settings.py
from pydantic import BaseSettings

class Settings(BaseSettings):
    tavily_api_key: str
    coin_gecko_url: str = "https://api.coingecko.com/api/v3"
    simulation_start: str = "2025-02-01"
    simulation_end: str = "2025-08-01"

    class Config:
        env_file = ".env"

settings = Settings()
```

---

## Tool Wrappers (LangChain Integration)

### 1. Tavily Tool

* **Location:** `tools/tavily_tool.py`
* **Responsibilities:**

  * Query news articles
  * Summarize top N articles

```python
from langchain.tools import BaseTool
import tavily_client

class TavilyTool(BaseTool):
    name = "tavily_news"
    description = "Fetch and summarize financial news"

    def _run(self, query: str, num_results: int = 5) -> str:
        client = tavily_client.Client(api_key=settings.tavily_api_key)
        articles = client.search(query, limit=num_results)
        return "\n".join([art.summary for art in articles])
```

### 2. CoinGecko Tool

* **Location:** `tools/coingecko_tool.py`
* **Responsibilities:**

  * Fetch current prices
  * Fetch historical price data

```python
from langchain.tools import BaseTool
import httpx

class CoinGeckoTool(BaseTool):
    name = "coingecko"
    description = "Get real-time and historical crypto prices"

    def _run(self, ids: list[str], vs_currency: str = "usd") -> dict:
        url = f"{settings.coin_gecko_url}/simple/price"
        params = {"ids": ",".join(ids), "vs_currencies": vs_currency}
        return httpx.get(url, params=params).json()

    def get_history(self, id: str, days: int = 180):
        url = f"{settings.coin_gecko_url}/coins/{id}/market_chart"
        return httpx.get(url, params={"vs_currency": "usd", "days": days}).json()
```

### 3. Trade Simulator Tool

* **Location:** `tools/simulator_tool.py`
* **Responsibilities:**

  * Simulate trades over a time window
  * Record buy/sell events + PnL

```python
from langchain.tools import BaseTool
from strategies.price_based import PriceBasedStrategy
import json

class SimulatorTool(BaseTool):
    name = "trade_simulator"
    description = "Simulate trades using historical price data"

    def _run(self, symbol: str, start: str, end: str) -> str:
        strategy = PriceBasedStrategy(symbol, start, end)
        trades = strategy.backtest()
        # Persist to JSON
        with open("data/trades_log.json", "w") as f:
            json.dump(trades, f)
        return f"Simulated {len(trades)} trades for {symbol}"  
```

---

## Agent Design

### MultiToolAgent Setup

```python
# agents/trading_agent.py
from langchain.agents import initialize_agent, AgentType
from tools.tavily_tool import TavilyTool
from tools.coingecko_tool import CoinGeckoTool
from tools.simulator_tool import SimulatorTool

tools = [TavilyTool(), CoinGeckoTool(), SimulatorTool()]

agent = initialize_agent(
    tools,
    llm=OpenAI(temperature=0),
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
)
```

### Prompt Engineering

* Craft prompts to invoke specific tools
* Example:

  ```text
  "Fetch latest financial headlines and summarize them using tavily_news."
  ```

---

## Trading Strategy Module

* **File:** `strategies/price_based.py`
* **Logic:**

  1. Fetch historical prices from CoinGecko.
  2. If price drops ≥ 5% from last buy, buy.
  3. If price rises ≥ 5% from last buy, sell.
  4. Track PnL per trade.

```python
import httpx
typing

class PriceBasedStrategy:
    def __init__(self, symbol: str, start: str, end: str):
        self.symbol, self.start, self.end = symbol, start, end
        self.history = CoinGeckoTool().get_history(symbol, days=180)["prices"]

    def backtest(self) -> list[dict]:
        trades = []
        last_buy_price = None
        for ts, price in self.history:
            if last_buy_price is None or price <= last_buy_price * 0.95:
                trades.append({"action": "buy", "price": price, "timestamp": ts})
                last_buy_price = price
            elif price >= last_buy_price * 1.05:
                trades.append({"action": "sell", "price": price, "timestamp": ts})
                last_buy_price = None
        return trades
```

---

## Data Models & Schemas

* **File:** `api/models.py`

```python
from pydantic import BaseModel
from typing import List, Dict

class NewsSummary(BaseModel):
    article: str
    summary: str

class PriceResponse(BaseModel):
    symbol: str
    price_usd: float

class TradeRecord(BaseModel):
    action: str  # buy/sell
    symbol: str
    price: float
    timestamp: int
    pnl: float | None

class SummaryResponse(BaseModel):
    news: List[NewsSummary]
    prices: List[PriceResponse]
    trades: List[TradeRecord]
```

---

## Scheduler & Background Tasks

* **File:** `tasks/scheduler.py`
* **Use APScheduler** to:

  * Fetch & cache news every hour.
  * Fetch real-time prices every 5 minutes.
  * Re-run trade simulation daily.

```python
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from tools.tavily_tool import TavilyTool
from tools.coingecko_tool import CoinGeckoTool
from tools.simulator_tool import SimulatorTool

sched = AsyncIOScheduler()

@sched.scheduled_job("interval", hours=1)
def fetch_news():
    TavilyTool().run("latest financial news")

@sched.scheduled_job("interval", minutes=5)
def fetch_prices():
    CoinGeckoTool().run(["bitcoin","ethereum"])

@sched.scheduled_job("cron", hour=0)
def simulate_trades():
    SimulatorTool().run("bitcoin", settings.simulation_start, settings.simulation_end)

sched.start()
```

---

## API Endpoints

* **File:** `api/routes.py`

```python
from fastapi import APIRouter
from api.models import SummaryResponse, NewsSummary, PriceResponse, TradeRecord
import json

router = APIRouter()

@router.get("/news", response_model=List[NewsSummary])
def get_news():
    summaries = TavilyTool().run("financial news", num_results=5).split("\n")
    return [NewsSummary(article=f, summary=s) for f, s in (x.split("::") for x in summaries)]

@router.get("/prices", response_model=List[PriceResponse])
def get_prices():
    data = CoinGeckoTool().run(["bitcoin","ethereum"])
    return [PriceResponse(symbol=k, price_usd=v["usd"]) for k, v in data.items()]

@router.get("/trades", response_model=List[TradeRecord])
def get_trades():
    with open("data/trades_log.json") as f:
        records = json.load(f)
    return [TradeRecord(**r) for r in records]

@router.get("/summary", response_model=SummaryResponse)
def get_summary():
    return SummaryResponse(
        news=get_news(),
        prices=get_prices(),
        trades=get_trades(),
    )
```

* **App startup:**

  ```python
  # app.py
  from fastapi import FastAPI
  from api.routes import router
  from tasks.scheduler import sched

  app = FastAPI()
  app.include_router(router)

  if __name__ == "__main__":
      import uvicorn
      uvicorn.run(app, host="0.0.0.0", port=8000)
  ```

---

## Persistence & Logging

* **Option 1:** JSON files (`data/*.json`) for simplicity.
* **Option 2:** SQLite via SQLAlchemy for structured querying.
* **Logging:** Use Python `logging` module to capture errors and request traces.

---

## Testing & Backtesting

1. **Unit Tests** (`pytest`):

   * Test each tool wrapper with mocked HTTP responses.
   * Validate strategy logic on synthetic price series.
2. **Integration Tests:**

   * Spin up FastAPI test client.
   * Hit `/news`, `/prices`, `/trades` and assert JSON schemas.
3. **Backtest Reports:**

   * Generate equity curve plots using Matplotlib (as separate script).

---

## Deployment Considerations

* **Dockerize** the service:

  * Multi-stage build: install deps, copy code, run `uvicorn`.
* **Environment**:

  * Use Kubernetes or AWS ECS for autoscaling.
  * Store secrets in AWS Secrets Manager or Kubernetes Secrets.
* **Monitoring**:

  * Integrate Prometheus + Grafana for metrics (API latency, job success).

---

## Next Steps & Milestones

1. ✅ Scaffold project & configure Pydantic settings
2. ✅ Implement tool wrappers & basic FastAPI routes
3. ✅ Build and test LangChain agent locally
4. ✅ Design and code trading strategy & simulator
5. ✅ Add scheduler jobs and data persistence

---
