# New Financial MAS: live multi-agent equity research

A rebuild of `financial_mas` (in `financial_mas.zip` in this repo) with **no Yahoo Finance dependency**.
Every number comes from **OpenAI's live web search** (Responses API, `web_search` tool), with its sources.

```
START → planner ─┬─► market ───────┐
                 ├─► fundamentals ─┤   only the agents the planner picks,
                 ├─► news ─────────┤   run in PARALLEL
                 └─► risk ─────────┘
                                   ▼
                               verifier → writer → END
```

| Node | LLM? | Web search? | What it does |
|---|---|---|---|
| **planner** | ✓ | ✓ | Works out the company, ticker, exchange, currency and benchmark from free text (any market: US, India, Japan…). It picks which specialists to run and gives each one a brief tailored to the user's question. If the request isn't about a stock, the run ends there. |
| **market** | ✓ | ✓ | Live quote, day and 52-week range, market cap, shares, volume, with a quote date |
| **fundamentals** | ✓ | ✓ | Valuation ratios, margins, growth, balance sheet, latest earnings |
| **news** | ✓ | ✓ | Last 30 days of news, sentiment, upcoming catalysts |
| **risk** | ✓ | ✓ | Beta, volatility, drawdown, analyst consensus and target, key risks |
| **verifier** | ✗ | ✗ | Deterministic cross-checks: quote freshness, price inside the 52-week range, market cap vs price × shares, P/E vs price / EPS, currency match, missing agents or sources. Gives a 0–100 data-quality score. |
| **writer** | ✓ | ✗ | Writes the brief from the verified data only. Code (not the LLM) caps the confidence by data quality and forces `INSUFFICIENT_DATA` when there's no live price. |

## What was fixed compared with the original

| Original problem | Now |
|---|---|
| Recommendation parsed by a regex that matched any "hold" in the text | Strict structured output: a `BUY/HOLD/SELL/INSUFFICIENT_DATA` enum |
| `'N/A'` formatted with `:,.0f` crashed the run | Missing values are `None` end to end; the UI shows "—" |
| Missing ratios became `0.0` ("P/E 0.00") | `None`, and the verifier reports what is missing |
| A failed agent left its slot empty, and the supervisor re-ran it until `GraphRecursionError` | A failed agent records an error and the run continues; `recursion_limit=12` |
| `errors` was never written | Every agent failure is recorded, streamed and lowers the confidence |
| A fixed sequence presented as a "supervisor" | The planner chooses agents from the request; the chosen ones run in parallel |
| S&P 500 beta and `$` for every stock | Benchmark and currency are resolved per stock |
| yfinance only, prone to rate limits and breakage | Live web search with cited sources for every agent |
| `.env` with an API key inside the repo zip; CORS `*`; no auth or rate limit | Bring-your-own key (never stored or logged); same-origin API; per-IP rate limit; CSP and security headers |
| Blocking `async` endpoints | Sync endpoint with a streamed generator (runs in a thread pool) |
| Unpinned dependencies, no tests | Pinned `requirements.txt`; 10 offline tests with a fake LLM |
| No disclaimer | Shown on every result and in exports |

## Run locally

```bash
cd new_financial_MAS
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                   # offline, no key needed
uvicorn api.index:app --reload           # open http://127.0.0.1:8000 and add your key in Settings
```

## Deploy (Vercel)

The folder is a self-contained Vercel project. The static UI is in `public/` and the Python function is `api/index.py`.

```bash
vercel deploy --prod
```

By default every user brings their own OpenAI key. To let the server pay instead, set
`ALLOW_SERVER_KEY=true` and `OPENAI_API_KEY` in the Vercel project, and protect the deployment.

## API

`POST /api/analyze` with header `X-OpenAI-Key: sk-…` and body
`{"query": "Is NVIDIA a buy?", "model": "gpt-5-mini", "search_context_size": "medium"}`.
It streams NDJSON events: `step`, `plan`, `agent`, `verification`, `report`, `done` or `error`.

> For education only. Not investment advice.
