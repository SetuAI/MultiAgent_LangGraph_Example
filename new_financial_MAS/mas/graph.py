"""The multi-agent pipeline.

    START → planner ─┬─► market ───────┐
                     ├─► fundamentals ─┤   (only the agents the planner picks,
                     ├─► news ─────────┤    run in parallel)
                     └─► risk ─────────┘
                                       ▼
                                   verifier → writer → END

* planner      LLM + web search. Resolves the company, ticker, exchange, currency and
               benchmark from free text (any market), and picks which specialists to run.
* specialists  LLM + live web search, each with a strict schema and its own sources.
* verifier     Plain Python, no LLM. Cross-checks the numbers (freshness, 52-week range,
               market cap vs price x shares, P/E vs price / EPS) and scores data quality.
* writer       LLM without tools. Writes the brief only from the verified data; code then
               caps the confidence by the data quality score.

The OpenAI client travels in `config["configurable"]["llm"]`, never in the state,
so the user's API key is never stored in graph state or streamed to the browser.
"""
from __future__ import annotations

import json
import operator
from datetime import date, datetime
from typing import Annotated, Any, TypedDict

import openai
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .schemas import AGENT_SCHEMAS, Plan, Report

AGENTS = ["market", "fundamentals", "news", "risk"]


def merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    query: str
    plan: dict
    results: Annotated[dict, merge]   # agent -> structured output
    sources: Annotated[dict, merge]   # agent -> [{title, url}]
    usage: Annotated[dict, merge]     # node  -> {input_tokens, output_tokens, web_searches}
    errors: Annotated[list, operator.add]
    verification: dict
    report: dict


# ── helpers ──────────────────────────────────────────────────────────────────
def safe_error(e: Exception) -> str:
    """Short, user-safe message. Never echoes keys or stack traces."""
    if isinstance(e, openai.AuthenticationError):
        return "OpenAI rejected the API key."
    if isinstance(e, openai.RateLimitError):
        return "OpenAI rate limit or quota reached."
    if isinstance(e, openai.BadRequestError):
        return f"OpenAI rejected the request: {getattr(e, 'message', '')[:200]}"
    if isinstance(e, openai.APITimeoutError):
        return "OpenAI request timed out."
    return f"{type(e).__name__} while calling the model."


def clean_sources(*lists) -> list[dict]:
    seen, out = set(), []
    for lst in lists:
        for s in lst or []:
            url = (s.get("url") or "").strip()
            if not url.startswith(("https://", "http://")) or url in seen:
                continue
            seen.add(url)
            out.append({"title": (s.get("title") or url)[:160], "url": url[:500]})
    return out[:12]


def usage_of(res) -> dict:
    return {"input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens, "web_searches": res.usage.web_searches}


def step(id_: str, status: str, detail: str = "") -> None:
    get_stream_writer()({"type": "step", "id": id_, "status": status, "detail": detail})


def company_context(plan: dict) -> str:
    keys = ["company_name", "ticker", "exchange", "country", "currency", "benchmark_index", "investment_horizon", "user_focus"]
    return "\n".join(f"{k}: {plan.get(k)}" for k in keys)


# ── nodes ────────────────────────────────────────────────────────────────────
PLANNER_PROMPT = """You are the lead of an equity research desk. Read the user's request, use web search
to identify exactly which listed security it is about (any country/exchange), and plan the work.
Pick only the specialists needed:
  market       live price, day and 52-week range, market cap, volume
  fundamentals valuation ratios, margins, growth, balance sheet, latest earnings
  news         last 30 days of news, sentiment, upcoming catalysts
  risk         beta, volatility, drawdown, analyst consensus, key risks
Always include market. For a general buy/hold/sell question include all four.
If the request is not about one specific listed stock or ETF, or asks for something unrelated
to investment research, set is_valid_security=false and explain why."""

AGENT_PROMPTS = {
    "market": "You are the Market Data specialist. Search the web for the LATEST quote of the given security and fill the schema. Use the most recent trading session; record its date in as_of. Prices in the security's own currency.",
    "fundamentals": "You are the Fundamental Analyst. Search the web for the latest reported financials and valuation ratios of the given company and fill the schema. Percentages in percent; debt_to_equity as a plain ratio. Then give concise, evidence-based insights.",
    "news": "You are the News & Sentiment analyst. Search the web for the most important news about the given company from the last 30 days and for upcoming catalysts (earnings dates, product launches, regulatory decisions).",
    "risk": "You are the Risk Analyst. Search the web for the stock's beta, 1-year volatility, 1-year max drawdown, analyst consensus and target price, and identify the key concrete risks.",
}

WRITER_PROMPT = """You are the Head of Equity Research. Write an investment brief for the user from the
DATA BRIEF only. Do not use any number that is not in the brief. Respect the verifier: if it reports
failures or poor data quality, say so plainly and lower your confidence. Recommend INSUFFICIENT_DATA
if there is no reliable live price. Tailor the brief to the user's focus and horizon.
Sections for report_markdown: ## Verdict, ## Market snapshot, ## Fundamentals, ## News & catalysts,
## Risks, ## Bottom line. Skip a section whose data is missing and say it was unavailable."""


def planner(state: State, config) -> dict:
    step("planner", "active", "Identifying the security")
    llm = config["configurable"]["llm"]
    res = llm.run(instructions=PLANNER_PROMPT, prompt=state["query"], schema=Plan, web=True, max_tool_calls=3)
    plan = res.parsed.model_dump(mode="json")
    plan["agents"] = ["market"] + [a for a in AGENTS[1:] if a in plan["agents"]]
    plan["agent_briefs"] = {b["agent"]: b["brief"] for b in plan["agent_briefs"]}
    detail = f"{plan.get('company_name')} ({plan.get('ticker')})" if plan["is_valid_security"] else "Not a stock request"
    step("planner", "done", detail)
    return {"plan": plan, "usage": {"planner": usage_of(res)}}


def make_agent(name: str):
    def node(state: State, config) -> dict:
        step(name, "active", "Searching the web")
        plan, llm = state["plan"], config["configurable"]["llm"]
        prompt = f"{company_context(plan)}\nYour brief from the lead: {plan['agent_briefs'].get(name, 'standard analysis')}"
        try:
            res = llm.run(instructions=AGENT_PROMPTS[name], prompt=prompt, schema=AGENT_SCHEMAS[name], web=True)
        except Exception as e:  # one agent failing must not kill the run
            msg = safe_error(e)
            step(name, "failed", msg)
            return {"errors": [f"{name}: {msg}"]}
        data = res.parsed.model_dump(mode="json")
        srcs = clean_sources(data.pop("sources", []), res.sources)
        step(name, "done", f"{len(srcs)} sources")
        return {"results": {name: data}, "sources": {name: srcs}, "usage": {name: usage_of(res)}}

    node.__name__ = name
    return node


def _days_old(as_of: Any) -> int | None:
    try:
        return (date.today() - datetime.fromisoformat(str(as_of)[:10]).date()).days
    except (ValueError, TypeError):
        return None


def verifier(state: State) -> dict:
    step("verifier", "active", "Cross-checking numbers")
    plan, r, srcs = state["plan"], state.get("results", {}), state.get("sources", {})
    checks: list[dict] = []
    add = lambda level, msg: checks.append({"level": level, "msg": msg})  # noqa: E731

    m = r.get("market") or {}
    price = m.get("price")
    if price is None:
        add("fail", "No live price found.")
    else:
        age = _days_old(m.get("as_of"))
        if age is None:
            add("warn", "Quote date unknown; price may not be current.")
        elif age > 4:
            add("warn", f"Quote is {age} days old.")
        else:
            add("ok", f"Quote is current (as of {m['as_of']}).")
        lo, hi = m.get("week52_low"), m.get("week52_high")
        if lo and hi:
            if lo * 0.95 <= price <= hi * 1.05:
                add("ok", "Price is inside the 52-week range.")
            else:
                add("warn", "Price is outside the reported 52-week range; one of them is likely stale.")
        cap, shares = m.get("market_cap"), m.get("shares_outstanding")
        if cap and shares:
            implied = price * shares
            if abs(implied - cap) / cap > 0.15:
                add("warn", "Market cap does not match price x shares outstanding (>15% apart).")
            else:
                add("ok", "Market cap matches price x shares.")
        if plan.get("currency") and m.get("currency") and plan["currency"].upper() != m["currency"].upper():
            add("warn", f"Currency mismatch: planner says {plan['currency']}, quote says {m['currency']}.")

    f = r.get("fundamentals") or {}
    pe, eps = f.get("pe_ttm"), f.get("eps_ttm")
    if price and pe and eps and eps > 0:
        if abs(price / eps - pe) / pe > 0.2:
            add("warn", f"P/E {pe} does not match price / EPS ({price / eps:.1f}).")
        else:
            add("ok", "P/E is consistent with price / EPS.")

    for a in plan.get("agents", []):
        if a not in r:
            add("fail", f"{a.capitalize()} agent returned no data.")
        elif not srcs.get(a):
            add("warn", f"{a.capitalize()} agent cited no sources.")

    fails = sum(c["level"] == "fail" for c in checks)
    warns = sum(c["level"] == "warn" for c in checks)
    score = max(0, 100 - 30 * fails - 10 * warns)
    quality = "good" if score >= 75 else "fair" if score >= 50 else "poor"
    step("verifier", "done", f"Data quality: {quality} ({score})")
    return {"verification": {"score": score, "quality": quality, "checks": checks}}


CONF_ORDER = ["LOW", "MEDIUM", "HIGH"]


def writer(state: State, config) -> dict:
    step("writer", "active", "Writing the brief")
    llm = config["configurable"]["llm"]
    brief = {
        "user_request": state["query"],
        "plan": state["plan"],
        "data": state.get("results", {}),
        "verifier": state["verification"],
        "agent_errors": state.get("errors", []),
    }
    res = llm.run(instructions=WRITER_PROMPT, prompt="DATA BRIEF:\n" + json.dumps(brief, default=str), schema=Report, web=False)
    rep = res.parsed.model_dump(mode="json")

    # Guardrails enforced in code, not left to the model.
    v = state["verification"]
    if (state.get("results", {}).get("market") or {}).get("price") is None:
        rep["recommendation"], rep["confidence"] = "INSUFFICIENT_DATA", "LOW"
    cap = {"good": "HIGH", "fair": "MEDIUM", "poor": "LOW"}[v["quality"]]
    if CONF_ORDER.index(rep["confidence"]) > CONF_ORDER.index(cap):
        rep["confidence"] = cap

    step("writer", "done", f"{rep['recommendation']} · {rep['confidence']}")
    return {"report": rep, "usage": {"writer": usage_of(res)}}


# ── graph ────────────────────────────────────────────────────────────────────
def route_after_plan(state: State):
    plan = state["plan"]
    return plan["agents"] if plan["is_valid_security"] else END


def build_graph():
    g = StateGraph(State)
    g.add_node("planner", planner)
    for a in AGENTS:
        g.add_node(a, make_agent(a))
        g.add_edge(a, "verifier")
    g.add_node("verifier", verifier)
    g.add_node("writer", writer)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_plan, AGENTS + [END])
    g.add_edge("verifier", "writer")
    g.add_edge("writer", END)
    return g.compile()


GRAPH = build_graph()
