"""Structured outputs for every agent.

Rules that fix shortcomings of the original yfinance version:
  * Missing data is `None`, never 0 (a missing P/E must not read as "P/E 0.00").
  * Every agent returns its own `sources` and an `as_of` date, so freshness can be checked.
  * Units are explicit: percentages are already in percent (12.5 means 12.5 %),
    ratios are plain ratios (1.5 means 1.5x), money is in the stock's own currency.
  * The recommendation is an enum, not a regex over free text.

OpenAI strict structured outputs need every field present, so optional values
are typed `X | None` with no default.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Source(BaseModel):
    title: str
    url: str


# ── Planner ──────────────────────────────────────────────────────────────────
class AgentName(str, Enum):
    market = "market"
    fundamentals = "fundamentals"
    news = "news"
    risk = "risk"


class AgentBrief(BaseModel):
    agent: AgentName
    brief: str


class Plan(BaseModel):
    is_valid_security: bool = Field(description="False if the request is not about a single listed stock/ETF, or it cannot be identified")
    rejection_reason: str | None = Field(description="Why the request cannot be analysed, if is_valid_security is false")
    company_name: str | None
    ticker: str | None = Field(description="Primary listing symbol, e.g. AAPL, RELIANCE.NS, 7203.T")
    exchange: str | None
    country: str | None
    currency: str | None = Field(description="ISO currency code the stock trades in, e.g. USD, INR")
    benchmark_index: str | None = Field(description="Most relevant local benchmark, e.g. S&P 500, NIFTY 50")
    investment_horizon: str | None = Field(description="Horizon the user asked about, e.g. '3 years'; null if not stated")
    user_focus: str = Field(description="One sentence on what the user actually wants to know")
    agents: list[AgentName] = Field(description="Specialists to run. Always include market. Add the others only when they help answer the request; for a general 'should I buy' request include all four.")
    agent_briefs: list[AgentBrief] = Field(description="One brief per chosen agent: what to look for given the user's focus")


# ── Specialists ──────────────────────────────────────────────────────────────
class MarketData(BaseModel):
    as_of: str | None = Field(description="Date/time of the quote, ISO format if possible")
    price: float | None
    currency: str | None
    change_pct: float | None = Field(description="Change vs previous close in percent")
    day_low: float | None
    day_high: float | None
    week52_low: float | None
    week52_high: float | None
    market_cap: float | None = Field(description="In absolute currency units (not billions)")
    shares_outstanding: float | None
    volume: float | None
    avg_volume: float | None
    summary: str = Field(description="2-3 sentences on the latest price action")
    sources: list[Source]


class Fundamentals(BaseModel):
    as_of: str | None = Field(description="Period or date the figures refer to, e.g. 'FY2026' or 'TTM to 2026-09-30'")
    pe_ttm: float | None
    forward_pe: float | None
    eps_ttm: float | None
    price_to_book: float | None
    ev_to_ebitda: float | None
    revenue_ttm: float | None = Field(description="Absolute currency units")
    revenue_growth_yoy_pct: float | None
    earnings_growth_yoy_pct: float | None
    gross_margin_pct: float | None
    operating_margin_pct: float | None
    net_margin_pct: float | None
    roe_pct: float | None
    debt_to_equity: float | None = Field(description="Plain ratio: 1.5 means total debt is 1.5x equity")
    free_cash_flow: float | None
    dividend_yield_pct: float | None
    latest_earnings: str | None = Field(description="One-line summary of the most recent reported quarter")
    insights: list[str] = Field(description="3-6 analyst insights on valuation, profitability, growth, balance sheet")
    sources: list[Source]


class NewsItem(BaseModel):
    date: str | None
    headline: str
    sentiment: str = Field(description="positive, negative or neutral for the stock")
    why_it_matters: str


class News(BaseModel):
    overall_sentiment: str = Field(description="positive, negative, mixed or neutral")
    items: list[NewsItem] = Field(description="Up to 6 of the most relevant items from the last 30 days, newest first")
    upcoming_catalysts: list[str]
    sources: list[Source]


class Risk(BaseModel):
    beta: float | None
    volatility_1y_pct: float | None = Field(description="Annualised volatility, percent")
    max_drawdown_1y_pct: float | None = Field(description="Largest peak-to-trough fall in the last year, percent, as a positive number")
    analyst_consensus: str | None = Field(description="e.g. 'Buy (28 analysts)'")
    analyst_target_price: float | None
    risk_level: str = Field(description="LOW, MEDIUM or HIGH")
    key_risks: list[str] = Field(description="3-6 concrete company, sector, macro or regulatory risks")
    insights: list[str]
    sources: list[Source]


# ── Writer ───────────────────────────────────────────────────────────────────
class Recommendation(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Report(BaseModel):
    recommendation: Recommendation
    confidence: Confidence
    headline: str = Field(description="One-line verdict")
    summary: str = Field(description="Executive summary, 3-5 sentences")
    bull_case: list[str]
    bear_case: list[str]
    valuation_view: str
    risk_view: str
    what_to_watch: list[str]
    report_markdown: str = Field(description="Full brief in Markdown with ## section headings. Use only numbers present in the data brief.")


AGENT_SCHEMAS: dict[str, type[BaseModel]] = {
    "market": MarketData,
    "fundamentals": Fundamentals,
    "news": News,
    "risk": Risk,
}
