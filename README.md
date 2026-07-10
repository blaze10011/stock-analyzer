# Stock Analyzer — an intraday confluence engine

A 2,000-line Python decision engine that treats intraday trading as a
**multi-layer confluence problem**: seven independent analytical layers each
form a view of a ticker, a 6-pillar composite score (0–100) measures how
strongly they agree, and a risk layer decides whether that agreement is even
worth acting on — with ATR-adaptive stops, fractional-Kelly position sizing,
and a daily-loss circuit breaker.

> ⚠️ **Decision support, not financial advice.** This tool researches and
> explains; it never places trades or moves money, and nothing it prints is a
> recommendation. Built as a personal research project.

```
$ python3 stock_analyzer.py NVDA AAPL --brief

📊 RANKED SUMMARY (by composite score)
------------------------------------------------------------------------
   🟢 NVDA   [B+ ] BUY  score= 71.5  conf= 7/10  setup=VWAP reclaim + OR breakout
   ⚪ AAPL   [C  ] SKIP score= 48.0  conf= 2/10  setup=range chop, no edge
```

## The seven layers

Each layer answers one question, independently, from its own data:

| Layer | Question it answers | Signals |
|---|---|---|
| **1 · Context** | Is the *market* on your side? | SPY trend, VIX regime, risk-on/off, sector relative strength (ticker vs its sector ETF), FOMC/CPI blackout calendar, time-of-day regime (open volatility / lunch chop / power hour) |
| **2 · Structure** | Where is price *located*? | Prior-day H/L/C, premarket H/L, 15-min opening range, anchored VWAPs from key pivots, VWAP ±1σ/±2σ bands, gap analysis with fill-probability, 5m/15m/1h/1d trend alignment |
| **3 · Order-flow proxy** | Who's in control *right now*? | Up-tick vs down-tick volume delta, tape-aggression score, volume-at-price profile (POC approximation), L1 spread quality, Bollinger-squeeze consolidation→expansion detection |
| **4 · Patterns** | Is price *saying* anything? | Engulfing / hammer / shooting star, failed-breakout & trap detection, inside-bar compression, continuation vs exhaustion |
| **5 · Derivatives** *(optional)* | What does the options market think? | IV rank/percentile, put/call volume ratio, unusual-activity flag, gamma-regime heuristic |
| **6 · News & sentiment** | Is there a catalyst? | Multi-source news ingestion, time-weighted sentiment (VADER-style lexicon, or local **FinBERT** with `USE_FINBERT=1`), high-impact catalyst detection, earnings-day hard block |
| **7 · Risk & execution** | Should you act, and how big? | ATR-adaptive stops anchored to structure, entry/T1/T2/T3 laddering, fractional-Kelly sizing, slippage-aware entries, daily-loss circuit breaker |

## How the layers become one decision

**Composite score.** Six weighted pillars sum to 100. The sixth pillar is
*confluence itself* — points awarded only when independent layers agree, so
one screaming indicator can't carry a mediocre setup ("edge stacking").

**Decision + confidence.** The engine picks a setup (or `SKIP` — most common
output by design), then derives confidence (1–10) from the score and adjusts
it for conflicts: high-impact sentiment *opposing* the trade direction costs
2 points and attaches an explicit warning; earnings tomorrow gets flagged;
improving news momentum in your direction adds 1. Every adjustment is
printed with its reason — the engine always shows its work.

**Kelly sizing.** Win probability is estimated conservatively from the score
(capped at 72%), payoff ratio from the T2 target, and the resulting Kelly
fraction is quartered (`KELLY_CAP_FRAC=0.25`) then still capped by both the
per-trade risk limit and a 25%-of-account position ceiling. Belt, suspenders,
and a second belt — because a sizing formula that trusts its own win-rate
estimate is how accounts die.

**Letter grade.** A+ through F, so a scan across ten tickers reads at a
glance.

## Resilience by design

Every external dependency is optional and every layer degrades gracefully:

- **Provider waterfall** — intraday bars try Polygon → Alpaca → IEX →
  yfinance-style fallbacks; each result is tagged with its source so you know
  what you're looking at.
- **No key, no crash** — missing API keys simply disable that layer;
  `--no-news`, `--no-macro`, `--no-options` disable them explicitly.
- **Per-ticker isolation** — one ticker's failure prints an error record and
  the scan continues.
- **`--json` mode** — full structured output for feeding downstream tools
  (this engine started as the analysis core for a larger automated research
  desk).

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env          # add whichever keys you have (all optional)

python3 stock_analyzer.py NVDA                    # full single-ticker report
python3 stock_analyzer.py NVDA AAPL TSLA --brief  # condensed multi-ticker
python3 stock_analyzer.py --scan NVDA AAPL TSLA AMD MSFT   # one-line-per-ticker scan
python3 stock_analyzer.py NVDA --json > nvda.json # machine-readable
```

## Design notes

- **Single file, deliberately.** The engine is one continuous, well-sectioned
  module — analysis code you audit top-to-bottom, not a package you navigate.
  Section banners mark each layer.
- **Everything explains itself.** Every score, skip, and size adjustment
  carries a human-readable reason string. A decision you can't interrogate is
  a decision you can't trust.
- **v9 of an actual iteration history** — v8's structure layer survived;
  the context, order-flow, and Kelly layers were added after watching earlier
  versions take structurally fine trades in hostile market regimes.

## Related work

Part of a set of market-research tools: see
[market-flow-desk](https://github.com/blaze10011/market-flow-desk) — a
sector-rotation research desk with 18 Claude Code skills that this engine's
philosophy grew into.
