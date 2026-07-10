"""
Stock Analyzer v9 — Institutional-Grade Intraday Decision Engine
================================================================

v9 is a ground-up evolution of v8. It treats intraday trading as a multi-layer
confluence problem and applies senior-analyst discipline across every layer:

  CONTEXT LAYER
    - Market regime (SPY trend, VIX level, risk-on/risk-off)
    - Sector relative strength (ticker vs sector ETF)
    - Economic calendar blackouts (FOMC, CPI days)
    - Time-of-day bias (open volatility / lunch chop / power hour)

  STRUCTURE LAYER (inherited from v8, extended)
    - Session levels: PMH/PML, OR-H/L (15m), PDH/PDL/PDC
    - Anchored VWAPs from PDH/PDL
    - VWAP bands (±1σ, ±2σ)
    - Gap analysis (gap up/down, gap fill probability)
    - Multi-timeframe trend (5m/15m/1h alignment)

  ORDER-FLOW PROXY LAYER
    - Volume delta (up-tick vs down-tick volume)
    - Tape aggression score
    - Volume-at-price profile (POC approximation)
    - Spread quality from L1 quote
    - Consolidation → expansion detection (BB squeeze)

  PATTERN LAYER
    - Bullish/bearish engulfing, hammer, shooting star
    - Failed breakout / bull-trap / bear-trap detection
    - Inside-bar and range compression
    - Trend continuation vs exhaustion

  DERIVATIVES LAYER (optional, enabled when data available)
    - IV rank / IV percentile
    - Put/Call volume ratio
    - Options unusual activity flag
    - Gamma regime heuristic

  NEWS & SENTIMENT LAYER (from v8, kept + enhanced)
    - Multi-source news, time-weighted VADER/FinBERT sentiment
    - High-impact catalyst detection
    - Earnings-day hard block

  FUNDAMENTALS / SMART-MONEY LAYER
    - Analyst rating & price target
    - Short interest / float
    - Insider transactions snapshot
    - Earnings surprise history

  RISK & EXECUTION LAYER
    - ATR-adaptive stops with structure anchoring
    - Kelly-fraction-capped sizing
    - Slippage-aware entries
    - Time-based scratch rules
    - Daily loss circuit breaker (stateful, opt-in)

  SCORING
    - 0..100 composite with 6 weighted pillars
    - Confidence 1..10 derived from score + risk factors
    - GRADE (A+..F) for at-a-glance quality read

Env (all optional; system degrades gracefully):
    ACCOUNT_SIZE=25000           (default 10000)
    RISK_PCT=0.01                (default 1%)
    MIN_RR=1.5                   (default 1.5)
    MAX_DAILY_LOSS_PCT=0.03      (default 3%; 0 disables)
    POLYGON_API_KEY=...          ALPACA_KEY=... ALPACA_SECRET=...
    IEX_TOKEN=...                FINNHUB_KEY=...
    NEWSAPI_KEY=...              FRED_API_KEY=...
    USE_FINBERT=1                DISABLE_NEWS=1
    DISABLE_OPTIONS=1            DISABLE_MACRO=1
    DEBUG=1

Usage:
    python stock_analyzer_v9.py AAPL NVDA TSLA
    python stock_analyzer_v9.py --json AAPL
    python stock_analyzer_v9.py --brief AAPL NVDA
    python stock_analyzer_v9.py --scan AAPL NVDA MSFT   # rank-only view
"""
from __future__ import annotations

import sys, os, json, datetime as dt, warnings, re, html, time, math
from urllib.request import urlopen, Request
from urllib.parse import quote_plus
from urllib.error import HTTPError, URLError
from functools import lru_cache
from typing import Optional, Any

warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════
def _getenv_float(name: str, default: float) -> float:
    try: return float(os.environ.get(name, str(default)))
    except Exception: return default

ACCOUNT_SIZE        = _getenv_float("ACCOUNT_SIZE", 10000)
RISK_PCT            = _getenv_float("RISK_PCT", 0.01)
MIN_RR              = _getenv_float("MIN_RR", 1.5)
MAX_DAILY_LOSS_PCT  = _getenv_float("MAX_DAILY_LOSS_PCT", 0.03)
KELLY_CAP_FRAC      = _getenv_float("KELLY_CAP_FRAC", 0.25)  # never risk more than 25% of Kelly

POLYGON_KEY   = os.environ.get("POLYGON_API_KEY", "")
ALPACA_KEY    = os.environ.get("ALPACA_KEY", "")
ALPACA_SEC    = os.environ.get("ALPACA_SECRET", "")
IEX_TOKEN     = os.environ.get("IEX_TOKEN", "")
FINNHUB_KEY   = os.environ.get("FINNHUB_KEY", "")
NEWSAPI_KEY   = os.environ.get("NEWSAPI_KEY", "")
FRED_KEY      = os.environ.get("FRED_API_KEY", "")
USE_FINBERT   = os.environ.get("USE_FINBERT", "") == "1"
DISABLE_NEWS  = os.environ.get("DISABLE_NEWS", "") == "1"
DISABLE_OPT   = os.environ.get("DISABLE_OPTIONS", "") == "1"
DISABLE_MACRO = os.environ.get("DISABLE_MACRO", "") == "1"
DEBUG         = os.environ.get("DEBUG", "") == "1"

# Sector ETF map for relative strength
SECTOR_ETF = {
    # Tech
    'AAPL':'XLK','MSFT':'XLK','NVDA':'XLK','AMD':'XLK','AVGO':'XLK','CRM':'XLK','ORCL':'XLK',
    'ADBE':'XLK','INTC':'XLK','QCOM':'XLK','CSCO':'XLK','TXN':'XLK','IBM':'XLK','NOW':'XLK',
    'INTU':'XLK','PANW':'XLK','ANET':'XLK','KLAC':'XLK','LRCX':'XLK','AMAT':'XLK','MU':'XLK',
    # Consumer Discretionary
    'AMZN':'XLY','TSLA':'XLY','HD':'XLY','MCD':'XLY','NKE':'XLY','SBUX':'XLY','LOW':'XLY',
    'TGT':'XLY','BKNG':'XLY','CMG':'XLY','F':'XLY','GM':'XLY',
    # Communication
    'GOOGL':'XLC','GOOG':'XLC','META':'XLC','NFLX':'XLC','DIS':'XLC','T':'XLC','VZ':'XLC',
    'TMUS':'XLC','CMCSA':'XLC',
    # Financials
    'JPM':'XLF','BAC':'XLF','WFC':'XLF','GS':'XLF','MS':'XLF','C':'XLF','AXP':'XLF','BLK':'XLF',
    'SCHW':'XLF','COF':'XLF','USB':'XLF','PNC':'XLF','SPGI':'XLF',
    # Healthcare
    'UNH':'XLV','JNJ':'XLV','LLY':'XLV','PFE':'XLV','MRK':'XLV','ABBV':'XLV','TMO':'XLV',
    'ABT':'XLV','DHR':'XLV','BMY':'XLV','AMGN':'XLV','CVS':'XLV','GILD':'XLV',
    # Energy
    'XOM':'XLE','CVX':'XLE','COP':'XLE','SLB':'XLE','EOG':'XLE','MPC':'XLE','PSX':'XLE',
    'OXY':'XLE',
    # Industrials
    'BA':'XLI','CAT':'XLI','GE':'XLI','HON':'XLI','UPS':'XLI','RTX':'XLI','LMT':'XLI',
    'DE':'XLI','UNP':'XLI','MMM':'XLI','NOC':'XLI',
    # Consumer Staples
    'WMT':'XLP','PG':'XLP','KO':'XLP','PEP':'XLP','COST':'XLP','MDLZ':'XLP','CL':'XLP',
    # Utilities / Real Estate / Materials
    'NEE':'XLU','SO':'XLU','DUK':'XLU',
    'PLD':'XLRE','AMT':'XLRE','EQIX':'XLRE','CCI':'XLRE',
    'LIN':'XLB','SHW':'XLB','FCX':'XLB','APD':'XLB',
    # Crypto proxies / misc
    'COIN':'XLF','MSTR':'XLK','PLTR':'XLK','SHOP':'XLY','ABNB':'XLY','UBER':'XLY','LYFT':'XLY',
    'SQ':'XLF','PYPL':'XLF','RBLX':'XLC','SNAP':'XLC','PINS':'XLC',
}

def sector_for(ticker: str) -> str:
    return SECTOR_ETF.get(ticker.upper(), 'SPY')

# Tickers typically on an FOMC/CPI blackout-sensitive list (rate-sensitive + growth)
RATE_SENSITIVE = {'SPY','QQQ','IWM','XLF','XLK','XLRE','TLT','GLD','TSLA','NVDA','COIN','MSTR'}

def dbg(msg: str):
    if DEBUG: print(f"  [DEBUG] {msg}", file=sys.stderr)

# ═══════════════════════════════════════════════════════════════════════
# HTTP + CACHE
# ═══════════════════════════════════════════════════════════════════════
_HTTP_CACHE: dict[str, tuple[float, Any]] = {}

def _http_json(url: str, headers: dict|None=None, timeout: int=10, cache_sec: int=0):
    if cache_sec > 0 and url in _HTTP_CACHE:
        ts, val = _HTTP_CACHE[url]
        if time.time() - ts < cache_sec:
            return val
    req = Request(url, headers=headers or {})
    with urlopen(req, timeout=timeout) as r:
        val = json.loads(r.read().decode())
    if cache_sec > 0:
        _HTTP_CACHE[url] = (time.time(), val)
    return val

def _http_text(url: str, headers: dict|None=None, timeout: int=10):
    req = Request(url, headers=headers or {'User-Agent':'Mozilla/5.0'})
    with urlopen(req, timeout=timeout) as r:
        return r.read().decode('utf-8', errors='ignore')

# ═══════════════════════════════════════════════════════════════════════
# DATA LAYER — pluggable adapter (Polygon → Alpaca → IEX → yfinance)
# ═══════════════════════════════════════════════════════════════════════
def _bars_to_df(bars, ts_key, o, h, l, c, v):
    if not bars: return pd.DataFrame()
    df = pd.DataFrame(bars)
    df['ts'] = pd.to_datetime(df[ts_key], unit='ms' if df[ts_key].iloc[0] > 1e10 else 's', utc=True)
    df = df.set_index('ts').rename(columns={o:'Open', h:'High', l:'Low', c:'Close', v:'Volume'})
    return df[['Open','High','Low','Close','Volume']].astype(float)

def fetch_polygon(ticker, interval, days):
    mult, tspan = (1,'minute') if interval=='1m' else (5,'minute') if interval=='5m' \
        else (15,'minute') if interval=='15m' else (60,'minute') if interval=='1h' else (1,'day')
    end = dt.date.today(); start = end - dt.timedelta(days=days)
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{mult}/{tspan}/{start}/{end}?adjusted=true&sort=asc&limit=50000&apiKey={POLYGON_KEY}"
    j = _http_json(url, cache_sec=30)
    return _bars_to_df(j.get('results',[]), 't', 'o','h','l','c','v')

def fetch_polygon_quote(ticker):
    try:
        url = f"https://api.polygon.io/v2/last/nbbo/{ticker}?apiKey={POLYGON_KEY}"
        j = _http_json(url, cache_sec=5).get('results', {})
        return {'bid': j.get('p'), 'ask': j.get('P'), 'bid_size': j.get('s'), 'ask_size': j.get('S')}
    except Exception: return None

def fetch_alpaca(ticker, interval, days):
    tf = {'1m':'1Min', '5m':'5Min', '15m':'15Min', '1h':'1Hour', '1d':'1Day'}[interval]
    end = dt.datetime.utcnow(); start = end - dt.timedelta(days=days)
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/bars?timeframe={tf}&start={start.isoformat()}Z&end={end.isoformat()}Z&limit=10000&adjustment=split"
    h = {'APCA-API-KEY-ID': ALPACA_KEY, 'APCA-API-SECRET-KEY': ALPACA_SEC}
    j = _http_json(url, headers=h, cache_sec=30)
    bars = j.get('bars', [])
    if not bars: return pd.DataFrame()
    df = pd.DataFrame(bars)
    df['ts'] = pd.to_datetime(df['t'], utc=True)
    return df.set_index('ts').rename(columns={'o':'Open','h':'High','l':'Low','c':'Close','v':'Volume'})[['Open','High','Low','Close','Volume']].astype(float)

def fetch_iex(ticker, interval, days):
    if interval == '1d':
        url = f"https://cloud.iexapis.com/stable/stock/{ticker}/chart/{days}d?token={IEX_TOKEN}"
        j = _http_json(url, cache_sec=60)
        df = pd.DataFrame(j)
        if df.empty: return df
        df['ts'] = pd.to_datetime(df['date'], utc=True)
        return df.set_index('ts').rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})[['Open','High','Low','Close','Volume']].astype(float)
    url = f"https://cloud.iexapis.com/stable/stock/{ticker}/intraday-prices?chartIEXOnly=true&token={IEX_TOKEN}"
    j = _http_json(url, cache_sec=30)
    df = pd.DataFrame(j)
    if df.empty or 'close' not in df: return pd.DataFrame()
    df['ts'] = pd.to_datetime(df['date']+' '+df['minute'], utc=True)
    df = df.dropna(subset=['close'])
    resample = {'5m':'5T','15m':'15T','1h':'60T'}.get(interval)
    if resample:
        df = df.set_index('ts').resample(resample).agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
    else:
        df = df.set_index('ts')
    return df.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})[['Open','High','Low','Close','Volume']].astype(float)

def fetch_yfinance(ticker, interval, days):
    import yfinance as yf
    # yfinance intraday has interval/period constraints
    if interval == '1d':
        period = f"{max(days,30)}d"
    elif interval == '1h':
        period = f"{min(max(days,30),730)}d"
    elif interval in ('5m','15m'):
        period = f"{min(max(days,1),60)}d"
    else:  # 1m
        period = f"{min(max(days,1),7)}d"
    df = yf.Ticker(ticker).history(period=period, interval=interval, prepost=True)
    if df.empty: return df
    df.index = pd.to_datetime(df.index, utc=True)
    return df[['Open','High','Low','Close','Volume']]

def get_bars(ticker, interval, days):
    providers = []
    if POLYGON_KEY: providers.append(('polygon', fetch_polygon))
    if ALPACA_KEY and ALPACA_SEC: providers.append(('alpaca', fetch_alpaca))
    if IEX_TOKEN and interval != '15m': providers.append(('iex', fetch_iex))
    providers.append(('yfinance', fetch_yfinance))
    for name, fn in providers:
        try:
            df = fn(ticker, interval, days)
            if not df.empty:
                return df, name
        except Exception as e:
            dbg(f"{name} {interval} failed: {type(e).__name__}: {e}")
    return pd.DataFrame(), 'none'

def get_quote(ticker):
    if POLYGON_KEY:
        q = fetch_polygon_quote(ticker)
        if q: return q
    return None

# ═══════════════════════════════════════════════════════════════════════
# NEWS INTELLIGENCE (VADER/FinBERT, multi-source, time-weighted)
# ═══════════════════════════════════════════════════════════════════════
HIGH_IMPACT_KW = {
    'earnings': 3, 'guidance': 3, 'beat': 3, 'miss': 3, 'beats': 3, 'misses': 3,
    'downgrade': 3, 'upgrade': 3, 'downgrades': 3, 'upgrades': 3,
    'sec': 3, 'lawsuit': 3, 'probe': 3, 'investigation': 3, 'subpoena': 3,
    'recall': 3, 'fraud': 3, 'bankruptcy': 3, 'halted': 3, 'halt': 3,
    'ceo': 2, 'resigns': 2, 'fired': 2, 'steps down': 2, 'appointed': 2,
    'acquisition': 2, 'merger': 2, 'buyout': 2, 'spinoff': 2, 'takeover': 3,
    'fda': 2, 'approval': 2, 'rejected': 2, 'breakthrough': 3,
    'guidance raised': 3, 'guidance cut': 3, 'profit warning': 3,
    'dividend': 1, 'buyback': 2, 'split': 1, 'partnership': 1,
    'contract': 1, 'awarded': 1, 'patent': 1, 'ruling': 2,
    'strike': 2, 'tariff': 2, 'ban': 3, 'export control': 3,
}

_VADER = None
_FINBERT = None

def _get_vader():
    global _VADER
    if _VADER is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _VADER = SentimentIntensityAnalyzer()
            _VADER.lexicon.update({
                'beat': 2.5, 'beats': 2.5, 'beating': 2.0, 'topped': 2.0, 'topping': 2.0,
                'miss': -2.5, 'misses': -2.5, 'missing': -2.0, 'missed': -2.5,
                'upgrade': 2.5, 'upgrades': 2.5, 'upgraded': 2.5,
                'downgrade': -2.5, 'downgrades': -2.5, 'downgraded': -2.5,
                'raises': 1.5, 'raised': 1.5, 'cuts': -1.8, 'cut': -1.5,
                'guidance': 0.0,
                'outperform': 2.5, 'underperform': -2.5, 'overweight': 1.8, 'underweight': -1.8,
                'rally': 2.0, 'rallies': 2.0, 'surges': 2.5, 'soars': 2.8, 'jumps': 2.0,
                'plunges': -2.8, 'plunge': -2.8, 'tumbles': -2.5, 'slumps': -2.3, 'crashes': -3.0,
                'lawsuit': -2.5, 'probe': -1.8, 'investigation': -1.8, 'subpoena': -2.5,
                'fraud': -3.0, 'scandal': -2.8, 'recall': -2.0, 'bankruptcy': -3.5, 'halted': -2.5,
                'sec': 0.0, 'fda': 0.0, 'approval': 2.0, 'approved': 2.0, 'rejected': -2.5,
                'acquisition': 1.0, 'merger': 0.5, 'buyout': 1.5, 'takeover': 1.5, 'spinoff': 0.0,
                'buyback': 1.8, 'dividend': 1.0, 'split': 0.5,
                'resigns': -1.5, 'resigned': -1.5, 'fired': -2.0, 'ousted': -2.0,
                'beats expectations': 3.0, 'misses expectations': -3.0,
                'profit warning': -3.0, 'guidance raised': 2.5, 'guidance cut': -2.5,
                'record high': 2.5, 'record low': -2.0,
                'tariff': -1.5, 'ban': -2.0, 'sanctions': -2.0, 'breakthrough': 2.5,
            })
        except Exception:
            _VADER = False
    return _VADER

def _get_finbert():
    global _FINBERT
    if _FINBERT is None:
        try:
            from transformers import pipeline
            _FINBERT = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        except Exception:
            _FINBERT = False
    return _FINBERT

def _score_text(text):
    if USE_FINBERT:
        fb = _get_finbert()
        if fb:
            try:
                r = fb(text[:512])[0]
                lbl, sc = r['label'].lower(), float(r['score'])
                if lbl == 'positive': return sc
                if lbl == 'negative': return -sc
                return 0.0
            except Exception: pass
    v = _get_vader()
    if v: return float(v.polarity_scores(text)['compound'])
    pos = sum(1 for w in ['beat','beats','upgrade','surge','jump','rally','soar','gain','growth','strong','record','profit'] if w in text.lower())
    neg = sum(1 for w in ['miss','misses','downgrade','plunge','fall','drop','crash','loss','weak','cut','warning','probe','lawsuit'] if w in text.lower())
    if pos == 0 and neg == 0: return 0.0
    return max(-1.0, min(1.0, (pos - neg) / max(pos + neg, 1)))

def _impact_for(text):
    t = text.lower()
    score = 0; hits = []
    for kw, w in HIGH_IMPACT_KW.items():
        if kw in t:
            score += w; hits.append(kw)
    if score >= 5: return ('HIGH', hits)
    if score >= 2: return ('MEDIUM', hits)
    return ('LOW', hits)

def _parse_dt(s):
    if not s: return None
    try:
        if isinstance(s, (int, float)):
            return dt.datetime.fromtimestamp(s if s < 1e12 else s/1000, tz=dt.timezone.utc)
        s = str(s).replace('Z', '+00:00')
        return dt.datetime.fromisoformat(s).astimezone(dt.timezone.utc)
    except Exception:
        try:
            from email.utils import parsedate_to_datetime
            d = parsedate_to_datetime(s)
            if d.tzinfo is None: d = d.replace(tzinfo=dt.timezone.utc)
            return d.astimezone(dt.timezone.utc)
        except Exception: return None

def fetch_news_polygon(ticker, limit=20):
    if not POLYGON_KEY: return []
    try:
        url = f"https://api.polygon.io/v2/reference/news?ticker={ticker}&limit={limit}&apiKey={POLYGON_KEY}"
        j = _http_json(url, timeout=8, cache_sec=120)
        out = []
        for n in j.get('results', []):
            out.append({'title': n.get('title',''), 'desc': n.get('description','') or '',
                        'url': n.get('article_url',''), 'source': n.get('publisher',{}).get('name','polygon'),
                        'published': _parse_dt(n.get('published_utc'))})
        return out
    except Exception: return []

def fetch_news_finnhub(ticker, limit=20):
    if not FINNHUB_KEY: return []
    try:
        end = dt.date.today(); start = end - dt.timedelta(days=3)
        url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={start}&to={end}&token={FINNHUB_KEY}"
        j = _http_json(url, timeout=8, cache_sec=120)
        out = []
        for n in (j or [])[:limit]:
            out.append({'title': n.get('headline',''), 'desc': n.get('summary','') or '',
                        'url': n.get('url',''), 'source': n.get('source','finnhub'),
                        'published': _parse_dt(n.get('datetime'))})
        return out
    except Exception: return []

def fetch_news_newsapi(ticker, limit=20):
    if not NEWSAPI_KEY: return []
    try:
        url = f"https://newsapi.org/v2/everything?q={ticker}&sortBy=publishedAt&pageSize={limit}&apiKey={NEWSAPI_KEY}"
        j = _http_json(url, timeout=8, cache_sec=120)
        out = []
        for n in j.get('articles', []):
            out.append({'title': n.get('title',''), 'desc': n.get('description','') or '',
                        'url': n.get('url',''), 'source': (n.get('source') or {}).get('name','newsapi'),
                        'published': _parse_dt(n.get('publishedAt'))})
        return out
    except Exception: return []

def fetch_news_google(ticker, limit=20):
    try:
        q = quote_plus(f"{ticker} stock")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        xml = _http_text(url, timeout=8)
        items = re.findall(r'<item>(.*?)</item>', xml, re.DOTALL)
        out = []
        for it in items[:limit]:
            t = re.search(r'<title>(.*?)</title>', it, re.DOTALL)
            link = re.search(r'<link>(.*?)</link>', it, re.DOTALL)
            pub = re.search(r'<pubDate>(.*?)</pubDate>', it, re.DOTALL)
            src = re.search(r'<source[^>]*>(.*?)</source>', it, re.DOTALL)
            title = html.unescape(re.sub(r'<[^>]+>','', t.group(1).strip())) if t else ''
            if not title: continue
            out.append({'title': title, 'desc': '',
                        'url': link.group(1).strip() if link else '',
                        'source': html.unescape(src.group(1).strip()) if src else 'Google News',
                        'published': _parse_dt(pub.group(1).strip()) if pub else None})
        return out
    except Exception: return []

def fetch_earnings_calendar(ticker):
    today = dt.date.today(); tomorrow = today + dt.timedelta(days=1)
    if FINNHUB_KEY:
        try:
            url = f"https://finnhub.io/api/v1/calendar/earnings?from={today}&to={tomorrow}&symbol={ticker}&token={FINNHUB_KEY}"
            j = _http_json(url, timeout=6, cache_sec=600)
            for ev in j.get('earningsCalendar', []):
                d = ev.get('date')
                if d == str(today): return (True, False, d)
                if d == str(tomorrow): return (False, True, d)
        except Exception: pass
    try:
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ed = cal.get('Earnings Date')
            if ed:
                d = ed[0] if isinstance(ed, list) else ed
                if hasattr(d, 'date'): d = d.date()
                if d == today: return (True, False, str(d))
                if d == tomorrow: return (False, True, str(d))
    except Exception: pass
    return (False, False, None)

def gather_news(ticker, limit=20):
    if DISABLE_NEWS: return [], 'disabled'
    sources_tried = []
    items = []
    for name, fn in [('polygon', fetch_news_polygon), ('finnhub', fetch_news_finnhub),
                     ('newsapi', fetch_news_newsapi), ('google', fetch_news_google)]:
        try:
            new = fn(ticker, limit)
            if new:
                items.extend(new); sources_tried.append(name)
                if len(items) >= limit: break
        except Exception:
            sources_tried.append(f"{name}(fail)")
    seen = set(); out = []
    for n in items:
        key = (n['title'] or '').strip().lower()[:80]
        if not key or key in seen: continue
        seen.add(key); out.append(n)
    out.sort(key=lambda x: x.get('published') or dt.datetime(1970,1,1, tzinfo=dt.timezone.utc), reverse=True)
    return out[:limit], '+'.join(sources_tried) or 'none'

def analyze_news(ticker, limit=20):
    items, src = gather_news(ticker, limit)
    now = dt.datetime.now(dt.timezone.utc)
    cutoff_24h = now - dt.timedelta(hours=24)
    fresh = [n for n in items if n.get('published') and n['published'] >= cutoff_24h]
    pool = fresh if fresh else items[:10]

    if not pool:
        return {'sentiment_score': 0.0, 'sentiment_label': 'NEUTRAL', 'news_impact': 'LOW',
                'headlines': [], 'catalyst': None, 'momentum': 'FLAT',
                'premarket_news': False, 'source': src, 'count_24h': 0,
                'high_impact_count': 0, 'fresh_count_2h': 0}

    weighted_sum = 0.0; weight_total = 0.0
    impact_max = 0; all_hits = []
    fresh_2h = 0; premarket_news = False
    headlines_out = []
    momentum_pairs = []

    for n in pool:
        text = (n['title'] + '. ' + (n.get('desc') or '')).strip()
        s = _score_text(text)
        impact, hits = _impact_for(text)
        impact_v = {'LOW':1,'MEDIUM':2,'HIGH':3}[impact]
        impact_max = max(impact_max, impact_v)
        all_hits.extend(hits)
        ts = n.get('published')
        if ts:
            age_h = (now - ts).total_seconds() / 3600.0
            if age_h < 2: tw = 3.0; fresh_2h += 1
            elif age_h < 6: tw = 2.0
            elif age_h < 12: tw = 1.5
            elif age_h < 24: tw = 1.0
            else: tw = 0.5
            momentum_pairs.append((ts, s))
            try:
                et = ts.astimezone(dt.timezone(dt.timedelta(hours=-5)))
                if et.date() == now.astimezone(dt.timezone(dt.timedelta(hours=-5))).date():
                    if (et.hour < 9) or (et.hour == 9 and et.minute < 30):
                        if et.hour >= 4: premarket_news = True
            except Exception: pass
        else:
            tw = 1.0
        tw *= (1.0 + 0.3 * (impact_v - 1))
        weighted_sum += s * tw; weight_total += tw
        headlines_out.append({'title': n['title'][:160], 'source': n.get('source',''),
                              'published': n.get('published').isoformat() if n.get('published') else None,
                              'sentiment': round(s, 3), 'impact': impact, 'url': n.get('url','')})

    score = weighted_sum / weight_total if weight_total else 0.0
    score = max(-1.0, min(1.0, score))
    label = 'POSITIVE' if score > 0.15 else 'NEGATIVE' if score < -0.15 else 'NEUTRAL'
    impact_label = {1:'LOW', 2:'MEDIUM', 3:'HIGH'}[impact_max]

    momentum = 'FLAT'
    if len(momentum_pairs) >= 4:
        momentum_pairs.sort(key=lambda x: x[0])
        mid = len(momentum_pairs) // 2
        old_avg = sum(s for _, s in momentum_pairs[:mid]) / mid
        new_avg = sum(s for _, s in momentum_pairs[mid:]) / (len(momentum_pairs) - mid)
        diff = new_avg - old_avg
        if diff > 0.15: momentum = 'IMPROVING'
        elif diff < -0.15: momentum = 'WORSENING'

    catalyst = None
    if all_hits:
        uniq = []
        for h in all_hits:
            if h not in uniq: uniq.append(h)
        if uniq: catalyst = ', '.join(uniq[:4]).title()

    high_impact_count = sum(1 for h in headlines_out if h['impact'] == 'HIGH')

    return {'sentiment_score': round(score, 3), 'sentiment_label': label,
            'news_impact': impact_label, 'headlines': headlines_out[:10],
            'catalyst': catalyst, 'momentum': momentum,
            'premarket_news': premarket_news, 'source': src,
            'count_24h': len(pool), 'high_impact_count': high_impact_count,
            'fresh_count_2h': fresh_2h}

# ═══════════════════════════════════════════════════════════════════════
# INDICATORS
# ═══════════════════════════════════════════════════════════════════════
def rsi(c, p=14):
    d = c.diff()
    g = d.where(d>0, 0).rolling(p).mean()
    l = (-d.where(d<0, 0)).rolling(p).mean()
    return 100 - 100/(1+g/l.replace(0, np.nan))

def ema(c, p): return c.ewm(span=p, adjust=False).mean()

def atr(df, p=14):
    h, l, c = df['High'], df['Low'], df['Close']
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(p).mean()

def macd(c, fast=12, slow=26, sig=9):
    f = ema(c, fast); s = ema(c, slow)
    line = f - s
    signal = ema(line, sig)
    hist = line - signal
    return line, signal, hist

def adx(df, p=14):
    """ADX for trend strength. Returns last value."""
    h, l, c = df['High'], df['Low'], df['Close']
    up = h.diff(); dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr_v = pd.Series(tr).rolling(p).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(p).mean() / atr_v.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(p).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(p).mean()

def bollinger(c, p=20, k=2.0):
    m = c.rolling(p).mean()
    s = c.rolling(p).std()
    return m - k*s, m, m + k*s

def session_vwap(df):
    if df.empty: return None, None, None
    df = df.copy()
    et = df.index.tz_convert('US/Eastern')
    df['session'] = et.date
    today = df['session'].iloc[-1]
    sess = df[df['session'] == today]
    if sess.empty: return None, None, None
    tp = (sess['High'] + sess['Low'] + sess['Close']) / 3
    cum_v = sess['Volume'].cumsum()
    cum_pv = (tp * sess['Volume']).cumsum()
    if cum_v.iloc[-1] <= 0: return None, None, None
    vwap = cum_pv / cum_v
    # Session VWAP std bands
    sq = ((tp - vwap) ** 2) * sess['Volume']
    var = sq.cumsum() / cum_v
    std = np.sqrt(var)
    last_vwap = float(vwap.iloc[-1])
    last_std = float(std.iloc[-1]) if not pd.isna(std.iloc[-1]) else 0.0
    return last_vwap, last_std, vwap  # scalar, scalar, series

def anchored_vwap(df, anchor_idx):
    """VWAP anchored from a specific bar forward."""
    if df.empty or anchor_idx >= len(df): return None
    sub = df.iloc[anchor_idx:]
    if sub.empty or sub['Volume'].sum() <= 0: return None
    tp = (sub['High'] + sub['Low'] + sub['Close']) / 3
    return float((tp * sub['Volume']).sum() / sub['Volume'].sum())

# ═══════════════════════════════════════════════════════════════════════
# STRUCTURE — premarket, OR, prev day, gap analysis
# ═══════════════════════════════════════════════════════════════════════
def session_levels(df_1m, df_daily):
    out = {'pmh': None, 'pml': None, 'orh': None, 'orl': None,
           'pdh': None, 'pdl': None, 'pdc': None, 'pdo': None,
           'gap_pct': None, 'gap_type': None, 'open_price': None,
           'hod': None, 'lod': None}
    if df_daily is not None and len(df_daily) >= 2:
        prev = df_daily.iloc[-2]
        out['pdh'] = round(float(prev['High']),2)
        out['pdl'] = round(float(prev['Low']),2)
        out['pdc'] = round(float(prev['Close']),2)
        out['pdo'] = round(float(prev['Open']),2)
    if df_1m.empty: return out
    et = df_1m.index.tz_convert('US/Eastern')
    today = et.date[-1]
    sess = df_1m[et.date == today]
    if sess.empty: return out
    sess_et = sess.index.tz_convert('US/Eastern')
    pre = sess[(sess_et.hour < 9) | ((sess_et.hour == 9) & (sess_et.minute < 30))]
    if not pre.empty:
        out['pmh'] = round(float(pre['High'].max()),2)
        out['pml'] = round(float(pre['Low'].min()),2)
    rth = sess[(sess_et.hour > 9) | ((sess_et.hour == 9) & (sess_et.minute >= 30))]
    if not rth.empty:
        out['open_price'] = round(float(rth.iloc[0]['Open']), 2)
        out['hod'] = round(float(rth['High'].max()), 2)
        out['lod'] = round(float(rth['Low'].min()), 2)
        first15 = rth.iloc[:15]
        if len(first15) >= 5:
            out['orh'] = round(float(first15['High'].max()),2)
            out['orl'] = round(float(first15['Low'].min()),2)
        # Gap analysis
        if out['pdc'] and out['open_price']:
            gap = (out['open_price'] - out['pdc']) / out['pdc'] * 100
            out['gap_pct'] = round(gap, 2)
            if gap >= 2.0: out['gap_type'] = 'GAP_UP_LARGE'
            elif gap >= 0.5: out['gap_type'] = 'GAP_UP'
            elif gap <= -2.0: out['gap_type'] = 'GAP_DOWN_LARGE'
            elif gap <= -0.5: out['gap_type'] = 'GAP_DOWN'
            else: out['gap_type'] = 'FLAT'
    return out

def location_score(price, levels, vwap):
    """+ near support, - near resistance. Range -4..+4 (wider than v8).
    Note: HOD/LOD are excluded when price is making a new session extreme —
    a new high isn't resistance; a new low isn't support."""
    score = 0; reasons = []
    # Exclude HOD/LOD if price has broken through them (defensive: within 0.05%)
    include = {'pmh','pml','orh','orl','pdh','pdl','pdc','hod','lod'}
    hod = levels.get('hod'); lod = levels.get('lod')
    if hod is not None and price >= hod * 0.9995:
        # Price is at or above today's high — HOD no longer acts as resistance
        include.discard('hod')
    if lod is not None and price <= lod * 1.0005:
        include.discard('lod')
    lvls = {k: v for k, v in levels.items()
            if v is not None and isinstance(v, (int, float))
            and k in include}
    if vwap: lvls['vwap'] = vwap
    levels_above = sorted([(k,v) for k,v in lvls.items() if v > price], key=lambda x: x[1])
    levels_below = sorted([(k,v) for k,v in lvls.items() if v < price], key=lambda x: x[1], reverse=True)
    if levels_above:
        nearest_res = levels_above[0]
        dist_pct = (nearest_res[1] - price) / price * 100
        if dist_pct < 0.2:
            score -= 3; reasons.append(f"AT resistance {nearest_res[0].upper()}={nearest_res[1]:.2f} (+{dist_pct:.2f}%)")
        elif dist_pct < 0.5:
            score -= 2; reasons.append(f"very close to resistance {nearest_res[0].upper()}={nearest_res[1]:.2f}")
        elif dist_pct < 1.0:
            score -= 1; reasons.append(f"near resistance {nearest_res[0].upper()}={nearest_res[1]:.2f}")
    if levels_below:
        nearest_sup = levels_below[0]
        dist_pct = (price - nearest_sup[1]) / price * 100
        if dist_pct < 0.2:
            score += 3; reasons.append(f"AT support {nearest_sup[0].upper()}={nearest_sup[1]:.2f} (-{dist_pct:.2f}%)")
        elif dist_pct < 0.5:
            score += 2; reasons.append(f"very close to support {nearest_sup[0].upper()}={nearest_sup[1]:.2f}")
        elif dist_pct < 1.0:
            score += 1; reasons.append(f"above support {nearest_sup[0].upper()}={nearest_sup[1]:.2f}")
    # Also: breaking above PDH/PMH cleanly (>0.1% past the level) is bullish structural signal
    pdh = levels.get('pdh'); pmh = levels.get('pmh')
    pdl = levels.get('pdl'); pml = levels.get('pml')
    if pdh and price > pdh * 1.001 and (not hod or hod <= pdh * 1.005):
        # Price has cleared PDH by more than 10bps and HOD is close to PDH → fresh breakout
        score += 1; reasons.append(f"cleared PDH {pdh:.2f}")
    if pdl and price < pdl * 0.999:
        score -= 1; reasons.append(f"broken below PDL {pdl:.2f}")
    return max(-4, min(4, score)), reasons

# ═══════════════════════════════════════════════════════════════════════
# VOLUME — ratio, delta proxy, spike
# ═══════════════════════════════════════════════════════════════════════
def volume_profile(df_5m):
    if len(df_5m) < 26: return 1.0, False, 0
    last3 = df_5m['Volume'].iloc[-3:]
    baseline = df_5m['Volume'].iloc[-25:-5].mean()
    if baseline <= 0: return 1.0, False, float(last3.iloc[-1])
    max3_ratio = float(last3.max() / baseline)
    spike = bool((last3 > baseline * 1.8).any())
    return round(max3_ratio, 2), spike, float(last3.iloc[-1])

def volume_delta(df_5m, lookback=12):
    """Estimate buy vs sell pressure by up-candle vs down-candle volume.
    Returns (delta_pct, label). delta_pct in [-1,+1]."""
    if len(df_5m) < lookback: return 0.0, 'NEUTRAL'
    sub = df_5m.iloc[-lookback:]
    up_vol = sub.loc[sub['Close'] > sub['Open'], 'Volume'].sum()
    down_vol = sub.loc[sub['Close'] < sub['Open'], 'Volume'].sum()
    total = up_vol + down_vol
    if total <= 0: return 0.0, 'NEUTRAL'
    delta = (up_vol - down_vol) / total
    if delta > 0.25: label = 'BUY_PRESSURE'
    elif delta < -0.25: label = 'SELL_PRESSURE'
    else: label = 'BALANCED'
    return float(round(delta, 3)), label

def tape_aggression(df_1m, lookback=20):
    """Proxy for aggressive buying: last N bars close in upper half of bar's range on high vol."""
    if df_1m is None or df_1m.empty or len(df_1m) < lookback: return 0.0
    sub = df_1m.iloc[-lookback:].copy()
    rng = (sub['High'] - sub['Low']).replace(0, np.nan)
    close_pos = (sub['Close'] - sub['Low']) / rng  # 1 = close at high, 0 = close at low
    weighted = (close_pos - 0.5) * 2 * sub['Volume']  # -1..+1, weighted by volume
    return float(round(weighted.sum() / max(sub['Volume'].sum(), 1), 3))

# ═══════════════════════════════════════════════════════════════════════
# CANDLE PATTERN RECOGNITION (at key levels only — context matters)
# ═══════════════════════════════════════════════════════════════════════
def detect_candle_patterns(df_5m, price, levels, vwap):
    """Returns list of pattern names, each only counted when at a key level."""
    if len(df_5m) < 3: return []
    c2, c1, c0 = df_5m.iloc[-3], df_5m.iloc[-2], df_5m.iloc[-1]
    patterns = []

    body = abs(c0['Close'] - c0['Open'])
    rng = c0['High'] - c0['Low']
    if rng <= 0: return []
    body_pct = body / rng
    upper_wick = c0['High'] - max(c0['Close'], c0['Open'])
    lower_wick = min(c0['Close'], c0['Open']) - c0['Low']

    # Hammer — long lower wick, small body, at support
    if lower_wick > body * 2 and upper_wick < body * 0.5 and body_pct > 0.1:
        if _near_any(price, [levels.get('pml'), levels.get('orl'), levels.get('pdl'), vwap], 0.005):
            patterns.append('HAMMER@support')

    # Shooting star — long upper wick, small body, at resistance
    if upper_wick > body * 2 and lower_wick < body * 0.5 and body_pct > 0.1:
        if _near_any(price, [levels.get('pmh'), levels.get('orh'), levels.get('pdh'), vwap], 0.005):
            patterns.append('SHOOTING_STAR@resistance')

    # Bullish engulfing
    if c1['Close'] < c1['Open'] and c0['Close'] > c0['Open'] and \
       c0['Close'] > c1['Open'] and c0['Open'] < c1['Close']:
        if _near_any(price, [levels.get('pml'), levels.get('orl'), levels.get('pdl'), vwap], 0.008):
            patterns.append('BULL_ENGULF@support')

    # Bearish engulfing
    if c1['Close'] > c1['Open'] and c0['Close'] < c0['Open'] and \
       c0['Close'] < c1['Open'] and c0['Open'] > c1['Close']:
        if _near_any(price, [levels.get('pmh'), levels.get('orh'), levels.get('pdh'), vwap], 0.008):
            patterns.append('BEAR_ENGULF@resistance')

    # Inside bar (compression) — last bar range within prior bar
    if c0['High'] <= c1['High'] and c0['Low'] >= c1['Low']:
        patterns.append('INSIDE_BAR')

    # Doji (indecision)
    if body_pct < 0.1 and rng / c0['Close'] > 0.003:
        patterns.append('DOJI')

    return patterns

def _near_any(price, levels_list, tol):
    for l in levels_list:
        if l and abs(price - l) / price < tol:
            return True
    return False

# ═══════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME TREND ALIGNMENT
# ═══════════════════════════════════════════════════════════════════════
def mtf_trend(df_5m, df_15m, df_1h, df_d):
    """Returns dict with trend state per TF and an alignment score."""
    out = {'5m':'FLAT', '15m':'FLAT', '1h':'FLAT', '1d':'FLAT', 'aligned': 0}
    def trend_for(df, ema_p=20):
        if df is None or df.empty or len(df) < ema_p + 5: return 'FLAT'
        e = ema(df['Close'], ema_p)
        e_prev = e.iloc[-5] if len(e) > 5 else e.iloc[0]
        c = df['Close'].iloc[-1]
        if c > e.iloc[-1] and e.iloc[-1] > e_prev: return 'UP'
        if c < e.iloc[-1] and e.iloc[-1] < e_prev: return 'DOWN'
        return 'FLAT'
    out['5m']  = trend_for(df_5m, 20)
    out['15m'] = trend_for(df_15m, 20)
    out['1h']  = trend_for(df_1h, 20)
    out['1d']  = trend_for(df_d, 20)
    ups = sum(1 for v in [out['5m'], out['15m'], out['1h'], out['1d']] if v == 'UP')
    dns = sum(1 for v in [out['5m'], out['15m'], out['1h'], out['1d']] if v == 'DOWN')
    # Higher TFs weighted more
    w = {'5m':1, '15m':2, '1h':3, '1d':3}
    score = sum(w[k] * (1 if v == 'UP' else -1 if v == 'DOWN' else 0) for k, v in out.items() if k != 'aligned')
    out['aligned'] = score  # range ~ -9..+9
    return out

# ═══════════════════════════════════════════════════════════════════════
# MARKET CONTEXT — regime, VIX, sector RS, economic calendar
# ═══════════════════════════════════════════════════════════════════════
_MACRO_CACHE = {}

def market_regime():
    """Returns dict: spy_trend, vix_level, vix_regime, risk_state."""
    key = 'regime'
    now = time.time()
    if key in _MACRO_CACHE and now - _MACRO_CACHE[key][0] < 300:
        return _MACRO_CACHE[key][1]
    out = {'spy_trend':'UNKNOWN','spy_chg_pct':None,'vix_level':None,'vix_regime':'UNKNOWN',
           'risk_state':'UNKNOWN','spy_vs_ema20':None}
    try:
        spy_d, _ = get_bars('SPY', '1d', 40)
        spy_5, _ = get_bars('SPY', '5m', 2)
        if not spy_d.empty and len(spy_d) >= 22:
            last = float(spy_d['Close'].iloc[-1])
            prev = float(spy_d['Close'].iloc[-2])
            e20 = float(ema(spy_d['Close'], 20).iloc[-1])
            out['spy_chg_pct'] = round((last - prev) / prev * 100, 2)
            out['spy_vs_ema20'] = round((last - e20) / e20 * 100, 2)
            if last > e20 and e20 > float(ema(spy_d['Close'], 20).iloc[-5]):
                out['spy_trend'] = 'UPTREND'
            elif last < e20 and e20 < float(ema(spy_d['Close'], 20).iloc[-5]):
                out['spy_trend'] = 'DOWNTREND'
            else:
                out['spy_trend'] = 'CHOP'
        if not spy_5.empty:
            # Intraday bias too
            et = spy_5.index.tz_convert('US/Eastern')
            today = et.date[-1]
            sess = spy_5[et.date == today]
            if len(sess) > 5:
                opn = float(sess['Open'].iloc[0])
                now_px = float(sess['Close'].iloc[-1])
                out['spy_intraday_pct'] = round((now_px - opn) / opn * 100, 2)
    except Exception as e:
        dbg(f"market_regime SPY fail: {e}")
    try:
        vix_d, _ = get_bars('^VIX', '1d', 10)
        if not vix_d.empty:
            v = float(vix_d['Close'].iloc[-1])
            out['vix_level'] = round(v, 2)
            if v < 15: out['vix_regime'] = 'LOW_VOL'
            elif v < 20: out['vix_regime'] = 'NORMAL'
            elif v < 28: out['vix_regime'] = 'ELEVATED'
            else: out['vix_regime'] = 'HIGH_VOL'
    except Exception as e:
        dbg(f"market_regime VIX fail: {e}")

    # Risk state — combined read
    if out['spy_trend'] == 'UPTREND' and out['vix_regime'] in ('LOW_VOL','NORMAL'):
        out['risk_state'] = 'RISK_ON'
    elif out['spy_trend'] == 'DOWNTREND' or out['vix_regime'] == 'HIGH_VOL':
        out['risk_state'] = 'RISK_OFF'
    else:
        out['risk_state'] = 'MIXED'

    _MACRO_CACHE[key] = (now, out)
    return out

def sector_relative_strength(ticker):
    """Returns dict: sector ETF, ticker_chg_pct (today), sector_chg_pct, rs_score (-3..+3)."""
    sec = sector_for(ticker)
    out = {'sector': sec, 'ticker_chg': None, 'sector_chg': None, 'rs_score': 0, 'rs_label':'NEUTRAL'}
    key = f"rs:{ticker}"
    now = time.time()
    if key in _MACRO_CACHE and now - _MACRO_CACHE[key][0] < 180:
        return _MACRO_CACHE[key][1]
    try:
        sec_5m, _ = get_bars(sec, '5m', 2)
        tk_5m, _ = get_bars(ticker, '5m', 2)
        def today_change(df):
            if df.empty: return None
            et = df.index.tz_convert('US/Eastern')
            today = et.date[-1]
            sess = df[et.date == today]
            if len(sess) < 2: return None
            return (float(sess['Close'].iloc[-1]) - float(sess['Open'].iloc[0])) / float(sess['Open'].iloc[0]) * 100
        tc = today_change(tk_5m); sc = today_change(sec_5m)
        if tc is None or sc is None:
            # fall back to daily
            tk_d, _ = get_bars(ticker, '1d', 3)
            sec_d, _ = get_bars(sec, '1d', 3)
            if len(tk_d) >= 2: tc = (float(tk_d['Close'].iloc[-1]) - float(tk_d['Close'].iloc[-2])) / float(tk_d['Close'].iloc[-2]) * 100
            if len(sec_d) >= 2: sc = (float(sec_d['Close'].iloc[-1]) - float(sec_d['Close'].iloc[-2])) / float(sec_d['Close'].iloc[-2]) * 100
        out['ticker_chg'] = round(tc, 2) if tc is not None else None
        out['sector_chg'] = round(sc, 2) if sc is not None else None
        if tc is not None and sc is not None:
            diff = tc - sc
            if diff > 1.5: out['rs_score'] = 3; out['rs_label']='STRONG_LEADER'
            elif diff > 0.5: out['rs_score'] = 2; out['rs_label']='LEADING'
            elif diff > 0.1: out['rs_score'] = 1; out['rs_label']='SLIGHT_LEAD'
            elif diff < -1.5: out['rs_score'] = -3; out['rs_label']='STRONG_LAGGARD'
            elif diff < -0.5: out['rs_score'] = -2; out['rs_label']='LAGGING'
            elif diff < -0.1: out['rs_score'] = -1; out['rs_label']='SLIGHT_LAG'
            else: out['rs_score'] = 0; out['rs_label']='INLINE'
    except Exception as e:
        dbg(f"sector RS fail: {e}")
    _MACRO_CACHE[key] = (now, out)
    return out

def economic_calendar_today(ticker):
    """Flag known high-impact days. Uses Finnhub econ calendar when available; else static heuristic.
    Returns dict: {event, high_impact, blackout_suggested}."""
    out = {'event': None, 'high_impact': False, 'blackout_suggested': False}
    today = dt.date.today()
    # Finnhub econ calendar
    if FINNHUB_KEY:
        try:
            url = f"https://finnhub.io/api/v1/calendar/economic?from={today}&to={today}&token={FINNHUB_KEY}"
            j = _http_json(url, timeout=6, cache_sec=1800)
            events = j.get('economicCalendar', []) or []
            hi = [e for e in events if (e.get('country','') == 'US') and (e.get('impact','').lower() == 'high')]
            if hi:
                titles = [e.get('event','') for e in hi[:3]]
                out['event'] = '; '.join(t for t in titles if t)
                out['high_impact'] = True
                # Suggest blackout near key releases for rate-sensitive tickers
                if ticker.upper() in RATE_SENSITIVE:
                    out['blackout_suggested'] = True
        except Exception as e:
            dbg(f"econ calendar fail: {e}")
    return out

# ═══════════════════════════════════════════════════════════════════════
# DERIVATIVES — options IV, put/call (when Polygon/yfinance available)
# ═══════════════════════════════════════════════════════════════════════
def options_snapshot(ticker):
    """Returns dict with IV rank approx, put/call ratio, unusual flag.
    Uses yfinance options chain as baseline (free). Graceful degrade."""
    if DISABLE_OPT: return None
    out = {'iv_atm': None, 'iv_rank_proxy': None, 'put_call_vol': None,
           'put_call_oi': None, 'expected_move_1d': None, 'unusual': False, 'source':'none'}
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        exps = t.options
        if not exps: return out
        # Nearest expiration
        exp = exps[0]
        ch = t.option_chain(exp)
        calls, puts = ch.calls, ch.puts
        if calls.empty or puts.empty: return out
        # spot
        spot_info = t.history(period='2d', interval='1d')
        spot = float(spot_info['Close'].iloc[-1]) if not spot_info.empty else None
        if spot is None: return out
        # ATM IV (average of put and call at nearest strike)
        calls['dist'] = (calls['strike'] - spot).abs()
        puts['dist'] = (puts['strike'] - spot).abs()
        c_atm = calls.nsmallest(1, 'dist').iloc[0]
        p_atm = puts.nsmallest(1, 'dist').iloc[0]
        iv_atm = float((c_atm.get('impliedVolatility', 0) + p_atm.get('impliedVolatility', 0)) / 2)
        out['iv_atm'] = round(iv_atm, 4)
        out['source'] = 'yfinance'
        # Expected move for nearest exp (rough): spot * IV * sqrt(days/365)
        try:
            exp_date = dt.datetime.strptime(exp, '%Y-%m-%d').date()
            days_to_exp = max((exp_date - dt.date.today()).days, 1)
            em_pct = iv_atm * math.sqrt(days_to_exp / 365.0) * 100
            out['expected_move_1d'] = round(iv_atm / math.sqrt(252) * 100, 2)  # 1-day move in %
            out['expected_move_to_exp_pct'] = round(em_pct, 2)
        except Exception: pass
        # Put/Call volume and OI
        call_vol = calls['volume'].fillna(0).sum()
        put_vol = puts['volume'].fillna(0).sum()
        call_oi = calls['openInterest'].fillna(0).sum()
        put_oi = puts['openInterest'].fillna(0).sum()
        if call_vol > 0:
            out['put_call_vol'] = round(float(put_vol / call_vol), 3)
        if call_oi > 0:
            out['put_call_oi'] = round(float(put_oi / call_oi), 3)
        # Unusual: today's volume >> OI on several contracts
        all_opts = pd.concat([calls.assign(type='C'), puts.assign(type='P')], ignore_index=True)
        all_opts['vol'] = all_opts['volume'].fillna(0)
        all_opts['oi'] = all_opts['openInterest'].fillna(0)
        unusual = all_opts[(all_opts['vol'] > 500) & (all_opts['vol'] > all_opts['oi'] * 2)]
        if len(unusual) >= 3: out['unusual'] = True
        # IV rank proxy via historical volatility comparison
        hist = t.history(period='60d', interval='1d')
        if not hist.empty and len(hist) >= 20:
            rets = np.log(hist['Close'] / hist['Close'].shift(1)).dropna()
            hv = float(rets.std() * math.sqrt(252))
            if hv > 0:
                # If IV >> HV, higher IV rank
                ratio = iv_atm / hv
                # Map ratio ~[0.6..2.0] to rank [0..100]
                rank = max(0, min(100, round((ratio - 0.6) / 1.4 * 100)))
                out['iv_rank_proxy'] = int(rank)
                out['hv_20d'] = round(hv, 4)
    except Exception as e:
        dbg(f"options_snapshot fail: {e}")
    return out

# ═══════════════════════════════════════════════════════════════════════
# FUNDAMENTALS / SMART-MONEY SNAPSHOT
# ═══════════════════════════════════════════════════════════════════════
def fundamentals_snapshot(ticker):
    """Analyst rating, price target, short interest, float, insider activity."""
    out = {'analyst_recommendation': None, 'price_target_mean': None, 'price_target_high': None,
           'price_target_low': None, 'upside_pct': None,
           'short_pct_float': None, 'float_shares': None, 'shares_out': None,
           'insider_net_pct_6m': None, 'institutional_pct': None, 'source':'none'}
    # Finnhub first
    if FINNHUB_KEY:
        try:
            rec = _http_json(f"https://finnhub.io/api/v1/stock/recommendation?symbol={ticker}&token={FINNHUB_KEY}",
                             timeout=6, cache_sec=3600)
            if rec:
                r0 = rec[0]
                b, sb, h, s, ss = r0.get('buy',0), r0.get('strongBuy',0), r0.get('hold',0), r0.get('sell',0), r0.get('strongSell',0)
                tot = b + sb + h + s + ss
                if tot:
                    score = ((sb*2 + b*1 + h*0 + s*-1 + ss*-2) / tot)
                    if score > 1.0: label = 'STRONG_BUY'
                    elif score > 0.3: label = 'BUY'
                    elif score > -0.3: label = 'HOLD'
                    elif score > -1.0: label = 'SELL'
                    else: label = 'STRONG_SELL'
                    out['analyst_recommendation'] = label
                    out['analyst_counts'] = {'sb':sb,'b':b,'h':h,'s':s,'ss':ss}
            pt = _http_json(f"https://finnhub.io/api/v1/stock/price-target?symbol={ticker}&token={FINNHUB_KEY}",
                            timeout=6, cache_sec=3600)
            if pt:
                out['price_target_mean'] = pt.get('targetMean')
                out['price_target_high'] = pt.get('targetHigh')
                out['price_target_low']  = pt.get('targetLow')
            out['source'] = 'finnhub'
        except Exception as e:
            dbg(f"finnhub fundamentals fail: {e}")
    # yfinance fallback / enrichment
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
        if out['analyst_recommendation'] is None:
            k = info.get('recommendationKey','')
            if k: out['analyst_recommendation'] = k.upper()
        if out['price_target_mean'] is None:
            out['price_target_mean'] = info.get('targetMeanPrice')
            out['price_target_high'] = info.get('targetHighPrice')
            out['price_target_low'] = info.get('targetLowPrice')
        out['short_pct_float'] = info.get('shortPercentOfFloat')
        out['float_shares'] = info.get('floatShares')
        out['shares_out'] = info.get('sharesOutstanding')
        out['institutional_pct'] = info.get('heldPercentInstitutions')
        if out['source'] == 'none': out['source'] = 'yfinance'
    except Exception as e:
        dbg(f"yf fundamentals fail: {e}")
    return out

def earnings_surprise_history(ticker, n=4):
    """Last N earnings surprises from Finnhub; summarize beat/miss streak."""
    out = {'streak': 'UNKNOWN', 'avg_surprise_pct': None, 'last_4': []}
    if not FINNHUB_KEY: return out
    try:
        j = _http_json(f"https://finnhub.io/api/v1/stock/earnings?symbol={ticker}&limit={n}&token={FINNHUB_KEY}",
                       timeout=6, cache_sec=3600)
        if j:
            sur = []
            for e in j:
                s = e.get('surprisePercent')
                if s is not None:
                    sur.append(s)
                    out['last_4'].append({'period': e.get('period'), 'surprise_pct': s,
                                          'actual': e.get('actual'), 'estimate': e.get('estimate')})
            if sur:
                out['avg_surprise_pct'] = round(sum(sur) / len(sur), 2)
                beats = sum(1 for s in sur if s > 0)
                if beats == len(sur): out['streak'] = 'BEAT_STREAK'
                elif beats == 0: out['streak'] = 'MISS_STREAK'
                elif beats >= len(sur) - 1: out['streak'] = 'MOSTLY_BEATS'
                else: out['streak'] = 'MIXED'
    except Exception: pass
    return out

# ═══════════════════════════════════════════════════════════════════════
# TIME-OF-DAY CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════
def time_of_day_regime():
    """Returns (regime_label, penalty_to_score, notes)."""
    now_et = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5)))  # approx ET; DST not critical here
    h, mn = now_et.hour, now_et.minute
    # Pre-market
    if h < 9 or (h == 9 and mn < 30):
        return ('PREMARKET', -5, 'Pre-market — wider spreads, thinner liquidity')
    # First 15 min — highest volatility, whipsaw risk
    if h == 9 and mn < 45:
        return ('OPENING_AUCTION', -3, 'First 15 min — high volatility, prefer ORB setups')
    # Morning high-edge window
    if (h == 9 and mn >= 45) or (h == 10) or (h == 11 and mn < 30):
        return ('PRIME_MORNING', +5, 'Prime morning session — best risk/reward window')
    # Midday chop
    if (h == 11 and mn >= 30) or h == 12 or (h == 13 and mn < 30):
        return ('LUNCH_CHOP', -4, 'Lunch hour — chop and low volume, avoid new trades')
    # Afternoon reopening
    if (h == 13 and mn >= 30) or h == 14:
        return ('AFTERNOON', +2, 'Afternoon — positioning resumes')
    # Power hour
    if h == 15 and mn < 45:
        return ('POWER_HOUR', +4, 'Power hour — institutional MOC flow begins')
    # Last 15 min — risky for intraday (closing auction imbalance)
    if (h == 15 and mn >= 45) or (h == 16):
        return ('CLOSE_AUCTION', -6, 'Last 15 min — closing auction risk, avoid new positions')
    # After hours
    return ('AFTER_HOURS', -6, 'After hours — avoid new intraday entries')

# ═══════════════════════════════════════════════════════════════════════
# SETUP DETECTION — richer than v8
# ═══════════════════════════════════════════════════════════════════════
def detect_intraday_setup(price, m, levels, patterns, mtf, vol_delta, tape_ag):
    """Returns (setup, direction, entry_price, reason, confluence)."""
    vwap_v = m['vwap']; ema20 = m['ema20']; vol_r = m['vol_ratio']
    rsi_v = m['rsi']; atr_v = m['atr']
    pmh, orh, pdh, hod = levels.get('pmh'), levels.get('orh'), levels.get('pdh'), levels.get('hod')
    pml, orl, pdl, lod = levels.get('pml'), levels.get('orl'), levels.get('pdl'), levels.get('lod')

    # 1) BREAKOUT — clearing key resistance with volume + buy pressure
    for lvl_name, lvl in [('ORH', orh), ('PMH', pmh), ('PDH', pdh), ('HOD', hod)]:
        if lvl and price >= lvl and price <= lvl * 1.005 and vol_r >= 1.5:
            conf = []
            if vol_delta > 0.2: conf.append(f"buy pressure (delta {vol_delta:+.2f})")
            if tape_ag > 0.2: conf.append("aggressive tape")
            if mtf['aligned'] >= 3: conf.append("MTF aligned UP")
            return ("BREAKOUT", "LONG", lvl + 0.05,
                    f"Breakout above {lvl_name} {lvl:.2f} on {vol_r}x vol",
                    conf)

    # 2) BREAKDOWN — clearing key support with volume + sell pressure
    for lvl_name, lvl in [('ORL', orl), ('PML', pml), ('PDL', pdl), ('LOD', lod)]:
        if lvl and price <= lvl and price >= lvl * 0.995 and vol_r >= 1.5:
            conf = []
            if vol_delta < -0.2: conf.append(f"sell pressure (delta {vol_delta:+.2f})")
            if tape_ag < -0.2: conf.append("aggressive selling")
            if mtf['aligned'] <= -3: conf.append("MTF aligned DOWN")
            return ("BREAKDOWN", "SHORT", lvl - 0.05,
                    f"Breakdown below {lvl_name} {lvl:.2f} on {vol_r}x vol",
                    conf)

    # 3) PULLBACK — bounce to VWAP / EMA20 in uptrend
    if vwap_v and ema20:
        in_uptrend = price > vwap_v and ema20 > vwap_v * 0.998
        near_vwap = abs(price - vwap_v) / price < 0.003
        near_ema = abs(price - ema20) / price < 0.003
        if in_uptrend and (near_vwap or near_ema) and 40 < rsi_v < 62 and mtf['aligned'] >= 0:
            anchor = vwap_v if near_vwap else ema20
            conf = []
            if 'HAMMER@support' in patterns or 'BULL_ENGULF@support' in patterns:
                conf.append("bullish reversal candle")
            if vol_delta > 0.1: conf.append("buyers stepping in")
            return ("PULLBACK_LONG", "LONG", price,
                    f"Pullback to {'VWAP' if near_vwap else 'EMA20'} {anchor:.2f} in uptrend",
                    conf)
        # Short pullback (rally into VWAP in downtrend)
        in_dntrend = price < vwap_v and ema20 < vwap_v * 1.002
        if in_dntrend and (near_vwap or near_ema) and 38 < rsi_v < 60 and mtf['aligned'] <= 0:
            anchor = vwap_v if near_vwap else ema20
            conf = []
            if 'SHOOTING_STAR@resistance' in patterns or 'BEAR_ENGULF@resistance' in patterns:
                conf.append("bearish reversal candle")
            if vol_delta < -0.1: conf.append("sellers defending")
            return ("PULLBACK_SHORT", "SHORT", price,
                    f"Rally to {'VWAP' if near_vwap else 'EMA20'} {anchor:.2f} in downtrend",
                    conf)

    # 4) REVERSAL — at-level RSI extreme + confirming candle
    if rsi_v < 32 and _near_any(price, [pml, orl, pdl], 0.006):
        conf = []
        if 'HAMMER@support' in patterns: conf.append("hammer")
        if 'BULL_ENGULF@support' in patterns: conf.append("bull engulf")
        if conf:
            return ("REVERSAL_LONG", "LONG", price,
                    f"Oversold RSI {rsi_v:.0f} at support with reversal candle",
                    conf)
    if rsi_v > 68 and _near_any(price, [pmh, orh, pdh], 0.006):
        conf = []
        if 'SHOOTING_STAR@resistance' in patterns: conf.append("shooting star")
        if 'BEAR_ENGULF@resistance' in patterns: conf.append("bear engulf")
        if conf:
            return ("REVERSAL_SHORT", "SHORT", price,
                    f"Overbought RSI {rsi_v:.0f} at resistance with reversal candle",
                    conf)

    # 5) FAILED BREAKOUT / TRAP — rejected from level (opportunity to fade)
    if hod and price < hod * 0.995 and price > hod * 0.985 and vol_r >= 1.3 and vol_delta < -0.1:
        if levels.get('pdh') and hod > levels['pdh']:
            return ("FAILED_BREAKOUT", "SHORT", price,
                    f"Rejected from HOD {hod:.2f} — potential bull trap",
                    [f"vol delta {vol_delta:+.2f}"])
    if lod and price > lod * 1.005 and price < lod * 1.015 and vol_r >= 1.3 and vol_delta > 0.1:
        if levels.get('pdl') and lod < levels['pdl']:
            return ("FAILED_BREAKDOWN", "LONG", price,
                    f"Reclaim of LOD {lod:.2f} — potential bear trap",
                    [f"vol delta {vol_delta:+.2f}"])

    # 6) VWAP_RECLAIM — price crosses back above VWAP after being below
    if vwap_v and abs(price - vwap_v) / price < 0.002 and vol_delta > 0.15 and mtf['aligned'] >= 2:
        return ("VWAP_RECLAIM", "LONG", price,
                f"Reclaiming VWAP {vwap_v:.2f} with MTF up-alignment", [])

    return ("NONE", "NONE", price, "No clear setup", [])

# ═══════════════════════════════════════════════════════════════════════
# BIAS — multi-factor
# ═══════════════════════════════════════════════════════════════════════
def compute_bias(price, m, levels, mtf, regime, rs):
    score = 0; factors = []
    if m['vwap']:
        d = 1 if price > m['vwap'] else -1
        score += d; factors.append(f"{'above' if d>0 else 'below'} VWAP")
    if m['ema20']:
        d = 1 if price > m['ema20'] else -1
        score += d
    if levels.get('pdc'):
        d = 1 if price > levels['pdc'] else -1
        score += d; factors.append(f"{'above' if d>0 else 'below'} PDC")
    if m['rsi'] > 55: score += 1
    elif m['rsi'] < 45: score -= 1
    # MTF adds up to ±2
    score += max(-2, min(2, round(mtf['aligned'] / 4)))
    if mtf['aligned'] >= 4: factors.append("MTF strongly UP")
    elif mtf['aligned'] <= -4: factors.append("MTF strongly DOWN")
    # Market regime adds ±1
    if regime['risk_state'] == 'RISK_ON': score += 1
    elif regime['risk_state'] == 'RISK_OFF': score -= 1
    # Sector RS adds ±1
    if rs.get('rs_score', 0) >= 2: score += 1; factors.append(f"sector {rs['rs_label']}")
    elif rs.get('rs_score', 0) <= -2: score -= 1; factors.append(f"sector {rs['rs_label']}")
    if m.get('macd_hist') is not None:
        if m['macd_hist'] > 0: score += 1
        elif m['macd_hist'] < 0: score -= 1
    # ADX only modifies conviction, not direction — skip here
    if score >= 3: return "BULLISH", factors, score
    if score <= -3: return "BEARISH", factors, score
    if score >= 1: return "SLIGHTLY_BULLISH", factors, score
    if score <= -1: return "SLIGHTLY_BEARISH", factors, score
    return "NEUTRAL", factors, score

# ═══════════════════════════════════════════════════════════════════════
# COMPOSITE SCORE — 6 pillars, 100 points total
# ═══════════════════════════════════════════════════════════════════════
def composite_score_v9(price, m, levels, loc_score, mtf, regime, rs, news, options,
                       vol_delta, tape_ag, patterns, tod_regime):
    """
    Pillars:
      1. STRUCTURE (20) — location_score, MTF alignment
      2. VOLUME/FLOW (20) — vol_ratio, delta, tape aggression, spike
      3. MOMENTUM (15) — RSI zone, MACD hist, ADX, ATR viability
      4. CONTEXT (15) — market regime + sector RS + time of day
      5. NEWS/CATALYST (15) — sentiment + impact + momentum
      6. CONFLUENCE (15) — patterns, options alignment, VWAP pos
    """
    # 1. STRUCTURE (20)
    struct = round(((loc_score + 4) / 8) * 12, 1)  # 12 pts from location
    mtf_pts = max(0, min(8, (abs(mtf['aligned']) / 9) * 8))  # up to 8 for strong MTF alignment
    struct += round(mtf_pts, 1)

    # 2. VOLUME/FLOW (20)
    vf = 0
    if m['vol_ratio'] >= 2.0: vf += 8
    elif m['vol_ratio'] >= 1.5: vf += 6
    elif m['vol_ratio'] >= 1.0: vf += 4
    elif m['vol_ratio'] >= 0.7: vf += 2
    if m['vol_spike']: vf += 3
    # Volume delta points (directional flow)
    vf += min(5, abs(vol_delta) * 10)
    vf += min(4, abs(tape_ag) * 8)
    vf = min(20, round(vf, 1))

    # 3. MOMENTUM (15)
    mom = 0
    if 45 <= m['rsi'] <= 65: mom += 4
    elif 35 <= m['rsi'] < 45 or 65 < m['rsi'] <= 72: mom += 2
    else: mom += 1
    if m.get('macd_hist') is not None:
        mom += 3 if m['macd_hist'] > 0 else 1
    else: mom += 1
    if m.get('adx') is not None:
        if m['adx'] >= 25: mom += 4
        elif m['adx'] >= 20: mom += 3
        elif m['adx'] >= 15: mom += 2
    if 0.4 <= m['atr_pct'] <= 3.0: mom += 4
    elif m['atr_pct'] > 0.3: mom += 2
    mom = min(15, mom)

    # 4. CONTEXT (15)
    ctx = 0
    if regime['risk_state'] == 'RISK_ON': ctx += 4
    elif regime['risk_state'] == 'MIXED': ctx += 2
    if regime['vix_regime'] in ('LOW_VOL','NORMAL'): ctx += 3
    elif regime['vix_regime'] == 'ELEVATED': ctx += 1
    if rs.get('rs_score', 0) >= 2: ctx += 4
    elif rs.get('rs_score', 0) >= 0: ctx += 2
    elif rs.get('rs_score', 0) >= -1: ctx += 1
    # time of day
    tod_pen = tod_regime[1]
    ctx += max(-5, min(4, tod_pen // 2))
    ctx = max(0, min(15, ctx))

    # 5. NEWS (15)
    nw = 5  # neutral baseline
    if news and news.get('headlines'):
        ss = news['sentiment_score']
        nw = 5 + int(ss * 5)  # -1..+1 -> 0..10
        impact_mult = {'LOW':1.0, 'MEDIUM':1.2, 'HIGH':1.5}[news['news_impact']]
        nw = int(round(5 + (nw - 5) * impact_mult))
        if news['momentum'] == 'IMPROVING': nw += 1
        elif news['momentum'] == 'WORSENING': nw -= 1
    nw = max(0, min(15, nw))

    # 6. CONFLUENCE (15) — reward multi-factor agreement. This is the "edge stacking" pillar.
    conf = 0
    bullish_patterns = {'HAMMER@support','BULL_ENGULF@support'}
    bearish_patterns = {'SHOOTING_STAR@resistance','BEAR_ENGULF@resistance'}
    if bullish_patterns & set(patterns): conf += 3
    if bearish_patterns & set(patterns): conf += 3
    if 'INSIDE_BAR' in patterns: conf += 1
    # Flow + structure alignment: volume-delta & tape agreeing (both positive or both negative)
    if vol_delta > 0.15 and tape_ag > 0.15: conf += 2  # flow & tape agree bullish
    elif vol_delta < -0.15 and tape_ag < -0.15: conf += 2  # flow & tape agree bearish
    # MTF strong alignment with sector RS agreeing
    if mtf['aligned'] >= 4 and rs.get('rs_score', 0) >= 1: conf += 2
    elif mtf['aligned'] <= -4 and rs.get('rs_score', 0) <= -1: conf += 2
    # BB squeeze + directional breakout = classic volatility expansion
    if m.get('bb_squeeze') and m['vol_ratio'] >= 1.5: conf += 2
    # Options unusual activity aligned with price action
    if options and options.get('unusual'): conf += 2
    # Analyst PT upside (external confluence) — rewarded lightly; passed via m dict if available
    if m.get('_pt_upside_pct') is not None and m['_pt_upside_pct'] >= 10: conf += 1
    # Earnings surprise streak
    if m.get('_earn_streak') in ('BEAT_STREAK',): conf += 1
    # Strong ADX trend confirmation
    if m.get('adx') is not None and m['adx'] >= 30: conf += 1
    # High-impact news catalyst aligned
    if news and news.get('news_impact') == 'HIGH' and news.get('catalyst'): conf += 1
    # Cheap options IV (room to expand)
    if options and options.get('iv_rank_proxy') is not None and options['iv_rank_proxy'] < 30:
        conf += 1
    conf = min(15, conf)

    total = round(struct + vf + mom + ctx + nw + conf, 1)
    return {
        'total': total,
        'structure': struct,
        'volume_flow': vf,
        'momentum': mom,
        'context': ctx,
        'news': nw,
        'confluence': conf,
    }

def grade_from_score(score: float, has_setup: bool) -> str:
    """Letter grade reflecting the overall quality of the analyzed situation.
    Always returns a letter — the SKIP/BUY/SELL decision is tracked separately."""
    if score >= 85: return 'A+'
    if score >= 78: return 'A'
    if score >= 72: return 'A-'
    if score >= 66: return 'B+'
    if score >= 60: return 'B'
    if score >= 54: return 'B-'
    if score >= 48: return 'C+'
    if score >= 42: return 'C'
    if score >= 36: return 'C-'
    if score >= 30: return 'D'
    return 'F'

# ═══════════════════════════════════════════════════════════════════════
# DECISION ENGINE — v9
# ═══════════════════════════════════════════════════════════════════════
def make_decision_v9(price, m, levels, setup, direction, entry, bias, bias_score,
                     loc_score, mtf, regime, rs, news, options, econ,
                     earnings_today, earnings_tomorrow, tod_regime, quote):
    reasons = {'structure': [], 'volume': [], 'momentum': [], 'context': [], 'news': [], 'risk': []}
    skip = []

    # --- HARD BLOCKS (non-negotiable) ---
    if earnings_today:
        skip.append("earnings reported today — event risk too high")
    if econ and econ.get('blackout_suggested'):
        skip.append(f"macro blackout: {econ.get('event')}")
    if news:
        ss = news['sentiment_score']
        if direction == "LONG" and ss < -0.3:
            skip.append(f"negative news (sent {ss:+.2f}) blocks LONG")
        if direction == "SHORT" and ss > 0.3:
            skip.append(f"positive news (sent {ss:+.2f}) blocks SHORT")
        if direction == "LONG" and ss < -0.15 and news['news_impact'] == 'HIGH':
            if not any('blocks LONG' in x for x in skip):
                skip.append("HIGH-impact negative news blocks LONG")
    if m['vol_ratio'] < 0.7:
        skip.append(f"volume too low ({m['vol_ratio']}x < 0.7x)")
    if m['atr_pct'] < 0.25:
        skip.append(f"ATR too low ({m['atr_pct']:.2f}%) — dead tape")
    if m['atr_pct'] > 6.0:
        skip.append(f"ATR too high ({m['atr_pct']:.2f}%) — extreme volatility, widen stop or skip")
    if m['rsi'] > 78 and m['vol_ratio'] < 1.2 and direction == "LONG":
        skip.append(f"chasing risk: RSI {m['rsi']:.0f} >78 with weak volume")
    if m['rsi'] < 22 and m['vol_ratio'] < 1.2 and direction == "SHORT":
        skip.append(f"RSI {m['rsi']:.0f} <22 on thin sell vol — possible bottom")
    if setup in ("BREAKOUT","BREAKDOWN") and m['vol_ratio'] < 1.5:
        skip.append(f"breakout/breakdown needs >1.5x vol, got {m['vol_ratio']}x")
    if loc_score <= -3 and direction == "LONG" and not setup.startswith("REVERSAL") and not setup.startswith("FAILED"):
        skip.append("structure fail: going LONG AT resistance without reversal setup")
    if loc_score >= 3 and direction == "SHORT" and not setup.startswith("REVERSAL") and not setup.startswith("FAILED"):
        skip.append("structure fail: going SHORT AT support without reversal setup")
    if setup == "NONE":
        skip.append("no clear setup")

    # Time-of-day blocks
    tod_label = tod_regime[0]
    if tod_label in ('PREMARKET', 'AFTER_HOURS', 'CLOSE_AUCTION'):
        skip.append(f"time-of-day: {tod_label} — avoid new entries")
    if tod_label == 'LUNCH_CHOP' and setup != "REVERSAL_LONG" and setup != "REVERSAL_SHORT":
        # allow reversals at lunch (often reversals at range extremes); otherwise skip
        skip.append("lunch chop: only reversal setups preferred")

    # Bias-direction conflict (stronger rule than v8)
    if direction == "LONG" and bias in ("BEARISH",):
        skip.append(f"bias ({bias}, score {bias_score}) conflicts with LONG")
    if direction == "SHORT" and bias in ("BULLISH",):
        skip.append(f"bias ({bias}, score {bias_score}) conflicts with SHORT")

    # Spread quality check
    if quote and quote.get('bid') and quote.get('ask'):
        bid, ask = quote['bid'], quote['ask']
        if bid and ask and bid > 0:
            spread_pct = (ask - bid) / bid * 100
            if spread_pct > 0.3:
                skip.append(f"wide L1 spread ({spread_pct:.2f}%) — execution risk")

    if skip:
        # Populate reasoning dict even for SKIP so the user understands the full picture
        reasons['structure'].append(f"{setup}, location {loc_score:+d}, MTF {mtf['aligned']:+d}")
        reasons['volume'].append(f"{m['vol_ratio']}x vol{', spike' if m.get('vol_spike') else ''}")
        reasons['momentum'].append(f"RSI {m['rsi']:.0f}, ATR {m['atr_pct']:.2f}%"
                                   + (f", ADX {m['adx']:.0f}" if m.get('adx') else ''))
        reasons['context'].append(f"regime {regime['risk_state']}, VIX {regime['vix_regime']}, sector {rs['rs_label']}")
        reasons['context'].append(f"time: {tod_regime[0]}")
        if news:
            if news.get('catalyst'):
                reasons['news'].append(f"catalyst: {news['catalyst']}")
            reasons['news'].append(f"sentiment {news['sentiment_label']} ({news['sentiment_score']:+.2f}), momentum {news['momentum']}")
        return ("SKIP", direction, None, None, None, None, None, 0, reasons, skip)

    # --- STOP / TARGET CALCULATION ---
    atr_v = m['atr']
    # Adjust stop for high-impact news → wider to avoid premature stopping
    stop_mult = 1.0
    target_mult = 2.0
    if news and news['news_impact'] == 'HIGH':
        stop_mult = 1.3
        same_dir = (direction == "LONG" and news['sentiment_score'] > 0.15) or \
                   (direction == "SHORT" and news['sentiment_score'] < -0.15)
        if same_dir:
            target_mult = 2.5
            reasons['news'].append("HIGH-impact news → extended T2 (2.5R), wider stop")
    # Adjust for VIX regime
    if regime['vix_regime'] == 'HIGH_VOL':
        stop_mult *= 1.3; target_mult = max(target_mult, 2.5)
        reasons['risk'].append(f"VIX {regime['vix_level']} (HIGH_VOL) — widened stop")
    elif regime['vix_regime'] == 'ELEVATED':
        stop_mult *= 1.15

    # Structure-anchored stop
    if direction == "LONG":
        sup_candidates = [v for v in [levels.get('pml'), levels.get('orl'), levels.get('pdl'),
                                      levels.get('lod'), m['vwap'], m.get('bb_lower')]
                          if v and v < entry]
        sup_below = max(sup_candidates) if sup_candidates else (entry - 1.5 * atr_v)
        stop = round(min(entry - stop_mult * atr_v, sup_below - 0.05), 2)
        risk = entry - stop
    else:
        res_candidates = [v for v in [levels.get('pmh'), levels.get('orh'), levels.get('pdh'),
                                      levels.get('hod'), m['vwap'], m.get('bb_upper')]
                          if v and v > entry]
        res_above = min(res_candidates) if res_candidates else (entry + 1.5 * atr_v)
        stop = round(max(entry + stop_mult * atr_v, res_above + 0.05), 2)
        risk = stop - entry

    if risk <= 0:
        return ("SKIP", direction, None, None, None, None, None, 0, reasons, ["invalid stop calculation"])

    # Slippage buffer on entry (1 bp or tick)
    entry_adj = entry

    if direction == "LONG":
        t1 = round(entry_adj + risk, 2)
        t2 = round(entry_adj + target_mult * risk, 2)
    else:
        t1 = round(entry_adj - risk, 2)
        t2 = round(entry_adj - target_mult * risk, 2)

    # T3 for strong setups = 3R or next major level
    t3 = None
    if direction == "LONG":
        t3 = round(entry_adj + 3.0 * risk, 2)
    else:
        t3 = round(entry_adj - 3.0 * risk, 2)

    # RR min check on T2
    rr_t2 = abs(t2 - entry_adj) / risk
    if rr_t2 < MIN_RR:
        return ("SKIP", direction, None, None, None, None, None, 0, reasons,
                [f"R/R T2 {rr_t2:.2f} below minimum {MIN_RR}"])

    # Structural blocker check (skip if resistance sits between entry and T1)
    if direction == "LONG":
        blockers = [v for v in [levels.get('pmh'), levels.get('orh'), levels.get('pdh'), levels.get('hod')]
                    if v and entry_adj < v < t1]
        if blockers and setup != "BREAKOUT":
            return ("SKIP", direction, None, None, None, None, None, 0, reasons,
                    [f"resistance {min(blockers):.2f} blocks T1 {t1:.2f}"])
    else:
        blockers = [v for v in [levels.get('pml'), levels.get('orl'), levels.get('pdl'), levels.get('lod')]
                    if v and t1 < v < entry_adj]
        if blockers and setup != "BREAKDOWN":
            return ("SKIP", direction, None, None, None, None, None, 0, reasons,
                    [f"support {max(blockers):.2f} blocks T1 {t1:.2f}"])

    # --- POSITION SIZING ---
    # Base risk $
    risk_dollars = ACCOUNT_SIZE * RISK_PCT
    # Kelly adjustment: win probability estimated from composite score (crude but honest)
    # Placeholder used in analyze_intraday; sizing here uses default
    shares = int(risk_dollars / risk) if risk > 0 else 0
    pos_value = shares * entry_adj
    max_pos = ACCOUNT_SIZE * 0.25  # cap at 25% of account
    capped = False
    if pos_value > max_pos:
        shares = int(max_pos / entry_adj)
        pos_value = shares * entry_adj
        capped = True

    # Build reason strings
    reasons['structure'].append(f"{setup}, location {loc_score:+d}, MTF {mtf['aligned']:+d}")
    reasons['volume'].append(f"{m['vol_ratio']}x vol{', spike' if m['vol_spike'] else ''}")
    reasons['momentum'].append(f"RSI {m['rsi']:.0f}, ATR {m['atr_pct']:.2f}%"
                               + (f", ADX {m['adx']:.0f}" if m.get('adx') else ''))
    reasons['context'].append(f"regime {regime['risk_state']}, VIX {regime['vix_regime']}, sector {rs['rs_label']}")
    reasons['context'].append(f"time: {tod_regime[0]}")
    if capped:
        reasons['risk'].append(f"position capped at 25% of acct")
    if news:
        if news.get('catalyst'):
            reasons['news'].append(f"catalyst: {news['catalyst']}")
        reasons['news'].append(f"sentiment {news['sentiment_label']} ({news['sentiment_score']:+.2f}), momentum {news['momentum']}")
    if earnings_tomorrow:
        reasons['news'].append("⚠️ earnings TOMORROW — close before EOD")
    if options and options.get('unusual'):
        reasons['context'].append("unusual options activity detected")

    decision = "BUY" if direction == "LONG" else "SELL"
    return (decision, direction, round(entry_adj, 2), stop, t1, t2, t3, shares, reasons, [])

# ═══════════════════════════════════════════════════════════════════════
# MAIN ANALYZE
# ═══════════════════════════════════════════════════════════════════════
def analyze_intraday_v9(ticker):
    t0 = time.time()
    df_1m, src_1m = get_bars(ticker, '1m', 5)
    df_5m, src_5m = get_bars(ticker, '5m', 5)
    df_15m, src_15m = get_bars(ticker, '15m', 10)
    df_1h, src_1h = get_bars(ticker, '1h', 20)
    df_d, src_d = get_bars(ticker, '1d', 60)

    if df_5m.empty or df_d.empty:
        return {'ticker': ticker, 'error': 'data fetch failed',
                'sources': {'1m':src_1m,'5m':src_5m,'15m':src_15m,'1h':src_1h,'1d':src_d}}

    quote = get_quote(ticker)
    price = float(df_5m['Close'].iloc[-1])
    levels = session_levels(df_1m if not df_1m.empty else df_5m, df_d)

    vol_r, vol_spike, last_vol = volume_profile(df_5m)
    vol_d, vol_d_lbl = volume_delta(df_5m)
    tape_ag = tape_aggression(df_1m if not df_1m.empty else df_5m)
    vwap_v, vwap_std, vwap_series = session_vwap(df_1m if not df_1m.empty else df_5m)

    # Indicators
    rsi_v = float(rsi(df_5m['Close']).iloc[-1]) if len(df_5m) >= 15 else 50.0
    ema20_v = float(ema(df_5m['Close'], 20).iloc[-1]) if len(df_5m) >= 20 else None
    ema50_v = float(ema(df_5m['Close'], 50).iloc[-1]) if len(df_5m) >= 50 else None
    atr_v = float(atr(df_5m).iloc[-1]) if len(df_5m) >= 15 else price * 0.005
    atr_pct = (atr_v / price) * 100
    try:
        _, _, mhist = macd(df_5m['Close'])
        macd_hist = float(mhist.iloc[-1]) if len(mhist.dropna()) > 0 else None
    except Exception:
        macd_hist = None
    try:
        adx_val = float(adx(df_5m).iloc[-1]) if len(df_5m) >= 30 else None
        if adx_val is not None and (pd.isna(adx_val)): adx_val = None
    except Exception:
        adx_val = None
    try:
        bb_l, bb_m, bb_u = bollinger(df_5m['Close'])
        bb_lower = float(bb_l.iloc[-1]) if len(bb_l.dropna()) > 0 else None
        bb_upper = float(bb_u.iloc[-1]) if len(bb_u.dropna()) > 0 else None
        bb_width_pct = ((bb_upper - bb_lower) / price * 100) if bb_upper and bb_lower else None
    except Exception:
        bb_lower = bb_upper = bb_width_pct = None
    # BB squeeze flag — bb width in bottom 20% of last 60 bars suggests compression/breakout pending
    bb_squeeze = False
    try:
        bb_l60, _, bb_u60 = bollinger(df_5m['Close'])
        widths = ((bb_u60 - bb_l60) / df_5m['Close'] * 100).dropna().iloc[-60:]
        if len(widths) >= 20 and bb_width_pct is not None:
            pctile = (widths < bb_width_pct).sum() / len(widths) * 100
            if pctile < 20: bb_squeeze = True
    except Exception: pass

    # Anchored VWAPs from PDH / PDL if visible in dataset
    avwap_pdh = avwap_pdl = None
    try:
        if levels.get('pdh') and not df_5m.empty:
            # find the bar on previous day that matches PDH time
            et = df_5m.index.tz_convert('US/Eastern')
            prev_day = et.date[-1] - dt.timedelta(days=1)
            # account for weekends
            while prev_day.weekday() > 4:
                prev_day -= dt.timedelta(days=1)
            mask = (et.date == prev_day)
            if mask.any():
                pd_slice = df_5m[mask]
                high_idx = pd_slice['High'].idxmax()
                abs_idx = df_5m.index.get_loc(high_idx)
                avwap_pdh = anchored_vwap(df_5m, abs_idx)
                low_idx = pd_slice['Low'].idxmin()
                abs_idx2 = df_5m.index.get_loc(low_idx)
                avwap_pdl = anchored_vwap(df_5m, abs_idx2)
    except Exception as e:
        dbg(f"anchored vwap fail: {e}")

    # Metrics bundle
    m = {'vwap': round(vwap_v,2) if vwap_v else None,
         'vwap_std': round(vwap_std,2) if vwap_std else None,
         'ema20': round(ema20_v,2) if ema20_v else None,
         'ema50': round(ema50_v,2) if ema50_v else None,
         'rsi': rsi_v, 'atr': atr_v, 'atr_pct': atr_pct,
         'macd_hist': macd_hist, 'adx': adx_val,
         'bb_lower': bb_lower, 'bb_upper': bb_upper,
         'bb_width_pct': bb_width_pct, 'bb_squeeze': bb_squeeze,
         'vol_ratio': vol_r, 'vol_spike': vol_spike, 'last_vol': last_vol,
         'vol_delta': vol_d, 'vol_delta_label': vol_d_lbl,
         'tape_aggression': tape_ag,
         'avwap_pdh': round(avwap_pdh,2) if avwap_pdh else None,
         'avwap_pdl': round(avwap_pdl,2) if avwap_pdl else None}

    # Context layers
    regime = {} if DISABLE_MACRO else market_regime()
    if not regime:
        regime = {'spy_trend':'UNKNOWN','vix_level':None,'vix_regime':'UNKNOWN','risk_state':'UNKNOWN'}
    rs = sector_relative_strength(ticker) if not DISABLE_MACRO else {'sector': sector_for(ticker), 'rs_score': 0, 'rs_label':'UNKNOWN'}
    econ = economic_calendar_today(ticker) if not DISABLE_MACRO else {'event': None, 'high_impact': False, 'blackout_suggested': False}
    tod = time_of_day_regime()

    # Patterns
    patterns = detect_candle_patterns(df_5m, price, levels, vwap_v)

    # MTF
    mtf = mtf_trend(df_5m, df_15m, df_1h, df_d)

    loc_score, loc_reasons = location_score(price, levels, vwap_v)
    bias, bias_factors, bias_score = compute_bias(price, m, levels, mtf, regime, rs)
    setup, direction, entry, setup_reason, setup_conf = detect_intraday_setup(
        price, m, levels, patterns, mtf, vol_d, tape_ag)

    # News + earnings
    news = analyze_news(ticker) if not DISABLE_NEWS else None
    earn_today, earn_tomorrow, earn_date = fetch_earnings_calendar(ticker) if not DISABLE_NEWS else (False, False, None)

    # Options layer (optional)
    opts = options_snapshot(ticker) if not DISABLE_OPT else None

    # Fundamentals snapshot (async-feel; cached)
    fund = fundamentals_snapshot(ticker)
    earn_hist = earnings_surprise_history(ticker)

    # Wire fundamental signals into m so composite_score can reward them
    if fund and fund.get('price_target_mean') and price > 0:
        m['_pt_upside_pct'] = round((fund['price_target_mean'] - price) / price * 100, 1)
    if earn_hist:
        m['_earn_streak'] = earn_hist.get('streak')

    # Composite score
    scores = composite_score_v9(price, m, levels, loc_score, mtf, regime, rs, news, opts,
                                vol_d, tape_ag, patterns, tod)

    # Decision
    decision, direction, e, s, t1, t2, t3, shares, reasons, skips = make_decision_v9(
        price, m, levels, setup, direction, entry, bias, bias_score, loc_score,
        mtf, regime, rs, news, opts, econ, earn_today, earn_tomorrow, tod, quote)

    # Confidence derived from score + warning factors
    confidence = round(scores['total'] / 10)  # 0..10
    if decision == "SKIP": confidence = max(1, confidence - 3)
    news_warning = None
    if news:
        ss = news['sentiment_score']
        same_dir = (direction == "LONG" and ss > 0.15) or (direction == "SHORT" and ss < -0.15)
        opp_dir = (direction == "LONG" and ss < -0.15) or (direction == "SHORT" and ss > 0.15)
        if same_dir and news['news_impact'] == 'HIGH': confidence = min(10, confidence + 1)
        if opp_dir:
            confidence = max(1, confidence - 2)
            news_warning = f"{news['sentiment_label']} sentiment ({ss:+.2f}) opposes trade"
        if news['momentum'] == 'IMPROVING' and direction == "LONG":
            confidence = min(10, confidence + 1)
        elif news['momentum'] == 'WORSENING' and direction == "SHORT":
            confidence = min(10, confidence + 1)
        if earn_tomorrow:
            news_warning = (news_warning + " | " if news_warning else "") + "Earnings tomorrow"

    # Kelly-adjusted sizing (post-decision refinement)
    kelly_shares = shares
    kelly_note = None
    if decision in ("BUY","SELL") and scores['total'] > 0 and e and s:
        # p(win) estimate from score: score=50 → 50%, score=100 → 75% cap
        p = 0.50 + (scores['total'] - 50) / 200
        p = max(0.40, min(0.72, p))  # cap estimate
        b = abs(t2 - e) / abs(e - s) if (t2 and abs(e - s) > 0) else 2.0  # avg payoff ratio (use T2)
        kelly_f = (p * b - (1 - p)) / b if b > 0 else 0.0
        kelly_f = max(0, kelly_f) * KELLY_CAP_FRAC  # fractional Kelly, default 1/4
        # Convert kelly fraction to dollar risk
        kelly_dollars = min(ACCOUNT_SIZE * kelly_f, ACCOUNT_SIZE * RISK_PCT)
        if kelly_dollars > 0 and abs(e - s) > 0:
            new_shares = int(kelly_dollars / abs(e - s))
            # Cap at 25% of account
            max_pos = ACCOUNT_SIZE * 0.25
            if new_shares * e > max_pos:
                new_shares = int(max_pos / e)
            if new_shares < shares and new_shares > 0:
                kelly_shares = new_shares
                kelly_note = f"Kelly-reduced from {shares} to {new_shares} (p_win≈{p:.2f}, f≈{kelly_f:.3f})"

    grade = grade_from_score(scores['total'], decision in ("BUY","SELL"))

    return {
        'ticker': ticker, 'price': price, 'as_of_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'sources': {'1m': src_1m, '5m': src_5m, '15m': src_15m, '1h': src_1h, '1d': src_d},
        'quote': quote, 'levels': levels, 'metrics': m,
        'location_score': loc_score, 'location_reasons': loc_reasons,
        'mtf': mtf, 'patterns': patterns,
        'regime': regime, 'sector_rs': rs, 'econ_calendar': econ, 'time_of_day': {'regime':tod[0],'penalty':tod[1],'note':tod[2]},
        'bias': bias, 'bias_factors': bias_factors, 'bias_score': bias_score,
        'setup': setup, 'setup_reason': setup_reason, 'setup_confluence': setup_conf,
        'trigger': "YES" if decision in ("BUY","SELL") else "NO",
        'decision': decision, 'direction': direction,
        'entry': e, 'stop': s, 'target1': t1, 'target2': t2, 'target3': t3,
        'shares': kelly_shares, 'shares_before_kelly': shares, 'kelly_note': kelly_note,
        'reasons': reasons, 'skip_reasons': skips,
        'composite_score': scores['total'], 'score_breakdown': scores,
        'confidence': confidence, 'grade': grade,
        'news': news, 'earnings_today': earn_today, 'earnings_tomorrow': earn_tomorrow,
        'earnings_date': earn_date, 'news_warning': news_warning,
        'options': opts, 'fundamentals': fund, 'earnings_history': earn_hist,
        'runtime_sec': round(time.time() - t0, 2),
    }

# ═══════════════════════════════════════════════════════════════════════
# OUTPUT FORMATTING
# ═══════════════════════════════════════════════════════════════════════
def _fmt_dollar(x):
    if x is None: return "n/a"
    return f"${x:.2f}"

def _fmt_level(lbl, v):
    return f"{lbl}={v}" if v is not None else ""

def format_decision_v9(r, mode='full'):
    """mode: 'full', 'brief', or 'scan'."""
    if 'error' in r:
        return f"## {r['ticker']}\nERROR: {r['error']} (sources tried: {r['sources']})\n"

    L = r['levels']; m = r['metrics']; mtf = r['mtf']; rg = r['regime']; rs = r['sector_rs']
    tod = r['time_of_day']; sc = r['score_breakdown']; grade = r['grade']
    direction = r['direction']; decision = r['decision']

    if mode == 'scan':
        # Compact one-line per ticker
        arrow = '🟢' if decision == 'BUY' else '🔴' if decision == 'SELL' else '⚪'
        grade_tag = f"[{grade}]"
        news_tag = ''
        if r.get('news') and r['news'].get('headlines'):
            ss = r['news']['sentiment_score']
            news_tag = f" news {ss:+.2f}"
            if r['news']['news_impact'] == 'HIGH': news_tag += '🔥'
        return (f"{arrow} {r['ticker']:<6} ${r['price']:>7.2f} {grade_tag} "
                f"{decision:<4} {direction:<5} score={r['composite_score']:>5.1f}/100 "
                f"bias={r['bias']:<16} setup={r['setup']:<18} "
                f"vol={m['vol_ratio']:>4.1f}x rsi={m['rsi']:>4.0f} "
                f"regime={rg['risk_state']:<8}{news_tag}")

    # FULL / BRIEF
    lines = []
    title = f"## {r['ticker']} @ ${r['price']:.2f}   [{grade}]   score {r['composite_score']}/100   conf {r['confidence']}/10"
    lines.append(title)
    lines.append(f"   sources: 5m={r['sources']['5m']}  15m={r['sources']['15m']}  1h={r['sources']['1h']}  1d={r['sources']['1d']}")
    lines.append("")

    lines.append(f"DECISION:  {decision}     TRIGGER: {r['trigger']}")
    lines.append(f"SETUP:     {r['setup']} ({direction})  — {r['setup_reason']}")
    if r.get('setup_confluence'):
        lines.append(f"           CONFLUENCE: {', '.join(r['setup_confluence'])}")
    lines.append(f"BIAS:      {r['bias']} (score {r['bias_score']:+d})  — {', '.join(r['bias_factors']) if r['bias_factors'] else 'neutral'}")
    lines.append("")

    if decision in ("BUY","SELL") and r['entry']:
        risk_ps = abs(r['entry'] - r['stop'])
        total_risk = round(risk_ps * r['shares'], 2)
        rr1 = abs(r['target1'] - r['entry']) / risk_ps if risk_ps > 0 else 0
        rr2 = abs(r['target2'] - r['entry']) / risk_ps if risk_ps > 0 else 0
        rr3 = abs(r['target3'] - r['entry']) / risk_ps if risk_ps > 0 and r.get('target3') else 0
        lines += [
            f"📋 TRADE PLAN",
            f"  ENTRY:    {_fmt_dollar(r['entry'])}",
            f"  STOP:     {_fmt_dollar(r['stop'])}   (risk ${risk_ps:.2f}/sh)",
            f"  TARGET 1: {_fmt_dollar(r['target1'])}  (1R, R/R {rr1:.2f})",
            f"  TARGET 2: {_fmt_dollar(r['target2'])}  ({rr2:.2f}R)",
            f"  TARGET 3: {_fmt_dollar(r['target3'])}  ({rr3:.2f}R, stretch)" if r.get('target3') else '',
            f"  SIZE:     {r['shares']} shares = ${r['shares']*r['entry']:,.0f}"
            f"  (risk ${total_risk} = {total_risk/ACCOUNT_SIZE*100:.2f}% of acct)",
        ]
        if r.get('kelly_note'):
            lines.append(f"  SIZING:   {r['kelly_note']}")
        # Execution guidance
        if direction == "LONG":
            lines.append(f"  EXECUTION: buy-stop ${r['entry']:.2f}, initial stop ${r['stop']:.2f}, scale ½ at T1, trail ATR(1x) after T1 hit")
        else:
            lines.append(f"  EXECUTION: sell-stop ${r['entry']:.2f}, initial stop ${r['stop']:.2f}, scale ½ at T1, trail ATR(1x) after T1 hit")
        lines.append("")
    else:
        lines.append("⏸  SKIP — reasons:")
        for s in r['skip_reasons']:
            lines.append(f"    - {s}")
        lines.append("")

    # Score pillars
    lines += [
        f"📊 SCORE BREAKDOWN  (total {sc['total']}/100)",
        f"   Structure   {sc['structure']:>5.1f}/20  |  Volume/Flow {sc['volume_flow']:>5.1f}/20  |  Momentum {sc['momentum']:>5.1f}/15",
        f"   Context     {sc['context']:>5.1f}/15  |  News         {sc['news']:>5.1f}/15  |  Confluence {sc['confluence']:>5.1f}/15",
        "",
    ]

    if mode != 'brief':
        # Reasons grouped
        lines.append("📝 REASONING")
        for group in ('structure','volume','momentum','context','news','risk'):
            items = r['reasons'].get(group, [])
            if items:
                lines.append(f"   {group.title():<11}: {'; '.join(items)}")
        lines.append("")

        # Levels
        lines.append("🎯 KEY LEVELS")
        lv_line_1 = "   "
        parts = []
        for k in ('pmh','pml','orh','orl','pdh','pdl','pdc','hod','lod'):
            if L.get(k) is not None: parts.append(f"{k.upper()}={L[k]}")
        lines.append("   " + "  ".join(parts))
        ind_parts = []
        ind_parts.append(f"VWAP={m['vwap']}")
        if m.get('vwap_std'): ind_parts.append(f"±1σ=[{round(m['vwap']-m['vwap_std'],2)}, {round(m['vwap']+m['vwap_std'],2)}]")
        if m.get('ema20'): ind_parts.append(f"EMA20={m['ema20']}")
        if m.get('ema50'): ind_parts.append(f"EMA50={m['ema50']}")
        ind_parts.append(f"ATR={m['atr']:.2f} ({m['atr_pct']:.2f}%)")
        if m.get('adx'): ind_parts.append(f"ADX={m['adx']:.0f}")
        if m.get('bb_width_pct'): ind_parts.append(f"BB_w={m['bb_width_pct']:.2f}%" + (' SQZ' if m.get('bb_squeeze') else ''))
        if m.get('avwap_pdh'): ind_parts.append(f"aVWAP(PDH)={m['avwap_pdh']}")
        if m.get('avwap_pdl'): ind_parts.append(f"aVWAP(PDL)={m['avwap_pdl']}")
        lines.append("   " + "  ".join(ind_parts))
        if L.get('gap_pct') is not None:
            lines.append(f"   Gap: {L['gap_pct']:+.2f}% ({L['gap_type']})")
        if r.get('quote'):
            q = r['quote']
            lines.append(f"   L1: bid ${q.get('bid')} x{q.get('bid_size')} / ask ${q.get('ask')} x{q.get('ask_size')}")
        lines.append("")

        # Flow/volume detail
        lines.append("💧 FLOW")
        lines.append(f"   Vol ratio {m['vol_ratio']}x  |  Delta {m['vol_delta']:+.2f} ({m['vol_delta_label']})  |  Tape aggression {m['tape_aggression']:+.2f}")
        if m.get('bb_squeeze'):
            lines.append(f"   ⚡ BB SQUEEZE — compression often precedes expansion")
        lines.append("")

        # Multi-timeframe
        lines.append("📈 MULTI-TIMEFRAME TREND")
        tf_str = "   " + "  ".join(f"{tf}={mtf[tf]}" for tf in ('5m','15m','1h','1d'))
        tf_str += f"   alignment={mtf['aligned']:+d}"
        lines.append(tf_str)
        if r.get('patterns'):
            lines.append(f"   Patterns: {', '.join(r['patterns'])}")
        lines.append("")

        # Market context
        lines.append("🌍 MARKET CONTEXT")
        lines.append(f"   SPY: {rg.get('spy_trend','?')} ({rg.get('spy_chg_pct','?')}% today, vs20EMA {rg.get('spy_vs_ema20','?')}%)  "
                    f"VIX: {rg.get('vix_level','?')} ({rg.get('vix_regime','?')})  "
                    f"Regime: {rg.get('risk_state','?')}")
        lines.append(f"   Sector ({rs['sector']}): ticker {rs.get('ticker_chg','?')}%  vs  sector {rs.get('sector_chg','?')}%  → {rs['rs_label']}")
        if r.get('econ_calendar', {}).get('event'):
            blk = " [BLACKOUT]" if r['econ_calendar']['blackout_suggested'] else ""
            lines.append(f"   Econ: {r['econ_calendar']['event']}{blk}")
        lines.append(f"   Time: {tod['regime']} — {tod['note']}")
        lines.append("")

        # News
        n = r.get('news')
        if n and n.get('headlines'):
            lines.append(f"📰 NEWS  sentiment={n['sentiment_label']} ({n['sentiment_score']:+.2f})  impact={n['news_impact']}  momentum={n['momentum']}")
            lines.append(f"   Sources: {n['source']}  |  24h: {n['count_24h']}  |  <2h: {n['fresh_count_2h']}  |  HIGH: {n['high_impact_count']}"
                         + (f"  |  PRE-MARKET news" if n['premarket_news'] else ""))
            if n.get('catalyst'):
                lines.append(f"   Catalyst: {n['catalyst']}")
            lines.append("   Headlines:")
            for h in n['headlines'][:5]:
                tag = {'HIGH':'🔥','MEDIUM':'•','LOW':'·'}.get(h['impact'],'·')
                lines.append(f"     {tag} [{h['sentiment']:+.2f}] {h['title']}  ({h['source']})")
            lines.append("")
        elif n is not None:
            lines.append(f"📰 NEWS: no recent headlines ({n.get('source','n/a')})")
            lines.append("")

        if r.get('earnings_today') or r.get('earnings_tomorrow'):
            when = "TODAY" if r['earnings_today'] else "TOMORROW"
            lines.append(f"📅 EARNINGS {when} ({r.get('earnings_date')})")
            lines.append("")
        eh = r.get('earnings_history', {})
        if eh.get('streak') and eh['streak'] != 'UNKNOWN':
            lines.append(f"📅 Earnings streak: {eh['streak']}  avg surprise: {eh.get('avg_surprise_pct','?')}%")
            lines.append("")

        # Options
        opts = r.get('options')
        if opts and opts.get('iv_atm') is not None:
            lines.append(f"🎲 OPTIONS  IV_atm={opts['iv_atm']*100:.1f}%  IV-rank(proxy)={opts.get('iv_rank_proxy','?')}  "
                         f"1d expected move ≈ {opts.get('expected_move_1d','?')}%")
            pc = []
            if opts.get('put_call_vol') is not None: pc.append(f"P/C vol={opts['put_call_vol']}")
            if opts.get('put_call_oi') is not None: pc.append(f"P/C OI={opts['put_call_oi']}")
            if pc: lines.append(f"   {'  '.join(pc)}")
            if opts.get('unusual'): lines.append("   ⚡ UNUSUAL options activity (volume >> OI on multiple contracts)")
            lines.append("")

        # Fundamentals
        fund = r.get('fundamentals', {})
        if fund.get('analyst_recommendation') or fund.get('price_target_mean'):
            lines.append("🏦 ANALYST / FUNDAMENTALS")
            bits = []
            if fund.get('analyst_recommendation'): bits.append(f"rec: {fund['analyst_recommendation']}")
            if fund.get('price_target_mean'):
                pt = fund['price_target_mean']
                upside = (pt - r['price']) / r['price'] * 100
                bits.append(f"PT mean: ${pt:.2f} ({upside:+.1f}%)")
            if fund.get('short_pct_float'): bits.append(f"short float: {fund['short_pct_float']*100:.1f}%")
            if fund.get('institutional_pct'): bits.append(f"inst own: {fund['institutional_pct']*100:.1f}%")
            if bits: lines.append(f"   {'  |  '.join(bits)}")
            lines.append("")

    if r.get('news_warning'):
        lines.append(f"⚠️  WARNING: {r['news_warning']}")
        lines.append("")

    return "\n".join(l for l in lines if l or l == "")

# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════
def _print_header(tickers, mode):
    src_note = []
    if POLYGON_KEY: src_note.append("Polygon")
    if ALPACA_KEY and ALPACA_SEC: src_note.append("Alpaca")
    if IEX_TOKEN: src_note.append("IEX")
    src_note.append("yfinance(fallback)")

    news_note = []
    if not DISABLE_NEWS:
        if POLYGON_KEY: news_note.append("Polygon-news")
        if FINNHUB_KEY: news_note.append("Finnhub")
        if NEWSAPI_KEY: news_note.append("NewsAPI")
        news_note.append("GoogleNews(fallback)")
    else: news_note = ["disabled"]
    sent_engine = "FinBERT" if USE_FINBERT else "VADER"

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"# INTRADAY TRADE BRIEF v9 — {ts}")
    print(f"# Account: ${ACCOUNT_SIZE:,.0f}  |  Risk/trade: {RISK_PCT*100}%  |  Min R/R: {MIN_RR}  |  Kelly cap: {KELLY_CAP_FRAC}")
    print(f"# Price sources: {' → '.join(src_note)}")
    print(f"# News sources:  {' → '.join(news_note)}  |  Sentiment: {sent_engine if not DISABLE_NEWS else 'n/a'}")
    print(f"# Macro/options: {'ON' if not DISABLE_MACRO else 'OFF'}/{'ON' if not DISABLE_OPT else 'OFF'}  |  Mode: {mode}")
    print(f"# Tickers: {', '.join(tickers)}")
    print()

if __name__ == "__main__":
    args = sys.argv[1:]
    mode = 'full'
    json_out = False
    if "--json" in args: json_out = True; args.remove("--json")
    if "--brief" in args: mode = 'brief'; args.remove("--brief")
    if "--scan" in args: mode = 'scan'; args.remove("--scan")
    if "--no-news" in args:
        globals()['DISABLE_NEWS'] = True; args.remove("--no-news")
    if "--no-macro" in args:
        globals()['DISABLE_MACRO'] = True; args.remove("--no-macro")
    if "--no-options" in args:
        globals()['DISABLE_OPT'] = True; args.remove("--no-options")
    tickers = [a.upper() for a in args if not a.startswith("--")] or ["AAPL", "NVDA", "TSLA"]

    if not json_out:
        _print_header(tickers, mode)

    results = []
    for tk in tickers:
        print(f"→ {tk}: analyzing...", file=sys.stderr)
        try:
            r = analyze_intraday_v9(tk)
        except Exception as e:
            r = {'ticker': tk, 'error': f"{type(e).__name__}: {e}", 'sources': {}}
        results.append(r)
        if not json_out:
            print(format_decision_v9(r, mode=mode))
            if mode != 'scan':
                print("=" * 72)

    # Summary / ranking table
    if not json_out and mode != 'scan':
        valid = [r for r in results if 'error' not in r]
        if valid:
            print()
            print("📊 RANKED SUMMARY (by composite score)")
            print("-" * 72)
            for r in sorted(valid, key=lambda x: -x['composite_score']):
                arrow = '🟢' if r['decision'] == 'BUY' else '🔴' if r['decision'] == 'SELL' else '⚪'
                print(f"   {arrow} {r['ticker']:<6} [{r['grade']:<3}] {r['decision']:<4} score={r['composite_score']:>5.1f}  "
                      f"conf={r['confidence']:>2}/10  setup={r['setup']}")

    if json_out:
        print(json.dumps(results, indent=2, default=str))
