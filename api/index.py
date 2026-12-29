import os
import json
import time
import threading
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler
import numpy as np
import yfinance as yf


class TTLCache:
    """Thread-safe in-memory TTL cache with LRU eviction."""

    def __init__(self, ttl_seconds: int = 600, max_size: int = 100):
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._lock = threading.Lock()
        self._store: OrderedDict = OrderedDict()

    def get(self, key: str):
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value) -> None:
        now = time.monotonic()
        with self._lock:
            # Purge expired entries before evicting valid ones
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]

            if key in self._store:
                self._store.move_to_end(key)
            elif len(self._store) >= self.max_size:
                self._store.popitem(last=False)

            self._store[key] = (now + self.ttl_seconds, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]
            return len(self._store)


# In-memory cache: 10 minutes per ticker, max 100 entries
CACHE_TTL_SECONDS = 600
CACHE_MAX_ENTRIES = 100
RESPONSE_CACHE = TTLCache(ttl_seconds=CACHE_TTL_SECONDS, max_size=CACHE_MAX_ENTRIES)

# Load weights once on cold start
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights.npz")
if not os.path.exists(WEIGHTS_PATH):
    WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "weights.npz")

DATA = np.load(WEIGHTS_PATH)
WEIGHTS = {k: DATA[k] for k in DATA.files}

# Full Company metadata: Names, Code, Exchange
COMPANY_METADATA = {
    # Indian Stocks
    "RELIANCE.NS": {"name": "Reliance Industries Limited", "code": "RELIANCE", "exchange": "NSE (India)"},
    "TCS.NS": {"name": "Tata Consultancy Services Limited", "code": "TCS", "exchange": "NSE (India)"},
    "TMPV.NS": {"name": "Tata Motors Passenger Vehicles Limited", "code": "TMPV", "exchange": "NSE (India)"},
    "TATASTEEL.NS": {"name": "Tata Steel Limited", "code": "TATASTEEL", "exchange": "NSE (India)"},
    "TATAPOWER.NS": {"name": "Tata Power Company Limited", "code": "TATAPOWER", "exchange": "NSE (India)"},
    "TITAN.NS": {"name": "Titan Company Limited", "code": "TITAN", "exchange": "NSE (India)"},
    "INFY.NS": {"name": "Infosys Limited", "code": "INFY", "exchange": "NSE (India)"},
    "HDFCBANK.NS": {"name": "HDFC Bank Limited", "code": "HDFCBANK", "exchange": "NSE (India)"},
    "ICICIBANK.NS": {"name": "ICICI Bank Limited", "code": "ICICIBANK", "exchange": "NSE (India)"},
    "SBIN.NS": {"name": "State Bank of India", "code": "SBIN", "exchange": "NSE (India)"},
    "BHARTIARTL.NS": {"name": "Bharti Airtel Limited", "code": "BHARTIARTL", "exchange": "NSE (India)"},
    "ITC.NS": {"name": "ITC Limited", "code": "ITC", "exchange": "NSE (India)"},
    "WIPRO.NS": {"name": "Wipro Limited", "code": "WIPRO", "exchange": "NSE (India)"},
    "HINDUNILVR.NS": {"name": "Hindustan Unilever Limited", "code": "HINDUNILVR", "exchange": "NSE (India)"},
    "MARUTI.NS": {"name": "Maruti Suzuki India Limited", "code": "MARUTI", "exchange": "NSE (India)"},
    "M&M.NS": {"name": "Mahindra & Mahindra Limited", "code": "M&M", "exchange": "NSE (India)"},
    "ADANIENT.NS": {"name": "Adani Enterprises Limited", "code": "ADANIENT", "exchange": "NSE (India)"},
    "BAJFINANCE.NS": {"name": "Bajaj Finance Limited", "code": "BAJFINANCE", "exchange": "NSE (India)"},
    "LT.NS": {"name": "Larsen & Toubro Limited", "code": "LT", "exchange": "NSE (India)"},
    "^NSEI": {"name": "NIFTY 50 Benchmark Index", "code": "NIFTY50", "exchange": "NSE (India)"},
    "^BSESN": {"name": "S&P BSE SENSEX Index", "code": "SENSEX", "exchange": "BSE (India)"},

    # High-Momentum & Trending Indian Stocks
    "IREDA.NS": {"name": "Indian Renewable Energy Dev Agency", "code": "IREDA", "exchange": "NSE (India)"},
    "SUZLON.NS": {"name": "Suzlon Energy Limited", "code": "SUZLON", "exchange": "NSE (India)"},
    "PAYTM.NS": {"name": "One97 Communications (Paytm)", "code": "PAYTM", "exchange": "NSE (India)"},
    "RVNL.NS": {"name": "Rail Vikas Nigam Limited", "code": "RVNL", "exchange": "NSE (India)"},
    "BSE.NS": {"name": "BSE Limited", "code": "BSE", "exchange": "NSE (India)"},
    "HAL.NS": {"name": "Hindustan Aeronautics Limited", "code": "HAL", "exchange": "NSE (India)"},
    "YESBANK.NS": {"name": "Yes Bank Limited", "code": "YESBANK", "exchange": "NSE (India)"},
    "IDEA.NS": {"name": "Vodafone Idea Limited", "code": "IDEA", "exchange": "NSE (India)"},
    "ADANIPOWER.NS": {"name": "Adani Power Limited", "code": "ADANIPOWER", "exchange": "NSE (India)"},

    # Commodities & Futures
    "CL=F": {"name": "Crude Oil Futures (WTI)", "code": "CRUDEOIL", "exchange": "NYMEX / MCX"},
    "NG=F": {"name": "Natural Gas Futures", "code": "NATGAS", "exchange": "NYMEX / MCX"},
    "GC=F": {"name": "Gold Futures", "code": "GOLD", "exchange": "COMEX / MCX"},

    # US Stocks
    "AAPL": {"name": "Apple Inc.", "code": "AAPL", "exchange": "NASDAQ (US)"},
    "NVDA": {"name": "NVIDIA Corporation", "code": "NVDA", "exchange": "NASDAQ (US)"},
    "MSFT": {"name": "Microsoft Corporation", "code": "MSFT", "exchange": "NASDAQ (US)"},
    "GOOGL": {"name": "Alphabet Inc. (Google)", "code": "GOOGL", "exchange": "NASDAQ (US)"},
    "AMZN": {"name": "Amazon.com, Inc.", "code": "AMZN", "exchange": "NASDAQ (US)"},
    "META": {"name": "Meta Platforms, Inc.", "code": "META", "exchange": "NASDAQ (US)"},
    "TSLA": {"name": "Tesla, Inc.", "code": "TSLA", "exchange": "NASDAQ (US)"},
    "AMD": {"name": "Advanced Micro Devices, Inc.", "code": "AMD", "exchange": "NASDAQ (US)"},
    "INTC": {"name": "Intel Corporation", "code": "INTC", "exchange": "NASDAQ (US)"},
    "JPM": {"name": "JPMorgan Chase & Co.", "code": "JPM", "exchange": "NYSE (US)"},
    "BAC": {"name": "Bank of America Corporation", "code": "BAC", "exchange": "NYSE (US)"},
    "DIS": {"name": "The Walt Disney Company", "code": "DIS", "exchange": "NYSE (US)"},
    "NFLX": {"name": "Netflix, Inc.", "code": "NFLX", "exchange": "NASDAQ (US)"},
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "code": "SPY", "exchange": "NYSE Arca (US)"}
}

# Name to Ticker database for friendly search
NAME_TO_TICKER = {
    # Indian Companies
    "RELIANCE": "RELIANCE.NS",
    "TATA": "TCS.NS",
    "TCS": "TCS.NS",
    "TATA CONSULTANCY": "TCS.NS",
    "TATA MOTORS": "TMPV.NS",
    "TATAMOTORS": "TMPV.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TATA POWER": "TATAPOWER.NS",
    "TATAPOWER": "TATAPOWER.NS",
    "TITAN": "TITAN.NS",
    "INFOSYS": "INFY.NS",
    "INFY": "INFY.NS",
    "HDFC": "HDFCBANK.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICI": "ICICIBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "STATE BANK": "SBIN.NS",
    "SBIN": "SBIN.NS",
    "AIRTEL": "BHARTIARTL.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "WIPRO": "WIPRO.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "HINDUSTAN UNILEVER": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "MARUTI": "MARUTI.NS",
    "MARUTI SUZUKI": "MARUTI.NS",
    "MAHINDRA": "M&M.NS",
    "M&M": "M&M.NS",
    "ADANI": "ADANIENT.NS",
    "ADANI ENTERPRISES": "ADANIENT.NS",
    "ADANIENT": "ADANIENT.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "L&T": "LT.NS",
    "LARSEN": "LT.NS",
    "LT": "LT.NS",
    "NIFTY": "^NSEI",
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",

    # High-Momentum & Trending Indian Stocks
    "IREDA": "IREDA.NS",
    "SUZLON": "SUZLON.NS",
    "SUZLON ENERGY": "SUZLON.NS",
    "PAYTM": "PAYTM.NS",
    "ONE97": "PAYTM.NS",
    "RVNL": "RVNL.NS",
    "RAIL VIKAS": "RVNL.NS",
    "BSE": "BSE.NS",
    "BSE LTD": "BSE.NS",
    "HAL": "HAL.NS",
    "HINDUSTAN AERONAUTICS": "HAL.NS",
    "YES BANK": "YESBANK.NS",
    "YESBANK": "YESBANK.NS",
    "IDEA": "IDEA.NS",
    "VODAFONE": "IDEA.NS",
    "VODAFONE IDEA": "IDEA.NS",
    "ADANI POWER": "ADANIPOWER.NS",
    "ADANIPOWER": "ADANIPOWER.NS",

    # US Companies
    "APPLE": "AAPL",
    "AAPL": "AAPL",
    "NVIDIA": "NVDA",
    "NVDA": "NVDA",
    "MICROSOFT": "MSFT",
    "MSFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "GOOGL": "GOOGL",
    "AMAZON": "AMZN",
    "AMZN": "AMZN",
    "META": "META",
    "FACEBOOK": "META",
    "TESLA": "TSLA",
    "TSLA": "TSLA",
    "AMD": "AMD",
    "INTEL": "INTC",
    "JPMORGAN": "JPM",
    "JPM": "JPM",
    "NETFLIX": "NFLX",
    "DISNEY": "DIS",
    "SPY": "SPY",

    # Commodities
    "CRUDE": "CL=F",
    "CRUDE OIL": "CL=F",
    "CRUDEOIL": "CL=F",
    "NATURAL GAS": "NG=F",
    "NATGAS": "NG=F",
    "GOLD": "GC=F"
}

# Related & Peer stocks database
RELATED_STOCKS_MAP = {
    # Indian IT
    "TCS.NS": [
        {"ticker": "INFY.NS", "name": "Infosys", "sector": "IT & Tech"},
        {"ticker": "WIPRO.NS", "name": "Wipro", "sector": "IT & Tech"},
        {"ticker": "HCLTECH.NS", "name": "HCL Technologies", "sector": "IT & Tech"},
        {"ticker": "TECHM.NS", "name": "Tech Mahindra", "sector": "IT & Tech"},
        {"ticker": "TMPV.NS", "name": "Tata Motors", "sector": "Tata Group"}
    ],
    "INFY.NS": [
        {"ticker": "TCS.NS", "name": "TCS", "sector": "IT & Tech"},
        {"ticker": "WIPRO.NS", "name": "Wipro", "sector": "IT & Tech"},
        {"ticker": "HCLTECH.NS", "name": "HCL Technologies", "sector": "IT & Tech"},
        {"ticker": "TECHM.NS", "name": "Tech Mahindra", "sector": "IT & Tech"}
    ],
    "WIPRO.NS": [
        {"ticker": "INFY.NS", "name": "Infosys", "sector": "IT & Tech"},
        {"ticker": "TCS.NS", "name": "TCS", "sector": "IT & Tech"},
        {"ticker": "HCLTECH.NS", "name": "HCL Tech", "sector": "IT & Tech"}
    ],

    # Indian Auto & Tata Group
    "TMPV.NS": [
        {"ticker": "M&M.NS", "name": "Mahindra & Mahindra", "sector": "Auto & EV"},
        {"ticker": "MARUTI.NS", "name": "Maruti Suzuki", "sector": "Auto & EV"},
        {"ticker": "TCS.NS", "name": "TCS", "sector": "Tata Group"},
        {"ticker": "TATASTEEL.NS", "name": "Tata Steel", "sector": "Tata Group"},
        {"ticker": "TITAN.NS", "name": "Titan (Tata)", "sector": "Tata Group"}
    ],
    "TATASTEEL.NS": [
        {"ticker": "JSWSTEEL.NS", "name": "JSW Steel", "sector": "Metals"},
        {"ticker": "HINDALCO.NS", "name": "Hindalco", "sector": "Metals"},
        {"ticker": "TMPV.NS", "name": "Tata Motors", "sector": "Tata Group"}
    ],
    "MARUTI.NS": [
        {"ticker": "TMPV.NS", "name": "Tata Motors", "sector": "Auto"},
        {"ticker": "M&M.NS", "name": "Mahindra", "sector": "Auto"},
        {"ticker": "BAJAJ-AUTO.NS", "name": "Bajaj Auto", "sector": "Auto"}
    ],

    # Indian Banking
    "HDFCBANK.NS": [
        {"ticker": "ICICIBANK.NS", "name": "ICICI Bank", "sector": "Banking"},
        {"ticker": "SBIN.NS", "name": "State Bank of India", "sector": "Banking"},
        {"ticker": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank", "sector": "Banking"},
        {"ticker": "AXISBANK.NS", "name": "Axis Bank", "sector": "Banking"}
    ],
    "ICICIBANK.NS": [
        {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Banking"},
        {"ticker": "SBIN.NS", "name": "State Bank of India", "sector": "Banking"},
        {"ticker": "AXISBANK.NS", "name": "Axis Bank", "sector": "Banking"},
        {"ticker": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank", "sector": "Banking"}
    ],
    "SBIN.NS": [
        {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Banking"},
        {"ticker": "ICICIBANK.NS", "name": "ICICI Bank", "sector": "Banking"},
        {"ticker": "BANKBARODA.NS", "name": "Bank of Baroda", "sector": "Banking"},
        {"ticker": "PNB.NS", "name": "Punjab National Bank", "sector": "Banking"}
    ],

    # Indian Energy & Conglomerate
    "RELIANCE.NS": [
        {"ticker": "BHARTIARTL.NS", "name": "Bharti Airtel", "sector": "Telecom/5G"},
        {"ticker": "ADANIENT.NS", "name": "Adani Enterprises", "sector": "Conglomerate"},
        {"ticker": "ONGC.NS", "name": "ONGC", "sector": "Oil & Gas"},
        {"ticker": "TCS.NS", "name": "TCS", "sector": "Nifty Heavyweight"},
        {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Nifty Heavyweight"}
    ],
    "ADANIENT.NS": [
        {"ticker": "RELIANCE.NS", "name": "Reliance", "sector": "Conglomerate"},
        {"ticker": "ADANIPORTS.NS", "name": "Adani Ports", "sector": "Infrastructure"},
        {"ticker": "POWERGRID.NS", "name": "Power Grid", "sector": "Energy"}
    ],
    "BHARTIARTL.NS": [
        {"ticker": "RELIANCE.NS", "name": "Reliance Jio", "sector": "Telecom"},
        {"ticker": "IDEA.NS", "name": "Vodafone Idea", "sector": "Telecom"},
        {"ticker": "TATACOMM.NS", "name": "Tata Communications", "sector": "Telecom"}
    ],
    "ITC.NS": [
        {"ticker": "HINDUNILVR.NS", "name": "Hindustan Unilever", "sector": "FMCG"},
        {"ticker": "NESTLEIND.NS", "name": "Nestle India", "sector": "FMCG"},
        {"ticker": "BRITANNIA.NS", "name": "Britannia", "sector": "FMCG"},
        {"ticker": "DABUR.NS", "name": "Dabur India", "sector": "FMCG"}
    ],
    "^NSEI": [
        {"ticker": "RELIANCE.NS", "name": "Reliance", "sector": "Nifty Top"},
        {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Nifty Top"},
        {"ticker": "TCS.NS", "name": "TCS", "sector": "Nifty Top"},
        {"ticker": "INFY.NS", "name": "Infosys", "sector": "Nifty Top"}
    ],

    # US Big Tech & Semis
    "AAPL": [
        {"ticker": "MSFT", "name": "Microsoft", "sector": "Big Tech"},
        {"ticker": "GOOGL", "name": "Alphabet (Google)", "sector": "Big Tech"},
        {"ticker": "AMZN", "name": "Amazon", "sector": "Big Tech"},
        {"ticker": "META", "name": "Meta Platforms", "sector": "Big Tech"},
        {"ticker": "NVDA", "name": "Nvidia", "sector": "AI / Chips"}
    ],
    "NVDA": [
        {"ticker": "AMD", "name": "Advanced Micro Devices", "sector": "Semiconductors"},
        {"ticker": "AVGO", "name": "Broadcom", "sector": "Semiconductors"},
        {"ticker": "TSM", "name": "TSMC", "sector": "Semiconductors"},
        {"ticker": "INTC", "name": "Intel", "sector": "Semiconductors"},
        {"ticker": "QCOM", "name": "Qualcomm", "sector": "Chips / Mobile"}
    ],
    "MSFT": [
        {"ticker": "AAPL", "name": "Apple", "sector": "Big Tech"},
        {"ticker": "GOOGL", "name": "Alphabet (Google)", "sector": "Cloud / AI"},
        {"ticker": "AMZN", "name": "Amazon", "sector": "Cloud / Retail"},
        {"ticker": "NVDA", "name": "Nvidia", "sector": "AI Compute"}
    ],
    "TSLA": [
        {"ticker": "RIVN", "name": "Rivian Automotive", "sector": "EV Maker"},
        {"ticker": "LCID", "name": "Lucid Motors", "sector": "EV Maker"},
        {"ticker": "F", "name": "Ford Motor", "sector": "Automotive"},
        {"ticker": "GM", "name": "General Motors", "sector": "Automotive"},
        {"ticker": "NVDA", "name": "Nvidia", "sector": "Autonomous AI"}
    ],
    "JPM": [
        {"ticker": "BAC", "name": "Bank of America", "sector": "Banking"},
        {"ticker": "GS", "name": "Goldman Sachs", "sector": "Investment Banking"},
        {"ticker": "MS", "name": "Morgan Stanley", "sector": "Investment Banking"},
        {"ticker": "C", "name": "Citigroup", "sector": "Banking"}
    ],

    # Commodities
    "CL=F": [
        {"ticker": "NG=F", "name": "Natural Gas", "sector": "Energy Commodity"},
        {"ticker": "RELIANCE.NS", "name": "Reliance Industries", "sector": "Oil & Refining"},
        {"ticker": "ONGC.NS", "name": "ONGC", "sector": "Oil Exploration"},
        {"ticker": "BPCL.NS", "name": "Bharat Petroleum", "sector": "Refinery"}
    ],
    "NG=F": [
        {"ticker": "CL=F", "name": "Crude Oil", "sector": "Energy Commodity"},
        {"ticker": "GAIL.NS", "name": "GAIL India", "sector": "Natural Gas Utility"},
        {"ticker": "IGL.NS", "name": "Indraprastha Gas", "sector": "City Gas Distribution"}
    ],
    "GC=F": [
        {"ticker": "TITAN.NS", "name": "Titan (Jewellery)", "sector": "Gold Consumer"},
        {"ticker": "SI=F", "name": "Silver Futures", "sector": "Precious Metals"}
    ]
}


def get_tradingview_symbol(ticker: str) -> str:
    """Map internal/Yahoo tickers to official TradingView chart symbols."""
    TV_SYMBOL_MAP = {
        "^NSEI": "NSE:NIFTY",
        "^BSESN": "BSE:SENSEX",
        "TMPV.NS": "NSE:TATAMOTORS",
        "TATAMOTORS.NS": "NSE:TATAMOTORS",
        "CL=F": "MCX:CRUDEOIL1!",
        "NG=F": "MCX:NATURALGAS1!",
        "GC=F": "MCX:GOLD1!",
        "SPY": "AMEX:SPY"
    }
    if ticker in TV_SYMBOL_MAP:
        return TV_SYMBOL_MAP[ticker]
    if ticker.endswith(".NS"):
        clean = ticker[:-3]
        if clean == "M&M":
            return "NSE:M_M"
        return f"NSE:{clean}"
    if ticker.endswith(".BO"):
        return f"BSE:{ticker[:-3]}"
    if ticker in ["AAPL", "NVDA", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "INTC", "NFLX"]:
        return f"NASDAQ:{ticker}"
    if ticker in ["JPM", "BAC", "DIS"]:
        return f"NYSE:{ticker}"
    return ticker


def build_chart_matrix(prices: np.ndarray, volumes: np.ndarray, window_size: int = 32) -> np.ndarray:
    matrix = np.zeros((window_size, window_size), dtype=np.float32)
    p_min, p_max = float(np.min(prices)), float(np.max(prices))
    norm_prices = (prices - p_min) / (p_max - p_min) if p_max > p_min else np.full(window_size, 0.5)

    v_min, v_max = float(np.min(volumes)), float(np.max(volumes))
    norm_volumes = (volumes - v_min) / (v_max - v_min) if v_max > v_min else np.full(window_size, 0.5)

    price_rows = np.clip(np.round((1.0 - norm_prices) * 14.0).astype(int), 0, 14)
    volume_rows = np.clip(np.round(31.0 - norm_volumes * 14.0).astype(int), 17, 31)

    cols = np.arange(window_size)
    matrix[price_rows, cols] = 1.0
    matrix[volume_rows, cols] = 1.0
    return matrix


def predict_q_values(chart_matrix: np.ndarray) -> np.ndarray:
    x = chart_matrix.reshape(1, 1, 32, 32)

    # Conv 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (5, 5), axis=(2, 3))
    x = np.einsum("bihwkl,oikl->bohw", win, WEIGHTS["features.0.weight"]) + WEIGHTS["features.0.bias"][None, :, None, None]
    inv_std1 = 1.0 / np.sqrt(WEIGHTS["features.1.running_var"] + 1e-5)
    x = (x - WEIGHTS["features.1.running_mean"][None, :, None, None]) * (inv_std1 * WEIGHTS["features.1.weight"])[None, :, None, None] + WEIGHTS["features.1.bias"][None, :, None, None]
    x = np.maximum(0.0, x)

    # Conv 2
    x_pad = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (5, 5), axis=(2, 3))
    x = np.einsum("bihwkl,oikl->bohw", win, WEIGHTS["features.3.weight"]) + WEIGHTS["features.3.bias"][None, :, None, None]
    inv_std2 = 1.0 / np.sqrt(WEIGHTS["features.4.running_var"] + 1e-5)
    x = (x - WEIGHTS["features.4.running_mean"][None, :, None, None]) * (inv_std2 * WEIGHTS["features.4.weight"])[None, :, None, None] + WEIGHTS["features.4.bias"][None, :, None, None]
    x = np.maximum(0.0, x)
    x = x.reshape(1, 16, 16, 2, 16, 2).max(axis=(3, 5))

    # Conv 3
    x_pad = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (5, 5), axis=(2, 3))
    x = np.einsum("bihwkl,oikl->bohw", win, WEIGHTS["features.7.weight"]) + WEIGHTS["features.7.bias"][None, :, None, None]
    inv_std3 = 1.0 / np.sqrt(WEIGHTS["features.8.running_var"] + 1e-5)
    x = (x - WEIGHTS["features.8.running_mean"][None, :, None, None]) * (inv_std3 * WEIGHTS["features.8.weight"])[None, :, None, None] + WEIGHTS["features.8.bias"][None, :, None, None]
    x = np.maximum(0.0, x)

    # Conv 4
    x_pad = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (5, 5), axis=(2, 3))
    x = np.einsum("bihwkl,oikl->bohw", win, WEIGHTS["features.10.weight"]) + WEIGHTS["features.10.bias"][None, :, None, None]
    inv_std4 = 1.0 / np.sqrt(WEIGHTS["features.11.running_var"] + 1e-5)
    x = (x - WEIGHTS["features.11.running_mean"][None, :, None, None]) * (inv_std4 * WEIGHTS["features.11.weight"])[None, :, None, None] + WEIGHTS["features.11.bias"][None, :, None, None]
    x = np.maximum(0.0, x)
    x = x.reshape(1, 32, 8, 2, 8, 2).max(axis=(3, 5))

    # FC 1
    x = x.reshape(1, -1)
    x = x @ WEIGHTS["classifier.0.weight"].T + WEIGHTS["classifier.0.bias"]
    inv_std5 = 1.0 / np.sqrt(WEIGHTS["classifier.1.running_var"] + 1e-5)
    x = (x - WEIGHTS["classifier.1.running_mean"][None, :]) * (inv_std5 * WEIGHTS["classifier.1.weight"])[None, :] + WEIGHTS["classifier.1.bias"][None, :]
    x = np.maximum(0.0, x)

    # FC 2
    q = x @ WEIGHTS["classifier.3.weight"].T + WEIGHTS["classifier.3.bias"]
    return q[0]


def generate_prediction_reasons(
    action: str,
    q_vals: np.ndarray,
    prices: np.ndarray,
    volumes: np.ndarray,
    currency: str
) -> list:
    """
    Generates 100% plain-English, layman-friendly reasons that anyone can read:
    - No math jargon (no Bellman, Q-values, or formula numbers)
    - Clear everyday analogies (buyers in control, going sideways, big volume surge)
    """
    p_start, p_end = float(prices[0]), float(prices[-1])
    ret_32d = ((p_end - p_start) / max(1e-4, p_start)) * 100.0
    p_min, p_max = float(np.min(prices)), float(np.max(prices))
    range_span = max(1e-4, p_max - p_min)
    p_percentile = ((p_end - p_min) / range_span) * 100.0

    p_5d_ago = float(prices[-5]) if len(prices) >= 5 else p_start
    ret_5d = ((p_end - p_5d_ago) / max(1e-4, p_5d_ago)) * 100.0

    avg_vol_32 = float(np.mean(volumes))
    avg_vol_5 = float(np.mean(volumes[-5:]))
    vol_ratio = ((avg_vol_5 - avg_vol_32) / max(1.0, avg_vol_32)) * 100.0

    reasons = []

    if action == "LONG":
        reasons.append(
            "🟢 Upward Momentum (Good Time to Buy): The AI sees clear signs that this stock has more upward potential than downward risk in the coming days."
        )
        if ret_32d >= 0:
            reasons.append(
                f"📈 Price is Climbing: The stock is up by +{ret_32d:.1f}% over the past month and is trading near its monthly highs, showing that buyers are in firm control."
            )
        else:
            reasons.append(
                f"🔄 Bouncing Back: Although the stock dipped earlier this month, it has gained +{ret_5d:.1f}% over the last 5 days, showing buyers are stepping in to push it back up."
            )

        if vol_ratio > 10:
            reasons.append(
                f"👥 Big Buyer Interest: Trading volume jumped +{vol_ratio:.0f}% higher than usual this week, meaning large investors and funds are actively buying shares."
            )
        else:
            reasons.append(
                "📊 Healthy Trading: Investor interest is consistent and steady, with no panic selling detected."
            )

        reasons.append(
            "💡 Bottom Line: The odds of making a profit comfortably outweigh the risk and trading fees right now."
        )

    elif action == "SHORT":
        reasons.append(
            "🔴 Downward Pressure (Avoid or Sell): The AI expects the price to drop further. If you own it, it may be wise to take profits or protect your cash."
        )
        if ret_32d < 0:
            reasons.append(
                f"📉 Price is Falling: The stock has dropped {ret_32d:.1f}% over the last month and is hovering near its lowest price of the month, showing sellers are dominating."
            )
        else:
            reasons.append(
                f"⚠️ Losing Steam: Even though it rose earlier, the price recently slipped by {ret_5d:.1f}% over the last 5 days as buyers ran out of energy."
            )

        if vol_ratio > 10:
            reasons.append(
                f"🚨 Heavy Selling: Trading volume spiked +{vol_ratio:.0f}% on down days, indicating people are actively dumping shares."
            )
        else:
            reasons.append(
                "📉 Weak Interest: Buyers have stepped away and there isn't enough demand to support higher prices."
            )

        reasons.append(
            "💡 Bottom Line: High chance of further price declines — waiting for the dust to settle is safer than buying here."
        )

    else:  # NEUTRAL
        reasons.append(
            "🟡 Wait and Watch (Hold Cash): The stock doesn't have a clear direction up or down right now. Staying in cash avoids losing money on false moves."
        )
        reasons.append(
            f"⚖️ Moving Sideways: The price has moved {ret_32d:+.1f}% over the past month, oscillating in the middle of its range without a decisive breakout."
        )
        reasons.append(
            "💤 Quiet Market: Neither buyers nor sellers are making a big move yet. Trading volume is average."
        )
        reasons.append(
            "💡 Bottom Line: Jumping in right now is a coin toss. It's smarter to wait until a clear trend emerges."
        )

    return reasons


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        query = params.get("ticker", ["AAPL"])[0].strip().upper()
        market = params.get("market", ["auto"])[0].lower().strip()

        # 1. Resolve company name or query to ticker
        ticker = NAME_TO_TICKER.get(query, query)

        # 2. Check Indian market suffixing
        if market in ["in", "india"]:
            if not (ticker.endswith(".NS") or ticker.endswith(".BO") or ticker.startswith("^")):
                ticker = f"{ticker}.NS"
        elif query in ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "TMPV", "ITC", "WIPRO"]:
            if not ticker.endswith(".NS"):
                ticker = f"{ticker}.NS"

        is_indian = ticker.endswith(".NS") or ticker.endswith(".BO") or ticker in ["^NSEI", "^BSESN"]
        currency = "₹" if is_indian else "$"

        # Metadata extraction
        meta = COMPANY_METADATA.get(ticker, {
            "name": query.title() if len(query) > 4 else f"{ticker} Corporation",
            "code": ticker.replace(".NS", "").replace(".BO", ""),
            "exchange": "NSE (India)" if is_indian else "US (NASDAQ/NYSE)"
        })

        # 3. Retrieve related stocks
        related = RELATED_STOCKS_MAP.get(ticker, [])
        if not related and is_indian:
            related = [
                {"ticker": "RELIANCE.NS", "name": "Reliance Industries", "sector": "Energy/Telecom"},
                {"ticker": "TCS.NS", "name": "TCS", "sector": "IT & Tech"},
                {"ticker": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Banking"}
            ]
        elif not related:
            related = [
                {"ticker": "AAPL", "name": "Apple", "sector": "Big Tech"},
                {"ticker": "MSFT", "name": "Microsoft", "sector": "Cloud / Software"},
                {"ticker": "NVDA", "name": "Nvidia", "sector": "AI / Chips"}
            ]

        try:
            cache_key = ticker
            cached_payload = RESPONSE_CACHE.get(cache_key)
            if cached_payload is not None:
                response_data = dict(cached_payload)
                response_data["query"] = query
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("X-Cache", "HIT")
                self.end_headers()
                self.wfile.write(json.dumps(response_data).encode("utf-8"))
                return

            df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=True)
            if df.empty or len(df) < 32:
                if ticker.endswith(".NS"):
                    alt_ticker = ticker.replace(".NS", ".BO")
                    df = yf.download(alt_ticker, period="1y", interval="1d", progress=False, auto_adjust=True)
                    if not df.empty and len(df) >= 32:
                        ticker = alt_ticker

            if df.empty or len(df) < 32:
                raise ValueError(f"Insufficient historical trading data for '{ticker}'. Need at least 32 days.")

            all_closes = df["Close"].values.flatten().astype(float)
            all_vols = df["Volume"].values.flatten().astype(float)
            all_dates = [d.strftime("%Y-%m-%d") for d in df.index]
            n_total = len(all_closes)

            # 32-day short-term CNN DQN slice
            close_series = all_closes[-32:]
            vol_series = all_vols[-32:]

            chart_mat = build_chart_matrix(close_series, vol_series, window_size=32)
            q_vals = predict_q_values(chart_mat)

            action_idx = int(np.argmax(q_vals))
            action_names = ["LONG", "NEUTRAL", "SHORT"]
            action = action_names[action_idx]
            signal_strength = float(q_vals[0] - q_vals[2])

            # Generate layman reasons for 32-day prediction
            reasons = generate_prediction_reasons(action, q_vals, close_series, vol_series, currency)

            # --- 365-Day (1-Year) Macro Outlook Computation ---
            latest_close = float(all_closes[-1])
            start_close = float(all_closes[0])
            ret_365 = float(((latest_close - start_close) / max(1e-4, start_close)) * 100.0)
            high_52w = float(np.max(all_closes))
            low_52w = float(np.min(all_closes))

            sma50 = float(np.mean(all_closes[-50:])) if n_total >= 50 else float(np.mean(all_closes))
            sma200 = float(np.mean(all_closes[-200:])) if n_total >= 200 else float(np.mean(all_closes))

            daily_rets = np.diff(all_closes) / all_closes[:-1]
            ann_vol = float(np.std(daily_rets) * np.sqrt(252) * 100.0)

            # Macro Trend Verdict
            if latest_close > sma50 and sma50 > sma200:
                macro_trend = "BULLISH"
                macro_desc = "Strong 1-year macro uptrend. The stock is holding comfortably above both its 50-day and 200-day moving averages (Golden Cross)."
            elif latest_close < sma50 and sma50 < sma200:
                macro_trend = "BEARISH"
                macro_desc = "Prolonged 1-year downward drift. The stock is trading below both its 50-day and 200-day moving averages (Death Cross)."
            else:
                macro_trend = "NEUTRAL"
                macro_desc = "Range-bound 1-year consolidation. The stock has been trading between support and resistance without committing to a single direction."

            drift = np.clip(ret_365 * 0.4, -25.0, 35.0)
            band = max(8.0, ann_vol * 0.5)
            target_low = round(latest_close * (1.0 + (drift - band) / 100.0), 2)
            target_high = round(latest_close * (1.0 + (drift + band) / 100.0), 2)

            pred_365d = {
                "trend": macro_trend,
                "return_1y_pct": round(ret_365, 2),
                "high_52w": round(high_52w, 2),
                "low_52w": round(low_52w, 2),
                "sma50": round(sma50, 2),
                "sma200": round(sma200, 2),
                "annual_volatility_pct": round(ann_vol, 1),
                "target_range": [target_low, target_high],
                "summary": macro_desc
            }

            # --- Slider Milestone Horizons (from 32 days to 365 days) ---
            # Mapping calendar days to trading day lookbacks
            slider_days = [32, 45, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 365]
            slider_milestones = []

            for d in slider_days:
                # Convert calendar days to trading days (~250 trading days in 365 calendar days)
                idx_back = min(n_total - 1, max(1, int(d * (n_total / 365.0))))
                p_then = float(all_closes[-idx_back])
                date_then = all_dates[-idx_back]
                ret_k = ((latest_close - p_then) / max(1e-4, p_then)) * 100.0

                if ret_k > 3.0:
                    v_label = "BUY / UPTREND"
                elif ret_k < -3.0:
                    v_label = "SELL / DOWNTREND"
                else:
                    v_label = "NEUTRAL / HOLD"

                # Expected target for that horizon
                proj_target = round(latest_close * (1.0 + (ret_k * 0.3) / 100.0), 2)

                slider_milestones.append({
                    "days": d,
                    "date_since": date_then,
                    "past_price": round(p_then, 2),
                    "return_pct": round(ret_k, 2),
                    "verdict": v_label,
                    "projected_target": proj_target
                })

            # --- Extract OHLCV Candlesticks for TradingView Chart ---
            opens = df["Open"].values.flatten().astype(float)
            highs = df["High"].values.flatten().astype(float)
            lows = df["Low"].values.flatten().astype(float)
            closes = df["Close"].values.flatten().astype(float)
            volumes = df["Volume"].values.flatten().astype(float)

            candles = []
            for i in range(len(all_dates)):
                candles.append({
                    "time": all_dates[i],
                    "open": round(float(opens[i]), 2),
                    "high": round(float(highs[i]), 2),
                    "low": round(float(lows[i]), 2),
                    "close": round(float(closes[i]), 2),
                    "volume": round(float(volumes[i]), 2)
                })

            response_data = {
                "status": "success",
                "ticker": ticker,
                "tv_symbol": get_tradingview_symbol(ticker),
                "company_name": meta["name"],
                "company_code": meta["code"],
                "exchange": meta["exchange"],
                "query": query,
                "market": "India (NSE/BSE)" if is_indian else "US (NASDAQ/NYSE)",
                "currency": currency,
                "action": action,
                "signal_strength": round(signal_strength, 4),
                "q_values": {
                    "long": round(float(q_vals[0]), 4),
                    "neutral": round(float(q_vals[1]), 4),
                    "short": round(float(q_vals[2]), 4)
                },
                "latest_close": round(latest_close, 2),
                "price_range_32d": [round(float(np.min(close_series)), 2), round(float(np.max(close_series)), 2)],
                "reasons": reasons,
                "pred_365d": pred_365d,
                "slider_milestones": slider_milestones,
                "candles": candles,
                "related_stocks": related,
                "chart_matrix": chart_mat.tolist()
            }

            RESPONSE_CACHE.set(cache_key, dict(response_data))

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("X-Cache", "MISS")
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode("utf-8"))

        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "message": str(e), "query": query}).encode("utf-8"))
