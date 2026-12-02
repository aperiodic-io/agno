import asyncio
import concurrent.futures
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from os import getenv
from typing import Any, Coroutine, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, TypeVar

from agno.tools import Toolkit
from agno.utils.log import log_debug

try:
    import aperiodic
    import httpx
    import pandas as pd
except ImportError:
    raise ImportError("`aperiodic` not installed. Please install using `pip install 'aperiodic[pandas]'`.")

T = TypeVar("T")

API_KEY_ENV = "APERIODIC_API_KEY"
PRICING_URL = "https://aperiodic.io/pricing"
PREVIEW_URL = "https://aperiodic.io/catalog#preview"

NO_KEY_MESSAGE = (
    f"No Aperiodic API key: set {API_KEY_ENV}, pass api_key=, or run "
    "aperiodic.login() once on this machine. A free account key covers a fixed "
    f"sample of markets and dates; see {PRICING_URL}."
)

PREVIEW_NOTE = (
    "No Aperiodic API key is set, so this used the public preview, which serves "
    f"only a small fixed sample (listed at {PREVIEW_URL}). Set {API_KEY_ENV} for "
    "more: a free account key covers a fixed sample of markets and dates; see "
    f"{PRICING_URL}."
)

ExchangeName = Literal["binance-futures", "okx-perps", "hyperliquid-perps"]
IntervalName = Literal["15s", "30s", "1m", "5m", "15m", "30m", "1h", "4h", "1d"]
TimestampName = Literal["exchange", "true"]
DerivativeMetricName = Literal["funding", "open_interest", "basis", "derivative_price"]
MetricName = Literal[
    "flow",
    "trade_size",
    "impact",
    "slippage",
    "vtwap",
    "range",
    "returns",
    "updownticks",
    "run_structure",
    "l1_price",
    "l1_imbalance",
    "l1_liquidity",
    "l2_imbalance",
    "l2_liquidity",
]

EXCHANGES: Tuple[str, ...] = ("binance-futures", "okx-perps", "hyperliquid-perps")

TIME_COLUMN = "time"  # The interval-start column (UTC) every Aperiodic dataset carries.
MAX_SEARCH_RESULTS = 50
MAX_LAST_ROWS = 50  # The most rows a tool result ever repeats verbatim.
DEFAULT_LAST_ROWS = 10
MAX_SUMMARY_COLUMNS = 8  # Columns summarized when the caller does not choose them.
SIGNIFICANT_DIGITS = 7

NO_ROWS_NOTE = (
    "No rows. The symbol may not exist on this exchange, or it has no data for "
    "these dates (not yet listed, or delisted). Check the id and its first and "
    "last day with aperiodic_symbol_search."
)

_INTERVAL_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

# Exchange -> symbol id -> (first day, last day).
Coverage = Dict[str, Dict[str, Tuple[str, str]]]


class AperiodicToolError(Exception):
    """A refusal or bad request, worded so a model can correct its next call."""


class AperiodicTools(Toolkit):
    """
    AperiodicTools gives an agent point-in-time market data for perpetual futures on Binance, OKX and
    Hyperliquid: crypto, tokenized stocks, indices and commodities, delisted contracts included.
    Every tool answers with a compact JSON summary sized for a model's context, not the full series.

    Without an API key the tools use Aperiodic's public preview, which serves only a small fixed sample.
    A key can be made at https://aperiodic.io/home/api.

    Args:
        api_key (Optional[str]): Aperiodic API key. Read from APERIODIC_API_KEY when not passed; the key
            saved by `aperiodic.login()` is used when neither is set.
        preview (Optional[bool]): None uses a key when one is found, else the public preview.
            True always uses the preview; False requires a key. Default: None.
        max_bars (int): Largest request, in intervals, the data tools accept. Default: 250,000.
        cache_seconds (float): How long symbol lists are reused before being fetched again. Default: 3600.
        enable_symbol_search (bool): Enable the aperiodic_symbol_search tool. Default: True.
        enable_ohlcv (bool): Enable the aperiodic_ohlcv tool. Default: True.
        enable_derivatives (bool): Enable the aperiodic_derivatives tool. Default: True.
        enable_metrics (bool): Enable the aperiodic_metrics tool. Default: True.
        all (bool): Enable all tools. Overrides individual flags when True. Default: False.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        preview: Optional[bool] = None,
        max_bars: int = 250_000,
        cache_seconds: float = 3600.0,
        enable_symbol_search: bool = True,
        enable_ohlcv: bool = True,
        enable_derivatives: bool = True,
        enable_metrics: bool = True,
        all: bool = False,
        **kwargs,
    ):
        self.api_key: Optional[str] = api_key or getenv(API_KEY_ENV)
        self.preview = preview
        self.max_bars = max_bars
        self.cache_seconds = cache_seconds
        self._symbol_cache: Dict[str, Tuple[float, List[str]]] = {}
        self._coverage_cache: Optional[Tuple[float, Coverage]] = None

        tools: List[Any] = []
        async_tools: List[tuple] = []
        if all or enable_symbol_search:
            tools.append(self.aperiodic_symbol_search)
            async_tools.append((self.aaperiodic_symbol_search, "aperiodic_symbol_search"))
        if all or enable_ohlcv:
            tools.append(self.aperiodic_ohlcv)
            async_tools.append((self.aaperiodic_ohlcv, "aperiodic_ohlcv"))
        if all or enable_derivatives:
            tools.append(self.aperiodic_derivatives)
            async_tools.append((self.aaperiodic_derivatives, "aperiodic_derivatives"))
        if all or enable_metrics:
            tools.append(self.aperiodic_metrics)
            async_tools.append((self.aaperiodic_metrics, "aperiodic_metrics"))

        name = kwargs.pop("name", "aperiodic_tools")
        super().__init__(name=name, tools=tools, async_tools=async_tools, **kwargs)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def aperiodic_symbol_search(
        self,
        query: str,
        exchange: Optional[ExchangeName] = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        """Find Aperiodic symbol ids for an asset across perpetual futures on binance-futures, okx-perps and
        hyperliquid-perps: crypto, tokenized stocks (TSLA, NVDA, AAPL), indices (SPX, US500) and commodities
        (XAU, GOLD, WTI), delisted contracts included. Search by ticker or common name. Returns exchange,
        symbol id and first_day/last_day, the first and last UTC day Aperiodic has data for the contract
        (a last_day in the past means it stopped trading). Call this before the other Aperiodic tools when
        unsure of a symbol id or its dates.

        Args:
            query (str): Asset ticker or name, e.g. 'BTC', 'TSLA', 'XAU', 'gold', 'S&P 500', or 'BTC-USDT'
                to fix the quote currency. A full Atlas id checks that it exists.
            exchange (Optional[str]): Limit to one venue (binance-futures, okx-perps or hyperliquid-perps);
                all three when left out.
            include_dated_futures (bool): Also list dated (expiring) futures, e.g. Binance quarterlies.
            limit (int): Most matches to return (1-50). Default: 20.

        Returns:
            str: JSON with the matches (exchange, symbol, first_day, last_day), the total, and a note when
                nothing matched or the list was cut. Errors come back as text.
        """
        return self._guard(lambda: _run_sync(self._search(query, exchange, include_dated_futures, limit)))

    async def aaperiodic_symbol_search(
        self,
        query: str,
        exchange: Optional[ExchangeName] = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        """Find Aperiodic symbol ids for an asset across perpetual futures on binance-futures, okx-perps and
        hyperliquid-perps: crypto, tokenized stocks (TSLA, NVDA, AAPL), indices (SPX, US500) and commodities
        (XAU, GOLD, WTI), delisted contracts included. Search by ticker or common name. Returns exchange,
        symbol id and first_day/last_day, the first and last UTC day Aperiodic has data for the contract
        (a last_day in the past means it stopped trading). Call this before the other Aperiodic tools when
        unsure of a symbol id or its dates.

        Args:
            query (str): Asset ticker or name, e.g. 'BTC', 'TSLA', 'XAU', 'gold', 'S&P 500', or 'BTC-USDT'
                to fix the quote currency. A full Atlas id checks that it exists.
            exchange (Optional[str]): Limit to one venue (binance-futures, okx-perps or hyperliquid-perps);
                all three when left out.
            include_dated_futures (bool): Also list dated (expiring) futures, e.g. Binance quarterlies.
            limit (int): Most matches to return (1-50). Default: 20.

        Returns:
            str: JSON with the matches (exchange, symbol, first_day, last_day), the total, and a note when
                nothing matched or the list was cut. Errors come back as text.
        """
        return await self._aguard(self._search(query, exchange, include_dated_futures, limit))

    def aperiodic_ohlcv(
        self,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
    ) -> str:
        """Get OHLCV price bars for a perpetual futures contract from Aperiodic: crypto, tokenized stocks,
        indices and commodities on Binance, OKX and Hyperliquid, delisted contracts included. The result's
        period block is the whole range as one bar (open, high, low, close, change_pct, volume). Returns a
        compact JSON summary, not the full series: row count, first/last time, per-column
        first/last/min/max/mean and the last_n rows. Refusals (plan or preview limits) come back as an error
        message. Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps),
        perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid HIP-3
        market; XYZ is its dex). If unsure of a symbol or its dates, call aperiodic_symbol_search first.
        Dates are UTC days, end_date inclusive; result times are UTC interval starts. Use a coarse interval
        (1h, 4h, 1d) for long ranges.

        Args:
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.

        Returns:
            str: A compact JSON summary of the bars. Errors come back as text.
        """
        return self._guard(
            lambda: _run_sync(
                self._summarize(
                    "ohlcv", None, exchange, symbol, start_date, end_date, interval, timestamp, last_n, None
                )
            )
        )

    async def aaperiodic_ohlcv(
        self,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
    ) -> str:
        """Get OHLCV price bars for a perpetual futures contract from Aperiodic: crypto, tokenized stocks,
        indices and commodities on Binance, OKX and Hyperliquid, delisted contracts included. The result's
        period block is the whole range as one bar (open, high, low, close, change_pct, volume). Returns a
        compact JSON summary, not the full series: row count, first/last time, per-column
        first/last/min/max/mean and the last_n rows. Refusals (plan or preview limits) come back as an error
        message. Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps),
        perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid HIP-3
        market; XYZ is its dex). If unsure of a symbol or its dates, call aperiodic_symbol_search first.
        Dates are UTC days, end_date inclusive; result times are UTC interval starts. Use a coarse interval
        (1h, 4h, 1d) for long ranges.

        Args:
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.

        Returns:
            str: A compact JSON summary of the bars. Errors come back as text.
        """
        return await self._aguard(
            self._summarize("ohlcv", None, exchange, symbol, start_date, end_date, interval, timestamp, last_n, None)
        )

    def aperiodic_derivatives(
        self,
        metric: DerivativeMetricName,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: Optional[List[str]] = None,
    ) -> str:
        """Get derivatives data for a perpetual futures contract from Aperiodic: funding (funding rate),
        open_interest (contracts and notional), basis (perpetual vs index price) or derivative_price (last,
        mark and index prices). Returns a compact JSON summary, not the full series: row count, first/last
        time, per-column first/last/min/max/mean and the last_n rows. Refusals (plan or preview limits) come
        back as an error message. Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures,
        okx-perps), perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid
        HIP-3 market; XYZ is its dex). If unsure of a symbol or its dates, call aperiodic_symbol_search
        first. Dates are UTC days, end_date inclusive; result times are UTC interval starts. Use a coarse
        interval (1h, 4h, 1d) for long ranges.

        Args:
            metric (str): funding: funding rate. open_interest: open interest in contracts and notional.
                basis: perpetual vs index price, also in bps. derivative_price: last, mark and index prices.
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.
            columns (Optional[List[str]]): Columns to summarize; all of them when left out.

        Returns:
            str: A compact JSON summary of the derivatives series. Errors come back as text.
        """
        return self._guard(
            lambda: _run_sync(
                self._summarize(
                    "derivatives", metric, exchange, symbol, start_date, end_date, interval, timestamp, last_n, columns
                )
            )
        )

    async def aaperiodic_derivatives(
        self,
        metric: DerivativeMetricName,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: Optional[List[str]] = None,
    ) -> str:
        """Get derivatives data for a perpetual futures contract from Aperiodic: funding (funding rate),
        open_interest (contracts and notional), basis (perpetual vs index price) or derivative_price (last,
        mark and index prices). Returns a compact JSON summary, not the full series: row count, first/last
        time, per-column first/last/min/max/mean and the last_n rows. Refusals (plan or preview limits) come
        back as an error message. Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures,
        okx-perps), perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid
        HIP-3 market; XYZ is its dex). If unsure of a symbol or its dates, call aperiodic_symbol_search
        first. Dates are UTC days, end_date inclusive; result times are UTC interval starts. Use a coarse
        interval (1h, 4h, 1d) for long ranges.

        Args:
            metric (str): funding: funding rate. open_interest: open interest in contracts and notional.
                basis: perpetual vs index price, also in bps. derivative_price: last, mark and index prices.
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.
            columns (Optional[List[str]]): Columns to summarize; all of them when left out.

        Returns:
            str: A compact JSON summary of the derivatives series. Errors come back as text.
        """
        return await self._aguard(
            self._summarize(
                "derivatives", metric, exchange, symbol, start_date, end_date, interval, timestamp, last_n, columns
            )
        )

    def aperiodic_metrics(
        self,
        metric: MetricName,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: Optional[List[str]] = None,
    ) -> str:
        """Get order flow, liquidity and market microstructure metrics for a perpetual futures contract from
        Aperiodic, computed per interval from trades and the order book (see metric). Datasets have many
        columns: pass columns to pick the ones you need (the result lists all of them). Returns a compact
        JSON summary, not the full series: row count, first/last time, per-column first/last/min/max/mean and
        the last_n rows. Refusals (plan or preview limits) come back as an error message. Symbols are Atlas
        ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps), perpetual-BTC-USDC:USDC
        (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid HIP-3 market; XYZ is its dex). If
        unsure of a symbol or its dates, call aperiodic_symbol_search first. Dates are UTC days, end_date
        inclusive; result times are UTC interval starts. Use a coarse interval (1h, 4h, 1d) for long ranges.

        Args:
            metric (str): flow: taker buy/sell volume and counts, volume delta, flow toxicity, by order size.
                trade_size: volume and counts by order size. impact: price impact (Amihud, Kyle lambda).
                slippage: taker slippage in bps. vtwap: VWAP and TWAP. range: high-low range and price
                distribution. returns: realized volatility, jumps, autocorrelation. updownticks: uptick and
                downtick counts and volumes. run_structure: runs of same-side trades. l1_price: best bid/ask
                and mid. l1_imbalance: top-of-book imbalance. l1_liquidity: spread and top-of-book depth.
                l2_imbalance and l2_liquidity: order book imbalance and depth at several levels.
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.
            columns (Optional[List[str]]): Columns to summarize. Left out, the first 8 are summarized and the
                result lists all column names.

        Returns:
            str: A compact JSON summary of the metric. Errors come back as text.
        """
        return self._guard(
            lambda: _run_sync(
                self._summarize(
                    "metrics", metric, exchange, symbol, start_date, end_date, interval, timestamp, last_n, columns
                )
            )
        )

    async def aaperiodic_metrics(
        self,
        metric: MetricName,
        exchange: ExchangeName,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: IntervalName = "1h",
        timestamp: TimestampName = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: Optional[List[str]] = None,
    ) -> str:
        """Get order flow, liquidity and market microstructure metrics for a perpetual futures contract from
        Aperiodic, computed per interval from trades and the order book (see metric). Datasets have many
        columns: pass columns to pick the ones you need (the result lists all of them). Returns a compact
        JSON summary, not the full series: row count, first/last time, per-column first/last/min/max/mean and
        the last_n rows. Refusals (plan or preview limits) come back as an error message. Symbols are Atlas
        ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps), perpetual-BTC-USDC:USDC
        (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a Hyperliquid HIP-3 market; XYZ is its dex). If
        unsure of a symbol or its dates, call aperiodic_symbol_search first. Dates are UTC days, end_date
        inclusive; result times are UTC interval starts. Use a coarse interval (1h, 4h, 1d) for long ranges.

        Args:
            metric (str): flow: taker buy/sell volume and counts, volume delta, flow toxicity, by order size.
                trade_size: volume and counts by order size. impact: price impact (Amihud, Kyle lambda).
                slippage: taker slippage in bps. vtwap: VWAP and TWAP. range: high-low range and price
                distribution. returns: realized volatility, jumps, autocorrelation. updownticks: uptick and
                downtick counts and volumes. run_structure: runs of same-side trades. l1_price: best bid/ask
                and mid. l1_imbalance: top-of-book imbalance. l1_liquidity: spread and top-of-book depth.
                l2_imbalance and l2_liquidity: order book imbalance and depth at several levels.
            exchange (str): Venue: binance-futures, okx-perps or hyperliquid-perps.
            symbol (str): Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX),
                perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC (Hyperliquid HIP-3).
                Find it with aperiodic_symbol_search.
            start_date (str): First UTC day, YYYY-MM-DD.
            end_date (str): Last UTC day, YYYY-MM-DD (inclusive).
            interval (str): Bar length (15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h or 1d). 15s and 30s are not
                available on every plan. Default: 1h.
            timestamp (str): 'exchange': times reported by the venue. 'true': when the data reached
                Aperiodic's servers. Default: exchange.
            last_n (int): How many of the latest rows to include (0-50). Default: 10.
            columns (Optional[List[str]]): Columns to summarize. Left out, the first 8 are summarized and the
                result lists all column names.

        Returns:
            str: A compact JSON summary of the metric. Errors come back as text.
        """
        return await self._aguard(
            self._summarize(
                "metrics", metric, exchange, symbol, start_date, end_date, interval, timestamp, last_n, columns
            )
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _guard(call: Any) -> str:
        try:
            return call()
        except AperiodicToolError as e:
            log_debug(f"Aperiodic tool refused: {e}")
            return str(e)

    @staticmethod
    async def _aguard(coro: Coroutine[Any, Any, str]) -> str:
        try:
            return await coro
        except AperiodicToolError as e:
            log_debug(f"Aperiodic tool refused: {e}")
            return str(e)

    def _access(self) -> Tuple[Optional[str], bool]:
        """The key to send and whether to use the public preview endpoint.

        preview=True always uses the preview. preview=None uses a key when one is found (passed in,
        APERIODIC_API_KEY or the one aperiodic.login() saved) and falls back to the preview.
        preview=False requires a key.
        """
        if self.preview:
            return None, True
        key = self.api_key or aperiodic.default_api_key()
        if key:
            return key, False
        if self.preview is False:
            raise AperiodicToolError(NO_KEY_MESSAGE)
        return None, True

    async def _summarize(
        self,
        dataset: str,
        metric: Optional[str],
        exchange: str,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str,
        timestamp: str,
        last_n: int,
        columns: Optional[List[str]],
    ) -> str:
        start, end = _parse_range(start_date, end_date)
        if not 0 <= last_n <= MAX_LAST_ROWS:
            raise AperiodicToolError(f"Invalid arguments: last_n must be between 0 and {MAX_LAST_ROWS}.")
        bars = estimate_bars(start, end, interval)
        if bars > self.max_bars:
            raise AperiodicToolError(
                f"This request spans about {bars:,} {interval} intervals, more than "
                f"this tool's limit of {self.max_bars:,}. Use a coarser interval or a "
                "shorter date range."
            )
        api_key, preview = self._access()
        frame = await _fetch_frame(
            dataset,
            metric=metric,
            exchange=exchange,
            symbol=symbol,
            interval=interval,
            timestamp=timestamp,
            start_date=start,
            end_date=end,
            api_key=api_key,
            preview=preview,
        )
        request: Dict[str, Any] = {
            "exchange": exchange,
            "symbol": symbol,
            "dataset": metric or dataset,
            "interval": interval,
            "timestamp": timestamp,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        if preview:
            request["access"] = "public preview (no API key)"
        summary = summarize_frame(frame, request=request, last_n=last_n, columns=columns, ohlcv=dataset == "ohlcv")
        return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

    def _fresh(self, fetched_at: float) -> bool:
        return time.monotonic() - fetched_at < self.cache_seconds

    async def _symbols(self, exchange: str, api_key: str) -> List[str]:
        cached = self._symbol_cache.get(exchange)
        if cached and self._fresh(cached[0]):
            return cached[1]
        symbols = await _fetch_symbols(exchange, api_key)
        self._symbol_cache[exchange] = (time.monotonic(), symbols)
        return symbols

    async def _coverage(self, *, required: bool) -> Coverage:
        cached = self._coverage_cache
        if cached and self._fresh(cached[0]):
            return cached[1]
        try:
            coverage = await _fetch_coverage()
        except AperiodicToolError:
            if required:
                raise
            return {}
        self._coverage_cache = (time.monotonic(), coverage)
        return coverage

    async def _search(
        self,
        query: str,
        exchange: Optional[str],
        include_dated_futures: bool,
        limit: int,
    ) -> str:
        if not query or not query.strip():
            raise AperiodicToolError("Invalid arguments: query must not be empty.")
        if not 1 <= limit <= MAX_SEARCH_RESULTS:
            raise AperiodicToolError(f"Invalid arguments: limit must be between 1 and {MAX_SEARCH_RESULTS}.")
        api_key, preview = self._access()
        venues: List[str] = [exchange] if exchange else list(EXCHANGES)
        if api_key and not preview:
            coverage, lists = await asyncio.gather(
                self._coverage(required=False),
                asyncio.gather(*(self._symbols(venue, api_key) for venue in venues)),
            )
            symbols = dict(zip(venues, lists))
        else:
            coverage = await self._coverage(required=True)
            symbols = {venue: list(coverage.get(venue, {})) for venue in venues}

        matches = find_matches(query, symbols, coverage, include_dated_futures=include_dated_futures)
        result: Dict[str, Any] = {"query": query}
        if preview:
            result["symbol_list"] = (
                "public coverage listing (no API key set); it may miss a few contracts the full symbol list has"
            )
        result["matches"] = [
            {
                key: value
                for key, value in (
                    ("exchange", match.exchange),
                    ("symbol", match.symbol),
                    ("first_day", match.first_day),
                    ("last_day", match.last_day),
                )
                if value is not None
            }
            for match in matches[:limit]
        ]
        result["total"] = len(matches)
        if not matches:
            result["note"] = (
                "No symbol matched. Search by ticker without the quote currency "
                "(BTC, ETH, TSLA, XAU, GOLD). Hyperliquid HIP-3 markets carry a dex "
                "prefix, e.g. XYZ:TSLA."
            )
        elif len(matches) > limit:
            result["note"] = (
                f"Showing the best {limit} of {len(matches)}. Narrow by exchange or "
                "quote currency (e.g. 'BTC-USDT'), or raise limit."
            )
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------


def _parse_range(start_date: str, end_date: str) -> Tuple[date, date]:
    try:
        start = date.fromisoformat(str(start_date))
        end = date.fromisoformat(str(end_date))
    except ValueError:
        raise AperiodicToolError("Invalid arguments: start_date and end_date must be UTC days as YYYY-MM-DD.")
    if end < start:
        raise AperiodicToolError("Invalid arguments: end_date must be on or after start_date")
    return start, end


def estimate_bars(start_date: date, end_date: date, interval: str) -> int:
    """Upper bound on the rows a request returns."""
    match = re.fullmatch(r"(\d+)([smhd])", interval)
    if not match:
        return 0
    seconds = int(match.group(1)) * _INTERVAL_SECONDS[match.group(2)]
    days = (end_date - start_date).days + 1
    return days * 86400 // seconds


def _run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code.

    Inside a running event loop (a notebook, an async framework calling a sync tool) the coroutine runs on
    its own loop in a worker thread, so nothing has to patch the caller's loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def describe_error(error: Exception, *, preview: bool) -> str:
    """A refusal or failure, worded so a model can correct its next call."""
    if isinstance(error, aperiodic.APIError):
        status = error.status_code
        text = f"Aperiodic API error {status}: {error.message}"
        details = [str(detail) for detail in (error.details or []) if detail]
        if details:
            text += f" ({'; '.join(details)})"
        if preview:
            return f"{text}. {PREVIEW_NOTE}"
        if status == 401:
            return f"{text}. The API key was rejected; check {API_KEY_ENV}."
        if status == 403:
            return f"{text}. See {PRICING_URL} for what each plan covers."
        if status == 429:
            return f"{text}. Rate limited: wait before retrying."
        return text
    if isinstance(error, aperiodic.DownloadError):
        return f"Downloading a data file from Aperiodic failed ({error}). Retry later."
    if isinstance(error, httpx.HTTPError):
        return f"Could not reach Aperiodic ({type(error).__name__}: {error}). Retry later."
    return str(error)


_HANDLED_ERRORS = (
    aperiodic.APIError,
    aperiodic.DownloadError,
    aperiodic.AperiodicDataError,
    httpx.HTTPError,
)


async def _fetch_frame(
    dataset: str,
    *,
    metric: Optional[str],
    exchange: str,
    symbol: str,
    interval: str,
    timestamp: str,
    start_date: date,
    end_date: date,
    api_key: Optional[str],
    preview: bool,
) -> "pd.DataFrame":
    """One dataset for one symbol and date range, as a pandas DataFrame."""
    params: Dict[str, Any] = {
        "api_key": api_key,
        "exchange": exchange,
        "symbol": symbol,
        "interval": interval,
        "timestamp": timestamp,
        "start_date": start_date,
        "end_date": end_date,
        "output": "pandas",
        "show_progress": False,
        "preview": preview,
    }
    try:
        if dataset == "ohlcv":
            return await aperiodic.get_ohlcv_async(**params)
        if dataset == "derivatives":
            return await aperiodic.get_derivative_metrics_async(metric=metric, **params)
        return await aperiodic.get_metrics_async(metric=metric, **params)
    except _HANDLED_ERRORS as e:
        raise AperiodicToolError(describe_error(e, preview=preview)) from e


async def _fetch_symbols(exchange: str, api_key: str) -> List[str]:
    """Every symbol id Aperiodic lists for ``exchange``, delisted ones included."""
    try:
        symbols = await aperiodic.get_symbols_async(api_key=api_key, exchange=exchange)
    except _HANDLED_ERRORS as e:
        raise AperiodicToolError(describe_error(e, preview=False)) from e
    return list(symbols)


async def _fetch_coverage() -> Coverage:
    """First and last day Aperiodic holds data for each contract (public, no key).

    Read from the raw data coverage listing: per dataset, venue and symbol, the first and last day captured.
    The days are merged across datasets.
    """
    try:
        listing = await aperiodic.get_raw_coverage_async()
    except _HANDLED_ERRORS as e:
        raise AperiodicToolError(describe_error(e, preview=False)) from e
    return parse_coverage(listing)


def parse_coverage(listing: Any) -> Coverage:
    coverage: Coverage = {}
    if not isinstance(listing, dict):
        return coverage
    datasets = listing.get("coverage", {}).get("datasets", {})
    if not isinstance(datasets, dict):
        return coverage
    for venues in datasets.values():
        if not isinstance(venues, dict):
            continue
        for exchange, symbols in venues.items():
            if not isinstance(symbols, dict):
                continue
            merged = coverage.setdefault(exchange, {})
            for symbol, days in symbols.items():
                if not isinstance(days, dict):
                    continue
                first, last = days.get("first"), days.get("last")
                if not isinstance(first, str) or not isinstance(last, str):
                    continue
                known = merged.get(symbol)
                if known:
                    first, last = min(first, known[0]), max(last, known[1])
                merged[symbol] = (first, last)
    return coverage


# ----------------------------------------------------------------------
# Summaries: turn a DataFrame into something small enough for a model's context
# ----------------------------------------------------------------------


def format_time(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    if stamp.second or stamp.microsecond:
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    return stamp.strftime("%Y-%m-%d %H:%M")


def compact_value(value: Any) -> Any:
    """A JSON-safe value with floats cut to a few significant digits."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return format_time(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}")
    return str(value)


def _first_valid(series: "pd.Series") -> Any:
    index = series.first_valid_index()
    return None if index is None else series.loc[index]


def _last_valid(series: "pd.Series") -> Any:
    index = series.last_valid_index()
    return None if index is None else series.loc[index]


def _column_stats(series: "pd.Series") -> Dict[str, Any]:
    if series.isna().all():
        return {"first": None, "last": None, "min": None, "max": None, "mean": None}
    return {
        "first": compact_value(_first_valid(series)),
        "last": compact_value(_last_valid(series)),
        "min": compact_value(series.min()),
        "max": compact_value(series.max()),
        "mean": compact_value(series.mean()),
    }


def _ohlcv_period(frame: "pd.DataFrame") -> Dict[str, Any]:
    """The whole range as one bar, plus its change."""
    period: Dict[str, Any] = {}
    if "open" in frame:
        period["open"] = compact_value(_first_valid(frame["open"]))
    if "high" in frame:
        period["high"] = compact_value(frame["high"].max())
    if "low" in frame:
        period["low"] = compact_value(frame["low"].min())
    if "close" in frame:
        period["close"] = compact_value(_last_valid(frame["close"]))
    opened, closed = period.get("open"), period.get("close")
    if isinstance(opened, (int, float)) and isinstance(closed, (int, float)) and opened:
        period["change_pct"] = compact_value((closed / opened - 1) * 100)
    for column in ("volume", "volume_notional"):
        if column in frame:
            period[column] = compact_value(frame[column].sum())
    return period


def select_columns(available: Sequence[str], requested: Optional[Sequence[str]]) -> List[str]:
    """The columns to summarize: the requested ones, else the first few."""
    if not requested:
        return list(available[:MAX_SUMMARY_COLUMNS])
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise AperiodicToolError(f"Unknown column(s): {', '.join(unknown)}. This dataset has: {', '.join(available)}.")
    return list(dict.fromkeys(requested))


def summarize_frame(
    frame: "pd.DataFrame",
    *,
    request: Dict[str, Any],
    last_n: int = DEFAULT_LAST_ROWS,
    columns: Optional[Sequence[str]] = None,
    ohlcv: bool = False,
) -> Dict[str, Any]:
    """Describe ``frame`` in a few hundred tokens, whatever its length.

    The result repeats ``request``, then gives the row count, the first and last interval, per-column
    statistics (or, for OHLCV, the range as one bar) and the last ``last_n`` rows (at most MAX_LAST_ROWS).
    """
    summary: Dict[str, Any] = dict(request)
    if frame.empty:
        summary["rows"] = 0
        summary["note"] = NO_ROWS_NOTE
        return summary

    value_columns = [name for name in frame.columns if name != TIME_COLUMN]
    selected = select_columns(value_columns, columns)
    has_time = TIME_COLUMN in frame.columns

    summary["rows"] = len(frame)
    if has_time:
        summary["first_time"] = format_time(frame[TIME_COLUMN].iloc[0])
        summary["last_time"] = format_time(frame[TIME_COLUMN].iloc[-1])
        summary["time_zone"] = "UTC, start of each interval"

    if len(selected) < len(value_columns):
        summary["all_columns"] = value_columns
        summary["columns_note"] = (
            f"Summarizing {len(selected)} of {len(value_columns)} columns; pass columns=[...] to choose others."
        )

    if ohlcv:
        summary["period"] = _ohlcv_period(frame)
    else:
        summary["stats"] = {
            name: _column_stats(frame[name]) for name in selected if pd.api.types.is_numeric_dtype(frame[name])
        }

    shown = max(0, min(last_n, MAX_LAST_ROWS))
    if shown:
        tail = frame.tail(shown)
        header = ([TIME_COLUMN] if has_time else []) + selected
        summary["last_rows"] = {
            "columns": header,
            "rows": [
                [compact_value(value) for value in row] for row in tail[header].itertuples(index=False, name=None)
            ],
        }
        if shown < len(frame):
            summary["rows_note"] = f"Showing the last {shown} of {len(frame)} rows."
    return summary


# ----------------------------------------------------------------------
# Symbol search: match a model's free-text asset query against Atlas symbol ids
# ----------------------------------------------------------------------

QUOTE_CURRENCIES = ("USDT0", "USDT", "USDC", "USDH", "USDE", "BUSD", "USD")
PERP_WORDS = frozenset({"PERP", "PERPS", "PERPETUAL", "PERPETUALS"})
MAIN_QUOTES = frozenset({"USDT", "USDC"})

# A few names a model is likely to use for markets whose tickers differ by venue.
ALIASES: Dict[str, Tuple[str, ...]] = {
    "GOLD": ("GOLD", "XAU", "XAUT", "PAXG"),
    "SILVER": ("SILVER", "XAG"),
    "OIL": ("OIL", "WTI", "BRENT"),
    "CRUDE": ("OIL", "WTI", "BRENT"),
    "CRUDEOIL": ("OIL", "WTI", "BRENT"),
    "SP500": ("SPX", "SP500", "US500", "USA500"),
    "SNP500": ("SPX", "SP500", "US500", "USA500"),
    "SPX": ("SPX", "SP500", "US500", "USA500"),
    "US500": ("SPX", "SP500", "US500", "USA500"),
    "NASDAQ": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
    "NASDAQ100": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
    "NDX": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
}


@dataclass(frozen=True)
class AtlasSymbol:
    """The parts of an Atlas id such as ``perpetual-XYZ:TSLA-USDC:USDC``."""

    symbol: str
    kind: str
    dex: Optional[str]
    asset: str
    quote: str
    settle: str


def parse_symbol(symbol: str) -> Optional[AtlasSymbol]:
    kind, separator, rest = symbol.partition("-")
    parts = rest.split("-")
    if not separator or len(parts) < 2 or not parts[0]:
        return None
    dex, _, asset = parts[0].rpartition(":")
    quote, _, settle = parts[1].partition(":")
    return AtlasSymbol(symbol, kind, dex or None, asset.upper(), quote, settle)


@dataclass(frozen=True)
class Query:
    assets: Tuple[str, ...]
    quote: Optional[str] = None
    dex: Optional[str] = None
    exact: Optional[str] = None


def parse_query(text: str) -> Query:
    """Read ``"TSLA"``, ``"btc-usdt"``, ``"BTCUSDT"``, ``"XYZ:TSLA"`` or a full id."""
    raw = text.strip()
    if raw.lower().startswith(("perpetual-", "future-")):
        return Query(assets=(), exact=raw)

    tokens = [token for token in re.split(r"[\s/_\-]+", raw.upper()) if token]
    if len(tokens) > 1:
        tokens = [token for token in tokens if token not in PERP_WORDS] or tokens
    if not tokens:
        return Query(assets=())
    alias = ALIASES.get(re.sub(r"[^A-Z0-9]", "", "".join(tokens).replace("&", "N")))
    if alias:
        return Query(assets=alias)

    head = tokens[0]
    quote = tokens[1] if len(tokens) > 1 else None
    dex, _, asset = head.rpartition(":")
    return Query(assets=(asset,), quote=quote, dex=dex or None)


def strip_quote(asset: str) -> Optional[Tuple[str, str]]:
    """``"BTCUSDT"`` -> ``("BTC", "USDT")``; None when no quote currency ends it."""
    for quote in QUOTE_CURRENCIES:
        if asset.endswith(quote) and len(asset) > len(quote):
            return asset[: -len(quote)], quote
    return None


def _rank(candidate: AtlasSymbol, query: Query) -> Optional[int]:
    if query.quote and query.quote not in (candidate.quote, candidate.settle):
        return None
    if query.dex and candidate.dex != query.dex:
        return None
    best: Optional[int] = None
    asset = candidate.asset
    unscaled = re.sub(r"^\d+", "", asset)
    for wanted in query.assets:
        if asset == wanted:
            rank = 0
        elif unscaled == wanted:
            rank = 1
        elif len(wanted) >= 3 and asset.startswith(wanted):
            rank = 2
        elif len(wanted) >= 3 and wanted in asset:
            rank = 3
        else:
            continue
        best = rank if best is None else min(best, rank)
    return best


@dataclass(frozen=True)
class Match:
    exchange: str
    symbol: str
    rank: int
    first_day: Optional[str]
    last_day: Optional[str]
    main_contract: bool = True  # A USDT- or USDC-quoted perpetual, listed ahead of other quotes and expiries.


def find_matches(
    query_text: str,
    symbols: Mapping[str, Iterable[str]],
    coverage: Mapping[str, Mapping[str, Tuple[str, str]]],
    *,
    include_dated_futures: bool = False,
) -> List[Match]:
    """Symbols matching the query, best first, contracts still trading first."""
    query = parse_query(query_text)
    matches = _collect(query, symbols, coverage, include_dated_futures)
    if not matches and not query.exact and query.assets and not query.quote:
        split = strip_quote(query.assets[0])
        if split:
            retry = Query(assets=(split[0],), quote=split[1], dex=query.dex)
            matches = _collect(retry, symbols, coverage, include_dated_futures)
    newest = max((match.last_day or "" for match in matches), default="")
    return sorted(
        matches,
        key=lambda match: (
            match.rank,
            (match.last_day or "") < newest,
            not match.main_contract,
            match.exchange,
            match.symbol,
        ),
    )


def _collect(
    query: Query,
    symbols: Mapping[str, Iterable[str]],
    coverage: Mapping[str, Mapping[str, Tuple[str, str]]],
    include_dated_futures: bool,
) -> List[Match]:
    matches: List[Match] = []
    for exchange, listed in symbols.items():
        days_by_symbol = coverage.get(exchange, {})
        for symbol in listed:
            parsed = parse_symbol(symbol)
            rank: Optional[int]
            if query.exact is not None:
                rank = 0 if symbol.lower() == query.exact.lower() else None
            elif parsed is None:
                continue
            elif parsed.kind != "perpetual" and not include_dated_futures:
                continue
            else:
                rank = _rank(parsed, query)
            if rank is None:
                continue
            first_day, last_day = days_by_symbol.get(symbol, (None, None))
            main_contract = parsed is not None and parsed.kind == "perpetual" and parsed.quote in MAIN_QUOTES
            matches.append(Match(exchange, symbol, rank, first_day, last_day, main_contract))
    return matches
