"""Unit tests for AperiodicTools. The ``aperiodic`` SDK is replaced by a fake, so nothing touches the network."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pytest

aperiodic = pytest.importorskip("aperiodic")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from agno.tools.aperiodic import (  # noqa: E402
    PREVIEW_URL,
    PRICING_URL,
    AperiodicTools,
    describe_error,
    estimate_bars,
    parse_coverage,
)

API_KEY = "test-key-123"

RANGE: Dict[str, Any] = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "start_date": "2025-05-01",
    "end_date": "2025-05-01",
    "interval": "5m",
}

SYMBOLS = {
    "binance-futures": [
        "perpetual-BTC-USDT:USDT",
        "perpetual-BTC-USDC:USDC",
        "perpetual-TSLA-USDT:USDT",
        "perpetual-XAU-USDT:USDT",
        "perpetual-PAXG-USDT:USDT",
        "perpetual-LUNA-BUSD:BUSD",
        "future-BTC-USDT:USDT-20250926",
    ],
    "okx-perps": ["perpetual-BTC-USDT:USDT", "perpetual-TSLA-USDT:USDT"],
    "hyperliquid-perps": [
        "perpetual-BTC-USDC:USDC",
        "perpetual-XYZ:TSLA-USDC:USDC",
        "perpetual-XYZ:GOLD-USDC:USDC",
    ],
}


def ohlcv_frame(rows: int = 288):
    close = 100.0 + np.arange(rows, dtype="float64")
    return pd.DataFrame(
        {
            "time": pd.date_range("2025-05-01", periods=rows, freq="5min"),
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(rows, 2.0),
            "volume_notional": close * 2.0,
        }
    )


def wide_frame(columns: int = 12, rows: int = 24):
    data: Dict[str, Any] = {"time": pd.date_range("2025-05-01", periods=rows, freq="1h")}
    for index in range(columns):
        data[f"col_{index}"] = np.linspace(index, index + 1, rows, dtype="float32")
    return pd.DataFrame(data)


def coverage_listing() -> Dict[str, Any]:
    def days(first: str, last: str = "2026-11-25") -> Dict[str, Any]:
        return {"first": first, "last": last, "days": 1}

    trades = {
        "binance-futures": {
            "perpetual-BTC-USDT:USDT": days("2020-01-01"),
            "perpetual-TSLA-USDT:USDT": days("2026-02-01"),
            "perpetual-XAU-USDT:USDT": days("2026-01-01"),
            "perpetual-PAXG-USDT:USDT": days("2025-04-01"),
        },
        "okx-perps": {"perpetual-TSLA-USDT:USDT": days("2026-03-01")},
        "hyperliquid-perps": {
            "perpetual-XYZ:TSLA-USDC:USDC": days("2026-01-01"),
            "perpetual-XYZ:GOLD-USDC:USDC": days("2026-01-01"),
        },
    }
    quotes = {"binance-futures": {"perpetual-BTC-USDT:USDT": days("2019-12-31")}}
    return {"schema_version": 1, "coverage": {"datasets": {"trades": trades, "quotes": quotes}}}


@dataclass
class FakeSDK:
    frame: Any = field(default_factory=ohlcv_frame)
    error: Optional[Exception] = None
    coverage_error: Optional[Exception] = None
    calls: List[Any] = field(default_factory=list)

    async def _data(self, name: str, kwargs: Dict[str, Any]):
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error
        return self.frame.copy()

    async def get_ohlcv_async(self, **kwargs: Any):
        return await self._data("get_ohlcv_async", kwargs)

    async def get_derivative_metrics_async(self, **kwargs: Any):
        return await self._data("get_derivative_metrics_async", kwargs)

    async def get_metrics_async(self, **kwargs: Any):
        return await self._data("get_metrics_async", kwargs)

    async def get_symbols_async(self, **kwargs: Any):
        self.calls.append(("get_symbols_async", kwargs))
        if self.error is not None:
            raise self.error
        return list(SYMBOLS[kwargs["exchange"]])

    async def get_raw_coverage_async(self, **kwargs: Any):
        self.calls.append(("get_raw_coverage_async", kwargs))
        if self.coverage_error is not None:
            raise self.coverage_error
        return coverage_listing()

    def names(self) -> List[str]:
        return [name for name, _ in self.calls]


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch, tmp_path):
    """Neither an environment key nor a key saved by aperiodic.login() leaks in."""
    monkeypatch.delenv("APERIODIC_API_KEY", raising=False)
    monkeypatch.setenv("APERIODIC_CONFIG_DIR", str(tmp_path / "aperiodic-config"))


@pytest.fixture
def fake_sdk(monkeypatch):
    fake = FakeSDK()
    for name in (
        "get_ohlcv_async",
        "get_derivative_metrics_async",
        "get_metrics_async",
        "get_symbols_async",
        "get_raw_coverage_async",
    ):
        monkeypatch.setattr(aperiodic, name, getattr(fake, name))
    return fake


# Initialization


def test_registers_all_four_tools_by_default():
    toolkit = AperiodicTools(api_key=API_KEY)
    assert toolkit.name == "aperiodic_tools"
    assert list(toolkit.functions) == [
        "aperiodic_symbol_search",
        "aperiodic_ohlcv",
        "aperiodic_derivatives",
        "aperiodic_metrics",
    ]
    assert set(toolkit.async_functions) == set(toolkit.functions)


def test_enable_flags_choose_tools():
    toolkit = AperiodicTools(enable_symbol_search=False, enable_derivatives=False, enable_metrics=False)
    assert list(toolkit.functions) == ["aperiodic_ohlcv"]
    assert list(AperiodicTools(enable_ohlcv=False, all=True).functions) == [
        "aperiodic_symbol_search",
        "aperiodic_ohlcv",
        "aperiodic_derivatives",
        "aperiodic_metrics",
    ]


def test_include_and_exclude_tools():
    assert list(AperiodicTools(include_tools=["aperiodic_metrics"]).functions) == ["aperiodic_metrics"]
    assert "aperiodic_ohlcv" not in AperiodicTools(exclude_tools=["aperiodic_ohlcv"]).functions


def test_api_key_from_argument_and_environment(monkeypatch):
    assert AperiodicTools(api_key="explicit").api_key == "explicit"
    monkeypatch.setenv("APERIODIC_API_KEY", "env_key")
    assert AperiodicTools().api_key == "env_key"
    monkeypatch.delenv("APERIODIC_API_KEY")
    assert AperiodicTools().api_key is None


def test_model_facing_schemas():
    toolkit = AperiodicTools(api_key=API_KEY)
    toolkit.functions["aperiodic_ohlcv"].process_entrypoint()
    toolkit.functions["aperiodic_metrics"].process_entrypoint()
    ohlcv = toolkit.functions["aperiodic_ohlcv"].to_dict()
    props = ohlcv["parameters"]["properties"]
    assert props["exchange"]["enum"] == ["binance-futures", "okx-perps", "hyperliquid-perps"]
    assert props["interval"]["enum"] == ["15s", "30s", "1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    assert set(ohlcv["parameters"]["required"]) == {"exchange", "symbol", "start_date", "end_date"}
    assert "First UTC day" in props["start_date"]["description"]
    assert "aperiodic_symbol_search" in ohlcv["description"]
    assert "metric" in toolkit.functions["aperiodic_metrics"].to_dict()["parameters"]["required"]


# Data tools


def test_ohlcv_summary(fake_sdk):
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE))
    assert result["rows"] == 288
    assert result["dataset"] == "ohlcv"
    assert result["first_time"] == "2025-05-01 00:00"
    assert result["time_zone"] == "UTC, start of each interval"
    assert result["period"]["open"] == 99.5
    assert result["period"]["close"] == 387.0
    assert result["period"]["high"] == 388.0
    assert result["period"]["volume"] == 576.0
    assert len(result["last_rows"]["rows"]) == 10
    assert result["rows_note"] == "Showing the last 10 of 288 rows."
    name, kwargs = fake_sdk.calls[0]
    assert name == "get_ohlcv_async"
    assert kwargs["api_key"] == API_KEY
    assert kwargs["preview"] is False
    assert kwargs["output"] == "pandas"


def test_output_is_compact(fake_sdk):
    text = AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE)
    assert len(text) < 3000
    assert "\n" not in text


def test_derivatives_pass_metric_and_columns(fake_sdk):
    fake_sdk.frame = wide_frame(columns=3)
    result = json.loads(
        AperiodicTools(api_key=API_KEY).aperiodic_derivatives(metric="funding", columns=["col_1"], **RANGE)
    )
    assert fake_sdk.calls[0][0] == "get_derivative_metrics_async"
    assert fake_sdk.calls[0][1]["metric"] == "funding"
    assert result["dataset"] == "funding"
    assert list(result["stats"]) == ["col_1"]


def test_metrics_default_columns_are_capped(fake_sdk):
    fake_sdk.frame = wide_frame(columns=12)
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_metrics(metric="flow", **RANGE))
    assert fake_sdk.calls[0][0] == "get_metrics_async"
    assert len(result["stats"]) == 8
    assert len(result["all_columns"]) == 12
    assert "pass columns" in result["columns_note"]


def test_unknown_column_is_reported(fake_sdk):
    fake_sdk.frame = wide_frame()
    text = AperiodicTools(api_key=API_KEY).aperiodic_metrics(metric="flow", columns=["nope"], **RANGE)
    assert "Unknown column(s): nope" in text
    assert "col_0" in text


def test_empty_result_explains_itself(fake_sdk):
    fake_sdk.frame = ohlcv_frame(rows=0)
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE))
    assert result["rows"] == 0
    assert "aperiodic_symbol_search" in result["note"]


def test_last_n_zero_omits_rows(fake_sdk):
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(last_n=0, **RANGE))
    assert "last_rows" not in result


def test_bad_arguments_are_returned_as_text(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    assert "end_date must be on or after start_date" in toolkit.aperiodic_ohlcv(
        **{**RANGE, "start_date": "2025-05-02", "end_date": "2025-05-01"}
    )
    assert "YYYY-MM-DD" in toolkit.aperiodic_ohlcv(**{**RANGE, "start_date": "May 1"})
    assert "last_n must be between" in toolkit.aperiodic_ohlcv(last_n=500, **RANGE)
    assert fake_sdk.calls == []


def test_oversized_request_is_refused(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY, max_bars=1000)
    text = toolkit.aperiodic_ohlcv(**{**RANGE, "interval": "1m", "end_date": "2025-05-31"})
    assert "more than this tool's limit of 1,000" in text
    assert fake_sdk.calls == []


def test_estimate_bars():
    from datetime import date

    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 1), "1h") == 24
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 2), "15s") == 11520
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 1), "weird") == 0


# Access: key, preview, errors


def test_no_key_falls_back_to_preview(fake_sdk):
    result = json.loads(AperiodicTools().aperiodic_ohlcv(**RANGE))
    assert result["access"] == "public preview (no API key)"
    assert fake_sdk.calls[0][1]["preview"] is True
    assert fake_sdk.calls[0][1]["api_key"] is None


def test_env_key_is_used(fake_sdk, monkeypatch):
    monkeypatch.setenv("APERIODIC_API_KEY", "env_key")
    AperiodicTools().aperiodic_ohlcv(**RANGE)
    assert fake_sdk.calls[0][1]["api_key"] == "env_key"
    assert fake_sdk.calls[0][1]["preview"] is False


def test_preview_true_ignores_the_key(fake_sdk):
    AperiodicTools(api_key=API_KEY, preview=True).aperiodic_ohlcv(**RANGE)
    assert fake_sdk.calls[0][1]["preview"] is True
    assert fake_sdk.calls[0][1]["api_key"] is None


def test_preview_false_requires_a_key(fake_sdk):
    text = AperiodicTools(preview=False).aperiodic_ohlcv(**RANGE)
    assert "No Aperiodic API key" in text
    assert fake_sdk.calls == []


def test_api_refusal_is_returned_as_text(fake_sdk):
    fake_sdk.error = aperiodic.APIError("Interval 15s requires an Institutional plan", 403)
    text = AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**{**RANGE, "interval": "15s"})
    assert "Aperiodic API error 403" in text
    assert PRICING_URL in text


def test_preview_refusal_points_to_the_catalog(fake_sdk):
    fake_sdk.error = aperiodic.APIError("Requested parameters do not match any available preview data", 400)
    text = AperiodicTools().aperiodic_ohlcv(**RANGE)
    assert PREVIEW_URL in text
    assert "free account key" in text


def test_unexpected_errors_propagate(fake_sdk):
    fake_sdk.error = RuntimeError("bug")
    with pytest.raises(RuntimeError):
        AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE)


def test_describe_error_wording():
    assert "check APERIODIC_API_KEY" in describe_error(aperiodic.APIError("Authorization Required", 401), preview=False)
    assert "Rate limited" in describe_error(aperiodic.APIError("slow down", 429), preview=False)
    assert "Retry later" in describe_error(aperiodic.DownloadError(2025, 5, Exception("boom")), preview=False)


def test_key_is_never_in_the_output(fake_sdk):
    assert API_KEY not in AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE)


# Async


async def test_async_tool(fake_sdk):
    text = await AperiodicTools(api_key=API_KEY).aaperiodic_ohlcv(**RANGE)
    assert json.loads(text)["rows"] == 288


async def test_async_tool_returns_errors_as_text(fake_sdk):
    fake_sdk.error = aperiodic.APIError("nope", 403)
    assert "403" in await AperiodicTools(api_key=API_KEY).aaperiodic_ohlcv(**RANGE)


async def test_sync_tool_inside_a_running_loop(fake_sdk):
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_ohlcv(**RANGE))
    assert result["rows"] == 288


# Symbol search


def matches_of(text: str) -> List[Dict[str, str]]:
    return json.loads(text)["matches"]


def test_search_with_key_uses_the_symbol_list(fake_sdk):
    text = AperiodicTools(api_key=API_KEY).aperiodic_symbol_search("TSLA")
    result = json.loads(text)
    assert {m["exchange"] for m in result["matches"]} == {"binance-futures", "okx-perps", "hyperliquid-perps"}
    assert "symbol_list" not in result
    assert fake_sdk.names().count("get_symbols_async") == 3
    binance = next(m for m in result["matches"] if m["exchange"] == "binance-futures")
    assert binance == {
        "exchange": "binance-futures",
        "symbol": "perpetual-TSLA-USDT:USDT",
        "first_day": "2026-02-01",
        "last_day": "2026-11-25",
    }


def test_search_without_key_uses_public_coverage(fake_sdk):
    result = json.loads(AperiodicTools().aperiodic_symbol_search("TSLA"))
    assert "public coverage listing" in result["symbol_list"]
    assert fake_sdk.names() == ["get_raw_coverage_async"]
    assert len(result["matches"]) == 3


def test_search_aliases_and_exchange_filter(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    gold = {m["symbol"] for m in matches_of(toolkit.aperiodic_symbol_search("gold"))}
    assert {"perpetual-XAU-USDT:USDT", "perpetual-PAXG-USDT:USDT", "perpetual-XYZ:GOLD-USDC:USDC"} <= gold
    only = matches_of(toolkit.aperiodic_symbol_search("TSLA", exchange="okx-perps"))
    assert [m["exchange"] for m in only] == ["okx-perps"]


def test_search_dated_futures_on_request(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    assert not any(m["symbol"].startswith("future-") for m in matches_of(toolkit.aperiodic_symbol_search("BTC")))
    dated = matches_of(toolkit.aperiodic_symbol_search("BTC", include_dated_futures=True))
    assert any(m["symbol"].startswith("future-") for m in dated)


def test_search_exact_id_and_quote(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    exact = matches_of(toolkit.aperiodic_symbol_search("perpetual-BTC-USDC:USDC"))
    assert {(m["exchange"], m["symbol"]) for m in exact} == {
        ("binance-futures", "perpetual-BTC-USDC:USDC"),
        ("hyperliquid-perps", "perpetual-BTC-USDC:USDC"),
    }
    quoted = matches_of(toolkit.aperiodic_symbol_search("BTC-USDT"))
    assert {m["symbol"] for m in quoted} == {"perpetual-BTC-USDT:USDT"}
    assert matches_of(toolkit.aperiodic_symbol_search("btcusdt"))[0]["symbol"] == "perpetual-BTC-USDT:USDT"


def test_search_limit_and_no_match(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    result = json.loads(toolkit.aperiodic_symbol_search("BTC", limit=1))
    assert len(result["matches"]) == 1
    assert result["total"] > 1
    assert "Showing the best 1" in result["note"]
    nothing = json.loads(toolkit.aperiodic_symbol_search("ZZZZ"))
    assert nothing["matches"] == []
    assert "No symbol matched" in nothing["note"]


def test_search_rejects_bad_arguments(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    assert "query must not be empty" in toolkit.aperiodic_symbol_search("  ")
    assert "limit must be between 1 and 50" in toolkit.aperiodic_symbol_search("BTC", limit=0)
    assert fake_sdk.calls == []


def test_search_caches_symbol_lists(fake_sdk):
    toolkit = AperiodicTools(api_key=API_KEY)
    toolkit.aperiodic_symbol_search("BTC")
    toolkit.aperiodic_symbol_search("TSLA")
    assert fake_sdk.names().count("get_symbols_async") == 3
    assert fake_sdk.names().count("get_raw_coverage_async") == 1
    AperiodicTools(api_key=API_KEY, cache_seconds=0).aperiodic_symbol_search("BTC")
    assert fake_sdk.names().count("get_symbols_async") == 6


def test_search_survives_missing_coverage_with_a_key(fake_sdk):
    fake_sdk.coverage_error = aperiodic.APIError("down", 500)
    result = json.loads(AperiodicTools(api_key=API_KEY).aperiodic_symbol_search("TSLA"))
    assert len(result["matches"]) == 3
    assert "first_day" not in result["matches"][0]


def test_search_without_key_reports_coverage_errors(fake_sdk):
    fake_sdk.coverage_error = aperiodic.APIError("down", 500)
    assert "Aperiodic API error 500" in AperiodicTools().aperiodic_symbol_search("TSLA")


async def test_async_search(fake_sdk):
    text = await AperiodicTools(api_key=API_KEY).aaperiodic_symbol_search("XAU")
    assert any(m["symbol"] == "perpetual-XAU-USDT:USDT" for m in matches_of(text))


def test_parse_coverage_merges_datasets_and_ignores_junk():
    merged = parse_coverage(coverage_listing())
    assert merged["binance-futures"]["perpetual-BTC-USDT:USDT"] == ("2019-12-31", "2026-11-25")
    assert parse_coverage("nope") == {}
    assert parse_coverage({"coverage": {"datasets": {"trades": {"x": {"s": {"first": 1}}}}}}) == {"x": {}}
