"""AkShare-first raw A-share history for Strategy V2 equity backtests."""
import sys
import types

import pandas as pd
import pytest

from app.services.strategy_v2 import equity_data


SESSIONS = ("2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06")
EM_DAILY = pd.DataFrame({
    "日期": [pd.Timestamp(day).date() for day in SESSIONS],
    "开盘": [180.0, 182.0, 176.0, 178.0],
    "收盘": [181.0, 181.5, 175.0, 179.0],
    "最高": [183.0, 183.0, 177.0, 180.0],
    "最低": [179.0, 180.0, 174.0, 177.0],
    "成交量": [1000, 2000, 3000, 4000],  # lots of 100 shares
})
TX_DAILY = pd.DataFrame({
    "date": [pd.Timestamp(day).date() for day in SESSIONS],
    "open": [180.0, 182.0, 176.0, 178.0],
    "close": [181.0, 181.5, 175.0, 179.0],
    "high": [183.0, 183.0, 177.0, 180.0],
    "low": [179.0, 180.0, 174.0, 177.0],
    "volume": [21403300.0, 19757600.0, 30111000.0, 40111200.0],  # already shares
})
EM_ACTIONS = pd.DataFrame([
    {"方案进度": "实施分配", "除权除息日": "2024-04-30", "送转股份-送转总比例": float("nan"),
     "现金分红-现金分红比例": 20.11},
    {"方案进度": "董事会预案", "除权除息日": "2024-06-10", "送转股份-送转总比例": 2.0,
     "现金分红-现金分红比例": 5.0},
])
SINA_ACTIONS = pd.DataFrame([
    {"进度": "实施", "除权除息日": "2024-04-30", "送股": 1, "转增": 0, "派息": 43.74},
    {"进度": "预案", "除权除息日": "2024-06-10", "送股": 0, "转增": 3, "派息": 10.0},
])


def fake_akshare(**overrides):
    """Stand-in for the akshare module: each entry is a frame, an exception or a callable."""
    module = types.ModuleType("akshare")

    def bind(value):
        def call(**kwargs):
            if isinstance(value, BaseException):
                raise value
            return value(**kwargs) if callable(value) else value
        return call

    for name, value in overrides.items():
        setattr(module, name, bind(value))
    return module


@pytest.fixture
def no_cutoff(monkeypatch):
    monkeypatch.setattr(equity_data, "_market_bar_cutoff", lambda *args, **kwargs: pd.Timestamp("2030-01-01"))


@pytest.fixture
def yahoo_calls(monkeypatch):
    calls = []

    def provider(*args, **kwargs):
        calls.append(args)
        return "yahoo-frame"

    monkeypatch.setattr(equity_data, "_fetch_raw_frame", provider)
    return calls


def test_cn_daily_uses_akshare_raw_prices_and_implemented_actions(monkeypatch, no_cutoff, yahoo_calls):
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(stock_zh_a_hist=EM_DAILY, stock_fhps_detail_em=EM_ACTIONS))
    frame = equity_data._fetch_default_raw_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06")
    assert yahoo_calls == []
    assert list(frame.columns) == ["open", "high", "low", "close", "volume", "split_ratio", "cash_dividend"]
    # Session midnight in Shanghai, expressed as UTC-naive like the Yahoo path.
    assert list(frame.index) == [pd.Timestamp(day) - pd.Timedelta(hours=8) for day in SESSIONS]
    assert list(frame["close"]) == [181.0, 181.5, 175.0, 179.0]
    assert list(frame["volume"]) == [100000.0, 200000.0, 300000.0, 400000.0]
    assert list(frame["split_ratio"]) == [1.0, 1.0, 1.0, 1.0]
    # 10派20.11元 is 2.011 per pre-action share; the unimplemented proposal is ignored.
    assert list(frame["cash_dividend"]) == [0.0, 0.0, pytest.approx(2.011), 0.0]


def test_cn_daily_falls_back_to_tencent_prices_and_sina_actions(monkeypatch, no_cutoff, yahoo_calls):
    reset = ConnectionError("Remote end closed connection without response")
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(
        stock_zh_a_hist=reset, stock_zh_a_hist_tx=TX_DAILY,
        stock_fhps_detail_em=reset, stock_history_dividend_detail=SINA_ACTIONS))
    frame = equity_data._fetch_default_raw_frame("CNStock", "600519", "1d", "2024-04-25", "2024-05-06")
    assert yahoo_calls == []
    assert list(frame["volume"])[0] == 21403300.0
    ex_date = frame.loc[pd.Timestamp("2024-04-30") - pd.Timedelta(hours=8)]
    assert ex_date["split_ratio"] == pytest.approx(1.1)
    assert ex_date["cash_dividend"] == pytest.approx(4.374)
    assert frame["cash_dividend"].sum() == pytest.approx(4.374)


def test_cn_daily_falls_back_to_yahoo_when_every_akshare_upstream_fails(monkeypatch, no_cutoff, yahoo_calls):
    reset = ConnectionError("Remote end closed connection without response")
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(
        stock_zh_a_hist=reset, stock_zh_a_hist_tx=reset, stock_zh_a_daily=reset,
        stock_fhps_detail_em=reset, stock_history_dividend_detail=reset))
    assert equity_data._fetch_default_raw_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06") == "yahoo-frame"
    assert len(yahoo_calls) == 1


def test_unavailable_action_feed_is_never_treated_as_no_actions(monkeypatch, no_cutoff, yahoo_calls):
    reset = ConnectionError("Remote end closed connection without response")
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(
        stock_zh_a_hist=EM_DAILY, stock_fhps_detail_em=reset, stock_history_dividend_detail=reset))
    assert equity_data._fetch_default_raw_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06") == "yahoo-frame"
    assert len(yahoo_calls) == 1


def test_empty_akshare_window_falls_back_to_yahoo(monkeypatch, no_cutoff, yahoo_calls):
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(
        stock_zh_a_hist=EM_DAILY.iloc[0:0], stock_zh_a_hist_tx=EM_DAILY.iloc[0:0],
        stock_zh_a_daily=EM_DAILY.iloc[0:0], stock_fhps_detail_em=EM_ACTIONS))
    assert equity_data._fetch_default_raw_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06") == "yahoo-frame"
    assert len(yahoo_calls) == 1


@pytest.mark.parametrize("market,timeframe", [("CNStock", "1h"), ("CNStock", "5m"), ("USStock", "1d"), ("HKStock", "1d")])
def test_intraday_and_other_markets_still_use_yahoo(monkeypatch, yahoo_calls, market, timeframe):
    def explode(**kwargs):
        raise AssertionError("akshare must not be contacted")

    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(
        stock_zh_a_hist=explode, stock_zh_a_hist_tx=explode, stock_zh_a_daily=explode,
        stock_fhps_detail_em=explode, stock_history_dividend_detail=explode))
    assert equity_data._fetch_default_raw_frame(market, "300750", timeframe, "2024-04-25", "2024-05-06") == "yahoo-frame"
    assert len(yahoo_calls) == 1


def test_unsupported_instrument_skips_every_provider(monkeypatch, yahoo_calls):
    def explode(**kwargs):
        raise AssertionError("akshare must not be contacted")

    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(stock_zh_a_hist=explode))
    with pytest.raises(ValueError, match="equityInstrumentUnsupported"):
        equity_data._fetch_default_raw_frame("CNStock", "510300", "1d", "2024-04-25", "2024-05-06")
    assert yahoo_calls == []


def test_action_without_price_bar_is_rejected(monkeypatch, no_cutoff):
    actions = EM_ACTIONS.copy()
    actions.loc[0, "除权除息日"] = "2024-04-28"  # inside the window, but no session bar
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(stock_zh_a_hist=EM_DAILY, stock_fhps_detail_em=actions))
    with pytest.raises(ValueError, match="action_without_price_bar"):
        equity_data._fetch_cn_akshare_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06")


def test_invalid_akshare_prices_are_rejected(monkeypatch, no_cutoff, yahoo_calls):
    broken = EM_DAILY.copy()
    broken.loc[1, "收盘"] = 0.0
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare(stock_zh_a_hist=broken, stock_fhps_detail_em=EM_ACTIONS))
    assert equity_data._fetch_default_raw_frame("CNStock", "300750", "1d", "2024-04-25", "2024-05-06") == "yahoo-frame"
    assert len(yahoo_calls) == 1


@pytest.mark.parametrize("symbol,expected", [
    ("300750", ("300750", "sz300750")),
    ("300750.SZ", ("300750", "sz300750")),
    ("600519", ("600519", "sh600519")),
    ("600519.SH", ("600519", "sh600519")),
    ("900901", ("900901", "sh900901")),
    ("200011", ("200011", "sz200011")),
    ("830799", ("830799", "bj830799")),
])
def test_akshare_symbol_mapping(symbol, expected):
    assert equity_data._cn_akshare_symbols("CNStock", symbol) == expected


@pytest.mark.parametrize("symbol", ["ABC", "30075", "3007500"])
def test_akshare_symbol_mapping_rejects_non_a_share_codes(symbol):
    with pytest.raises(ValueError, match="equityInstrumentUnsupported"):
        equity_data._cn_akshare_symbols("CNStock", symbol)
