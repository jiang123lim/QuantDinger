"""A-share point-in-time fundamental history (Eastmoney by-report statements)."""

import sys
import types

import pandas as pd
import pytest

from app.data_sources import cn_hk_fundamentals
from app.services.fundamental_data import FUNDAMENTAL_FIELDS, FundamentalDataService


def _row(period_end, notice_date, *, revenue, net_income, equity):
    return {
        "period_end": period_end,
        "notice_date": notice_date,
        "update_date": notice_date,
        "revenue": revenue,
        "operating_income": net_income * 2,
        "net_income": net_income,
        "total_assets": 1000.0,
        "total_liabilities": 400.0,
        "shareholder_equity": equity,
        "current_assets": 300.0,
        "current_liabilities": 200.0,
        "shares_outstanding": 100.0,
        "short_loan": 50.0,
        "long_loan": 30.0,
        "bond_payable": None,
        "operating_cash_flow": 15.0,
        "capital_expenditure": 5.0,
    }


def _history_rows():
    # Cumulative year-to-date reports, exactly as Eastmoney returns them.
    return [
        _row("2024-03-31", "2024-04-25", revenue=100.0, net_income=10.0, equity=500.0),
        _row("2024-06-30", "2024-07-28", revenue=220.0, net_income=30.0, equity=550.0),
        _row("2024-09-30", "2024-10-25", revenue=360.0, net_income=60.0, equity=600.0),
        _row("2024-12-31", "2025-03-20", revenue=520.0, net_income=100.0, equity=700.0),
        _row("2025-03-31", "2025-04-25", revenue=150.0, net_income=25.0, equity=720.0),
    ]


def _closes():
    return {
        "2024-04-25": 10.0,
        "2024-07-28": 12.0,
        "2024-10-25": 14.0,
        "2025-03-20": 16.0,
        "2025-04-25": 18.0,
    }


def _service(monkeypatch, rows, closes):
    monkeypatch.setattr(cn_hk_fundamentals, "fetch_cn_financial_history", lambda _code: rows)
    monkeypatch.setattr(cn_hk_fundamentals, "fetch_cn_close_history", lambda _code, _start, _end: closes)
    persisted = []
    service = FundamentalDataService()
    monkeypatch.setattr(service, "upsert", persisted.append)
    return service, persisted


def test_cn_history_persists_point_in_time_quarters(monkeypatch):
    service, persisted = _service(monkeypatch, _history_rows(), _closes())

    result = service.sync_history(market="CNStock", symbol="300750")

    assert result["observations"] == 5
    assert result["providerSymbol"] == "SZ300750"
    assert result["firstAvailableAt"] == "2024-04-26"
    assert result["lastAvailableAt"] == "2025-04-26"
    # Disclosure date plus one day: an evening announcement is never usable on its own day.
    assert persisted[3]["available_at"].isoformat() == "2025-03-21"
    assert persisted[3]["metadata"]["availabilitySource"] == "reported_notice_date"
    assert persisted[3]["metadata"]["pointInTime"] is True
    assert persisted[3]["source"] == "akshare_em_quarterly"
    assert persisted[3]["currency"] == "CNY"
    assert set(FUNDAMENTAL_FIELDS).issubset(persisted[3])


def test_cn_history_derives_ttm_from_cumulative_reports(monkeypatch):
    service, persisted = _service(monkeypatch, _history_rows(), _closes())

    service.sync_history(market="CNStock", symbol="300750")

    # Fewer than four contiguous quarters cannot be annualized.
    assert [row["net_income_ttm"] for row in persisted[:3]] == [None, None, None]
    # 10 + (30-10) + (60-30) + (100-60)
    assert persisted[3]["net_income_ttm"] == 100
    # (30-10) + (60-30) + (100-60) + 25
    assert persisted[4]["net_income_ttm"] == 115


def test_cn_history_computes_valuation_from_disclosure_close(monkeypatch):
    service, persisted = _service(monkeypatch, _history_rows(), _closes())

    service.sync_history(market="CNStock", symbol="300750")

    assert persisted[3]["market_cap"] == 1600.0
    assert persisted[3]["pe_ratio"] == pytest.approx(16.0)
    assert persisted[3]["pb_ratio"] == pytest.approx(1600.0 / 700.0)
    assert persisted[3]["return_on_equity"] == pytest.approx(100.0 / 700.0)
    assert persisted[3]["total_debt"] == 80.0
    assert persisted[3]["debt_to_equity"] == pytest.approx(80.0 / 700.0)
    assert persisted[3]["free_cash_flow"] == 10.0
    assert persisted[4]["revenue_growth"] == pytest.approx(0.5)
    facts = persisted[3]["metadata"]["providerStatements"]
    assert facts["balance_sheet"]["Stockholders Equity"] == 700.0
    assert facts["income_statement"]["Net Income"] == 100.0


def test_cn_history_without_prices_keeps_statement_facts(monkeypatch):
    service, persisted = _service(monkeypatch, _history_rows(), {})

    service.sync_history(market="CNStock", symbol="300750")

    assert persisted[3]["market_cap"] is None
    assert persisted[3]["pe_ratio"] is None
    assert persisted[3]["pb_ratio"] is None
    assert persisted[3]["shareholder_equity"] == 700.0


def test_cn_history_rejects_empty_provider_result(monkeypatch):
    service, _persisted = _service(monkeypatch, [], {})

    with pytest.raises(ValueError, match="factor.fundamentalDataUnavailable"):
        service.sync_history(market="CNStock", symbol="300750")


def test_cn_close_history_falls_back_when_eastmoney_is_unavailable(monkeypatch):
    def _unavailable(**_kwargs):
        raise ConnectionError("RemoteDisconnected")

    def _tencent(**kwargs):
        assert kwargs["symbol"] == "sz300750"
        return pd.DataFrame({"date": ["2026-10-20", "2026-10-21"], "close": [10.0, 11.5]})

    fake = types.ModuleType("akshare")
    fake.stock_zh_a_hist = _unavailable
    fake.stock_zh_a_hist_tx = _tencent
    fake.stock_zh_a_daily = _unavailable
    monkeypatch.setitem(sys.modules, "akshare", fake)

    closes = cn_hk_fundamentals.fetch_cn_close_history("SZ300750", "2026-01-01", "2026-12-21")

    assert closes == {"2026-10-20": 10.0, "2026-10-21": 11.5}


def test_cn_close_history_returns_empty_when_every_source_fails(monkeypatch):
    def _unavailable(**_kwargs):
        raise ConnectionError("RemoteDisconnected")

    fake = types.ModuleType("akshare")
    fake.stock_zh_a_hist = _unavailable
    fake.stock_zh_a_hist_tx = _unavailable
    fake.stock_zh_a_daily = _unavailable
    monkeypatch.setitem(sys.modules, "akshare", fake)

    assert cn_hk_fundamentals.fetch_cn_close_history("SZ300750", "2026-01-01", "2026-12-21") == {}
