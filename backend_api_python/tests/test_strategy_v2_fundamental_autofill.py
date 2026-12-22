"""On-demand fundamental fetch for backtests that miss point-in-time data."""

import pytest

from app.services.strategy_v2 import service as service_module
from app.services.strategy_v2.service import StrategyV2BacktestService


class _FundamentalService:
    def __init__(self, observations=42, error=None):
        self.calls = []
        self._observations = observations
        self._error = error

    def sync_history(self, *, market, symbol):
        self.calls.append((market, symbol))
        if self._error:
            raise ValueError(self._error)
        return {"observations": self._observations}


class _MarketRun:
    data_kind = "market"


class _SnapshotRun:
    data_kind = "snapshot"


def _candidates(*keys):
    return [
        {"key": key, "market": key.split(":", 1)[0], "symbol": key.split(":", 1)[1]}
        for key in keys
    ]


def _gaps(*keys, field="pe_ratio"):
    return [{"symbol": key, "field": field} for key in keys]


def _install(monkeypatch, service, stored=None):
    monkeypatch.setattr(service_module, "get_fundamental_data_service", lambda: service)
    monkeypatch.setattr("app.services.fundamental_sync.query", lambda *_args, **_kwargs: stored)


def test_missing_symbols_are_fetched_once(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519", "CNStock:000858"), _candidates("CNStock:600519", "CNStock:000858")
    )

    assert provider.calls == [("CNStock", "000858"), ("CNStock", "600519")]
    assert report["attempted"] == 2
    assert [item["symbol"] for item in report["fetched"]] == ["CNStock:000858", "CNStock:600519"]
    assert all(item["observations"] == 42 for item in report["fetched"])
    assert report["failed"] == []


def test_symbols_with_existing_snapshots_are_not_resynced(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored={"hit": 1})

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:300750"), _candidates("CNStock:300750")
    )

    # A refresh would land as a revision that is only visible from tomorrow.
    assert provider.calls == []
    assert report["fetched"] == []
    assert report["failed"] == [{"symbol": "CNStock:300750", "reason": "existingSnapshotsIncomplete"}]


def test_symbol_limit_prevents_a_market_wide_sync(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL_MAX_SYMBOLS", "2")

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(),
        _gaps("CNStock:600519", "CNStock:000858", "CNStock:601318"),
        _candidates("CNStock:600519", "CNStock:000858", "CNStock:601318"),
    )

    assert provider.calls == []
    assert report["skipped"] == "symbolLimit:3>2"


def test_autofill_can_be_disabled_by_environment(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL", "0")

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert provider.calls == []
    assert report["skipped"] == "disabled"


def test_snapshot_replays_never_reach_providers(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _SnapshotRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert provider.calls == []
    assert report["skipped"] == "disabled"


def test_coverage_check_failure_skips_the_symbol(monkeypatch):
    provider = _FundamentalService()

    def _broken_query(*_args, **_kwargs):
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    monkeypatch.setattr(service_module, "get_fundamental_data_service", lambda: provider)
    monkeypatch.setattr("app.services.fundamental_sync.query", _broken_query)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert provider.calls == []
    assert report["failed"] == [{"symbol": "CNStock:600519", "reason": "coverageCheckFailed:RuntimeError"}]


def test_provider_failure_is_reported_without_raising(monkeypatch):
    provider = _FundamentalService(error="factor.fundamentalDataUnavailable")
    _install(monkeypatch, provider, stored=None)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert report["fetched"] == []
    assert report["failed"][0]["symbol"] == "CNStock:600519"
    assert "factor.fundamentalDataUnavailable" in report["failed"][0]["reason"]


def test_markets_without_a_history_importer_are_skipped(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("Crypto:BTC/USDT"), _candidates("Crypto:BTC/USDT")
    )

    assert provider.calls == []
    assert report["failed"] == [{"symbol": "Crypto:BTC/USDT", "reason": "unsupportedMarket"}]


def test_wall_clock_budget_stops_the_fetch(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL_TIMEOUT_SEC", "0")

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert provider.calls == []
    assert report["failed"] == [{"symbol": "CNStock:600519", "reason": "timeout"}]


def test_underlying_identity_is_used_for_routed_products(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    candidates = [
        {
            "key": "Crypto:00700/HKD@gate:spot",
            "market": "Crypto",
            "symbol": "00700/HKD",
            "underlying_market": "HKStock",
            "underlying_symbol": "00700",
        }
    ]

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("Crypto:00700/HKD@gate:spot"), candidates
    )

    assert provider.calls == [("HKStock", "00700")]
    assert report["fetched"][0]["symbol"] == "Crypto:00700/HKD@gate:spot"


@pytest.mark.parametrize("flag", ["1", "true", "on", "yes"])
def test_autofill_is_enabled_by_default(monkeypatch, flag):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL", flag)

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert report["fetched"]
    assert provider.calls == [("CNStock", "600519")]


def test_unparsable_environment_values_fall_back_to_defaults(monkeypatch):
    provider = _FundamentalService()
    _install(monkeypatch, provider, stored=None)
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL_MAX_SYMBOLS", "not-a-number")
    monkeypatch.setenv("STRATEGY_V2_FUNDAMENTAL_AUTOFILL_TIMEOUT_SEC", "not-a-number")

    report = StrategyV2BacktestService._autofill_fundamentals(
        _MarketRun(), _gaps("CNStock:600519"), _candidates("CNStock:600519")
    )

    assert report["fetched"]
    assert isinstance(report["seconds"], float)
