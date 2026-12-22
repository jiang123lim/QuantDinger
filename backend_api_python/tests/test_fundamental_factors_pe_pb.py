"""PE/PB point-in-time valuation factors."""

import pandas as pd
import pytest

from app.services.factors import FactorError, compute_factor, get_factor
from app.services.strategy_v2.contract import compile_strategy_v2


def _frame(**columns):
    return pd.DataFrame(columns, index=pd.to_datetime(["2026-06-30", "2026-09-30"]))


@pytest.mark.parametrize("factor_id", ["pe_ratio", "pb_ratio"])
def test_valuation_factor_is_registered_as_fundamental(factor_id):
    definition = get_factor(factor_id)
    assert definition.factor_type == "fundamental"
    assert definition.category == "valuation"
    assert definition.required_fields == (factor_id,)


def test_valuation_factor_returns_latest_visible_value():
    frame = _frame(pe_ratio=[12.0, 15.5], pb_ratio=[2.0, 2.4])
    assert compute_factor("pe_ratio", frame) == 15.5
    assert compute_factor("pb_ratio", frame) == 2.4


def test_valuation_factor_requires_enriched_column():
    with pytest.raises(FactorError) as error:
        compute_factor("pe_ratio", _frame(close=[10.0, 11.0]))
    assert error.value.code == "factor.missingFields"


def test_valuation_factor_rejects_missing_latest_observation():
    with pytest.raises(FactorError) as error:
        compute_factor("pe_ratio", _frame(pe_ratio=[12.0, float("nan")]))
    assert error.value.code == "factor.insufficientHistory"


def test_strategy_factor_call_declares_fundamental_dependency():
    code = """
def initialize(context):
    context.set_universe(["CNStock:300750"])
    context.subscribe(frequency="1d", fields=["close"])

def handle_data(context, data):
    valuation = factor("pe_ratio", "CNStock:300750") + factor("pb_ratio", "CNStock:300750")
"""
    manifest = compile_strategy_v2(code).manifest

    assert manifest.factor_dependencies == ()
    assert manifest.fundamental_dependencies == ("PB_RATIO", "PE_RATIO")
