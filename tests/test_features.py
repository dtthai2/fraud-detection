import pandas as pd
import pytest
from features import build_model_frame


def _make_inputs(transactions, accounts):
    tx = pd.DataFrame(transactions)
    ac = pd.DataFrame(accounts)
    return tx, ac


def _single(tx_fields, ac_fields):
    tx_fields.setdefault("transaction_id", 1)
    tx_fields.setdefault("account_id", 1)
    ac_fields.setdefault("account_id", 1)
    return _make_inputs([tx_fields], [ac_fields])


# ---------------------------------------------------------------------------
# build_model_frame — merge
# ---------------------------------------------------------------------------

def test_account_fields_joined():
    tx, ac = _single(
        {"amount_usd": 50, "failed_logins_24h": 0},
        {"kyc_level": "full", "prior_chargebacks": 0},
    )
    result = build_model_frame(tx, ac)
    assert "kyc_level" in result.columns
    assert result.iloc[0]["kyc_level"] == "full"


def test_unknown_account_produces_nan_not_error():
    tx = pd.DataFrame([{"transaction_id": 1, "account_id": 99, "amount_usd": 100, "failed_logins_24h": 0}])
    ac = pd.DataFrame([{"account_id": 1, "prior_chargebacks": 0}])
    result = build_model_frame(tx, ac)
    assert len(result) == 1
    assert pd.isna(result.iloc[0]["prior_chargebacks"])


# ---------------------------------------------------------------------------
# build_model_frame — is_large_amount
# ---------------------------------------------------------------------------

def test_is_large_amount_false_below_threshold():
    tx, ac = _single({"amount_usd": 999, "failed_logins_24h": 0}, {})
    result = build_model_frame(tx, ac)
    assert result.iloc[0]["is_large_amount"] == 0


def test_is_large_amount_true_at_threshold():
    tx, ac = _single({"amount_usd": 1000, "failed_logins_24h": 0}, {})
    result = build_model_frame(tx, ac)
    assert result.iloc[0]["is_large_amount"] == 1


def test_is_large_amount_true_above_threshold():
    tx, ac = _single({"amount_usd": 5000, "failed_logins_24h": 0}, {})
    result = build_model_frame(tx, ac)
    assert result.iloc[0]["is_large_amount"] == 1


# ---------------------------------------------------------------------------
# build_model_frame — login_pressure
# ---------------------------------------------------------------------------

def test_login_pressure_none_at_zero():
    tx, ac = _single({"amount_usd": 10, "failed_logins_24h": 0}, {})
    result = build_model_frame(tx, ac)
    assert result.iloc[0]["login_pressure"] == "none"


def test_login_pressure_low_at_one_and_two():
    for logins in [1, 2]:
        tx, ac = _single({"amount_usd": 10, "failed_logins_24h": logins}, {})
        result = build_model_frame(tx, ac)
        assert result.iloc[0]["login_pressure"] == "low", f"failed for failed_logins_24h={logins}"


def test_login_pressure_high_above_two():
    tx, ac = _single({"amount_usd": 10, "failed_logins_24h": 5}, {})
    result = build_model_frame(tx, ac)
    assert result.iloc[0]["login_pressure"] == "high"


# ---------------------------------------------------------------------------
# build_model_frame — row count preserved
# ---------------------------------------------------------------------------

def test_output_row_count_matches_transactions():
    txs = [
        {"transaction_id": i, "account_id": 1, "amount_usd": 10 * i, "failed_logins_24h": 0}
        for i in range(1, 6)
    ]
    tx = pd.DataFrame(txs)
    ac = pd.DataFrame([{"account_id": 1}])
    result = build_model_frame(tx, ac)
    assert len(result) == 5
