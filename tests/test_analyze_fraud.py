import pandas as pd
import pytest
from analyze_fraud import score_transactions, summarize_results


def _make_account(account_id=1, prior_chargebacks=0):
    return {
        "account_id": account_id,
        "prior_chargebacks": prior_chargebacks,
    }


def _make_transaction(**fields):
    base = {
        "transaction_id": 1,
        "account_id": 1,
        "amount_usd": 50.0,
        "device_risk_score": 5,
        "is_international": 0,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
    }
    base.update(fields)
    return base


# ---------------------------------------------------------------------------
# score_transactions
# ---------------------------------------------------------------------------

def test_score_transactions_adds_risk_score_and_label_columns():
    txs = pd.DataFrame([_make_transaction()])
    acs = pd.DataFrame([_make_account()])
    result = score_transactions(txs, acs)
    assert "risk_score" in result.columns
    assert "risk_label" in result.columns


def test_score_transactions_risk_score_in_valid_range():
    txs = pd.DataFrame([_make_transaction()])
    acs = pd.DataFrame([_make_account()])
    result = score_transactions(txs, acs)
    assert 0 <= result.iloc[0]["risk_score"] <= 100


def test_score_transactions_risk_label_is_valid_string():
    txs = pd.DataFrame([_make_transaction()])
    acs = pd.DataFrame([_make_account()])
    result = score_transactions(txs, acs)
    assert result.iloc[0]["risk_label"] in {"low", "medium", "high"}


def test_score_transactions_high_risk_profile_labelled_high():
    txs = pd.DataFrame([_make_transaction(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
    )])
    acs = pd.DataFrame([_make_account(prior_chargebacks=1)])
    result = score_transactions(txs, acs)
    assert result.iloc[0]["risk_label"] == "high"


def test_score_transactions_clean_profile_labelled_low():
    txs = pd.DataFrame([_make_transaction(
        device_risk_score=5,
        is_international=0,
        amount_usd=20,
        velocity_24h=1,
        failed_logins_24h=0,
    )])
    acs = pd.DataFrame([_make_account(prior_chargebacks=0)])
    result = score_transactions(txs, acs)
    assert result.iloc[0]["risk_label"] == "low"


def test_score_transactions_preserves_all_input_rows():
    txs = pd.DataFrame([
        _make_transaction(transaction_id=i, account_id=1) for i in range(1, 6)
    ])
    acs = pd.DataFrame([_make_account()])
    result = score_transactions(txs, acs)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# summarize_results — structure
# ---------------------------------------------------------------------------

def _scored_and_chargebacks():
    scored = pd.DataFrame([
        {"transaction_id": 1, "amount_usd": 100.0, "risk_label": "low"},
        {"transaction_id": 2, "amount_usd": 200.0, "risk_label": "medium"},
        {"transaction_id": 3, "amount_usd": 300.0, "risk_label": "high"},
        {"transaction_id": 4, "amount_usd": 400.0, "risk_label": "high"},
    ])
    chargebacks = pd.DataFrame([{"transaction_id": 3}, {"transaction_id": 4}])
    return scored, chargebacks


def test_summarize_results_has_required_columns():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks)
    for col in ["risk_label", "transactions", "total_amount_usd", "avg_amount_usd", "chargebacks", "chargeback_rate"]:
        assert col in summary.columns, f"missing column: {col}"


def test_summarize_results_transaction_counts():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["low", "transactions"] == 1
    assert summary.loc["medium", "transactions"] == 1
    assert summary.loc["high", "transactions"] == 2


def test_summarize_results_total_amount():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["high", "total_amount_usd"] == pytest.approx(700.0)
    assert summary.loc["low", "total_amount_usd"] == pytest.approx(100.0)


def test_summarize_results_avg_amount():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["high", "avg_amount_usd"] == pytest.approx(350.0)


def test_summarize_results_chargeback_counts():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 2
    assert summary.loc["low", "chargebacks"] == 0
    assert summary.loc["medium", "chargebacks"] == 0


def test_summarize_results_chargeback_rate():
    scored, chargebacks = _scored_and_chargebacks()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["high", "chargeback_rate"] == pytest.approx(1.0)
    assert summary.loc["low", "chargeback_rate"] == pytest.approx(0.0)
    assert summary.loc["medium", "chargeback_rate"] == pytest.approx(0.0)


def test_summarize_results_partial_chargeback_rate():
    scored = pd.DataFrame([
        {"transaction_id": 1, "amount_usd": 100.0, "risk_label": "high"},
        {"transaction_id": 2, "amount_usd": 100.0, "risk_label": "high"},
        {"transaction_id": 3, "amount_usd": 100.0, "risk_label": "high"},
        {"transaction_id": 4, "amount_usd": 100.0, "risk_label": "high"},
    ])
    chargebacks = pd.DataFrame([{"transaction_id": 1}, {"transaction_id": 2}])
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["high", "chargeback_rate"] == pytest.approx(0.5)


def test_summarize_results_no_chargebacks():
    scored = pd.DataFrame([
        {"transaction_id": 1, "amount_usd": 50.0, "risk_label": "low"},
        {"transaction_id": 2, "amount_usd": 50.0, "risk_label": "low"},
    ])
    chargebacks = pd.DataFrame(columns=["transaction_id"])
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert summary.loc["low", "chargebacks"] == 0
    assert summary.loc["low", "chargeback_rate"] == pytest.approx(0.0)
