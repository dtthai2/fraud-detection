import pytest
from risk_rules import label_risk, score_transaction


# ---------------------------------------------------------------------------
# label_risk
# ---------------------------------------------------------------------------

def test_label_risk_low():
    assert label_risk(0) == "low"
    assert label_risk(29) == "low"


def test_label_risk_medium():
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"


def test_label_risk_high():
    assert label_risk(60) == "high"
    assert label_risk(100) == "high"


# ---------------------------------------------------------------------------
# score_transaction — baseline (clean transaction scores 0)
# ---------------------------------------------------------------------------

def _clean_tx(**overrides):
    base = {
        "device_risk_score": 0,
        "is_international": 0,
        "amount_usd": 10,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    base.update(overrides)
    return base


def test_clean_transaction_scores_zero():
    assert score_transaction(_clean_tx()) == 0


# ---------------------------------------------------------------------------
# score_transaction — device risk signal
# ---------------------------------------------------------------------------

def test_device_risk_low_no_points():
    # score below 40 adds nothing
    assert score_transaction(_clean_tx(device_risk_score=39)) == 0


def test_device_risk_medium_adds_10():
    assert score_transaction(_clean_tx(device_risk_score=40)) == 10
    assert score_transaction(_clean_tx(device_risk_score=69)) == 10


def test_device_risk_high_adds_25():
    assert score_transaction(_clean_tx(device_risk_score=70)) == 25
    assert score_transaction(_clean_tx(device_risk_score=100)) == 25


# ---------------------------------------------------------------------------
# score_transaction — international signal
# ---------------------------------------------------------------------------

def test_domestic_transaction_no_international_points():
    assert score_transaction(_clean_tx(is_international=0)) == 0


def test_international_transaction_adds_15():
    assert score_transaction(_clean_tx(is_international=1)) == 15


# ---------------------------------------------------------------------------
# score_transaction — amount signal
# ---------------------------------------------------------------------------

def test_small_amount_no_points():
    assert score_transaction(_clean_tx(amount_usd=499)) == 0


def test_medium_amount_adds_10():
    assert score_transaction(_clean_tx(amount_usd=500)) == 10
    assert score_transaction(_clean_tx(amount_usd=999)) == 10


def test_large_amount_adds_25():
    assert score_transaction(_clean_tx(amount_usd=1000)) == 25
    assert score_transaction(_clean_tx(amount_usd=5000)) == 25


# ---------------------------------------------------------------------------
# score_transaction — velocity signal
# ---------------------------------------------------------------------------

def test_low_velocity_no_points():
    assert score_transaction(_clean_tx(velocity_24h=2)) == 0


def test_medium_velocity_adds_5():
    assert score_transaction(_clean_tx(velocity_24h=3)) == 5
    assert score_transaction(_clean_tx(velocity_24h=5)) == 5


def test_high_velocity_adds_20():
    assert score_transaction(_clean_tx(velocity_24h=6)) == 20
    assert score_transaction(_clean_tx(velocity_24h=20)) == 20


# ---------------------------------------------------------------------------
# score_transaction — failed logins signal
# ---------------------------------------------------------------------------

def test_no_failed_logins_no_points():
    assert score_transaction(_clean_tx(failed_logins_24h=0)) == 0
    assert score_transaction(_clean_tx(failed_logins_24h=1)) == 0


def test_medium_failed_logins_adds_10():
    assert score_transaction(_clean_tx(failed_logins_24h=2)) == 10
    assert score_transaction(_clean_tx(failed_logins_24h=4)) == 10


def test_high_failed_logins_adds_20():
    assert score_transaction(_clean_tx(failed_logins_24h=5)) == 20
    assert score_transaction(_clean_tx(failed_logins_24h=10)) == 20


# ---------------------------------------------------------------------------
# score_transaction — prior chargebacks signal
# ---------------------------------------------------------------------------

def test_no_prior_chargebacks_no_points():
    assert score_transaction(_clean_tx(prior_chargebacks=0)) == 0


def test_one_prior_chargeback_adds_5():
    assert score_transaction(_clean_tx(prior_chargebacks=1)) == 5


def test_multiple_prior_chargebacks_adds_20():
    assert score_transaction(_clean_tx(prior_chargebacks=2)) == 20
    assert score_transaction(_clean_tx(prior_chargebacks=5)) == 20


# ---------------------------------------------------------------------------
# score_transaction — score clamping
# ---------------------------------------------------------------------------

def test_score_clamped_at_100():
    # Every signal maxed out would exceed 100
    tx = _clean_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=2000,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=3,
    )
    assert score_transaction(tx) == 100


def test_score_cannot_go_below_zero():
    # Even with all zeros the score should never be negative
    assert score_transaction(_clean_tx()) >= 0


# ---------------------------------------------------------------------------
# score_transaction — combined realistic cases
# ---------------------------------------------------------------------------

def test_high_risk_fraud_profile_scores_high():
    # Matches transaction 50011: crypto, Russia, device 85, velocity 8, 7 failed logins
    tx = _clean_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_low_risk_legitimate_profile_scores_low():
    # Small domestic grocery purchase, clean account
    tx = _clean_tx(
        device_risk_score=8,
        is_international=0,
        amount_usd=45,
        velocity_24h=1,
        failed_logins_24h=0,
        prior_chargebacks=0,
    )
    assert label_risk(score_transaction(tx)) == "low"
