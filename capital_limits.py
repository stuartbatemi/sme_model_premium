"""
capital_limits.py
==================
Defensible per-activity minimum-capital validation.

Thresholds are NOT invented — they are the 10th percentile of REAL,
observed Estimated_Startup_Capital_TZS values for that activity in this
tier's own dataset (falls back to the sector's 10th percentile for
activities with under 5 observations). Regenerate capital_minimums.json
any time you retrain, using build_capital_minimums.py, so the thresholds
always match your current data.
"""
import json
import os

_THRESHOLDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capital_minimums.json")
with open(_THRESHOLDS_PATH) as f:
    _RAW = json.load(f)
    CAPITAL_MINIMUMS = {int(k): v for k, v in _RAW.items()}


def get_minimum_capital(isic_detailed: int):
    return CAPITAL_MINIMUMS.get(int(isic_detailed))


def check_capital_minimum(isic_detailed: int, capital_tzs, activity_name: str = "this business type"):
    if capital_tzs is None:
        return None
    info = get_minimum_capital(isic_detailed)
    if info is None:
        return None
    minimum = info["min_capital_tzs"]
    if capital_tzs < minimum:
        return (
            f"Your starting capital (TZS {capital_tzs:,.0f}) is below what's typically "
            f"needed for {activity_name} — businesses of this type in our data usually "
            f"start with at least TZS {minimum:,.0f}. Your predicted outcome below may be "
            f"optimistic; consider a business type suited to your budget, or plan to raise "
            f"additional capital."
        )
    return None
