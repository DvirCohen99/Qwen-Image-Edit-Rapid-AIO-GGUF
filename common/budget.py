"""Workspace budget snapshots, backed by Modal's measured monthly usage."""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_UP
MONTHLY_BUDGET = Decimal("30")
SNAPSHOT_KEY = "billing/starter-monthly"


def month_key(now):
    return now.strftime("%Y-%m")


def build_snapshot(summary, now):
    used = Decimal(summary.metered_cost)
    if not used.is_finite() or used < 0:
        raise ValueError("Invalid Modal usage")
    used_display = used.quantize(Decimal(".01"), rounding=ROUND_UP)
    remaining = max(Decimal(0), MONTHLY_BUDGET-used).quantize(Decimal(".01"), rounding=ROUND_DOWN)
    return {
        "cycle": month_key(now),
        "updated_at": now.isoformat(),
        "limit_usd": str(MONTHLY_BUDGET),
        "used_usd": str(used_display),
        "remaining_usd": str(remaining),
    }


def update_snapshot(records, fetch_summary, now=None):
    now = now or datetime.now(timezone.utc)
    snapshot = build_snapshot(fetch_summary(month_key(now)), now)
    records[SNAPSHOT_KEY] = snapshot
    return snapshot


def read_snapshot(records, now=None):
    now = now or datetime.now(timezone.utc)
    snapshot = records.get(SNAPSHOT_KEY)
    if snapshot and snapshot["cycle"] == month_key(now):
        return snapshot
    return None
