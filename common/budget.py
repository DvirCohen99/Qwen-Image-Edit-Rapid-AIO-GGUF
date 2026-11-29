"""Workspace budget snapshots, backed by Modal's measured monthly usage."""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import logging
import threading

log = logging.getLogger(__name__)
MONTHLY_BUDGET = Decimal("30")
SNAPSHOT_KEY = "billing/starter-monthly"
REFRESH_SECONDS = 180


def month_key(now):
    return now.strftime("%Y-%m")


def build_snapshot(summary, now):
    used = Decimal(summary.metered_cost)
    if not used.is_finite() or used < 0:
        raise ValueError("Invalid Modal usage")
    used_display = used.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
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


def budget_reader(records, fetch_summary, clock=lambda: datetime.now(timezone.utc)):
    lock = threading.Lock()
    retry_after = 0.0

    def read():
        nonlocal retry_after
        with lock:
            now = clock()
            snapshot = records.get(SNAPSHOT_KEY)
            if snapshot and snapshot["cycle"] != month_key(now):
                snapshot = None
            fresh = snapshot and (
                now - datetime.fromisoformat(snapshot["updated_at"])
            ).total_seconds() < REFRESH_SECONDS
            if fresh or now.timestamp() < retry_after:
                return snapshot
            try:
                return update_snapshot(records, fetch_summary, now)
            except Exception as exc:
                retry_after = now.timestamp() + REFRESH_SECONDS
                log.warning("Modal billing refresh unavailable (%s)", type(exc).__name__)
                return snapshot

    return read
