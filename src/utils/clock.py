"""Display times in India Standard Time.

Timestamps are stored in UTC; they are converted to IST only when shown to people.
IST is a fixed UTC+05:30 offset (India has no daylight saving), so no tz database is needed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30), "IST")


def to_ist(value: datetime | str | None) -> datetime | None:
    """``value`` (aware datetime, naive UTC datetime or ISO string) in IST."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:  # stored values without an offset are UTC
        value = value.replace(tzinfo=UTC)
    return value.astimezone(IST)


def fmt_ist(value: datetime | str | None, fmt: str = "%Y-%m-%d %H:%M",
            suffix: bool = True) -> str:
    """Format ``value`` in IST, e.g. ``2026-12-01 11:59 IST``; ``"—"`` when missing."""
    local = to_ist(value)
    if local is None:
        return "—"
    return local.strftime(fmt) + (" IST" if suffix else "")


def now_ist() -> datetime:
    """The current time in IST."""
    return datetime.now(IST)
