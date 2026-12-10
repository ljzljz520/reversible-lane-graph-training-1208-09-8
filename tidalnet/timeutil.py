"""Time helpers. The simulation is a single canonical day in seconds [0, 86400)."""
from __future__ import annotations

DAY = 24 * 3600


def parse_clock(value) -> float:
    """Parse 'HH:MM' / 'HH:MM:SS' / seconds (int|float|str number) into seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        raise ValueError("empty time")
    if ":" not in s:
        return float(s)
    parts = s.split(":")
    if len(parts) == 2:
        h, m = parts
        sec = 0
    elif len(parts) == 3:
        h, m, sec = parts
    else:
        raise ValueError(f"bad clock time: {value!r}")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def fmt_clock(seconds: float) -> str:
    seconds = int(round(seconds))
    seconds %= DAY
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_minutes(seconds: float) -> str:
    return f"{seconds / 60:.2f} min"
