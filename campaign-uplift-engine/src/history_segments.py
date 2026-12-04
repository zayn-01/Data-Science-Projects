import math


HISTORY_SEGMENT_RANGES = {
    "1) $0 - $100": (0.0, 100.0),
    "2) $100 - $200": (100.0, 200.0),
    "3) $200 - $350": (200.0, 350.0),
    "4) $350 - $500": (350.0, 500.0),
    "5) $500 - $750": (500.0, 750.0),
    "6) $750 - $1,000": (750.0, 1000.0),
    "7) $1,000 +": (1000.0, None),
}


def history_segment_matches_value(history: float, history_segment: str) -> bool:
    if not math.isfinite(history):
        return False
    bounds = HISTORY_SEGMENT_RANGES.get(history_segment)
    if bounds is None:
        return False
    lower, upper = bounds
    return history >= lower and (upper is None or history < upper)


def history_segment_for_value(history: float) -> str:
    for history_segment, bounds in HISTORY_SEGMENT_RANGES.items():
        if history_segment_matches_value(history, history_segment):
            return history_segment
    raise ValueError("history must be a finite, non-negative value.")
