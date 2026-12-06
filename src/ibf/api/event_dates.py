"""Calendar dates and explicit event ranges in search excerpts and public bullets."""

import calendar
import re
from datetime import date

_MONTHS = {
    spelling.lower(): number
    for number in range(1, 13)
    for spelling in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTH = "(?:" + "|".join(_MONTHS) + r"|sept)\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_ENDPOINT = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:{_MONTH}\s+{_DAY}|{_DAY}(?:\s+{_MONTH})?)(?:,?\s+\d{{4}})?)"
_WEEKDAY = r"(?:(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)[.,]?\s+)?"
_DATE_EXPR = re.compile(
    rf"\b{_WEEKDAY}(?P<first>{_ENDPOINT})(?:\s*(?:[-–—]|\bto\b|\bthrough\b|\buntil\b)\s*{_WEEKDAY}(?P<last>{_ENDPOINT}))?(?!\w)",
    re.IGNORECASE,
)
_PUBLICATION = re.compile(r"(?:published|posted|last modified|updated)(?:\s+(?:date|on|at))*\s*[:–-]?\s*$", re.I)


def _parts(endpoint: str) -> tuple[int | None, int | None, int]:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", endpoint):
        year, month, day = map(int, endpoint.split("-"))
        return year, month, day
    year = re.search(r"\b\d{4}$", endpoint)
    month = re.search(_MONTH, endpoint, re.I)
    day = re.search(r"\b\d{1,2}\b", re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", endpoint, flags=re.I))
    return (
        int(year[0]) if year else None,
        _MONTHS[month[0][:3].lower()] if month else None,
        int(day[0]),
    )


def event_date_spans(text: str) -> list[tuple[date, date]]:
    """Resolve shared months/years only across explicitly joined endpoints."""
    spans = []
    for match in _DATE_EXPR.finditer(text):
        if _PUBLICATION.search(text[:match.start()]):
            continue
        y1, m1, d1 = _parts(match["first"])
        y2, m2, d2 = _parts(match["last"] or match["first"])
        if not (y1 or y2) or not (m1 or m2):
            continue
        m1, m2 = m1 or m2, m2 or m1
        if y1 is None:
            y1 = y2 - (m1 > m2)
        if y2 is None:
            y2 = y1 + (m2 < m1)
        try:
            first, last = date(y1, m1, d1), date(y2, m2, d2)
        except ValueError:
            continue
        if first <= last:
            spans.append((first, last))
    return spans
