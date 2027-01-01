"""Small functions that turn hand-entered values into clean ones."""
import re

import numpy as np
import pandas as pd

MULTIPLIER = {"": 1, "k": 1e3, "m": 1e6}


def normalise_labels(labels: pd.Series, allowed: list[str]) -> pd.Series:
    """Lowercase and trim labels, and fail on any unknown value."""
    clean = labels.astype("string").str.strip().str.lower()
    unknown = sorted(set(clean.dropna()) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; expected {allowed}")
    return clean


def parse_count(value) -> float:
    """'1.3K' -> 1300, '9,990' -> 9990, '3,8k' -> 3800, '23k views' -> 23000, '99+' -> 99.

    Anything that is not a count becomes NaN, so missing is never confused with zero.
    """
    if isinstance(value, (int, float)):
        return float(value)
    s = re.sub(r"\s+", " ", str(value)).strip().lower()
    s = re.sub(r"^(\d+),(\d{1,2}) ?([km])\b", r"\1.\2\3", s)  # decimal comma
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)  # thousands comma
    s = re.sub(r"k(?=videos|friends|subscriber)", "k ", s)
    m = re.fullmatch(r"(\d+(?:\.\d*)?) ?([km]?)(?![a-z])[a-z +]*", s)
    return float(m[1]) * MULTIPLIER[m[2]] if m else np.nan


MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_PATTERNS = [  # each gives named parts; a missing day becomes the 1st
    r"(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?!\d)",
    r"(?<!\d)(?P<d>\d{1,2})[\\/](?P<m>\d{1,2})[\\/](?P<y>\d{4})(?!\d)",  # day first
    rf"{MONTH.replace('(', '(?P<m>', 1)}[\s-]+(?P<d>\d{{1,2}})[\s,.-]+(?P<y>\d{{4}})(?!\d)",
    rf"(?<!\d)(?P<d>\d{{1,2}})[\s,\\-]*{MONTH.replace('(', '(?P<m>', 1)}[\s,\\-]*(?P<y>\d{{4}}|\d{{2}})(?![\d:])",
    rf"{MONTH.replace('(', '(?P<m>', 1)}[\s,]+(?P<y>\d{{4}})(?!\d)",
]


def parse_date(value) -> pd.Timestamp:
    """Read the many hand-entered date styles. Dates without a year ('March 30',
    '2 months ago') become NaT, because the year cannot be known."""
    s = str(value).strip().lower()
    for pattern in DATE_PATTERNS:
        m = re.search(pattern, s)
        if not m:
            continue
        parts = m.groupdict()
        month = parts["m"]
        if not month.isdigit():
            month = "jan feb mar apr may jun jul aug sep oct nov dec".split().index(month) + 1
        year = int(parts["y"]) + (2000 if len(parts["y"]) == 2 else 0)
        try:
            return pd.Timestamp(year=year, month=int(month), day=int(parts.get("d") or 1) or 1)
        except ValueError:
            return pd.NaT
    return pd.NaT


def clean_platform(value) -> str:
    s = str(value).strip().lower()
    if "thread" in s:
        return "other"
    for prefixes, name in [
        (("f",), "facebook"),
        (("ins",), "instagram"),
        (("you",), "youtube"),
        (("tw", "tei", "x"), "twitter"),
    ]:
        if s.startswith(prefixes):
            return name
    return "other"


def _cp1252_bytes() -> dict[str, int]:
    table = {}
    for i in range(256):
        try:
            table[bytes([i]).decode("cp1252")] = i
        except UnicodeDecodeError:  # five byte values are undefined in cp1252
            table[chr(i)] = i
    return table


CP1252 = _cp1252_bytes()


def repair_text(text: str) -> str:
    """Undo UTF-8 that was read as Windows-1252 ('cÃ³mo' -> 'cómo').

    Text is changed only if the whole string converts cleanly, so normal text is safe.
    """
    s = re.sub(r"_x00([0-9a-fA-F]{2})_", lambda m: chr(int(m[1], 16)), text)
    if not re.search(r"[\u00c2-\u00f4]", s) or any(ch not in CP1252 for ch in s):
        return text
    try:
        return bytes(CP1252[ch] for ch in s).decode("utf-8")
    except UnicodeDecodeError:
        return text
