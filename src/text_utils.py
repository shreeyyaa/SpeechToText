"""Transcript cleaning.

English for now: lowercase a-z, apostrophe and space. For Hindi/Marathi later,
pass a different `allowed` set (e.g. the Devanagari block) - nothing else changes.
"""

import re
import unicodedata

ENGLISH_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz' ")

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_SPACES = re.compile(r"\s+")


def normalize_text(text, allowed=ENGLISH_CHARS):
    """Return (clean_text, removed_chars).

    Characters outside `allowed` become spaces (so "well-known" -> "well known"),
    then whitespace is collapsed. `removed_chars` lets callers report what was dropped.
    """
    text = unicodedata.normalize("NFKC", text).lower().translate(_APOSTROPHES)
    removed = {c for c in text if c not in allowed and not c.isspace()}
    if removed:
        text = "".join(c if c in allowed else " " for c in text)
    text = _SPACES.sub(" ", text).strip()
    return text, removed
