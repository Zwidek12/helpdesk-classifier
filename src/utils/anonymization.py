import re

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\b",
)
# Numery PL: +48/0048 i 9 cyfr lub format 123-456-789 (bez samej sekwencji 9 cyfr — mniej false positives)
_PHONE_RE = re.compile(
    r"(?:\+48|0048)[\s\-]?\d{3}[\s\-]?\d{3}[\s\-]?\d{3}\b"
    r"|\b\d{3}[\s\-]\d{3}[\s\-]\d{3}\b",
)


def anonymize_text(text: str) -> str:
    """
    Podmienia e-mail, IPv4 oraz numery telefonu na placeholdery (RODO).
    Kolejność: e-mail → IP → telefon (ogranicza fałszywe dopasowania).
    """
    if not text:
        return ""
    step = _EMAIL_RE.sub("[EMAIL]", text)
    step = _IPV4_RE.sub("[IP]", step)
    step = _PHONE_RE.sub("[TELEFON]", step)
    return step
