import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_QUOTE_LINE_RE = re.compile(r"(?m)(?:^|\n)\s*>")
_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?is)\bta\s+wiadomość\s+jest\s+poufn[aą][\s\S]*$",
    ),
    re.compile(
        r"(?is)\bthis\s+e-?mail\s+is\s+confidential[\s\S]*$",
    ),
    re.compile(
        r"(?is)-----original\s+message-----[\s\S]*$",
    ),
    re.compile(
        r"(?is)-----forwarded\s+message-----[\s\S]*$",
    ),
    re.compile(
        r"(?is)\bpoufn[aą]\s+wiadomość[\s\S]*$",
    ),
    re.compile(
        r"(?is)\bdisclaimer\s*:[\s\S]*$",
    ),
)


def strip_html_tags(text: str) -> str:
    """Usuwa znaczniki HTML i dekoduje encje (&amp; itd.)."""
    unescaped = html.unescape(text)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return without_tags


def remove_quote_history(text: str) -> str:
    """
    Usuwa historię cytowań mailowych: treść od pierwszej linii zaczynającej się od '>'.
    """
    match = _QUOTE_LINE_RE.search(text)
    if match is None:
        return text
    return text[: match.start()].rstrip()


def remove_mail_footers(text: str) -> str:
    """Usuwa typowe stopki / klauzule poufności od wykrytego wzorca do końca tekstu."""
    result = text
    for pattern in _FOOTER_PATTERNS:
        result = pattern.sub("", result)
    return result.rstrip()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Pełny potok czyszczenia przed anonimizacją."""
    if not text:
        return ""
    step = strip_html_tags(text)
    step = remove_quote_history(step)
    step = remove_mail_footers(step)
    return normalize_whitespace(step)
