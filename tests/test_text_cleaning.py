from utils.text_cleaning import (
    clean_text,
    remove_mail_footers,
    remove_quote_history,
    strip_html_tags,
)


def test_strip_html_tags_removes_tags_and_unescapes() -> None:
    raw = "<p>Hello &amp; <b>world</b></p>"
    out = strip_html_tags(raw).strip()
    assert "Hello &" in out
    assert "world" in out
    assert "<" not in out
    assert "amp;" not in out


def test_remove_quote_history_truncates_at_quoted_line() -> None:
    raw = "Treść odpowiedzi\n> stary mail\n> druga linia"
    assert remove_quote_history(raw) == "Treść odpowiedzi"


def test_remove_mail_footers_polish_confidential() -> None:
    raw = "Proszę o reset hasła.\n\nTa wiadomość jest poufna i przeznaczona tylko dla adresata."
    assert remove_mail_footers(raw).strip() == "Proszę o reset hasła."


def test_clean_text_pipeline() -> None:
    raw = '<span>Issue</span> opis\n> cytat\n\nta wiadomość jest poufna — nie udostępniać'
    out = clean_text(raw)
    assert ">" not in out or "cytat" not in out
    assert "poufna" not in out.lower()
    assert "<span>" not in out
