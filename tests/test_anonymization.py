from utils.anonymization import anonymize_text


def test_anonymize_email() -> None:
    text = "Napisz na jan.kowalski@firma.pl albo na backup@x.co.uk"
    out = anonymize_text(text)
    assert "[EMAIL]" in out
    assert "jan.kowalski" not in out
    assert "backup@" not in out


def test_anonymize_ipv4() -> None:
    text = "Serwer 10.0.5.22 nie odpowiada"
    out = anonymize_text(text)
    assert "[IP]" in out
    assert "10.0.5.22" not in out


def test_anonymize_phone_pl() -> None:
    text = "Oddzwon na +48 601 222 333"
    out = anonymize_text(text)
    assert "[TELEFON]" in out
    assert "601" not in out
