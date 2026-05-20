import tempfile
from pathlib import Path

import pandas as pd

from utils.ingest import (
    build_processed_text,
    load_raw_csv,
    process_dataframe,
    run_ingestion,
)
from utils.config import get_settings


def test_load_and_process_minimal_csv() -> None:
    content = "Temat;Opis;Kategoria;Priorytet\nA;B opis;Dostęp;Niski\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".csv",
        delete=False,
    ) as f:
        f.write(content)
        path = Path(f.name)
    try:
        df = load_raw_csv(path)
        out = process_dataframe(df)
        assert list(out.columns) == ["text", "Kategoria", "Priorytet"]
        assert len(out) == 1
        assert out.iloc[0]["text"] == "A B opis"
        assert out.iloc[0]["Kategoria"] == "Dostęp"
    finally:
        path.unlink(missing_ok=True)


def test_build_processed_text_anonymizes_in_pipeline() -> None:
    raw = "Help kontakt@firma.pl"
    assert "[EMAIL]" in build_processed_text(raw)
    assert "firma.pl" not in build_processed_text(raw)


def test_run_ingestion_writes_file() -> None:
    content = (
        "Temat;Opis;Kategoria;Priorytet\n"
        "T;<b>x</b> y@z.pl;Sieć;Średni\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        raw_p = Path(tmp) / "in.csv"
        out_p = Path(tmp) / "out.csv"
        raw_p.write_text(content, encoding="utf-8")
        result_path = run_ingestion(raw_path=raw_p, output_path=out_p)
        assert result_path == out_p
        assert out_p.is_file()
        loaded = pd.read_csv(out_p, sep=";", encoding="utf-8")
        assert "[EMAIL]" in loaded.iloc[0]["text"]
        assert "<b>" not in str(loaded.iloc[0]["text"])


def test_settings_paths_include_tickets_filenames() -> None:
    s = get_settings()
    assert s.raw_tickets_path.name == s.raw_tickets_filename
    assert s.processed_tickets_path.name == s.processed_tickets_filename
