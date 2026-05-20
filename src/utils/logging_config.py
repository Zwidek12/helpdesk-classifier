import logging
from pathlib import Path


def setup_logging(log_file: Path, log_level: str = "INFO") -> None:
    """
    Konfiguruje logowanie: konsola (poziom z konfiguracji) oraz plik (ERROR i wyżej).
    Nieobsłużone wyjątki w API powinny być logowane z pełnym tracebackiem do pliku.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    level_name = log_level.upper()
    console.setLevel(getattr(logging, level_name, logging.INFO))
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.ERROR)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
