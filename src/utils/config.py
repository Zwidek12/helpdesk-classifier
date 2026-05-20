from functools import lru_cache
from pathlib import Path

from pydantic import computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def _resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


class Settings(BaseSettings):
    """Ścieżki i parametry z zmiennych środowiskowych / pliku `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"
    model_checkpoint_dir: str = "models/checkpoints"
    log_dir: str = "logs"
    log_file: str = "logs/api_errors.log"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_predict_rate_limit_per_minute: int = 60
    confidence_tier_low_below: float = 0.5
    confidence_tier_high_from: float = 0.8

    raw_tickets_filename: str = "tickets.csv"
    processed_tickets_filename: str = "tickets_clean.csv"
    eda_summary_filename: str = "eda_summary.json"
    label_encoder_kategoria_filename: str = "label_encoder_kategoria.json"
    label_encoder_priorytet_filename: str = "label_encoder_priorytet.json"
    class_weights_kategoria_filename: str = "class_weights_kategoria.json"
    dataset_split_manifest_filename: str = "dataset_split_manifest.json"

    hf_pretrained_model: str = "allegro/herbert-base-cased"
    max_seq_length: int = 512
    data_random_seed: int = 42
    train_split_ratio: float = 0.8
    val_split_ratio: float = 0.1
    test_split_ratio: float = 0.1

    training_learning_rate: float = 2e-5
    training_per_device_batch_size: int = 4
    training_num_epochs: int = 5
    training_early_stopping_patience: int = 2
    training_weight_decay: float = 0.01
    training_save_total_limit: int = 3
    training_logging_steps: int = 10
    training_run_id: str = ""

    trained_model_path: str = ""
    evaluation_reports_dir: str = "reports/evaluation"
    evaluation_batch_size: int = 8
    high_confidence_error_threshold: float = 0.99
    lime_num_samples: int = 400
    lime_max_texts: int = 5
    lime_max_chars: int = 2000

    @model_validator(mode="after")
    def validate_confidence_tier_thresholds(self) -> "Settings":
        lo = self.confidence_tier_low_below
        hi = self.confidence_tier_high_from
        if not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0):
            raise ValueError(
                "confidence_tier_low_below i confidence_tier_high_from muszą być w [0, 1]"
            )
        if lo >= hi:
            raise ValueError(
                "confidence_tier_low_below musi być mniejsze niż confidence_tier_high_from"
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def data_raw_path(self) -> Path:
        return _resolve_project_path(self.data_raw_dir)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def data_processed_path(self) -> Path:
        return _resolve_project_path(self.data_processed_dir)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def model_checkpoint_path(self) -> Path:
        return _resolve_project_path(self.model_checkpoint_dir)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def log_dir_path(self) -> Path:
        return _resolve_project_path(self.log_dir)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def log_file_path(self) -> Path:
        return _resolve_project_path(self.log_file)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def raw_tickets_path(self) -> Path:
        return self.data_raw_path / self.raw_tickets_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def processed_tickets_path(self) -> Path:
        return self.data_processed_path / self.processed_tickets_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def eda_summary_path(self) -> Path:
        return self.data_processed_path / self.eda_summary_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def label_encoder_kategoria_path(self) -> Path:
        return self.data_processed_path / self.label_encoder_kategoria_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def label_encoder_priorytet_path(self) -> Path:
        return self.data_processed_path / self.label_encoder_priorytet_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def class_weights_kategoria_path(self) -> Path:
        return self.data_processed_path / self.class_weights_kategoria_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def dataset_split_manifest_path(self) -> Path:
        return self.data_processed_path / self.dataset_split_manifest_filename

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evaluation_reports_path(self) -> Path:
        return _resolve_project_path(self.evaluation_reports_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
