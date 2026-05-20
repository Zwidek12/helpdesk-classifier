from utils.config import PROJECT_ROOT, get_settings


def test_settings_default_paths_resolve() -> None:
    settings = get_settings()
    assert settings.data_raw_path == (PROJECT_ROOT / "data" / "raw").resolve()
    assert settings.data_processed_path == (PROJECT_ROOT / "data" / "processed").resolve()
    assert settings.model_checkpoint_path == (PROJECT_ROOT / "models" / "checkpoints").resolve()
    assert settings.log_file_path == (PROJECT_ROOT / "logs" / "api_errors.log").resolve()
