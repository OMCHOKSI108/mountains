from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # PostgreSQL — required, no default. Must be set in server/.env or environment.
    database_url: str

    # Server — required, no default. Must be set in server/.env or environment.
    port: int
    host: str

    # Directories resolved relative to repo root (one level above server/)
    _repo_root: Path = Path(__file__).resolve().parent.parent
    models_dir: Path = _repo_root / "models"
    docs_dir: Path = _repo_root / "docs"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
