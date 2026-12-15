from functools import lru_cache
from logging.config import dictConfig
from pathlib import Path
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    PydanticBaseSettingsSource,
    YamlConfigSettingsSource,
)

import yaml
import logging

logger = logging.getLogger(__name__)


def get_api_release_version() -> str:
    with Path("CITATION.cff").open(encoding="utf-8") as citation_file:
        citation = yaml.safe_load(citation_file)
    version = citation.get("version") if isinstance(citation, dict) else None
    if not isinstance(version, str) or not version.strip():
        raise ValueError("CITATION.cff must declare the SKOPE API release version")
    return version


class Settings(BaseSettings):
    allowed_origins: list[str] = Field(default_factory=lambda: ["*"])
    environment: str = "dev"
    skope_build_id: str = "development"
    name: str = "SKOPE API Services (development)"
    max_processing_time: int = 20000  # in milliseconds
    max_request_body_size: int = Field(default=1_048_576, ge=1)  # bytes
    # Deployment-wide extraction slots, coordinated by the job store.
    max_concurrent_jobs: int = Field(default=1, ge=1, le=32)
    analysis_processing_time: int = Field(default=20000, ge=1, le=60000)
    extraction_dispatch_seconds: int = Field(default=10, ge=1, le=60)
    extraction_recovery_grace_seconds: int = Field(default=5, ge=1, le=60)
    # Per-transfer limits, not a replacement for the extraction job deadline.
    raster_connect_timeout_seconds: int = Field(default=5, ge=1, le=20)
    raster_http_timeout_seconds: int = Field(default=15, ge=1, le=20)
    max_window_cells: int = Field(default=250_000, ge=1)  # clipped spatial window
    default_max_cells: int = 1_000_000  # cells across all bands in one raster read
    max_series_options: int = Field(default=10, ge=1, le=100)
    max_geometry_shapes: int = Field(default=100, ge=1, le=1_000)
    max_geometry_coordinates: int = Field(default=10_000, ge=4, le=1_000_000)
    redis_url: str | None = None
    redis_password_file: Path | None = None
    sentry_dsn: str = ""
    tile_server_url: str
    # The pin file and where the pin's release_root is mounted (PIN-001).
    release_pin_path: str = "config/releases.yml"
    release_root: str = "/releases"
    # How datasets are shown (release consumption spec Section 4).
    display_preferences_path: str = "config/display/preferences.yml"
    display_palettes_path: str = "config/display/palettes.yml"

    model_config = SettingsConfigDict(yaml_file="config/app_settings.yml")

    @classmethod
    def create(cls):
        instance = cls()
        with open(instance.logging_config_file) as f:
            dictConfig(yaml.safe_load(f))
        return instance

    @property
    def is_production(self):
        return self.environment == "prod"

    @property
    def logging_config_file(self):
        return "config/logging.yml"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


@lru_cache()
def get_settings():
    return Settings.create()
