"""Application settings, read from environment variables / the root .env file."""
from __future__ import annotations

import secrets
import warnings
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = f"sqlite:///{(ROOT / 'data' / 'app' / 'cinematch.db').as_posix()}"
    jwt_secret: str = ""
    jwt_expire_minutes: int = 60 * 24 * 7
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    artifacts_dir: Path = ROOT / "artifacts"
    reports_dir: Path = ROOT / "reports"
    cache_dir: Path = ROOT / "data" / "cache"

    # TMDB (optional). Keep the token server-side; never expose it to the browser.
    tmdb_api_token: str = ""
    tmdb_api_base: str = "https://api.themoviedb.org/3"
    tmdb_cache_ttl_hours: int = 24
    tmdb_region: str = "US"
    tmdb_live_search: bool = True

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def tmdb_enabled(self) -> bool:
        return bool(self.tmdb_api_token.strip())


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if not s.jwt_secret:
        warnings.warn("JWT_SECRET not set — using a random secret; logins will not survive a restart.")
        s.jwt_secret = secrets.token_urlsafe(48)
    return s
