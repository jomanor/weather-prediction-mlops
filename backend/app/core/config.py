"""Single source of truth for configuration.

Everything the service can be tuned with lives here; no ``os.getenv`` anywhere
else in the package.
"""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # ``.env`` is the repo-root file (docker-compose and the scripts read it).
        # ``../.env`` is the same file seen from ``backend/``, so
        # ``cd backend && uvicorn app.main:app`` also picks up the real
        # connection string without exporting it by hand. Both entries are
        # optional and absent in the Docker image, where Render injects the env.
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    service_name: str = "weather-api"
    app_version: str = "2.0.0"
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "json"

    # MONGO_URL is accepted for backwards compatibility with the old scripts.
    mongo_uri: str = Field(
        default="mongodb://localhost:27017",
        validation_alias=AliasChoices("MONGO_URI", "MONGO_URL"),
    )
    mongo_db: str = "weather_db"
    mongo_timeout_ms: int = 5000
    mongo_socket_timeout_ms: int = 15000
    mongo_max_pool_size: int = 10
    mongo_query_max_time_ms: int = 10000

    #: Index creation and registry seeding run once per process, asynchronously,
    #: so a cold request does not pay for them. Set false to skip entirely.
    ensure_indexes_on_start: bool = True

    cors_origins: str = "http://localhost:5173"

    #: In-process token-bucket rate limiter on registry writes and external proxies.
    rate_limit_enabled: bool = True
    #: Number of trusted reverse-proxy hops appending the real client IP to the
    #: right side of ``X-Forwarded-For`` (1 behind Render or Nginx; 2 behind
    #: Netlify Edge -> Render; 0 ignores XFF and keys solely on ``request.client.host``).
    trusted_proxy_hops: int = Field(default=1, ge=0)

    #: Bounded in-process TTL cache entry caps tuned for 512 MB Render containers.
    cache_max_entries: int = Field(default=128, ge=1, le=2048)
    proxy_cache_max_entries: int = Field(default=64, ge=1, le=2048)

    aemet_api_key: str | None = None
    aemet_base_url: str = "https://opendata.aemet.es/opendata/api"
    aemet_timeout_seconds: float = 10.0
    aemet_retries: int = 3
    aemet_backoff_seconds: float = 0.5
    aemet_cache_ttl_seconds: int = 3600

    geo_timeout_seconds: float = 8.0

    #: Real-time aircraft overlay (OpenSky). The API route is on by default; the
    #: frontend layer is off by default, so no anonymous credits are spent until
    #: a user enables it. ``AIR_TRAFFIC_TTL_SECONDS`` is the process-wide cache
    #: TTL per rounded viewport, and the poll interval the client is expected to
    #: respect: OpenSky's anonymous budget is 400 credits/day at 10 s resolution.
    air_traffic_enabled: bool = True
    air_traffic_ttl_seconds: int = 60
    air_traffic_timeout_seconds: float = 8.0
    #: ``auto`` tries adsb.fi then adsb.lol so a transient provider outage
    #: falls through to the other keyless upstream. Set ``adsbfi``, ``adsblol``
    #: or ``opensky`` to pin one provider explicitly.
    air_traffic_provider: Literal["auto", "opensky", "adsblol", "adsbfi"] = "auto"
    #: Route aircraft upstream calls through the Netlify edge proxy by default;
    #: Render's shared free egress IPs are frequently rate-limited by ADS-B
    #: providers. Set a provider base URL to override it with a direct URL.
    air_traffic_adsbfi_base_url: str = "https://meteoml.netlify.app/aviation/adsbfi/v2"
    air_traffic_adsblol_base_url: str = "https://meteoml.netlify.app/aviation/adsblol/v2"

    #: Zero-storage 120-city real-time Spain live map mesh (batched Open-Meteo).
    #: Cached 10 minutes in its dedicated single-slot TTL cache (<= 1,358 weighted calls/day).
    spain_live_enabled: bool = True
    spain_live_ttl_seconds: int = Field(default=600, ge=30, le=3600)
    spain_live_timeout_seconds: float = Field(default=8.0, gt=0.0)
    spain_live_max_stale_seconds: int = Field(default=3600, ge=60)
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"

    #: Atlas M0 (512 MiB) 54-city retention windows (days), reconciled via
    #: ``collMod`` on startup by ``ensure_indexes``.
    ttl_raw_weather_days: int = Field(default=30, ge=1, le=365)
    ttl_weather_features_days: int = Field(default=180, ge=1, le=730)
    ttl_weather_predictions_days: int = Field(default=14, ge=1, le=365)
    ttl_prediction_errors_days: int = Field(default=30, ge=1, le=365)
    ttl_weather_data_days: int = Field(default=30, ge=1, le=365)

    #: Shared secret for the registry writes (``POST /cities``,
    #: ``DELETE /cities/{name}``). The registry drives ingestion and the quality
    #: meter, so an anonymous caller must not be able to add or delete a station:
    #: unset (the default) answers both writes with a 503, and an empty
    #: ``CITY_WRITES_TOKEN`` means unset, never "no auth". Reads are unaffected.
    city_writes_token: str | None = None

    @field_validator("city_writes_token", mode="before")
    @classmethod
    def _blank_token_is_unset(cls, value: object) -> object:
        """``CITY_WRITES_TOKEN=`` in a deploy env disables writes, it does not open them."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def cors_origins_list(self) -> list[str]:
        """Comma separated ``CORS_ORIGINS`` as a list, blanks dropped."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
