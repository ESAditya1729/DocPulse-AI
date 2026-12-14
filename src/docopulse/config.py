"""Configuration and settings management for DocoPulse."""

import json
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, ValidationError, model_validator

from docopulse.errors import ConfigError

DEFAULT_CONFIG_DIR = Path.home() / ".docopulse"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.json"

SETUP_HINT = "Run 'docopulse init' to configure a backend, or set environment variables:\n  DOCOPULSE_PROVIDER / DOCOPULSE_ENDPOINT_URL / DOCOPULSE_API_KEY / DOCOPULSE_MODEL_ID"

Provider = Literal["ica", "openai-compatible"]
TokenParameter = Literal["max_tokens", "max_completion_tokens"]


class Config(BaseModel):
    """DocoPulse runtime configuration."""

    provider: Provider = Field(default="ica", description="Backend adapter; existing configurations default to ICA")
    endpoint_url: str = Field(
        default="",
        description="ICA gateway root, or complete OpenAI-compatible API base URL (including /v1 if required)",
    )
    api_key: str = Field(
        default="",
        description="Optional backend Bearer API key",
    )
    namespace: str = Field(
        default="chat-models",
        description="ICA Namespace (chat-models, assistants, agents, digital-workforce)",
    )
    model_id: str = Field(
        default="ibm/granite-3-8b-instruct",
        description="Default LLM model identifier",
    )
    temperature: float | None = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="LLM generation temperature",
    )
    max_tokens: int = Field(
        default=2048,
        gt=0,
        description="Maximum response tokens",
    )
    request_timeout: float = Field(
        default=120.0,
        gt=0,
        description="Seconds to wait for a gateway response before giving up",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="How many times to retry a failed or throttled gateway request",
    )
    retry_backoff: float = Field(
        default=0.8,
        ge=0.0,
        description="Base seconds for exponential retry backoff (jitter is added on top)",
    )

    token_parameter: TokenParameter = Field(
        default="max_tokens", description="Chat Completions output-limit field required by the model"
    )

    @model_validator(mode="before")
    @classmethod
    def provider_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("provider") == "openai-compatible":
            data = dict(data)
            data.setdefault("model_id", "")
            data.setdefault("temperature", None)
        return data

    @property
    def api_base_url(self) -> str:
        base = self.endpoint_url.rstrip("/")
        namespace = self.namespace.strip("/")
        return f"{base}/{namespace}" if self.provider == "ica" and namespace else base

    def missing_fields(self) -> list[str]:
        """Names of the settings that still need a value before any LLM call."""
        return [name for name in ("endpoint_url", "model_id") if not getattr(self, name).strip()]

    def validate_for_command(self) -> None:
        """Raise ConfigError with recovery instructions if the config is unusable.

        An API key is *not* required - some gateways are keyless - so a missing
        key is reported by the caller as a warning rather than blocking here.
        """
        missing = self.missing_fields()
        if missing:
            raise ConfigError(
                "DocoPulse is not configured: missing " + ", ".join(missing) + ".",
                hint=SETUP_HINT,
            )
        try:
            parsed = urlsplit(self.endpoint_url)
            valid = (
                parsed.scheme in ("http", "https") and bool(parsed.hostname)
                and parsed.username is None and parsed.password is None
                and "?" not in self.endpoint_url and "#" not in self.endpoint_url
            )
            _ = parsed.port  # Validate malformed port values too.
        except ValueError:
            valid = False
        if not valid:
            raise ConfigError(
                "Configured endpoint_url is not a valid URL: use an HTTP(S) API base without credentials, query, or fragment.",
                hint=SETUP_HINT,
            )
        if self.provider == "ica" and not self.namespace.strip("/").strip():
            raise ConfigError("ICA requires a non-empty namespace.", hint=SETUP_HINT)

    def redacted(self) -> dict[str, Any]:
        """Config as a dict with the API key masked, safe to print or log."""
        data = self.model_dump()
        key = data.get("api_key") or ""
        if key:
            data["api_key"] = f"{key[:4]}...{key[-2:]}" if len(key) > 8 else "***"
        return data


def get_config_path() -> Path:
    """Return the configuration file path, allowing override via env var."""
    custom_path = os.getenv("DOCOPULSE_CONFIG_PATH")
    if custom_path:
        return Path(custom_path)
    return DEFAULT_CONFIG_FILE


def load_config() -> Config:
    """Load configuration from disk or environment variables."""
    config_file = get_config_path()
    data = {}

    if config_file.exists():
        try:
            with open(config_file, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}

    if not isinstance(data, dict):
        raise ConfigError("Configuration must be a JSON object.", hint=SETUP_HINT)

    # A provider switch must not reuse another backend's endpoint, key or model.
    env_provider = os.getenv("DOCOPULSE_PROVIDER")
    if env_provider is not None:
        if env_provider != data.get("provider", "ica"):
            for field in ("endpoint_url", "api_key", "model_id", "namespace", "temperature", "token_parameter"):
                data.pop(field, None)
        data["provider"] = env_provider
    is_ica = data.get("provider", "ica") == "ica"
    for field, suffix in (
        ("endpoint_url", "ENDPOINT_URL"), ("api_key", "API_KEY"),
        ("namespace", "NAMESPACE"), ("model_id", "MODEL_ID"),
    ):
        value = os.getenv(f"DOCOPULSE_{suffix}")
        # Empty keys explicitly clear saved auth; other empty values retain the
        # historical ICA fallback/default behavior.
        if (value is None or (field != "api_key" and not value)) and is_ica:
            value = os.getenv(f"ICA_{suffix}")
        if value is not None and (field == "api_key" or value):
            data[field] = value
    if "DOCOPULSE_TOKEN_PARAMETER" in os.environ:
        data["token_parameter"] = os.environ["DOCOPULSE_TOKEN_PARAMETER"]

    # Transport tuning. Invalid values fall back to the defaults instead of
    # raising, so a typo in an env var can't make every command unusable.
    env_timeout = _env_float("DOCOPULSE_TIMEOUT")
    if env_timeout is not None and env_timeout > 0:
        data["request_timeout"] = env_timeout
    env_retries = _env_int("DOCOPULSE_MAX_RETRIES")
    if env_retries is not None and env_retries >= 0:
        data["max_retries"] = env_retries
    env_backoff = _env_float("DOCOPULSE_RETRY_BACKOFF")
    if env_backoff is not None and env_backoff >= 0:
        data["retry_backoff"] = env_backoff

    try:
        return Config(**data)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, item["loc"])) for item in exc.errors())
        raise ConfigError(f"Invalid configuration fields: {fields}.", hint=SETUP_HINT) from exc


def _env_float(name: str) -> float | None:
    """Read an env var as a float, returning None when unset or unparseable."""
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _env_int(name: str) -> int | None:
    """Read an env var as an int, returning None when unset or unparseable."""
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def save_config(config: Config) -> Path:
    """Save configuration to disk."""
    config_file = get_config_path()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config.model_dump(), f, indent=2)
    # Config contains the API key; restrict to owner read/write (no-op on Windows).
    try:
        os.chmod(config_file, 0o600)
    except OSError:
        pass
    return config_file
