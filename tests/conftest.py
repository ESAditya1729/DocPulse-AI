"""Shared pytest fixtures."""

import pytest

from docopulse.config import Config, save_config


@pytest.fixture(autouse=True)
def isolate_docopulse_state(tmp_path, monkeypatch):
    """Give every test an isolated cache and a config with a usable endpoint.

    Commands now refuse to run against an unconfigured DocoPulse, so tests get a
    pre-written config pointing at a fake gateway. Both paths live under
    tmp_path so no test can read or write the developer's real ~/.docopulse.
    """
    for key in (
        "DOCOPULSE_PROVIDER", "DOCOPULSE_ENDPOINT_URL", "DOCOPULSE_API_KEY", "DOCOPULSE_NAMESPACE",
        "DOCOPULSE_MODEL_ID", "DOCOPULSE_TOKEN_PARAMETER", "DOCOPULSE_TIMEOUT", "DOCOPULSE_MAX_RETRIES",
        "DOCOPULSE_RETRY_BACKOFF", "ICA_ENDPOINT_URL", "ICA_API_KEY", "ICA_NAMESPACE", "ICA_MODEL_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DOCOPULSE_CACHE_DIR", str(tmp_path / "cache"))

    # The path must be redirected BEFORE save_config runs, otherwise it writes
    # to the developer's real ~/.docopulse/config.json.
    config_path = tmp_path / "config.json"
    monkeypatch.setenv("DOCOPULSE_CONFIG_PATH", str(config_path))
    save_config(
        Config(
            endpoint_url="https://gateway.example.com/v1",
            api_key="test-api-key",
            namespace="chat-models",
            model_id="test-model",
        )
    )
    return config_path