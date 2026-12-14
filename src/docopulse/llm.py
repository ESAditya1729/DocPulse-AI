"""Provider-neutral LLM contract and Chat Completions backend adapters."""

import json
import random
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from docopulse.config import SETUP_HINT, Config
from docopulse.errors import ConfigError, DocoPulseError, LLMError

# Statuses worth retrying: rate limiting plus transient upstream failures.
# Any other 4xx is a bad request and retrying it just wastes the user's time.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# Never sleep longer than this between attempts, even if Retry-After asks for it.
MAX_RETRY_DELAY = 30.0

# Substrings that mark a gateway error body as an unknown/unusable *model* rather
# than a bad URL or namespace. Used so the failure is attributed to the model id
# instead of being reported as a bogus endpoint/namespace configuration problem.
_MODEL_ERROR_MARKERS = (
    "not found",
    "unknown",
    "does not exist",
    "no such",
    "invalid",
    "unsupported",
    "not available",
)


class EndpointNotFoundError(ConfigError):
    """A route-shaped 404, distinct from authentication and missing-model errors."""


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMResponse(BaseModel):
    content: str
    model: str
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """True when the model stopped because it hit the token limit.

        The gateway still returns HTTP 200 for these, and the content arrives
        mid-sentence - which for our JSON commands means a payload that parses
        into nothing. Callers must check this rather than reporting "no
        concepts found".
        """
        return self.finish_reason == "length"


# One pooled client per process. Building a fresh httpx.Client per request (as
# an earlier version did) threw away TCP/TLS reuse between a document's
# several calls, which is the dominant cost for short gateway round-trips.
_shared_client: httpx.Client | None = None


def get_shared_client() -> httpx.Client:
    """Return the process-wide HTTP client, creating it on first use."""
    global _shared_client
    if _shared_client is None:
        _shared_client = httpx.Client(limits=httpx.Limits(max_connections=16, max_keepalive_connections=8))
    return _shared_client


def close_shared_client() -> None:
    """Close the shared client. Safe to call when none was ever created."""
    global _shared_client
    if _shared_client is not None:
        _shared_client.close()
        _shared_client = None


def _parse_retry_after(resp: httpx.Response) -> float | None:
    """Read a numeric Retry-After header, ignoring HTTP-date form."""
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def _looks_like_model_error(detail: str) -> bool:
    """True when a gateway error body reads like an unknown/unusable model id."""
    lower = detail.lower()
    return "model" in lower and any(marker in lower for marker in _MODEL_ERROR_MARKERS)


def _extract_models(data: Any) -> list[dict[str, Any]]:
    """Normalize a /models response into a list of model dicts.

    Gateways return the list under different keys (or as a bare list), and an
    entry may be a plain id string. Accept all of those so discovery doesn't
    silently come back empty - an empty list is indistinguishable from "no
    models", which is what made a misconfigured model hard to diagnose.
    """
    if isinstance(data, list):
        raw: list[Any] = data
    elif isinstance(data, dict):
        raw = []
        for key in ("data", "models", "items"):
            value = data.get(key)
            if isinstance(value, list):
                raw = value
                break
    else:
        raw = []
    models: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict):
            models.append(item)
        elif isinstance(item, str) and item.strip():
            models.append({"id": item.strip()})
    return models


RetryCallback = Callable[[int, int, float, DocoPulseError], None]


class LLMClient(Protocol):
    """Backend-independent interface used by commands and caching."""

    def list_models(self) -> list[dict[str, Any]]: ...
    def check_health(self) -> dict[str, Any]: ...
    def probe_chat(self) -> dict[str, Any]: ...
    def chat_complete(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        on_chunk: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...


class ChatCompletionsClient:
    """Shared HTTP transport; adapters choose URL and generation conventions."""

    def __init__(self, config: Config, on_retry: Callable[[int, int, float, DocoPulseError], None] | None = None):
        self.config = config
        self.base_url = config.endpoint_url.rstrip("/")
        self.namespace = config.namespace.strip("/")
        self.on_retry = on_retry
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if config.api_key:
            self.headers["Authorization"] = f"Bearer {config.api_key}"

    @property
    def api_base_url(self) -> str:
        return self.base_url

    def _url(self, resource: str) -> str:
        return f"{self.api_base_url}/{resource}"

    def _generation_settings(self, temperature: float | None, max_tokens: int | None) -> dict[str, Any]:
        settings: dict[str, Any] = {}
        temp = self.config.temperature if temperature is None else temperature
        if temp is not None:
            settings["temperature"] = temp
        settings[self.config.token_parameter] = self.config.max_tokens if max_tokens is None else max_tokens
        return settings

    # --- internals ---------------------------------------------------------

    def _redact(self, text: str) -> str:
        """Strip the API key out of text destined for an error message.

        Gateways sometimes echo the Authorization header back in an error body;
        without this the key would land in a terminal scrollback or a log.
        """
        key = self.config.api_key
        if key and key in text:
            return text.replace(key, "***")
        return text

    def _error_detail(self, resp: httpx.Response) -> str:
        """Pull the most useful error text out of a failed response."""
        try:
            body = resp.json()
        except ValueError:
            return self._redact(resp.text[:200])
        if isinstance(body, dict):
            for field in ("detail", "message", "error"):
                if body.get(field):
                    return self._redact(str(body[field])[:200])
        return self._redact(str(body)[:200])

    def _http_error(self, resp: httpx.Response) -> DocoPulseError:
        """Map an HTTP error response to the most specific error type."""
        url = str(resp.url)
        if resp.status_code in (401, 403):
            return ConfigError(
                f"Gateway rejected the API key (HTTP {resp.status_code}) at {url}.",
                hint="Re-run 'docopulse init' to re-enter the key, or update DOCOPULSE_API_KEY.",
            )
        detail = self._error_detail(resp)
        scope = f"namespace '{self.namespace}'" if self.config.provider == "ica" else "the configured API base"
        if _looks_like_model_error(detail):
            return ConfigError(
                f"Gateway rejected model '{self.config.model_id}' for {scope} (HTTP {resp.status_code}): {detail}",
                hint="Check model access with 'docopulse init', or set DOCOPULSE_MODEL_ID.",
            )
        if resp.status_code == 404:
            return EndpointNotFoundError(
                f"Gateway returned 404 for {url} - check the endpoint URL and {scope}.",
                hint=SETUP_HINT,
            )
        return LLMError(f"Gateway returned HTTP {resp.status_code} for {url}: {detail}")

    def _request_timeout(self) -> httpx.Timeout:
        total = self.config.request_timeout
        return httpx.Timeout(total, connect=min(10.0, total))

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with jitter, capped so retries stay bounded."""
        base = self.config.retry_backoff * (2 ** (attempt - 1))
        return min(base * (1.0 + random.random() * 0.25), MAX_RETRY_DELAY)  # noqa: S311 - retry jitter, not security

    def _post_with_retries(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        """POST with retry on throttling/transient failures; raise on give-up."""
        attempts = self.config.max_retries + 1
        client = get_shared_client()

        for attempt in range(1, attempts + 1):
            retry_after: float | None = None
            try:
                resp = client.post(
                    url,
                    headers=self.headers,
                    json=payload,
                    timeout=self._request_timeout(),
                )
            except httpx.TimeoutException as exc:
                error: DocoPulseError = LLMError(
                    f"Timed out after {self.config.request_timeout:g}s waiting for {url} "
                    f"(attempt {attempt}/{attempts}): {self._redact(str(exc))}",
                    hint="Raise the limit with DOCOPULSE_TIMEOUT=300, or check whether the gateway is overloaded.",
                )
            except httpx.RequestError as exc:
                error = LLMError(
                    f"Could not reach {self.base_url} (attempt {attempt}/{attempts}): "
                    f"{self._redact(f'{type(exc).__name__}: {exc}')}",
                    hint="Verify the endpoint URL with 'docopulse init' and check your network or proxy settings.",
                )
            else:
                if not resp.is_error:
                    return resp
                error = self._http_error(resp)
                if resp.status_code not in RETRYABLE_STATUS:
                    raise error
                retry_after = _parse_retry_after(resp)

            if attempt == attempts:
                raise error

            delay = retry_after if retry_after is not None else self._backoff_delay(attempt)
            delay = min(delay, MAX_RETRY_DELAY)
            if self.on_retry is not None:
                self.on_retry(attempt, attempts, delay, error)
            time.sleep(delay)

        # Unreachable: the loop either returns a response or raises.
        raise LLMError(f"Gateway request to {url} failed after {attempts} attempts: {error.message}")

    def _stream_with_retries(
        self, url: str, payload: dict[str, Any], on_chunk: Callable[[str], None]
    ) -> LLMResponse:
        """Stream SSE chunks with retry on throttling/transient failures."""
        attempts = self.config.max_retries + 1
        client = get_shared_client()
        stream_payload = dict(payload)
        stream_payload["stream"] = True

        for attempt in range(1, attempts + 1):
            retry_after: float | None = None
            emitted = False
            try:
                with client.stream(
                    "POST",
                    url,
                    headers=self.headers,
                    json=stream_payload,
                    timeout=self._request_timeout(),
                ) as resp:
                    if resp.is_error:
                        resp.read()
                        error = self._http_error(resp)
                        if resp.status_code not in RETRYABLE_STATUS:
                            raise error
                        retry_after = _parse_retry_after(resp)
                    else:
                        collected: list[str] = []
                        finish_reason: str | None = None
                        model_id: str = self.config.model_id
                        usage: dict[str, Any] | None = None

                        for line in resp.iter_lines():
                            line_str = line.strip()
                            if not line_str or line_str.startswith(":"):
                                continue
                            if line_str.startswith("data:"):
                                data_str = line_str[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk_json = json.loads(data_str)
                                except json.JSONDecodeError as exc:
                                    raise LLMError("Gateway returned malformed JSON in the response stream.") from exc
                                if not isinstance(chunk_json, dict):
                                    raise LLMError("Gateway returned an invalid response stream event.")
                                if chunk_json.get("error"):
                                    raise LLMError("Gateway reported an error in the response stream.")
                                model_id = chunk_json.get("model") or model_id
                                if "usage" in chunk_json and isinstance(chunk_json["usage"], dict):
                                    usage = chunk_json["usage"]
                                choices = chunk_json.get("choices")
                                if isinstance(choices, list) and choices:
                                    choice = choices[0]
                                    if not isinstance(choice, dict):
                                        raise LLMError("Gateway returned an invalid stream choice.")
                                    delta = choice.get("delta") or choice.get("message") or {}
                                    if not isinstance(delta, dict):
                                        raise LLMError("Gateway returned an invalid stream delta.")
                                    if delta.get("refusal") or choice.get("finish_reason") == "content_filter":
                                        raise LLMError("The selected model refused or filtered this request.")
                                    content_piece = delta.get("content") or ""
                                    if not isinstance(content_piece, str):
                                        raise LLMError("Gateway returned non-text stream content.")
                                    if content_piece:
                                        collected.append(content_piece)
                                        emitted = True
                                        on_chunk(content_piece)
                                    if choice.get("finish_reason"):
                                        finish_reason = choice.get("finish_reason")

                        if finish_reason is None:
                            raise LLMError("Gateway stream ended without a finish reason; the response may be incomplete.")
                        if not "".join(collected).strip():
                            raise LLMError("Gateway stream contained no message content.")
                        return LLMResponse(
                            content="".join(collected),
                            model=model_id,
                            usage=usage,
                            finish_reason=finish_reason,
                        )
            except httpx.TimeoutException as exc:
                error = LLMError(
                    f"Timed out after {self.config.request_timeout:g}s waiting for stream from {url} "
                    f"(attempt {attempt}/{attempts}): {self._redact(str(exc))}",
                    hint="Raise the limit with DOCOPULSE_TIMEOUT=300, or check whether the gateway is overloaded.",
                )
            except httpx.RequestError as exc:
                error = LLMError(
                    f"Could not reach {self.base_url} (attempt {attempt}/{attempts}): "
                    f"{self._redact(f'{type(exc).__name__}: {exc}')}",
                    hint="Verify the endpoint URL with 'docopulse init' and check your network or proxy settings.",
                )

            if emitted:
                raise LLMError("Gateway stream was interrupted after partial output; not retrying to avoid duplicate text.")
            if attempt == attempts:
                raise error

            delay = retry_after if retry_after is not None else self._backoff_delay(attempt)
            delay = min(delay, MAX_RETRY_DELAY)
            if self.on_retry is not None:
                self.on_retry(attempt, attempts, delay, error)
            time.sleep(delay)

        raise LLMError(f"Gateway request to {url} failed after {attempts} attempts: {error.message}")

    # --- public API --------------------------------------------------------

    def list_models(self) -> list[dict[str, Any]]:
        """Fetch available models/assistants/agents under current namespace."""
        url = self._url("models")
        client = get_shared_client()
        try:
            resp = client.get(url, headers=self.headers, timeout=httpx.Timeout(10.0))
        except httpx.TimeoutException as exc:
            raise LLMError(f"Timed out after 10s listing models at {url}: {self._redact(str(exc))}") from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"Could not reach {self.base_url} while listing models: {self._redact(f'{type(exc).__name__}: {exc}')}",
                hint="Verify the endpoint URL with 'docopulse init'.",
            ) from exc
        if resp.is_error:
            raise self._http_error(resp)
        try:
            return _extract_models(resp.json())
        except ValueError as exc:
            raise LLMError(f"Gateway returned a non-JSON model list from {url}.") from exc

    def check_health(self) -> dict[str, Any]:
        """Read-only discovery probe. Never generates tokens or falls back to another service."""
        url = self._url("models")
        try:
            models = self.list_models()
        except ConfigError as exc:
            # Some otherwise compatible services do not expose model discovery.
            # Authentication and model errors must still be reported as failures.
            unsupported = isinstance(exc, EndpointNotFoundError)
            return {
                "status": "warning" if unsupported else "error",
                "message": exc.user_message() + (
                    " Model discovery may be unsupported; use 'docopulse init' for an optional generation test."
                    if unsupported else ""
                ),
                "code": 404 if unsupported else None,
            }
        except Exception as exc:  # noqa: BLE001 - diagnostics report failures instead of raising
            return {"status": "error", "message": self._redact(str(exc)), "code": None}
        return {"status": "ok", "endpoint": url, "code": 200, "models_count": len(models)}

    def probe_chat(self) -> dict[str, Any]:
        """Confirm the configured model can actually be called.

        check_health() is satisfied by a 200 from GET /models, which says nothing
        about whether config.model_id is callable under this namespace. This sends
        a minimal chat request so a listed-but-unusable model is caught at setup
        instead of on the first analysis command.
        """
        url = self._url("chat/completions")
        client = get_shared_client()
        try:
            resp = client.post(
                url,
                headers=self.headers,
                json={
                    "model": self.config.model_id,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    **self._generation_settings(None, self.config.max_tokens),
                },
                timeout=self._request_timeout(),
            )
            if resp.is_error:
                return {"status": "error", "message": self._http_error(resp).user_message()}
            self._parse_response(resp, url)
        except Exception as exc:  # noqa: BLE001 - a failed probe is reported, never raised
            return {"status": "error", "message": self._redact(f"{type(exc).__name__}: {exc}")}
        return {"status": "ok", "message": "model responded to a test call."}

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        on_chunk: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """Send chat messages and get complete generation response."""
        req_messages = []
        if system_prompt:
            req_messages.append({"role": "system", "content": system_prompt})
        req_messages.extend(messages)

        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": req_messages,
        }

        payload.update(self._generation_settings(temperature, max_tokens))

        endpoint = self._url("chat/completions")
        if on_chunk is not None:
            return self._stream_with_retries(endpoint, payload, on_chunk)
        resp = self._post_with_retries(endpoint, payload)
        return self._parse_response(resp, endpoint)

    def _parse_response(self, resp: httpx.Response, endpoint: str) -> LLMResponse:
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"Gateway returned a non-JSON response from {endpoint}: {self._redact(resp.text[:200])}") from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMError(f"Gateway response from {endpoint} contained no choices: {self._redact(str(data)[:200])}")

        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = message.get("content")
        if message.get("refusal") or first.get("finish_reason") == "content_filter":
            raise LLMError("The selected model refused or filtered this request; no alternative provider was contacted.")
        if not isinstance(content, str) or not content.strip():
            raise LLMError(f"Gateway response from {endpoint} contained no message content.")

        usage = data.get("usage") if isinstance(data, dict) else None
        return LLMResponse(
            content=str(content),
            model=data.get("model") or self.config.model_id,
            usage=usage if isinstance(usage, dict) else None,
            finish_reason=first.get("finish_reason"),
        )


class ICAGatewayClient(ChatCompletionsClient):
    """IBM ICA adapter preserving namespaced URLs and legacy temperature behavior."""

    @property
    def api_base_url(self) -> str:
        return f"{self.base_url}/{self.namespace}" if self.namespace else self.base_url

    def _generation_settings(self, temperature: float | None, max_tokens: int | None) -> dict[str, Any]:
        settings = super()._generation_settings(temperature, max_tokens)
        if settings.get("temperature") == 0.2:
            settings.pop("temperature")
        return settings


class OpenAICompatibleClient(ChatCompletionsClient):
    """Chat Completions adapter; endpoint_url already includes the API version/path.

    This is not an OpenCode agent/server adapter, nor a Responses/Messages adapter.
    """


def create_client(config: Config, on_retry: RetryCallback | None = None) -> LLMClient:
    """Select exactly one configured backend; never infer a provider or fail over."""
    if config.provider == "ica":
        return ICAGatewayClient(config, on_retry=on_retry)
    if config.provider == "openai-compatible":
        return OpenAICompatibleClient(config, on_retry=on_retry)
    raise ConfigError("Unsupported provider. Choose 'ica' or 'openai-compatible'.", hint=SETUP_HINT)