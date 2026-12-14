"""Backend contract tests. All HTTP traffic uses an in-memory transport, not live APIs."""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from docopulse.cache import _cache_key, get_cached_or_generate
from docopulse.cli import app
from docopulse.config import Config, load_config, save_config
from docopulse.errors import ConfigError, LLMError
from docopulse.llm import ICAGatewayClient, OpenAICompatibleClient, create_client

runner = CliRunner()


def settings(**kwargs):
    return Config(
        provider="openai-compatible",
        endpoint_url="https://gateway.example.test/custom/v1/",
        model_id="example-model",
        max_retries=0,
        **kwargs,
    )


def answer(content="Example answer", **message_fields):
    return {
        "model": "example-model",
        "choices": [{"message": {"content": content, **message_fields}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 12},
    }


@pytest.fixture
def transport(monkeypatch):
    requests = []
    response = {"status": 200, "body": answer()}

    def handle(request):
        requests.append(request)
        return httpx.Response(response["status"], json=response["body"])

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr("docopulse.llm.get_shared_client", lambda: client)
        monkeypatch.setattr("docopulse.llm.time.sleep", lambda _: None)
        yield requests, response


@pytest.mark.parametrize(
    ("provider", "client_type", "base"),
    [
        ("ica", ICAGatewayClient, "https://gateway.example.test/custom/v1/chat-models"),
        ("openai-compatible", OpenAICompatibleClient, "https://gateway.example.test/custom/v1"),
    ],
)
def test_factory_and_exact_backend_contract(transport, provider, client_type, base):
    requests, response = transport
    cfg = Config(
        provider=provider,
        endpoint_url="https://gateway.example.test/custom/v1/",
        model_id="example-model",
        api_key="example-secret",
        temperature=0.7,
    )
    client = create_client(cfg)
    assert isinstance(client, client_type)
    response["body"] = {"data": [{"id": "example-model"}]}
    assert client.list_models() == [{"id": "example-model"}]
    assert str(requests[-1].url) == base + "/models"
    response["body"] = answer()
    result = client.chat_complete([{"role": "user", "content": "Question"}], system_prompt="System")
    request = requests[-1]
    assert str(request.url) == base + "/chat/completions"
    assert cfg.api_base_url == base
    assert request.headers["authorization"] == "Bearer example-secret"
    assert json.loads(request.content) == {
        "model": "example-model",
        "messages": [{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}],
        "temperature": 0.7,
        "max_tokens": 2048,
    }
    assert result.content == "Example answer"
    assert result.usage == {"total_tokens": 12}


@pytest.mark.parametrize(
    "base",
    [
        "http://localhost:1234/v1",
        "http://127.0.0.1:11434/v1/",
        "https://gateway.example.test",
        "https://gateway.example.test/inference/openai/v1/",
    ],
)
def test_compatible_base_is_used_without_inserting_version_or_namespace(transport, base):
    requests, _ = transport
    cfg = Config(provider="openai-compatible", endpoint_url=base, model_id="m", namespace="ignored")
    cfg.validate_for_command()
    create_client(cfg).chat_complete([{"role": "user", "content": "hi"}])
    assert str(requests[-1].url) == base.rstrip("/") + "/chat/completions"
    assert "authorization" not in requests[-1].headers
    assert "temperature" not in json.loads(requests[-1].content)


@pytest.mark.parametrize("token_parameter", ["max_tokens", "max_completion_tokens"])
def test_generation_and_probe_use_selected_token_field(transport, token_parameter):
    requests, _ = transport
    client = create_client(settings(token_parameter=token_parameter, temperature=None, max_tokens=512))
    client.chat_complete([{"role": "user", "content": "hi"}], max_tokens=128)
    assert json.loads(requests[-1].content)[token_parameter] == 128
    assert client.probe_chat()["status"] == "ok"
    payload = json.loads(requests[-1].content)
    assert payload[token_parameter] == 512
    assert "temperature" not in payload
    assert set(payload) & {"max_tokens", "max_completion_tokens"} == {token_parameter}


def test_compatible_explicit_default_temperature_is_not_silently_dropped(transport):
    requests, _ = transport
    create_client(settings(temperature=0.2)).chat_complete([{"role": "user", "content": "hi"}])
    assert json.loads(requests[-1].content)["temperature"] == 0.2
    create_client(Config(endpoint_url="https://ica.example.test")).chat_complete([])
    assert "temperature" not in json.loads(requests[-1].content)


@pytest.mark.parametrize("status", [401, 403, 404, 429, 503])
def test_failures_never_contact_another_backend(transport, status):
    requests, response = transport
    response.update(status=status, body={"error": "unavailable"})
    with pytest.raises((ConfigError, LLMError)):
        create_client(settings()).chat_complete([])
    assert len(requests) == 1
    assert requests[0].url.host == "gateway.example.test"


@pytest.mark.parametrize("status", [200, 401, 404, 503])
def test_health_is_read_only_even_when_discovery_fails(transport, status):
    requests, response = transport
    response.update(status=status, body={"data": ["a", "b"]} if status == 200 else {"error": "unavailable"})
    result = create_client(settings()).check_health()
    assert result["status"] == ("ok" if status == 200 else "warning" if status == 404 else "error")
    assert all(request.method == "GET" for request in requests)
    if status == 200:
        assert result["models_count"] == 2


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        answer("", refusal="policy"),
        answer("", tool_calls=[]),
        answer([{"text": "x"}]),
    ],
)
def test_invalid_or_refused_responses_fail_including_probe(transport, body):
    _, response = transport
    response["body"] = body
    client = create_client(settings())
    with pytest.raises(LLMError):
        client.chat_complete([])
    assert client.probe_chat()["status"] == "error"


def test_stream_normalizes_text_usage_and_finish_reason(monkeypatch):
    events = "\n\n".join(
        [
            ": keep-alive",
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"model":"stream-model","choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"length"}]}',
            'data: {"choices":[],"usage":{"total_tokens":42}}',
            "data: [DONE]",
        ]
    )
    requests = []

    def handle(req):
        requests.append(req)
        return httpx.Response(200, text=events, headers={"Content-Type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr("docopulse.llm.get_shared_client", lambda: http)
        chunks = []
        result = create_client(settings()).chat_complete([], on_chunk=chunks.append)
    assert chunks == ["Hello", " world"]
    assert result.content == "Hello world" and result.truncated
    assert result.model == "stream-model" and result.usage == {"total_tokens": 42}
    assert json.loads(requests[0].content)["stream"] is True


@pytest.mark.parametrize(
    "event",
    [
        "data: not-json",
        "data: []",
        'data: {"error":{"message":"failed"}}',
        'data: {"choices":[{"delta":{"content":"partial"}}]}\n\ndata: [DONE]',
    ],
)
def test_invalid_or_incomplete_stream_is_not_cached(monkeypatch, event):
    count = []

    def handle(req):
        count.append(req)
        return httpx.Response(200, text=event)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr("docopulse.llm.get_shared_client", lambda: http)
        cfg = settings()
        for _ in range(2):
            with pytest.raises(LLMError):
                get_cached_or_generate(
                    create_client(cfg), cfg, system_prompt=None, messages=[], on_chunk=lambda _: None
                )
    assert len(count) == 2


def test_stream_network_failure_after_text_does_not_replay(monkeypatch):
    fake_http = MagicMock()
    response = fake_http.stream.return_value.__enter__.return_value
    response.is_error = False

    def lines():
        yield 'data: {"choices":[{"delta":{"content":"partial"}}]}'
        raise httpx.ReadError("broken pipe")

    response.iter_lines.side_effect = lines
    monkeypatch.setattr("docopulse.llm.get_shared_client", lambda: fake_http)
    cfg = settings().model_copy(update={"max_retries": 3})
    chunks = []
    with pytest.raises(LLMError, match="not retrying"):
        create_client(cfg).chat_complete([], on_chunk=chunks.append)
    assert chunks == ["partial"]
    assert fake_http.stream.call_count == 1


def test_old_config_defaults_to_ica_and_legacy_environment_still_works(monkeypatch):
    monkeypatch.setenv("ICA_ENDPOINT_URL", "https://ica.example.test")
    monkeypatch.setenv("ICA_MODEL_ID", "old-model")
    cfg = load_config()
    assert cfg.provider == "ica"
    assert cfg.api_base_url == "https://ica.example.test/chat-models"
    assert cfg.model_id == "old-model"
    monkeypatch.setenv("DOCOPULSE_MODEL_ID", "new-model")
    assert load_config().model_id == "new-model"


def test_environment_provider_switch_clears_old_credentials_and_ignores_ica_aliases(monkeypatch):
    monkeypatch.setenv("DOCOPULSE_PROVIDER", "openai-compatible")
    monkeypatch.setenv("ICA_API_KEY", "must-not-forward")
    cfg = load_config()
    assert cfg.endpoint_url == "" and cfg.api_key == "" and cfg.model_id == ""
    assert cfg.temperature is None
    monkeypatch.setenv("DOCOPULSE_ENDPOINT_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("DOCOPULSE_MODEL_ID", "local-model")
    cfg = load_config()
    cfg.validate_for_command()
    assert cfg.api_key == ""


def test_compatible_saved_config_and_generation_settings_round_trip(monkeypatch):
    save_config(settings(token_parameter="max_completion_tokens", temperature=None))
    monkeypatch.setenv("ICA_ENDPOINT_URL", "https://should-not-use.test")
    monkeypatch.setenv("ICA_MODEL_ID", "should-not-use")
    monkeypatch.setenv("ICA_API_KEY", "should-not-use")
    cfg = load_config()
    assert cfg.provider == "openai-compatible"
    assert cfg.model_id == "example-model"
    assert cfg.token_parameter == "max_completion_tokens"  # noqa: S105 - parameter name, not a credential
    assert cfg.temperature is None and cfg.api_key == ""
    monkeypatch.setenv("DOCOPULSE_TOKEN_PARAMETER", "max_tokens")
    assert load_config().token_parameter == "max_tokens"  # noqa: S105 - parameter name, not a credential


def test_empty_generic_key_overrides_saved_and_legacy_key(monkeypatch):
    save_config(Config(endpoint_url="https://ica.example.test", api_key="saved-secret"))
    monkeypatch.setenv("ICA_API_KEY", "legacy-secret")
    monkeypatch.setenv("DOCOPULSE_API_KEY", "")
    assert load_config().api_key == ""


@pytest.mark.parametrize(
    "url",
    [
        "https://",
        "https://user:secret@example.test/v1",
        "https://example.test/v1?key=secret",
        "https://example.test/#v1",
        "https://example.test:bad/v1",
    ],
)
def test_bad_base_url_rejected_without_echoing_secrets(url):
    with pytest.raises(ConfigError) as exc:
        settings().model_copy(update={"endpoint_url": url}).validate_for_command()
    assert "secret" not in exc.value.message


def test_cache_isolated_by_provider_and_token_parameter():
    cfg = settings(temperature=0.2)
    other_provider = cfg.model_copy(update={"provider": "ica"})
    other_param = cfg.model_copy(update={"token_parameter": "max_completion_tokens"})
    assert len({_cache_key(c, "sys", []) for c in (cfg, other_provider, other_param)}) == 3


@pytest.mark.parametrize("provider", ["ica", "openai-compatible"])
def test_cli_real_factory_generation_with_mock_http(transport, tmp_path, provider):
    requests, _ = transport
    save_config(Config(provider=provider, endpoint_url="https://gateway.example.test/v1", model_id="m"))
    doc = tmp_path / "doc.md"
    doc.write_text("# Test\nA document to analyze.", encoding="utf-8")
    result = runner.invoke(app, ["analyze", str(doc), "--format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["analysis"] == "Example answer"
    assert str(requests[-1].url).endswith(
        "/v1/chat-models/chat/completions" if provider == "ica" else "/v1/chat/completions"
    )


def test_compatible_multi_turn_qa_replays_local_history(transport, tmp_path):
    requests, _ = transport
    save_config(settings())
    doc = tmp_path / "doc.md"
    doc.write_text("# Test\nA document for questions.", encoding="utf-8")
    result = runner.invoke(app, ["ask", str(doc)], input="First question?\nFollow up?\nexit\n")
    assert result.exit_code == 0, result.output
    assert len(requests) == 2
    history = json.loads(requests[-1].content)["messages"]
    assert any(m["role"] == "assistant" and m["content"] == "Example answer" for m in history)
    assert history[-1]["content"] == "Follow up?"


def test_compatible_long_document_uses_backend_for_chunks_and_final_answer(transport, tmp_path):
    requests, _ = transport
    save_config(settings())
    doc = tmp_path / "long.md"
    doc.write_text("# Long document\n\n" + "Some content. " * 2000, encoding="utf-8")
    result = runner.invoke(app, ["analyze", str(doc), "--format", "json"])
    assert result.exit_code == 0, result.output
    assert len(requests) >= 3
    assert all(str(req.url).endswith("/custom/v1/chat/completions") for req in requests)
    assert json.loads(result.output)["analysis"] == "Example answer"


@patch("docopulse.cli.create_client")
def test_init_interactive_switch_does_not_default_to_old_endpoint_key_or_model(factory):
    client = factory.return_value
    client.list_models.return_value = []
    client.check_health.return_value = {"status": "warning", "message": "discovery unsupported"}
    result = runner.invoke(
        app, ["init", "--skip-check"], input="openai-compatible\nhttp://localhost:1234/v1\n\nlocal-model\n"
    )
    assert result.exit_code == 0, result.output
    cfg = load_config()
    assert cfg.provider == "openai-compatible" and cfg.api_key == "" and cfg.model_id == "local-model"
    assert cfg.endpoint_url == "http://localhost:1234/v1"
    assert "Enter ICA Namespace" not in result.output
    assert "test-api-key" not in result.output
    assert "test-model" not in result.output
    client.probe_chat.assert_not_called()


@pytest.mark.parametrize("consent", ["y", "n"])
@patch("docopulse.cli.create_client")
def test_setup_generation_requires_explicit_consent_even_without_discovery(factory, consent):
    client = factory.return_value
    client.list_models.side_effect = LLMError("discovery unsupported")
    client.check_health.return_value = {"status": "warning", "message": "discovery unsupported"}
    client.probe_chat.return_value = {"status": "ok"}
    result = runner.invoke(
        app, ["init", "--provider", "openai-compatible"], input=f"http://localhost:1234/v1\n\nlocal-model\n{consent}\n"
    )
    assert result.exit_code == 0, result.output
    assert "may incur API charges" in result.output
    assert client.probe_chat.call_count == (1 if consent == "y" else 0)


def test_doctor_reports_compatible_provider_and_never_generates(transport):
    requests, _ = transport
    save_config(settings())
    result = runner.invoke(app, ["doctor", "--format", "json"])
    assert result.exit_code == 0
    assert "openai-compatible" in result.output and "generation not tested" in result.output
    assert all(req.method == "GET" for req in requests)


@pytest.mark.parametrize("command", [["doctor", "--format", "json"], ["analyze", "sample_doc.md", "--format", "json"]])
def test_bad_provider_is_a_machine_readable_configuration_error(monkeypatch, command):
    monkeypatch.setenv("DOCOPULSE_PROVIDER", "invalid")
    result = runner.invoke(app, command)
    assert result.exit_code == 2, result.output
    json.loads(result.output)
    assert "provider" in result.output and "Invalid configuration" in result.output


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_at_port_containing_404_remains_a_failure(transport, status):
    requests, response = transport
    response.update(status=status, body={"error": "bad credentials"})
    cfg = settings().model_copy(update={"endpoint_url": "http://localhost:4040/v1"})
    assert create_client(cfg).check_health()["status"] == "error"
    save_config(cfg)
    result = runner.invoke(app, ["doctor", "--format", "json"])
    assert result.exit_code == 3
    assert all(req.method == "GET" for req in requests)


@pytest.mark.parametrize("suffix", ["?", "#"])
def test_empty_query_and_fragment_delimiters_rejected(suffix):
    with pytest.raises(ConfigError):
        settings().model_copy(update={"endpoint_url": "https://example.test/v1" + suffix}).validate_for_command()


def test_whitespace_stream_not_cached(monkeypatch):
    event = 'data: {"choices":[{"delta":{"content":" "},"finish_reason":"stop"}]}\n\ndata: [DONE]'
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=event))) as http:
        monkeypatch.setattr("docopulse.llm.get_shared_client", lambda: http)
        cfg = settings()
        with pytest.raises(LLMError, match="no message content"):
            get_cached_or_generate(create_client(cfg), cfg, system_prompt=None, messages=[], on_chunk=lambda _: None)


@patch("docopulse.cli.create_client")
def test_same_provider_endpoint_change_does_not_forward_saved_key(factory):
    save_config(settings(api_key="previous-service-secret"))
    factory.return_value.list_models.return_value = []
    factory.return_value.check_health.return_value = {"status": "ok", "endpoint": "local"}
    result = runner.invoke(
        app,
        ["init", "--provider", "openai-compatible", "--skip-check"],
        input="http://localhost:1234/v1\n\nlocal-model\n",
    )
    assert result.exit_code == 0, result.output
    assert all(call.args[0].api_key == "" for call in factory.call_args_list)
    assert load_config().api_key == ""
    assert "previous-service-secret" not in result.output


@pytest.mark.parametrize(
    ("suffix", "field"), [("ENDPOINT_URL", "endpoint_url"), ("MODEL_ID", "model_id"), ("NAMESPACE", "namespace")]
)
def test_empty_non_key_environment_keeps_legacy_fallback(monkeypatch, suffix, field):
    monkeypatch.setenv("DOCOPULSE_" + suffix, "")
    monkeypatch.setenv("ICA_" + suffix, "legacy-value")
    assert getattr(load_config(), field) == "legacy-value"


def test_invalid_provider_in_setup_makes_no_network_call(transport):
    requests, _ = transport
    result = runner.invoke(app, ["init", "--provider", "not-supported"])
    assert result.exit_code == 2
    assert requests == []
