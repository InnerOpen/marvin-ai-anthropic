"""The endpoint override reaches the wire, built the way Marvin builds the provider (only declared credentials pass)."""

from fake_server import FakeAnthropicServer
from marvin_integration_sdk.ai import Message, read_credentials

from marvin_ai_anthropic import AnthropicProvider


def _host_called(values: dict) -> str:
    server = FakeAnthropicServer()
    server.reply_text("ok")
    provider = AnthropicProvider.from_credentials(read_credentials(AnthropicProvider.credentials, values, require=False))
    provider._http_client = server.client()
    provider.complete([Message("user", "hi")], "claude-sonnet-5")
    return server.requests[-1].url.host


def test_a_base_url_is_used():
    assert _host_called({"api_key": "k", "base_url": "https://gateway.example.test"}) == "gateway.example.test"


def test_no_base_url_means_the_vendors_own_endpoint(monkeypatch):
    for name in ("ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert _host_called({"api_key": "k", "base_url": None}) == "api.anthropic.com"
    assert _host_called({"api_key": "k", "base_url": ""}) == "api.anthropic.com"


def test_the_platform_setting_is_named_for_the_vendor():
    assert "ANTHROPIC_BASE_URL" in [c.env("anthropic") for c in AnthropicProvider.credentials]
