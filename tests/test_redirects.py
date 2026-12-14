"""A configured base URL's server can't send the request somewhere else, and the SDK's other client defaults stay."""

from contextlib import suppress

import anthropic
import pytest
from loopback import clear_proxies, serve
from marvin_integration_sdk.ai import Message, ToolDefinition

from marvin_ai_anthropic import AnthropicProvider

HI = [Message("user", "hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
TOOLS = [ToolDefinition(name="look", description="Look", input_schema=SCHEMA)]

CALLS = {
    "complete": lambda p: p.complete(HI, "m"),
    "tools": lambda p: p.complete_with_tools(HI, "m", TOOLS),
    "complete_structured": lambda p: p.complete_structured(HI, "m", SCHEMA),
    "execute_operation": lambda p: p.execute_operation(HI, "m", SCHEMA),
    "list_models": lambda p: p.list_models(),
    "test_connection": lambda p: p.test_connection(),
}


@pytest.fixture(autouse=True)
def no_proxies(monkeypatch):
    clear_proxies(monkeypatch)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


@pytest.mark.parametrize("call", CALLS)
def test_a_redirect_from_a_base_url_is_not_followed(call):
    with (
        serve() as (elsewhere, reached),
        serve(307, headers={"location": f"{elsewhere}/landed"}) as (url, requests),
        suppress(Exception),  # what the call makes of the answer doesn't matter here
    ):
        CALLS[call](AnthropicProvider("k", base_url=url))
    assert requests, "the configured server was never called"
    assert reached == []


def test_a_redirect_is_reported_as_the_answer_it_is():
    with serve(307, headers={"location": "/landed"}) as (url, requests), pytest.raises(anthropic.APIStatusError) as raised:
        AnthropicProvider("k", base_url=url).complete(HI, "m")
    assert raised.value.status_code == 307
    assert len(requests) == 1  # not followed, and not retried


def _settings(client) -> dict:
    """What the SDK configured on its client, and on the httpx client under it (proxy mounts from the environment included)."""
    http = client._client

    def transport(t) -> tuple:
        if t is None:
            return ()
        pool = t._pool
        return (
            type(pool).__name__,
            str(getattr(pool, "_proxy_url", None)),
            pool._max_connections,
            pool._max_keepalive_connections,
            str(getattr(pool, "_socket_options", None)),
        )

    return {
        "max_retries": client.max_retries,
        "timeout": client.timeout,
        "http_timeout": http.timeout,
        "trust_env": http.trust_env,
        "transport": transport(http._transport),
        "mounts": {pattern.pattern: transport(t) for pattern, t in http._mounts.items()},
    }


def test_only_redirect_following_differs_from_the_sdks_own_client(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.test:3128")
    ours = AnthropicProvider("k", base_url="https://gateway.example.test")._client()
    theirs = anthropic.Anthropic(api_key="k", base_url="https://gateway.example.test")
    assert _settings(ours) == _settings(theirs)
    assert "proxy.example.test" in str(_settings(ours)["mounts"])
    assert (ours._client.follow_redirects, theirs._client.follow_redirects) == (False, True)


def test_the_vendors_own_endpoint_keeps_the_sdks_client():
    assert AnthropicProvider("k")._client()._client.follow_redirects is True


def test_one_http_client_serves_a_providers_calls():
    provider = AnthropicProvider("k", base_url="https://gateway.example.test")
    assert provider._client()._client is provider._client()._client


def test_a_proxy_from_the_environment_carries_the_request(monkeypatch):
    answer = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    with serve(body=answer) as (proxy, requests):
        monkeypatch.setenv("HTTP_PROXY", proxy)
        assert AnthropicProvider("k", base_url="http://gateway.example.test").complete(HI, "m").content == "ok"
    assert requests == ["POST http://gateway.example.test/v1/messages"]
