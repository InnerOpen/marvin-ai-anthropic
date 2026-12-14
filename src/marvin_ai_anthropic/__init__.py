"""Anthropic for Marvin: Claude through the Messages API, as an AI provider plugin.

One entry point in ``marvin.ai_providers``: ``anthropic``. It reads ``ANTHROPIC_API_KEY`` or a workspace's
own key.
"""

from marvin_integration_sdk.ai import AIProviderPlugin

from .provider import AnthropicProvider

__all__ = ["AnthropicProvider", "plugin"]

plugin = AIProviderPlugin(slug="anthropic", name="Anthropic", provider=AnthropicProvider, description="Claude, through Anthropic's Messages API.")
