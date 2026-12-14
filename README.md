# marvin-ai-anthropic

Anthropic for [Marvin](https://github.com/InnerOpen/marvin), as an AI provider plugin: Claude through the
**Messages API**.

- Chat completions, **tool calling** (`tool_use` / `tool_result` blocks; consecutive results are merged
  into one user turn), **vision** (base64 images) and **structured output** (a forced call of one tool
  whose input schema is the output schema).
- `default_model` is `claude-sonnet-5`. No model names are coded anywhere except the price table and
  the one-token model `test_connection` uses: a new model works the day it ships.
- `list_models` lists what the account can use (`GET /v1/models`).

## Install

This plugin is baked into the Marvin backend image (the `plugins` group in Marvin's `pyproject.toml`, pinned
to a release tag), so there is nothing to install. Only a platform admin changes what the image holds; every
workspace can then pick the provider in **Settings → AI**. To change the version, move the pin in Marvin.
An entry in the chart's `plugins.packages` for a package the image already has is dropped in favour of the
image's copy.

It registers in the `marvin.ai_providers` entry-point group under the slug `anthropic`. Marvin core ships no AI
provider of its own. **Admin → Plugins** lists `marvin-ai-anthropic` with kind *AI provider*.

## Settings

| Setting | |
|---|---|
| `ANTHROPIC_API_KEY` | secret, masked |
| `ANTHROPIC_BASE_URL` | optional endpoint override (a proxy or gateway); a workspace's provider row sets its own `base_url`. Redirects from a base URL aren't followed, so give its final address |

Platform credentials apply to every workspace in *platform* credential mode; a workspace in *workspace*
mode uses its own key (a workspace secret).

## Prices

`prices.py` holds Anthropic's prices per model (USD per million tokens, base input and output), taken
from [LiteLLM's model price list](https://github.com/BerriAI/litellm) on 2026-10-10. Base ids only: a
dated snapshot (`claude-haiku-4-5-20251001`) takes its base id's price; a model that isn't listed has no
estimate, and Marvin shows the run as unpriced rather than free. A new model's price is a release of this
package, not of Marvin. `suggested_models` is the same table.

**Prompt caching.** Every call marks the system prompt and the tool list for Anthropic's prompt cache, so after the
first call of a conversation (and within an agent's own tool loop) that prefix — the bulk of the prompt — is read at
a tenth of the input rate. The write costs 1.25× once; a lone call with no tool use pays that premium on the prefix
and nothing else. The usage reports what was read (`cached_prompt_tokens`) and written (`cache_write_tokens`), and
every price here carries the two cache rates, so Marvin's estimate is what Anthropic bills.

## Develop

```sh
uv run --extra dev pytest -q -rs
uv run --extra dev ruff check . && uv run --extra dev ruff format --check .
```

The tests never call Anthropic. `tests/fake_server.py` is a fake Messages API behind
`httpx.MockTransport`, so requests and answers still go through the `anthropic` SDK's own encoding and
parsing; the SDK's conformance kit (`marvin_integration_sdk.ai.testing`) runs over it. `tests/test_live.py`
makes one real call when `ANTHROPIC_API_KEY` is set and is skipped otherwise.
