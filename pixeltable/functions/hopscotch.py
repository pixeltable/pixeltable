"""
Pixeltable UDFs that wrap the Hopscotch API.

Hopscotch is an OpenAI-compatible LLM router. In order to use it, you must first create an API key at
https://hopscotchlabs.ai and configure it as `HOPSCOTCH_API_KEY` or as `api_key` in the `[hopscotch]` section.
"""

import json
from typing import TYPE_CHECKING, Any

import pixeltable as pxt
from pixeltable.env import Env, register_client
from pixeltable.runtime import get_runtime

if TYPE_CHECKING:
    import openai


@register_client('hopscotch', credential_param='api_key')
def _(api_key: str, base_url: str = 'https://api.hopscotchlabs.ai/v1') -> 'openai.AsyncOpenAI':
    import openai

    return openai.AsyncOpenAI(api_key=api_key, base_url=base_url)


def _hopscotch_client() -> 'openai.AsyncOpenAI':
    return get_runtime().get_client('hopscotch')


@pxt.udf(is_deterministic=False, resource_pool='request-rate:hopscotch')
async def chat_completions(
    messages: list,
    *,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
) -> dict:
    """
    Creates a model response for the given chat conversation, using the Hopscotch `chat/completions` endpoint.

    For additional details, see: <https://docs.hopscotchlabs.ai/integrations/openai-sdk-python>

    Model IDs name the serving provider, in the form `provider/model`, for example
    `'google-aistudio/gemini-4-neon'`.
    Available models are listed at: <https://docs.hopscotchlabs.ai/features/models>

    Request throttling:
    Applies the rate limit set in the config (section `hopscotch`, key `rate_limit`). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        messages: A list of messages comprising the conversation so far.
        model: ID of the model to use, for example `'google-aistudio/gemini-4-neon'` or `'z-ai/glm-5.3'`.
        model_kwargs: Additional keyword args for the OpenAI-compatible `chat/completions` API, such as
            `max_tokens`. Setting `max_tokens` is recommended.
        tools: An optional list of Pixeltable tools to use for the request.
        tool_choice: An optional tool choice configuration.

    Returns:
        A dictionary containing the response in OpenAI format.

    Examples:
        Add a computed column that applies the model `google-aistudio/gemini-4-neon` to an existing Pixeltable
        column `tbl.prompt` of the table `tbl`:

        >>> messages = [{'role': 'user', 'content': tbl.prompt}]
        >>> tbl.add_computed_column(
        ...     response=chat_completions(
        ...         messages,
        ...         model='google-aistudio/gemini-4-neon',
        ...         model_kwargs={'max_tokens': 1024},
        ...     )
        ... )
    """
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    Env.get().require_package('openai')

    if tools is not None:
        model_kwargs['tools'] = [{'type': 'function', 'function': tool} for tool in tools]

    if tool_choice is not None:
        if tool_choice['auto']:
            model_kwargs['tool_choice'] = 'auto'
        elif tool_choice['required']:
            model_kwargs['tool_choice'] = 'required'
        else:
            assert tool_choice['tool'] is not None
            model_kwargs['tool_choice'] = {'type': 'function', 'function': {'name': tool_choice['tool']}}

    if tool_choice is not None and not tool_choice['parallel_tool_calls']:
        model_kwargs['parallel_tool_calls'] = False

    result = await _hopscotch_client().chat.completions.with_raw_response.create(
        messages=messages, model=model, **model_kwargs
    )

    return json.loads(result.text)


__all__ = ['chat_completions']


def __dir__() -> list[str]:
    return __all__
