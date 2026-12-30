"""
Pixeltable UDFs
that wrap various endpoints from the Anthropic API. In order to use them, you must
first `pip install anthropic` and configure your Anthropic credentials, as described in
the [Working with Anthropic](https://docs.pixeltable.com/howto/providers/working-with-anthropic) tutorial.
"""

import datetime
import json
import logging
from typing import TYPE_CHECKING, Any, Iterable, NotRequired, Required, TypedDict, cast

import pixeltable as pxt
from pixeltable import env, exprs, telemetry_schemas
from pixeltable.func import Tools
from pixeltable.runtime import get_runtime
from pixeltable.utils.http import exponential_backoff

if TYPE_CHECKING:
    import anthropic
    import httpx2

_logger = logging.getLogger(__name__)


@env.register_client('anthropic', credential_param='api_key')
def _(api_key: str) -> 'anthropic.AsyncAnthropic':
    env.Env.get().require_package('anthropic')
    import anthropic
    import httpx2

    return anthropic.AsyncAnthropic(
        api_key=api_key,
        # recommended to increase limits for async client to avoid connection errors
        http_client=httpx2.AsyncClient(limits=httpx2.Limits(max_keepalive_connections=100, max_connections=500)),
    )


def _anthropic_client() -> 'anthropic.AsyncAnthropic':
    return get_runtime().get_client('anthropic')


def _get_header_info(
    headers: 'httpx2.Headers',
) -> tuple[
    tuple[int, int, datetime.datetime] | None,
    tuple[int, int, datetime.datetime] | None,
    tuple[int, int, datetime.datetime] | None,
]:
    """Extract rate limit info from Anthropic API response headers."""
    requests_limit_str = headers.get('anthropic-ratelimit-requests-limit')
    requests_limit = int(requests_limit_str) if requests_limit_str is not None else None
    requests_remaining_str = headers.get('anthropic-ratelimit-requests-remaining')
    requests_remaining = int(requests_remaining_str) if requests_remaining_str is not None else None
    requests_reset_str = headers.get('anthropic-ratelimit-requests-reset')
    requests_reset = (
        datetime.datetime.fromisoformat(requests_reset_str.replace('Z', '+00:00')) if requests_reset_str else None
    )
    requests_info = (
        (requests_limit, requests_remaining, requests_reset) if requests_reset and requests_remaining else None
    )

    input_tokens_limit_str = headers.get('anthropic-ratelimit-input-tokens-limit')
    input_tokens_limit = int(input_tokens_limit_str) if input_tokens_limit_str is not None else None
    input_tokens_remaining_str = headers.get('anthropic-ratelimit-input-tokens-remaining')
    input_tokens_remaining = int(input_tokens_remaining_str) if input_tokens_remaining_str is not None else None
    input_tokens_reset_str = headers.get('anthropic-ratelimit-input-tokens-reset')
    input_tokens_reset = (
        datetime.datetime.fromisoformat(input_tokens_reset_str.replace('Z', '+00:00'))
        if input_tokens_reset_str
        else None
    )
    input_tokens_info = (
        (input_tokens_limit, input_tokens_remaining, input_tokens_reset)
        if input_tokens_reset and input_tokens_remaining
        else None
    )

    output_tokens_limit_str = headers.get('anthropic-ratelimit-output-tokens-limit')
    output_tokens_limit = int(output_tokens_limit_str) if output_tokens_limit_str is not None else None
    output_tokens_remaining_str = headers.get('anthropic-ratelimit-output-tokens-remaining')
    output_tokens_remaining = int(output_tokens_remaining_str) if output_tokens_remaining_str is not None else None
    output_tokens_reset_str = headers.get('anthropic-ratelimit-output-tokens-reset')
    output_tokens_reset = (
        datetime.datetime.fromisoformat(output_tokens_reset_str.replace('Z', '+00:00'))
        if output_tokens_reset_str
        else None
    )
    output_tokens_info = (
        (output_tokens_limit, output_tokens_remaining, output_tokens_reset)
        if output_tokens_reset and output_tokens_remaining
        else None
    )

    if requests_info is None or input_tokens_info is None or output_tokens_info is None:
        _logger.debug(f'get_header_info(): incomplete rate limit info: {headers}')

    return requests_info, input_tokens_info, output_tokens_info


class AnthropicRateLimitsInfo(env.RateLimitsInfo):
    def record_exc(self, request_ts: datetime.datetime, exc: Exception) -> None:
        import anthropic

        if (
            not isinstance(exc, anthropic.APIError)
            or not hasattr(exc, 'response')
            or not hasattr(exc.response, 'headers')
        ):
            return

        with self._lock:
            requests_info, input_tokens_info, output_tokens_info = _get_header_info(exc.response.headers)
            _logger.debug(
                f'record_exc(): request_ts: {request_ts}, requests_info={requests_info} '
                f'input_tokens_info={input_tokens_info} output_tokens_info={output_tokens_info}'
            )
            self.record(
                request_ts=request_ts,
                requests=requests_info,
                input_tokens=input_tokens_info,
                output_tokens=output_tokens_info,
            )
            self.has_exc = True

            retry_after_str = exc.response.headers.get('retry-after')
            if retry_after_str is not None:
                _logger.debug(f'retry-after: {retry_after_str}')

    def get_retry_delay(self, exc: Exception, attempt: int) -> float | None:
        import anthropic

        # deal with timeouts separately, they don't come with headers
        if isinstance(exc, anthropic.APITimeoutError):
            return exponential_backoff(attempt)

        if not isinstance(exc, anthropic.APIStatusError):
            return None
        _logger.debug(f'headers={exc.response.headers}')
        should_retry_str = exc.response.headers.get('x-should-retry', '')
        if should_retry_str.lower() != 'true':
            return None
        return super().get_retry_delay(exc, attempt)


# Mirrors of the Pydantic models in anthropic.types; the response JSON of the messages API has the same keys.


class Usage(TypedDict):
    """The token counts of a message."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: NotRequired[int | None]
    cache_read_input_tokens: NotRequired[int | None]
    cache_creation: NotRequired[dict[str, Any] | None]
    """The cache creation tokens by TTL."""
    inference_geo: NotRequired[str | None]
    """The geographic region where inference ran."""
    output_tokens_details: NotRequired[dict[str, Any] | None]
    """The output tokens by category; `output_tokens` is the billed total."""
    server_tool_use: NotRequired[dict[str, Any] | None]
    """The number of server tool requests."""
    service_tier: NotRequired[str | None]
    """The service tier: `'priority'`, `'standard'` or `'batch'`."""
    speed: NotRequired[str | None]
    """The inference speed: `'standard'` or `'fast'`."""


class ContentBlock(TypedDict, total=False):
    """The fields of all content block types; a block's `type` determines its fields."""

    type: Required[str]
    """The block type: `'text'`, `'thinking'`, `'redacted_thinking'`, `'tool_use'`, `'server_tool_use'`,
    `'container_upload'`, or a tool result such as `'web_search_tool_result'`."""
    text: str
    """The generated text, in a `'text'` block."""
    citations: list[dict[str, Any]] | None
    """The text's citations, in a `'text'` block."""
    thinking: str
    """Claude's thinking, in a `'thinking'` block."""
    signature: str
    """The opaque signature of a `'thinking'` block."""
    data: str
    """The encrypted contents of a `'redacted_thinking'` block."""
    id: str
    """The tool use id, in a `'tool_use'` or `'server_tool_use'` block."""
    name: str
    """The tool name, in a tool use block."""
    input: dict[str, Any]
    """The tool input, in a tool use block."""
    caller: dict[str, Any] | None
    """The tool's invoker, in a tool use block or a web search or web fetch result block."""
    toolset_name: str | None
    """The tool's toolset family, in a `'tool_use'` block."""
    tool_use_id: str
    """The tool use id, in a tool result block."""
    content: pxt.Json
    """The result, in a tool result block."""
    file_id: str
    """The uploaded file's id, in a `'container_upload'` block."""


class Message(TypedDict):
    """A response of the Anthropic messages API."""

    id: str
    type: str
    """Always `'message'`."""
    role: str
    """Always `'assistant'`."""
    model: str
    content: list[ContentBlock]
    stop_reason: str | None
    """Why generation stopped: `'end_turn'`, `'max_tokens'`, `'stop_sequence'`, `'tool_use'`, `'pause_turn'`,
    `'refusal'` or `'model_context_window_exceeded'`."""
    stop_sequence: str | None
    """The custom stop sequence that ended generation."""
    usage: Usage
    container: NotRequired[dict[str, Any] | None]
    """The code execution tool's container."""
    stop_details: NotRequired[dict[str, Any] | None]
    """The details of a refusal."""
    diagnostics: NotRequired[dict[str, Any] | None]
    """Why the prompt cache couldn't fully reuse the request's prefix."""


@pxt.udf(is_deterministic=False)
async def messages(
    messages: list[dict[str, str]],
    *,
    model: str,
    max_tokens: int,
    model_kwargs: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    _runtime_ctx: env.RuntimeCtx | None = None,
) -> Message:
    """
    Create a Message.

    Equivalent to the Anthropic `messages` API endpoint.
    For additional details, see: <https://docs.anthropic.com/en/api/messages>

    Request throttling:
    Uses the rate limit-related headers returned by the API to throttle requests adaptively, based on available
    request and token capacity. No configuration is necessary.

    __Requirements:__

    - `pip install anthropic`

    Args:
        messages: Input messages.
        model: The model that will complete your prompt.
        model_kwargs: Additional keyword args for the Anthropic `messages` API.
            For details on the available parameters, see: <https://docs.anthropic.com/en/api/messages>
        tools: An optional list of Pixeltable tools to use for the request.
        tool_choice: An optional tool choice configuration.

    Returns:
        The Anthropic `Message` object as a dictionary. With thinking enabled, the first content block is a
        `'thinking'` block.

    Examples:
        Add a computed column that applies the model `claude-sonnet-5-5`
        to an existing Pixeltable column `tbl.prompt` of the table `tbl`:

        >>> msgs = [{'role': 'user', 'content': tbl.prompt}]
        ... tbl.add_computed_column(
        ...     response=messages(msgs, model='claude-sonnet-5-5', max_tokens=1024)
        ... )

        Add a computed column with the generated text, from the `'text'` content block:

        >>> tbl.add_computed_column(
        ...     text=tbl.response.content.filter(lambda b: b.type == 'text')[0].text
        ... )
    """
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    if tools is not None:
        # Reformat `tools` into Anthropic format
        model_kwargs['tools'] = [
            {
                'name': tool['name'],
                'description': tool['description'],
                'input_schema': {
                    'type': 'object',
                    'properties': tool['parameters']['properties'],
                    'required': tool['required'],
                },
            }
            for tool in tools
        ]

    if tool_choice is not None:
        if tool_choice['auto']:
            model_kwargs['tool_choice'] = {'type': 'auto'}
        elif tool_choice['required']:
            model_kwargs['tool_choice'] = {'type': 'any'}
        else:
            assert tool_choice['tool'] is not None
            model_kwargs['tool_choice'] = {'type': 'tool', 'name': tool_choice['tool']}
        if not tool_choice['parallel_tool_calls']:
            model_kwargs['tool_choice']['disable_parallel_tool_use'] = True

    # make sure the pool info exists prior to making the request
    resource_pool_id = f'rate-limits:anthropic:{model}'
    rate_limits_info = env.Env.get().get_resource_pool_info(resource_pool_id, AnthropicRateLimitsInfo)
    assert isinstance(rate_limits_info, env.RateLimitsInfo)

    # TODO: timeouts should be set system-wide and be user-configurable
    from anthropic.types import MessageParam

    start_ts = datetime.datetime.now(tz=datetime.timezone.utc)

    result = await _anthropic_client().messages.with_raw_response.create(
        messages=cast(Iterable[MessageParam], messages), model=model, max_tokens=max_tokens, **model_kwargs
    )

    requests_info, input_tokens_info, output_tokens_info = _get_header_info(result.headers)
    # retry_after_str = result.headers.get('retry-after')
    # if retry_after_str is not None:
    #     _logger.debug(f'retry-after: {retry_after_str}')
    is_retry = _runtime_ctx is not None and _runtime_ctx.is_retry
    rate_limits_info.record(
        request_ts=start_ts,
        requests=requests_info,
        input_tokens=input_tokens_info,
        output_tokens=output_tokens_info,
        reset_exc=is_retry,
    )

    result_dict = json.loads(await result.text())
    telemetry_schemas.record_token_usage(
        f'{__name__}.messages', model, result_dict.get('usage'), 'input_tokens', 'output_tokens'
    )
    return result_dict


@messages.resource_pool
def _(model: str) -> str:
    return f'rate-limits:anthropic:{model}'


@messages.resource_estimator
def _(messages: list[dict[str, str]], max_tokens: int) -> dict[str, int]:
    input_len = 0
    for message in messages:
        try:
            if 'role' in message:
                input_len += len(message['role'])
            if 'content' in message:
                input_len += len(message['content'])
        except Exception:
            pass  # best effort: skip what can't be read
    return {'requests': 1, 'input_tokens': int(input_len / 4), 'output_tokens': max_tokens}


def invoke_tools(tools: Tools, response: exprs.Expr) -> exprs.InlineDict:
    """Converts an Anthropic response dict to Pixeltable tool invocation format and calls `tools._invoke()`."""
    return tools._invoke(_anthropic_response_to_pxt_tool_calls(response))


@pxt.udf
def _anthropic_response_to_pxt_tool_calls(response: dict) -> dict | None:
    anthropic_tool_calls = [r for r in response['content'] if r['type'] == 'tool_use']
    if len(anthropic_tool_calls) == 0:
        return None
    pxt_tool_calls: dict[str, list[dict[str, Any]]] = {}
    for tool_call in anthropic_tool_calls:
        tool_name = tool_call['name']
        if tool_name not in pxt_tool_calls:
            pxt_tool_calls[tool_name] = []
        pxt_tool_calls[tool_name].append({'args': tool_call['input']})
    return pxt_tool_calls


__all__ = ['invoke_tools', 'messages']


def __dir__() -> list[str]:
    return __all__
