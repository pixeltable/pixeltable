"""
Pixeltable UDFs
that wrap various endpoints from the OpenAI API. In order to use them, you must
first `pip install openai` and configure your OpenAI credentials, as described in
the [Working with OpenAI](https://docs.pixeltable.com/howto/providers/working-with-openai) tutorial.
"""

import base64
import copy
import datetime
import io
import json
import logging
import math
import pathlib
import re
from typing import TYPE_CHECKING, Any, Literal, NotRequired, Required, Type, TypedDict, TypeVar, cast

import numpy as np
import PIL
from deprecated import deprecated

import pixeltable as pxt
from pixeltable import env, exceptions as excs, exprs, telemetry_schemas, type_system as ts
from pixeltable.config import Config
from pixeltable.func import Batch, Tools
from pixeltable.runtime import get_runtime
from pixeltable.utils.http import parse_duration_str
from pixeltable.utils.image import save as save_image, to_base64
from pixeltable.utils.local_store import TempStore
from pixeltable.utils.system import set_file_descriptor_limit

if TYPE_CHECKING:
    import httpx2
    import openai

_logger = logging.getLogger(__name__)


@env.register_client('openai', credential_param='api_key')
def _(api_key: str, base_url: str | None = None, api_version: str | None = None) -> 'openai.AsyncOpenAI':
    env.Env.get().require_package('openai', [3])

    import httpx2
    import openai

    max_connections = Config.get().get_int_value('openai.max_connections') or 2000
    max_keepalive_connections = Config.get().get_int_value('openai.max_keepalive_connections') or None
    read_timeout = Config.get().get_float_value('openai.read_timeout') or 120.0
    write_timeout = Config.get().get_float_value('openai.write_timeout') or 5.0
    set_file_descriptor_limit(max_connections * 2)
    default_query = None if api_version is None else {'api-version': api_version}

    # TODO(PXT-1013): once there's enough confidence in this HTTP client configuration, we should apply it to other
    # clients.
    # Pixeltable scheduler's retry logic takes into account the rate limit-related response headers, so in theory we can
    # benefit from disabling retries in the OpenAI client (max_retries=0). However to do that, we need to get smarter
    # about idempotency keys and possibly more.
    http_limits = httpx2.Limits(max_keepalive_connections=max_keepalive_connections, max_connections=max_connections)
    # Connect and pool timeouts should be unset because requests can spend an unbounded time waiting in the queue.
    # Note: the clock starts ticking for the connect timeout when the request enters the queue, not when it is put on
    # the wire.
    http_timeouts = httpx2.Timeout(connect=None, read=read_timeout, write=write_timeout, pool=None)
    _logger.debug(f'Initializing AsyncOpenAI client with httpx limits: {http_limits} and timeouts: {http_timeouts}')
    return openai.AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        default_query=default_query,
        http_client=httpx2.AsyncClient(
            limits=http_limits,
            # HTTP1 tends to perform better on this kind of workloads
            http2=False,
            http1=True,
            timeout=http_timeouts,
        ),
    )


def _openai_client() -> 'openai.AsyncOpenAI':
    return get_runtime().get_client('openai')


# models that share rate limits; see https://platform.openai.com/settings/organization/limits for details
_shared_rate_limits = {
    'gpt-4-turbo': ['gpt-4-turbo', 'gpt-4-turbo-latest', 'gpt-4-turbo-2024-04-09', 'gpt-4-1106-preview'],
    'gpt-4o': [
        'gpt-4o',
        'gpt-4o-latest',
        'gpt-4o-2024-05-13',
        'gpt-4o-2024-08-06',
        'gpt-4o-2024-11-20',
        'gpt-4o-audio-preview',
        'gpt-4o-audio-preview-2024-10-01',
        'gpt-4o-audio-preview-2024-12-17',
    ],
    'gpt-4o-mini': [
        'gpt-4o-mini',
        'gpt-4o-mini-latest',
        'gpt-4o-mini-2024-07-18',
        'gpt-4o-mini-audio-preview',
        'gpt-4o-mini-audio-preview-2024-12-17',
    ],
    'gpt-4o-mini-realtime-preview': [
        'gpt-4o-mini-realtime-preview',
        'gpt-4o-mini-realtime-preview-latest',
        'gpt-4o-mini-realtime-preview-2024-12-17',
    ],
}


def _rate_limits_pool(model: str) -> str:
    for model_family, models in _shared_rate_limits.items():
        if model in models:
            return f'rate-limits:openai:{model_family}'
    return f'rate-limits:openai:{model}'


def _get_header_info(
    headers: 'httpx2.Headers',
) -> tuple[tuple[int, int, datetime.datetime] | None, tuple[int, int, datetime.datetime] | None]:
    """Parses rate limit related headers"""
    # Requests and project-requests are two separate limits of requests per minute. project-requests headers will be
    # present if an RPM limit is configured on the project limit.
    requests_info = _get_resource_info(headers, 'requests')
    requests_fraction_remaining = _fract_remaining(requests_info)
    project_requests_info = _get_resource_info(headers, 'project-requests')
    project_requests_fraction_remaining = _fract_remaining(project_requests_info)

    # If both limit infos are present, pick the one with the least percentage remaining
    best_requests_info = requests_info or project_requests_info
    if (
        requests_fraction_remaining is not None
        and project_requests_fraction_remaining is not None
        and project_requests_fraction_remaining < requests_fraction_remaining
    ):
        best_requests_info = project_requests_info

    # Same story with tokens
    tokens_info = _get_resource_info(headers, 'tokens')
    tokens_fraction_remaining = _fract_remaining(tokens_info)
    project_tokens_info = _get_resource_info(headers, 'project-tokens')
    project_tokens_fraction_remaining = _fract_remaining(project_tokens_info)

    best_tokens_info = tokens_info or project_tokens_info
    if (
        tokens_fraction_remaining is not None
        and project_tokens_fraction_remaining is not None
        and project_tokens_fraction_remaining < tokens_fraction_remaining
    ):
        best_tokens_info = project_tokens_info

    if best_requests_info is None or best_tokens_info is None:
        _logger.debug(f'get_header_info(): incomplete rate limit info: {headers}')

    return best_requests_info, best_tokens_info


def _get_resource_info(headers: 'httpx2.Headers', resource: str) -> tuple[int, int, datetime.datetime] | None:
    remaining_str = headers.get(f'x-ratelimit-remaining-{resource}')
    if remaining_str is None:
        return None
    remaining = int(remaining_str)
    limit_str = headers.get(f'x-ratelimit-limit-{resource}')
    limit = int(limit_str) if limit_str is not None else None
    reset_str = headers.get(f'x-ratelimit-reset-{resource}')
    reset_in_seconds = parse_duration_str(reset_str) or 5.0  # Default to 5 seconds
    reset_ts = datetime.datetime.now(tz=datetime.timezone.utc) + datetime.timedelta(seconds=reset_in_seconds)
    return (limit, remaining, reset_ts)


def _fract_remaining(resource_info: tuple[int, int, datetime.datetime] | None) -> float | None:
    if resource_info is None:
        return None
    limit, remaining, _ = resource_info
    if limit is None or remaining is None:
        return None
    return remaining / limit


class OpenAIRateLimitsInfo(env.RateLimitsInfo):
    retryable_errors: tuple[Type[Exception], ...]

    def __init__(self) -> None:
        super().__init__()
        import openai

        self.retryable_errors = (
            # ConnectionError: we occasionally see this error when the AsyncConnectionPool is trying to close
            # expired connections
            # (AsyncConnectionPool._close_expired_connections() fails with ConnectionError when executing
            # 'await connection.aclose()', which is very likely a bug in AsyncConnectionPool)
            openai.APIConnectionError,
            # the following errors are retryable according to OpenAI's API documentation
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.UnprocessableEntityError,
            openai.InternalServerError,
        )

    def record_exc(self, request_ts: datetime.datetime, exc: Exception) -> None:
        import openai

        _ = isinstance(exc, openai.APIError)
        if not isinstance(exc, openai.APIError) or not hasattr(exc, 'response') or not hasattr(exc.response, 'headers'):
            return

        with self._lock:
            requests_info, tokens_info = _get_header_info(exc.response.headers)
            _logger.debug(
                f'record_exc(): request_ts: {request_ts}, requests_info={requests_info} tokens_info={tokens_info}'
            )
            self.record(request_ts=request_ts, requests=requests_info, tokens=tokens_info)
            self.has_exc = True

    def _retry_delay_from_exception(self, exc: Exception) -> float | None:
        try:
            retry_after_str = exc.response.headers.get('retry-after')  # type: ignore
        except AttributeError:
            return None
        if retry_after_str is not None and re.fullmatch(r'\d{1,4}', retry_after_str):
            return float(retry_after_str)
        return None

    def get_retry_delay(self, exc: Exception, attempt: int) -> float | None:
        import openai

        if not isinstance(exc, self.retryable_errors):
            return None
        assert isinstance(exc, openai.APIError)
        return self._retry_delay_from_exception(exc) or super().get_retry_delay(exc, attempt)


#####################################
# Audio Endpoints


@pxt.udf(is_deterministic=False)
async def speech(input: str, *, model: str, voice: str, model_kwargs: dict[str, Any] | None = None) -> pxt.Audio:
    """
    Generates audio from the input text.

    Equivalent to the OpenAI `audio/speech` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/text-to-speech>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        input: The text to synthesize into speech.
        model: The model to use for speech synthesis.
        voice: The voice profile to use for speech synthesis. Supported options include:
            `alloy`, `echo`, `fable`, `onyx`, `nova`, and `shimmer`.
        model_kwargs: Additional keyword args for the OpenAI `audio/speech` API. For details on the available
            parameters, see: <https://platform.openai.com/docs/api-reference/audio/createSpeech>

    Returns:
        An audio file containing the synthesized speech.

    Examples:
        Add a computed column that applies the model `tts-1` to an existing Pixeltable column `tbl.text`
        of the table `tbl`:

        >>> tbl.add_computed_column(
        ...     audio=speech(tbl.text, model='tts-1', voice='nova')
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    content = await _openai_client().audio.speech.create(input=input, model=model, voice=voice, **model_kwargs)
    ext = model_kwargs.get('response_format', 'mp3')
    output_filename = str(TempStore.create_path(extension=f'.{ext}'))
    content.write_to_file(output_filename)
    return output_filename


# Mirror of the audio transcription / translation response shapes. Field names match
# openai.types.audio.transcription / translation (and their verbose variants). The output dict only
# contains the fields that actually apply to the response_format used, hence total=False; we don't
# pad-with-None to a fixed shape. Nullability inside each field matches the SDK Pydantic model.
# usage is a discriminated union in the SDK (tokens vs duration); kept as dict to avoid committing
# to one variant.


class TranscriptionWord(TypedDict):
    word: str
    start: float
    end: float


class TranscriptionSegment(TypedDict):
    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: list[int]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float


class Logprob(TypedDict):
    token: str | None
    bytes: list[float] | None
    logprob: float | None


class TranscriptionLanguage(TypedDict):
    code: str


class TranscriptionResponse(TypedDict, total=False):
    # Present for response_format='text' / 'srt' / 'vtt' / 'json' / 'verbose_json'. Each path
    # populates a different subset; no field is present across all paths.
    text: str
    srt: str
    vtt: str
    # Transcription (response_format='json')
    languages: list[TranscriptionLanguage] | None
    logprobs: list[Logprob] | None
    # TranscriptionVerbose (response_format='verbose_json')
    duration: float
    language: str
    segments: list[TranscriptionSegment] | None
    words: list[TranscriptionWord] | None
    # Transcription and TranscriptionVerbose
    usage: dict | None


class TranslationResponse(TypedDict, total=False):
    text: str
    srt: str
    vtt: str
    # TranslationVerbose
    duration: float
    language: str
    segments: list[TranscriptionSegment] | None


_AudioResponseT = TypeVar('_AudioResponseT', TranscriptionResponse, TranslationResponse)


def _create_audio_response(cls: type[_AudioResponseT], result: Any, response_format: str) -> _AudioResponseT:
    """Build a response dict conforming to cls from either a pydantic model or a raw-string SDK result."""
    out: dict[str, Any]
    if isinstance(result, str):
        if response_format == 'text':
            out = {'text': result}
        elif response_format == 'srt':
            out = {'srt': result}
        elif response_format == 'vtt':
            out = {'vtt': result}
        else:
            raise excs.ExternalServiceError(
                excs.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE,
                f'Unexpected string response from audio API (response_format={response_format!r})',
                provider='openai',
            )
    else:
        out = result.model_dump(mode='json')
    return cast(_AudioResponseT, out)


@pxt.udf
async def transcriptions(
    audio: pxt.Audio, *, model: str, model_kwargs: dict[str, Any] | None = None
) -> TranscriptionResponse:
    """
    Transcribes audio into the input language.

    Equivalent to the OpenAI `audio/transcriptions` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/speech-to-text>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        audio: The audio to transcribe.
        model: The model to use for speech transcription.
        model_kwargs: Additional keyword args for the OpenAI `audio/transcriptions` API. For details on the available
            parameters, see: <https://platform.openai.com/docs/api-reference/audio/createTranscription>

    Returns:
        A dictionary containing the transcription and other metadata.

    Examples:
        Add a computed column that applies the model `whisper-1` to an existing Pixeltable column `tbl.audio`
        of the table `tbl`. The optional `language` setting is passed to the API via `model_kwargs`:

        >>> tbl.add_computed_column(
        ...     transcription=transcriptions(
        ...         tbl.audio, model='whisper-1', model_kwargs={'language': 'en'}
        ...     )
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    file = pathlib.Path(audio)
    transcription = await _openai_client().audio.transcriptions.create(file=file, model=model, **model_kwargs)
    rf = model_kwargs.get('response_format', 'json')
    return _create_audio_response(TranscriptionResponse, transcription, rf)


@pxt.udf
async def translations(
    audio: pxt.Audio, *, model: str, model_kwargs: dict[str, Any] | None = None
) -> TranslationResponse:
    """
    Translates audio into English.

    Equivalent to the OpenAI `audio/translations` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/speech-to-text>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        audio: The audio to translate.
        model: The model to use for speech transcription and translation.
        model_kwargs: Additional keyword args for the OpenAI `audio/translations` API. For details on the available
            parameters, see: <https://platform.openai.com/docs/api-reference/audio/createTranslation>

    Returns:
        A dictionary containing the translation and other metadata.

    Examples:
        Add a computed column that applies the model `whisper-1` to an existing Pixeltable column `tbl.audio`
        of the table `tbl`:

        >>> tbl.add_computed_column(
        ...     translation=translations(tbl.audio, model='whisper-1')
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    file = pathlib.Path(audio)
    translation = await _openai_client().audio.translations.create(file=file, model=model, **model_kwargs)
    rf = model_kwargs.get('response_format', 'json')
    return _create_audio_response(TranslationResponse, translation, rf)


#####################################
# Chat/Responses Endpoints


def _default_max_tokens(model: str) -> int:
    if (
        _is_model_family(model, 'gpt-4o-realtime')
        or _is_model_family(model, 'gpt-4o-mini-realtime')
        or _is_model_family(model, 'gpt-4-turbo')
        or _is_model_family(model, 'gpt-3.5-turbo')
    ):
        return 4096
    if _is_model_family(model, 'gpt-4'):
        return 8192  # All other gpt-4 models (will not match on gpt-4o models)
    if _is_model_family(model, 'gpt-4o') or _is_model_family(model, 'gpt-4.5-preview'):
        return 16384  # All other gpt-4o / gpt-4.5 models
    if _is_model_family(model, 'o3'):
        return 100000  # All o3 models
    return 100000  # global default


def _is_model_family(model: str, family: str) -> bool:
    # `model.startswith(family)` would be a simpler match, but increases the risk of false positives.
    # We use a slightly more complicated criterion to make things a little less error prone.
    return model == family or model.startswith(f'{family}-')


def _token_count_for_image(image: PIL.Image.Image) -> int:
    # calculate image tokens based on
    # https://platform.openai.com/docs/guides/vision/calculating-costs#calculating-costs
    # assuming detail='high' (which appears to be the default, according to community forum posts)

    # number of 512x512 crops; ceil(): partial crops still count as full crops
    crops_width = math.ceil(image.width / 512)
    crops_height = math.ceil(image.height / 512)
    total_crops = crops_width * crops_height

    base_tokens = 85  # base cost for the initial 512x512 overview
    crop_tokens = 170  # cost per additional 512x512 crop
    img_tokens = base_tokens + (crop_tokens * total_crops)

    return int(
        img_tokens + 4  # for <im_start>{role/name}\n{content}<im_end>\n
    )


def _image_data_url(img: PIL.Image.Image) -> str:
    return f'data:image/png;base64,{to_base64(img, format="png")}'


def _encode_chat_images(messages: list) -> list:
    messages = copy.deepcopy(messages)
    for message in messages:
        content = message.get('content') if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get('type') != 'image_url':
                continue
            image_url = part.get('image_url')
            if isinstance(image_url, PIL.Image.Image):
                part['image_url'] = {'url': _image_data_url(image_url)}
            elif isinstance(image_url, dict) and isinstance(image_url.get('url'), PIL.Image.Image):
                image_url['url'] = _image_data_url(image_url['url'])
    return messages


def _messages_resource_estimate(
    messages: list, max_completion_tokens: int, text_type: str, image_type: str
) -> dict[str, int]:
    num_tokens = 0.0
    for message in messages:
        num_tokens += 4  # every message follows <im_start>{role/name}\n{content}<im_end>\n
        try:
            for key, value in message.items():
                if isinstance(value, str):
                    num_tokens += len(value) / 4
                elif isinstance(value, list):
                    for part in value:
                        if isinstance(part, dict):
                            if part.get('type') == text_type and isinstance(part.get('text'), str):
                                num_tokens += len(part['text']) / 4
                            elif part.get('type') == image_type:
                                image = part.get('image_url')
                                if isinstance(image, dict):
                                    image = image.get('url')
                                # an image URL counts 0 tokens: the image size is unknown without fetching it
                                if isinstance(image, PIL.Image.Image):
                                    num_tokens += _token_count_for_image(image)
                if key == 'name':  # if there's a name, the role is omitted
                    num_tokens -= 1  # role is always required and always 1 token
        except Exception:
            pass  # best effort: skip what can't be read

    num_tokens += 2  # every reply is primed with <im_start>assistant
    return {'requests': 1, 'tokens': int(num_tokens) + max_completion_tokens}


# Mirrors of the Pydantic models in openai.types.chat, for the response JSON of the chat/completions API. A field
# that the SDK declares Optional can be absent from the JSON.


class ChatCompletionTopLogprob(TypedDict):
    """One of the most likely tokens at a position, with its log probability."""

    token: str
    bytes: NotRequired[list[int] | None]
    """The UTF-8 bytes of the token."""
    logprob: float
    """The log probability; `-9999.0` for a token outside the 20 most likely tokens."""


class ChatCompletionTokenLogprob(TypedDict):
    """A generated token, with its log probability."""

    token: str
    bytes: NotRequired[list[int] | None]
    """The UTF-8 bytes of the token."""
    logprob: float
    """The log probability; `-9999.0` for a token outside the 20 most likely tokens."""
    top_logprobs: list[ChatCompletionTopLogprob]
    """The most likely tokens at this position."""


class ChatCompletionChoiceLogprobs(TypedDict):
    """The log probabilities of a choice's tokens."""

    content: NotRequired[list[ChatCompletionTokenLogprob] | None]
    """The tokens of the message content."""
    refusal: NotRequired[list[ChatCompletionTokenLogprob] | None]
    """The tokens of the refusal message."""


class ChatCompletionURLCitation(TypedDict):
    """A web page cited in the message."""

    end_index: int
    """The index of the citation's last character in the message content."""
    start_index: int
    """The index of the citation's first character in the message content."""
    title: str
    url: str


class ChatCompletionAnnotation(TypedDict):
    """A web search citation."""

    type: str
    """Always `'url_citation'`."""
    url_citation: ChatCompletionURLCitation


class ChatCompletionAudio(TypedDict):
    """The audio reply, if the request asks for audio output."""

    id: str
    data: str
    """The base64-encoded audio, in the requested format."""
    expires_at: int
    """The Unix time in seconds after which a multi-turn conversation can no longer refer to the audio."""
    transcript: str


class ChatCompletionFunctionCall(TypedDict):
    """A function call that the model generated."""

    arguments: str
    """The arguments as a JSON string; the model does not always generate valid JSON."""
    name: str


class ChatCompletionCustomToolCall(TypedDict):
    """A call of a custom tool that the model generated."""

    input: str
    name: str


class ChatCompletionToolCall(TypedDict, total=False):
    """A tool call that the model generated."""

    id: Required[str]
    type: Required[str]
    """`'function'`, with the `function` field, or `'custom'`, with the `custom` field."""
    function: ChatCompletionFunctionCall
    custom: ChatCompletionCustomToolCall


class ChatCompletionMessage(TypedDict):
    """The message that the model generated."""

    content: NotRequired[str | None]
    """The generated text."""
    refusal: NotRequired[str | None]
    """The model's refusal message."""
    role: str
    """Always `'assistant'`."""
    annotations: NotRequired[list[ChatCompletionAnnotation] | None]
    audio: NotRequired[ChatCompletionAudio | None]
    function_call: NotRequired[ChatCompletionFunctionCall | None]
    """Deprecated: `tool_calls` replaces it."""
    tool_calls: NotRequired[list[ChatCompletionToolCall] | None]


class ChatCompletionChoice(TypedDict):
    """A completion of the conversation."""

    finish_reason: str
    """`'stop'`, `'length'`, `'tool_calls'`, `'content_filter'` or `'function_call'`."""
    index: int
    logprobs: NotRequired[ChatCompletionChoiceLogprobs | None]
    message: ChatCompletionMessage


class CompletionTokensDetails(TypedDict):
    """The completion tokens by category."""

    accepted_prediction_tokens: NotRequired[int | None]
    """With Predicted Outputs, the predicted tokens that appear in the completion."""
    audio_tokens: NotRequired[int | None]
    reasoning_tokens: NotRequired[int | None]
    rejected_prediction_tokens: NotRequired[int | None]
    """With Predicted Outputs, the predicted tokens missing from the completion; they count as completion tokens."""
    text_tokens: NotRequired[int | None]


class PromptTokensDetails(TypedDict):
    """The prompt tokens by category."""

    audio_tokens: NotRequired[int | None]
    cache_write_tokens: NotRequired[int | None]
    """The prompt tokens written to the cache."""
    cached_tokens: NotRequired[int | None]
    """The prompt tokens read from the cache."""
    image_tokens: NotRequired[int | None]
    text_tokens: NotRequired[int | None]


class CompletionUsage(TypedDict):
    """The token counts of a chat completion."""

    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    completion_tokens_details: NotRequired[CompletionTokensDetails | None]
    prompt_tokens_details: NotRequired[PromptTokensDetails | None]


class ChatCompletion(TypedDict):
    """A response of the OpenAI chat completions API."""

    id: str
    choices: list[ChatCompletionChoice]
    """The completions; more than one if the request sets `n`."""
    created: int
    """The creation time, as a Unix timestamp in seconds."""
    model: str
    object: str
    """Always `'chat.completion'`."""
    metadata: NotRequired[dict[str, Any] | None]
    moderation: NotRequired[dict[str, Any] | None]
    """The moderation results, if the request asks for moderated completions."""
    service_tier: NotRequired[str | None]
    """The service tier that processed the request."""
    system_fingerprint: NotRequired[str | None]
    """The backend configuration; a change can affect the determinism of a request with a `seed`."""
    usage: NotRequired[CompletionUsage | None]


@pxt.udf(is_deterministic=False)
async def chat_completions(
    messages: list,
    *,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    _runtime_ctx: env.RuntimeCtx | None = None,
) -> ChatCompletion:
    """
    Creates a model response for the given chat conversation.

    Equivalent to the OpenAI `chat/completions` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/chat-completions>

    Request throttling:
    Uses the rate limit-related headers returned by the API to throttle requests adaptively, based on available
    request and token capacity. No configuration is necessary.

    __Requirements:__

    - `pip install openai`

    Args:
        messages: A list of messages to use for chat completion, as described in the OpenAI API documentation.
        model: The model to use for chat completion.
        model_kwargs: Additional keyword args for the OpenAI `chat/completions` API. For details on the available
            parameters, see: <https://platform.openai.com/docs/api-reference/chat/create>

    Returns:
        The OpenAI `ChatCompletion` object as a dictionary.

    Examples:
        Add a computed column that applies the model `gpt-4o-mini` to an existing Pixeltable column `tbl.prompt`
        of the table `tbl`:

        >>> messages = [
        ...     {'role': 'system', 'content': 'You are a helpful assistant.'},
        ...     {'role': 'user', 'content': tbl.prompt},
        ... ]
        ... tbl.add_computed_column(
        ...     response=chat_completions(messages, model='gpt-4o-mini')
        ... )

        Add a computed column with the generated text:

        >>> tbl.add_computed_column(text=tbl.response.choices[0].message.content)

        You can also include images in the messages list by passing image data directly in the input dictionary, in
        the `'image_url'` field of the message content, as in this example:

        >>> messages = [
        ...     {
        ...         'role': 'user',
        ...         'content': [
        ...             {'type': 'text', 'text': "What's in this image?"},
        ...             {'type': 'image_url', 'image_url': tbl.image},
        ...         ],
        ...     }
        ... ]
        ... tbl.add_computed_column(
        ...     response=chat_completions(messages, model='gpt-4o-mini')
        ... )

        The `'image_url'` field also accepts the API's `{'url': ...}` form. Its `'url'` can be an image or a URL
        string, such as `tbl.image.fileurl`; OpenAI fetches a URL itself, so it has to be publicly accessible.
    """
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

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

    messages = _encode_chat_images(messages)

    # make sure the pool info exists prior to making the request
    resource_pool = _rate_limits_pool(model)
    rate_limits_info = env.Env.get().get_resource_pool_info(resource_pool, OpenAIRateLimitsInfo)

    request_ts = datetime.datetime.now(tz=datetime.timezone.utc)
    result = await _openai_client().chat.completions.with_raw_response.create(
        messages=messages, model=model, **model_kwargs
    )

    requests_info, tokens_info = _get_header_info(result.headers)
    is_retry = _runtime_ctx is not None and _runtime_ctx.is_retry
    rate_limits_info.record(request_ts=request_ts, requests=requests_info, tokens=tokens_info, reset_exc=is_retry)

    result_dict = json.loads(result.text)
    telemetry_schemas.record_token_usage(
        f'{__name__}.chat_completions', model, result_dict.get('usage'), 'prompt_tokens', 'completion_tokens'
    )
    return result_dict


@chat_completions.resource_estimator
def _(messages: list, model: str, model_kwargs: dict[str, Any] | None = None) -> dict[str, int]:
    if model_kwargs is None:
        model_kwargs = {}

    max_completion_tokens = model_kwargs.get('max_completion_tokens')
    max_tokens = model_kwargs.get('max_tokens')
    n = model_kwargs.get('n')

    return _messages_resource_estimate(
        messages,
        (n or 1) * (max_completion_tokens or max_tokens or _default_max_tokens(model)),
        text_type='text',
        image_type='image_url',
    )


# Mirrors of the Pydantic models in openai.types.responses, for the response JSON of the responses API. A field
# that the SDK declares Optional can be absent from the JSON. A field whose type depends on the item kind, a tool
# or a request option is Json.


class ResponseOutputContent(TypedDict, total=False):
    """A content part of an output item."""

    type: Required[str]
    """`'output_text'` or `'refusal'` in a `'message'` item; `'reasoning_text'` in a `'reasoning'` item."""
    text: str
    """The text of an `'output_text'` or `'reasoning_text'` part."""
    annotations: list[dict[str, Any]]
    """The annotations of an `'output_text'` part, such as citations."""
    logprobs: list[dict[str, Any]] | None
    """The token log probabilities of an `'output_text'` part."""
    refusal: str
    """The refusal message of a `'refusal'` part."""


class ResponseSummary(TypedDict):
    """A part of the reasoning summary in a `'reasoning'` item."""

    text: str
    type: str
    """Always `'summary_text'`."""


# An item of Response.output: its type decides which fields are present. A 'message' has role and content, a
# 'reasoning' item has summary and content, and a tool call has fields such as call_id, name and arguments. The
# functional syntax allows the key 'async'.
ResponseOutputItem = TypedDict(
    'ResponseOutputItem',
    {
        'type': Required[str],
        'id': str | None,
        'status': str | None,
        'role': str,
        'phase': str | None,
        'content': list[ResponseOutputContent] | None,
        'summary': list[ResponseSummary],
        'encrypted_content': str | None,
        'call_id': str | None,
        'name': str | None,
        'namespace': str | None,
        'arguments': pxt.Json,
        'async': bool | None,
        'caller': pxt.Json | None,
        'created_by': str | None,
        'input': str,
        'output': pxt.Json | None,
        'outputs': pxt.Json | None,
        'error': pxt.Json | None,
        'action': pxt.Json | None,
        'actions': pxt.Json | None,
        'pending_safety_checks': list[dict[str, Any]],
        'acknowledged_safety_checks': list[dict[str, Any]] | None,
        'queries': list[str],
        'results': list[dict[str, Any]] | None,
        'code': str | None,
        'container_id': str,
        'fingerprint': str,
        'result': str | None,
        'background': str | None,
        'output_format': str | None,
        'quality': str | None,
        'revised_prompt': str | None,
        'size': str | None,
        'svg_usage': dict[str, Any] | None,
        'execution': str | None,
        'environment': pxt.Json | None,
        'operation': pxt.Json,
        'max_output_length': int | None,
        'server_label': str,
        'approval_request_id': str | None,
        'approve': bool,
        'reason': str | None,
        'tools': list[dict[str, Any]],
        'deadline': str,
        'current_time': str,
        'file_id': str | None,
        'video_id': str | None,
        'compression': float | None,
        'start_seconds': float | None,
        'end_seconds': float | None,
        'frames': dict[str, Any] | None,
        'modalities': list[str] | None,
    },
    total=False,
)


class ResponseInputTokensDetails(TypedDict):
    """The input tokens by category."""

    cache_write_tokens: int
    """The input tokens written to the cache."""
    cache_write_tokens_details: NotRequired[dict[str, Any] | None]
    """The input tokens written to the cache, by time to live."""
    cached_tokens: int
    """The input tokens read from the cache."""


class ResponseOutputTokensDetails(TypedDict):
    """The output tokens by category."""

    reasoning_tokens: int


class ResponseUsage(TypedDict):
    """The token counts of a response."""

    input_tokens: int
    input_tokens_details: ResponseInputTokensDetails
    output_tokens: int
    output_tokens_details: ResponseOutputTokensDetails
    total_tokens: int


class Response(TypedDict):
    """A response of the OpenAI responses API. Most fields without a description repeat a request option."""

    id: str
    access_programs: NotRequired[dict[str, Any] | None]
    created_at: float
    """The creation time, as a Unix timestamp in seconds."""
    error: NotRequired[dict[str, Any] | None]
    """The error, if the model failed to generate a response."""
    incomplete_details: NotRequired[dict[str, Any] | None]
    """Why the response is incomplete."""
    instructions: NotRequired[pxt.Json | None]
    metadata: NotRequired[dict[str, Any] | None]
    model: str
    object: str
    """Always `'response'`."""
    output: list[ResponseOutputItem]
    """The output items, such as messages, reasoning and tool calls."""
    output_text: str
    """The text of the `'output_text'` parts of the `'message'` items, as the SDK's `Response.output_text`
    computes it."""
    parallel_tool_calls: bool
    temperature: NotRequired[float | None]
    tool_choice: pxt.Json
    tools: list[dict[str, Any]]
    top_p: NotRequired[float | None]
    background: NotRequired[bool | None]
    completed_at: NotRequired[float | None]
    """The completion time, as a Unix timestamp in seconds."""
    conversation: NotRequired[dict[str, Any] | None]
    max_output_tokens: NotRequired[int | None]
    max_tool_calls: NotRequired[int | None]
    moderation: NotRequired[dict[str, Any] | None]
    """The moderation results, if the request asks for moderated completions."""
    previous_response_id: NotRequired[str | None]
    prompt: NotRequired[dict[str, Any] | None]
    prompt_cache_diagnostics: NotRequired[dict[str, Any] | None]
    """The prompt cache diagnostics, if `prompt_cache_options` has a `comparison_response_id`."""
    prompt_cache_key: NotRequired[str | None]
    prompt_cache_options: NotRequired[dict[str, Any] | None]
    prompt_cache_retention: NotRequired[str | None]
    """Deprecated: `prompt_cache_options.ttl` replaces it."""
    reasoning: NotRequired[dict[str, Any] | None]
    safety_identifier: NotRequired[str | None]
    service_tier: NotRequired[str | None]
    status: NotRequired[str | None]
    """`'completed'`, `'failed'`, `'in_progress'`, `'cancelled'`, `'queued'` or `'incomplete'`."""
    text: NotRequired[dict[str, Any] | None]
    top_logprobs: NotRequired[int | None]
    truncation: NotRequired[str | None]
    usage: NotRequired[ResponseUsage | None]
    user: NotRequired[str | None]
    """Deprecated: `safety_identifier` and `prompt_cache_key` replace it."""
    image: NotRequired[dict[str, Any] | None]
    input_transformations: NotRequired[list[dict[str, Any]] | None]
    """The input items the API removed, such as reasoning items it could not reuse, each with the reason."""
    tool_usage: NotRequired[dict[str, Any] | None]
    """The usage of hosted tools, such as web search and image generation, apart from `usage`."""


def _serialize_input_images(input: list) -> list:
    """Returns a copy of `input` in which each PIL image of an `input_image` part is replaced by a PNG data URL."""
    input = copy.deepcopy(input)
    for item in input:
        if not isinstance(item, dict):
            continue
        for content in (item.get('content'), item.get('instructions'), item.get('output')):
            if not isinstance(content, list):
                continue
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get('type') == 'input_image'
                    and isinstance(part.get('image_url'), PIL.Image.Image)
                ):
                    part['image_url'] = _image_data_url(part['image_url'])
    return input


@pxt.udf(is_deterministic=False)
async def responses(
    input: list,
    *,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    _runtime_ctx: env.RuntimeCtx | None = None,
) -> Response:
    """
    Creates a model response for the given input.

    Equivalent to the OpenAI `responses` API endpoint.
    For additional details, see: <https://developers.openai.com/api/docs/guides/migrate-to-responses>

    Request throttling:
    Uses the rate limit-related headers returned by the API to throttle requests adaptively, based on available
    request and token capacity. No configuration is necessary.

    __Requirements:__

    - `pip install openai`

    Args:
        input: A list of input items for the model, as described in the OpenAI API documentation.
        model: The model to use for generating a response.
        model_kwargs: Additional keyword args for the OpenAI `responses` API. For details on the available
            parameters, see: <https://developers.openai.com/api/docs/api-reference/responses/create>
            Common options include `instructions`, `temperature`, `max_output_tokens`, `reasoning`, `text`
            (for structured outputs), `previous_response_id` (for multi-turn), and `store`.

    Returns:
        The OpenAI `Response` object as a dictionary. Its `output` list has every item, such as `'message'`,
        `'reasoning'` and tool calls.

    Examples:
        Add a computed column that applies the model `gpt-4o-mini` to an existing Pixeltable column `tbl.prompt`
        of the table `tbl`:

        >>> messages = [{'role': 'user', 'content': tbl.prompt}]
        ... tbl.add_computed_column(
        ...     response=responses(
        ...         messages,
        ...         model='gpt-4o-mini',
        ...         model_kwargs={'instructions': 'You are a helpful assistant.'},
        ...     )
        ... )

        Add a computed column with the generated text:

        >>> tbl.add_computed_column(text=tbl.response.output_text)

        You can also include images in the input list by passing image data directly, using the Responses API
        `input_image` content type:

        >>> messages = [
        ...     {
        ...         'role': 'user',
        ...         'content': [
        ...             {'type': 'input_text', 'text': "What's in this image?"},
        ...             {'type': 'input_image', 'image_url': tbl.image},
        ...         ],
        ...     }
        ... ]
        ... tbl.add_computed_column(response=responses(messages, model='gpt-4o-mini'))

        The `image_url` field also accepts a URL string, such as `tbl.image.fileurl`; OpenAI fetches it itself, so it
        has to be publicly accessible.
    """
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    # In Responses API, functions use internally-tagged polymorphism (flat structure)
    if tools is not None:
        model_kwargs['tools'] = [{'type': 'function', **tool} for tool in tools]

    if tool_choice is not None:
        if tool_choice['auto']:
            model_kwargs['tool_choice'] = 'auto'
        elif tool_choice['required']:
            model_kwargs['tool_choice'] = 'required'
        else:
            assert tool_choice['tool'] is not None
            model_kwargs['tool_choice'] = {'type': 'function', 'name': tool_choice['tool']}

    if tool_choice is not None and not tool_choice['parallel_tool_calls']:
        model_kwargs['parallel_tool_calls'] = False

    input = _serialize_input_images(input)

    resource_pool = _rate_limits_pool(model)
    rate_limits_info = env.Env.get().get_resource_pool_info(resource_pool, OpenAIRateLimitsInfo)

    request_ts = datetime.datetime.now(tz=datetime.timezone.utc)
    result = await _openai_client().responses.with_raw_response.create(input=input, model=model, **model_kwargs)

    requests_info, tokens_info = _get_header_info(result.headers)
    is_retry = _runtime_ctx is not None and _runtime_ctx.is_retry
    rate_limits_info.record(request_ts=request_ts, requests=requests_info, tokens=tokens_info, reset_exc=is_retry)

    result_dict = json.loads(result.text)
    # the SDK computes Response.output_text as a property; the JSON has no such field
    result_dict['output_text'] = result.parse().output_text
    telemetry_schemas.record_token_usage(
        f'{__name__}.responses', model, result_dict.get('usage'), 'input_tokens', 'output_tokens'
    )
    return result_dict


@responses.resource_estimator
def _(input: list, model: str, model_kwargs: dict[str, Any] | None = None) -> dict[str, int]:
    if model_kwargs is None:
        model_kwargs = {}

    max_output_tokens = model_kwargs.get('max_output_tokens', _default_max_tokens(model))

    return _messages_resource_estimate(input, max_output_tokens, text_type='input_text', image_type='input_image')


@pxt.udf(is_deterministic=False)
@deprecated(
    reason='vision() is deprecated as a separate API; use chat_completions() or responses() instead',
    version='0.5.18',
    category=excs.PixeltableDeprecationWarning,
)
async def vision(
    prompt: str,
    image: PIL.Image.Image,
    *,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    _runtime_ctx: env.RuntimeCtx | None = None,
) -> str:
    """
    Analyzes an image with the OpenAI vision capability. This is a convenience function that takes an image and
    prompt, and constructs a chat completion request that utilizes OpenAI vision.

    For additional details, see: <https://platform.openai.com/docs/guides/vision>

    Request throttling:
    Uses the rate limit-related headers returned by the API to throttle requests adaptively, based on available
    request and token capacity. No configuration is necessary.

    __Requirements:__

    - `pip install openai`

    Args:
        prompt: A prompt for the OpenAI vision request.
        image: The image to analyze.
        model: The model to use for OpenAI vision.

    Returns:
        A dictionary containing the response and associated metadata.

    Examples:
        Add a computed column that applies the model `gpt-4o-mini` to an existing Pixeltable column `tbl.image`
        of the table `tbl`:

        >>> tbl.add_computed_column(
        ...     response=vision(
        ...         "What's in this image?", tbl.image, model='gpt-4o-mini'
        ...     )
        ... )
    """
    # Since version 0.5.18, this function is deprecated in favor of using `chat_completions()`, which now handles
    # embedded images.
    messages = [
        {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': image}]}
    ]
    response = await chat_completions.py_fn(messages, model=model, model_kwargs=model_kwargs, _runtime_ctx=_runtime_ctx)
    return response['choices'][0]['message']['content']


@vision.resource_estimator
def _(prompt: str, image: PIL.Image.Image, model: str, model_kwargs: dict[str, Any] | None = None) -> dict[str, int]:
    if model_kwargs is None:
        model_kwargs = {}
    max_tokens = model_kwargs.get('max_tokens') or _default_max_tokens(model)
    # 4 tokens message overhead + prompt text + image tokens + 2 tokens reply priming
    num_tokens = 4 + len(prompt) / 4 + _token_count_for_image(image) + 2
    return {'requests': 1, 'tokens': int(num_tokens) + max_tokens}


#####################################
# Embeddings Endpoints

_embedding_dimensions_cache: dict[str, int] = {
    'text-embedding-ada-002': 1536,
    'text-embedding-3-small': 1536,
    'text-embedding-3-large': 3072,
}


@pxt.udf(batch_size=32)
async def embeddings(
    input: Batch[str],
    *,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    _runtime_ctx: env.RuntimeCtx | None = None,
) -> Batch[pxt.Array[(None,), pxt.Float]]:
    """
    Creates an embedding vector representing the input text.

    Equivalent to the OpenAI `embeddings` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/embeddings>

    Request throttling:
    Uses the rate limit-related headers returned by the API to throttle requests adaptively, based on available
    request and token capacity. No configuration is necessary.

    __Requirements:__

    - `pip install openai`

    Args:
        input: The text to embed.
        model: The model to use for the embedding.
        model_kwargs: Additional keyword args for the OpenAI `embeddings` API. For details on the available
            parameters, see: <https://platform.openai.com/docs/api-reference/embeddings>

    Returns:
        An array representing the application of the given embedding to `input`.

    Examples:
        Add a computed column that applies the model `text-embedding-3-small` to an existing
        Pixeltable column `tbl.text` of the table `tbl`:

        >>> tbl.add_computed_column(
        ...     embed=embeddings(tbl.text, model='text-embedding-3-small')
        ... )

        Add an embedding index to an existing column `text`, using the model `text-embedding-3-small`:

        >>> tbl.add_embedding_index(
        ...     embedding=embeddings.using(model='text-embedding-3-small')
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    _logger.debug(f'embeddings: batch_size={len(input)}')
    resource_pool = _rate_limits_pool(model)
    rate_limits_info = env.Env.get().get_resource_pool_info(resource_pool, OpenAIRateLimitsInfo)
    request_ts = datetime.datetime.now(tz=datetime.timezone.utc)
    result = await _openai_client().embeddings.with_raw_response.create(
        input=input, model=model, encoding_format='float', **model_kwargs
    )
    requests_info, tokens_info = _get_header_info(result.headers)
    is_retry = _runtime_ctx is not None and _runtime_ctx.is_retry
    rate_limits_info.record(request_ts=request_ts, requests=requests_info, tokens=tokens_info, reset_exc=is_retry)
    return [np.array(data['embedding'], dtype=np.float64) for data in json.loads(result.content)['data']]


@embeddings.conditional_return_type
def _(model: str, model_kwargs: dict[str, Any] | None = None) -> ts.ArrayType:
    dimensions: int | None = None
    if model_kwargs is not None:
        dimensions = model_kwargs.get('dimensions')
    if dimensions is None:
        if model not in _embedding_dimensions_cache:
            # TODO: find some other way to retrieve a sample
            return ts.ArrayType((None,), dtype=ts.FloatType(), nullable=False)
        dimensions = _embedding_dimensions_cache.get(model)
    return ts.ArrayType((dimensions,), dtype=ts.FloatType(), nullable=False)


@embeddings.resource_estimator
def _(input: list[str]) -> dict[str, int]:
    input_len = sum(len(s) for s in input)
    return {'requests': 1, 'tokens': int(input_len / 4)}


#####################################
# Images Endpoints

_GPT_IMAGE_MODEL_PREFIXES = ('gpt-image-',)


def _is_gpt_image_model(model: str) -> bool:
    return any(model.startswith(prefix) for prefix in _GPT_IMAGE_MODEL_PREFIXES)


def _pil_to_png_bytes(image: PIL.Image.Image) -> io.BytesIO:
    """Serialize a PIL image to a PNG BytesIO. The OpenAI images/edits and images/variations endpoints
    require images as PNG file objects."""
    buf = io.BytesIO()
    save_image(image, buf, format='PNG')
    buf.seek(0)
    cast(Any, buf).name = 'image.png'
    return buf


def _decode_image_response(result: dict) -> dict:
    """Decode base64 image data in an OpenAI images API response dict, replacing each entry with a PIL image."""
    data = result.get('data')
    if data is None or len(data) == 0:
        raise excs.ExternalServiceError(
            excs.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE, 'No image content in the response.', provider='openai'
        )
    for i in range(len(data)):
        b64_str = data[i].get('b64_json')
        if b64_str is None:
            raise excs.ExternalServiceError(
                excs.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE,
                'Image content is missing in the response.',
                provider='openai',
            )
        b64_bytes = base64.b64decode(b64_str)
        img = PIL.Image.open(io.BytesIO(b64_bytes))
        img.load()
        data[i] = img
    return result


# TypedDict mirrors of the pydantic models in `openai.types.images_response`, with the SDK's field names so that
# the schema matches the OpenAI docs. They are defined here because openai is an optional dependency that this
# module can't import at load time, and because `data` holds decoded PIL images, not the SDK's `Image` models.
#
# Each field is nullable exactly when the SDK's is, except `data`, which is never null: `_decode_image_response()`
# raises on a missing payload. Every output dict has all keys, except the `NotRequired` ones, which only newer SDK
# versions return.


class UsageInputTokensDetails(TypedDict):
    image_tokens: int
    text_tokens: int


class UsageOutputTokensDetails(TypedDict):
    image_tokens: int
    text_tokens: int


class Usage(TypedDict):
    input_tokens: int
    input_tokens_details: UsageInputTokensDetails
    output_tokens: int
    total_tokens: int
    output_tokens_details: UsageOutputTokensDetails | None


class SvgUsage(TypedDict):
    input_tokens: int
    model: str
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int


class ImagesResponse(TypedDict):
    created: int
    data: list[PIL.Image.Image]
    usage: Usage | None
    background: str | None
    output_format: str | None
    quality: str | None
    size: str | None
    safety_identifier: NotRequired[str | None]  # openai>=3.33
    svg_usage: NotRequired[SvgUsage | None]  # openai>=3.46
    model: NotRequired[str | None]  # openai>=3.68


@pxt.udf(is_deterministic=False)
async def image_generations(prompt: str, *, model: str, model_kwargs: dict[str, Any] | None = None) -> ImagesResponse:
    """
    Creates an image given a prompt.

    Equivalent to the OpenAI `images/generations` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/images>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        prompt: Prompt for the image.
        model: The model to use for the generations. See the OpenAI docs for supported models.
        model_kwargs: Additional keyword args for the OpenAI `images/generations` API. For details on the available
            parameters, see: <https://developers.openai.com/api/reference/resources/images/methods/generate>

    Returns:
        A dictionary containing the generated image data. Images will be deserialized into `PIL.Image.Image` objects,
        and the result dictionary will have the following form:
        ```json
        {
            "created": 1234567890,
            "data": [
                PIL.Image.Image(...),
                PIL.Image.Image(...),
                ...
            ],
            "usage": <optional usage data, depending on model>
        }
        ```

    Examples:
        Add a computed column that applies the model `gpt-image-1.5` to an existing
        Pixeltable column `tbl.text` of the table `tbl`:

        >>> tbl.add_computed_column(
        ...     gen_image=image_generations(tbl.text, model='gpt-image-1.5')
        ... )

        Generate an image using the `gpt-image-2` model:

        >>> tbl.add_computed_column(
        ...     gen_image=image_generations(tbl.text, model='gpt-image-2')
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    kwargs: dict[str, Any] = {'prompt': prompt, 'model': model, **model_kwargs}
    # GPT image models do not support the response_format parameter and always return b64_json.
    # DALL-E models default to returning URLs (which expire after 60 min), so we explicitly request b64_json.
    # https://developers.openai.com/api/reference/resources/images/methods/generate
    if not _is_gpt_image_model(model):
        kwargs.setdefault('response_format', 'b64_json')

    result_model = await _openai_client().images.generate(**kwargs)
    return cast(ImagesResponse, _decode_image_response(result_model.model_dump(mode='json')))


@pxt.udf(is_deterministic=False)
async def image_edits(
    image: PIL.Image.Image,
    *,
    prompt: str,
    model: str,
    mask: PIL.Image.Image | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> ImagesResponse:
    """
    Creates an edited or extended image given a source image and a prompt.

    Equivalent to the OpenAI `images/edits` API endpoint.
    For additional details, see: <https://developers.openai.com/api/docs/guides/image-generation#edit-images>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        image: The source image to edit.
        prompt: A text description of the desired edit.
        model: The model to use for image editing.
        mask: An optional mask image. See: <https://developers.openai.com/api/reference/resources/images/methods/edit>
        model_kwargs: Additional keyword args for the OpenAI `images/edits` API. For details on the available
            parameters, see: <https://developers.openai.com/api/reference/resources/images/methods/edit>

    Returns:
        A dictionary containing the edited image data. Images will be deserialized into `PIL.Image.Image` objects,
        and the result dictionary will have the following form:
        ```json
        {
            "created": 1234567890,
            "data": [
                PIL.Image.Image(...),
                ...
            ],
            "usage": <optional usage data, depending on model>
        }
        ```

    Examples:
        Edit an image with a text prompt:

        >>> tbl.add_computed_column(
        ...     edited=image_edits(
        ...         tbl.source_image,
        ...         prompt='Add a sunset background',
        ...         model='gpt-image-2',
        ...     )
        ... )

        Edit an image with a mask to specify the edit area:

        >>> tbl.add_computed_column(
        ...     edited=image_edits(
        ...         tbl.source_image,
        ...         mask=tbl.mask_image,
        ...         prompt='Replace with a beach scene',
        ...         model='gpt-image-2',
        ...     )
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    png_image_buffer = _pil_to_png_bytes(image)
    kwargs: dict[str, Any] = {'image': png_image_buffer, 'prompt': prompt, 'model': model, **model_kwargs}

    if mask is not None:
        kwargs['mask'] = _pil_to_png_bytes(mask)

    # GPT image models do not support the response_format parameter and always return b64_json.
    # DALL-E models default to returning URLs (which expire after 60 min), so we explicitly request b64_json.
    # https://developers.openai.com/api/reference/resources/images/methods/edit
    if not _is_gpt_image_model(model):
        kwargs.setdefault('response_format', 'b64_json')

    result_model = await _openai_client().images.edit(**kwargs)
    return cast(ImagesResponse, _decode_image_response(result_model.model_dump(mode='json')))


@pxt.udf(is_deterministic=False)
async def image_variations(
    image: PIL.Image.Image, *, model: str, model_kwargs: dict[str, Any] | None = None
) -> ImagesResponse:
    """
    Creates a variation of a given image.

    Equivalent to the OpenAI `images/variations` API endpoint.
    For additional details, see: <https://developers.openai.com/api/docs/guides/image-generation#image-variations>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        image: The source image to create a variation of.
        model: The model to use for creating variations.
        model_kwargs: Additional keyword args for the OpenAI `images/variations` API. For details on the available
            parameters, see: <https://developers.openai.com/api/reference/resources/images/methods/create_variation>

    Returns:
        A dictionary containing the variation image data. Images will be deserialized into `PIL.Image.Image` objects,
        and the result dictionary will have the following form:
        ```json
        {
            "created": 1234567890,
            "data": [
                PIL.Image.Image(...),
                ...
            ]
        }
        ```

    Examples:
        Generate a variation of an existing image:

        >>> tbl.add_computed_column(
        ...     variation=image_variations(tbl.source_image, model='gpt-image-1.5')
        ... )
    """
    if model_kwargs is None:
        model_kwargs = {}

    png_image_buffer = _pil_to_png_bytes(image)
    kwargs: dict[str, Any] = {'image': png_image_buffer, 'model': model, **model_kwargs}
    # GPT image models do not support the response_format parameter and always return b64_json.
    # DALL-E models default to returning URLs (which expire after 60 min), so we explicitly request b64_json.
    # https://developers.openai.com/api/reference/resources/images/methods/create_variation
    if not _is_gpt_image_model(model):
        kwargs.setdefault('response_format', 'b64_json')
    result_model = await _openai_client().images.create_variation(**kwargs)
    return cast(ImagesResponse, _decode_image_response(result_model.model_dump(mode='json')))


# TODO: We can resurrect this logic once we have proper typed Json support.

# @image_generations.conditional_return_type
# def _(model_kwargs: dict[str, Any] | None = None) -> ts.ImageType:
#     if model_kwargs is None or 'size' not in model_kwargs:
#         # default size is 1024x1024
#         return ts.ImageType(size=(1024, 1024))
#     size = model_kwargs['size']
#     x_pos = size.find('x')
#     if x_pos == -1:
#         return ts.ImageType()
#     try:
#         width, height = int(size[:x_pos]), int(size[x_pos + 1 :])
#     except ValueError:
#         return ts.ImageType()
#     return ts.ImageType(size=(width, height))


#####################################
# Moderations Endpoints


# TypedDict mirrors of openai.types.moderation and openai.types.moderation_create_response. Field names and
# nullability match the SDK. Defined locally rather than reused because openai is an optional dependency.


class Categories(TypedDict):
    harassment: bool
    harassment_threatening: bool
    hate: bool
    hate_threatening: bool
    illicit: bool | None
    illicit_violent: bool | None
    self_harm: bool
    self_harm_instructions: bool
    self_harm_intent: bool
    sexual: bool
    sexual_minors: bool
    violence: bool
    violence_graphic: bool


class CategoryScores(TypedDict):
    harassment: float
    harassment_threatening: float
    hate: float
    hate_threatening: float
    illicit: float
    illicit_violent: float
    self_harm: float
    self_harm_instructions: float
    self_harm_intent: float
    sexual: float
    sexual_minors: float
    violence: float
    violence_graphic: float


class CategoryAppliedInputTypes(TypedDict):
    harassment: list[str]
    harassment_threatening: list[str]
    hate: list[str]
    hate_threatening: list[str]
    illicit: list[str]
    illicit_violent: list[str]
    self_harm: list[str]
    self_harm_instructions: list[str]
    self_harm_intent: list[str]
    sexual: list[str]
    sexual_minors: list[str]
    violence: list[str]
    violence_graphic: list[str]


class Moderation(TypedDict):
    categories: Categories
    category_applied_input_types: CategoryAppliedInputTypes
    category_scores: CategoryScores
    flagged: bool


class ModerationCreateResponse(TypedDict):
    id: str
    model: str
    results: list[Moderation]


@pxt.udf(is_deterministic=False)
async def moderations(input: str, *, model: str = 'omni-moderation-latest') -> ModerationCreateResponse:
    """
    Classifies if text is potentially harmful.

    Equivalent to the OpenAI `moderations` API endpoint.
    For additional details, see: <https://platform.openai.com/docs/guides/moderation>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install openai`

    Args:
        input: Text to analyze with the moderations model.
        model: The model to use for moderations.

    For details on the other parameters, see: <https://platform.openai.com/docs/api-reference/moderations>

    Returns:
        Details of the moderations results.

    Examples:
        Add a computed column that applies the default moderation model to an existing Pixeltable column `tbl.input`
        of the table `tbl`:

        >>> tbl.add_computed_column(moderations=moderations(tbl.input))
    """
    result = await _openai_client().moderations.create(input=input, model=model)
    return cast(ModerationCreateResponse, result.model_dump(mode='json'))


#####################################
# Decisions Endpoints


class DecisionProbability(TypedDict):
    probability: float
    value: pxt.Json
    label: NotRequired[str]


class DecisionAnswer(TypedDict):
    type: Literal['predicate', 'choice', 'score', 'refusal']
    name: NotRequired[str | None]
    probability: NotRequired[float]
    choice: NotRequired[pxt.Json]
    score: NotRequired[float]
    confidence: NotRequired[float]
    probabilities: NotRequired[list[DecisionProbability]]


class DecisionInputTokensDetails(TypedDict):
    cache_write_tokens: int
    cached_tokens: int


class DecisionOutputTokensDetails(TypedDict):
    reasoning_tokens: int


class DecisionUsage(TypedDict):
    input_tokens: int
    input_tokens_details: DecisionInputTokensDetails
    output_tokens: int
    output_tokens_details: DecisionOutputTokensDetails
    total_tokens: int


class DecisionResponse(TypedDict):
    answers: list[DecisionAnswer]
    model: str
    usage: DecisionUsage


@pxt.udf(is_deterministic=False)
async def decisions(
    input: pxt.Json, *, questions: list, model: str, model_kwargs: dict[str, Any] | None = None
) -> DecisionResponse:
    """
    Answers predicate, choice, and score questions about a shared input.

    Equivalent to the OpenAI `decisions` API endpoint.
    For additional details, see: <https://developers.openai.com/api/docs/guides/decisions>

    Request throttling:
    Applies the rate limit set in the config (section `openai.rate_limits`; use the model id as the key). If no rate
    limit is configured, uses a default of 600 RPM.

    __Requirements:__

    - `pip install 'openai>=3.32'`

    Args:
        input: A text string, or a list of messages, function calls and outputs, or custom tool calls and outputs.
            Message `content` and tool `output` lists can contain `input_text`, `input_image`, and `input_json`
            parts. An `input_image` part's `image_url` can be an image column, a public HTTP(S) URL, or a base64
            data URL.
        questions: Between 1 and 400 questions, each with a `type` of `predicate`, `choice`, or `score`, an
            `instructions` string or list of `input_text`, `input_image`, and `input_json` parts, and an optional
            `name`. A `choice` question lists its `choices`, and a `score` question lists its `levels`.
        model: The model to use.
        model_kwargs: Additional keyword args for the OpenAI `decisions` API, such as `prompt_cache_key`,
            `prompt_cache_options`, and `safety_identifier`. For details on the available parameters, see:
            <https://developers.openai.com/api/reference/python/resources/decisions/methods/create>

    Returns:
        A dictionary with one answer per question, in question order, plus `model` and `usage`. A predicate answer
        has a `probability`. A choice answer has a `choice`, and a score answer has a `score`; both have a
        `confidence` and a list of `probabilities`. The model can decline a question; that answer has the `type`
        `refusal` and no value, and the other questions still receive answers.

    Examples:
        Add a computed column that asks whether the text in an existing Pixeltable column `tbl.review` of the
        table `tbl` is a complaint, then read the answer's probability:

        >>> questions = [
        ...     {
        ...         'type': 'predicate',
        ...         'name': 'complaint',
        ...         'instructions': 'Is the review a complaint?',
        ...     }
        ... ]
        >>> tbl.add_computed_column(
        ...     decision=decisions(
        ...         tbl.review, questions=questions, model='gpt-6-luna'
        ...     )
        ... )
        >>> tbl.select(
        ...     tbl.review, complaint=tbl.decision.answers[0].probability
        ... ).collect()

        Ask several questions in one request:

        >>> questions = [
        ...     {
        ...         'type': 'choice',
        ...         'name': 'topic',
        ...         'instructions': 'What is the review about?',
        ...         'choices': [
        ...             {'value': 'shipping'},
        ...             {'value': 'quality'},
        ...             {'value': 'price'},
        ...         ],
        ...     },
        ...     {
        ...         'type': 'score',
        ...         'name': 'sentiment',
        ...         'instructions': 'How positive is the review?',
        ...         'levels': [
        ...             {'label': 'negative'},
        ...             {'label': 'neutral'},
        ...             {'label': 'positive'},
        ...         ],
        ...     },
        ... ]
        >>> tbl.add_computed_column(
        ...     decision=decisions(
        ...         tbl.review, questions=questions, model='gpt-6-luna'
        ...     )
        ... )

        Ask a question about an image column `tbl.image`:

        >>> messages = [
        ...     {
        ...         'role': 'user',
        ...         'content': [
        ...             {'type': 'input_text', 'text': 'Product photo:'},
        ...             {'type': 'input_image', 'image_url': tbl.image},
        ...         ],
        ...     }
        ... ]
        >>> questions = [
        ...     {
        ...         'type': 'predicate',
        ...         'name': 'damaged',
        ...         'instructions': 'Is the product damaged?',
        ...     }
        ... ]
        >>> tbl.add_computed_column(
        ...     decision=decisions(messages, questions=questions, model='gpt-6-luna')
        ... )
    """
    env.Env.get().require_package('openai', [3, 32])

    if not isinstance(input, (str, list)):
        raise pxt.RequestError(
            pxt.ErrorCode.INVALID_ARGUMENT,
            f'`input` must be a string or a list of input items, got {type(input).__name__}',
        )
    if not isinstance(questions, list):
        raise pxt.RequestError(
            pxt.ErrorCode.INVALID_ARGUMENT, f'`questions` must be a list, got {type(questions).__name__}'
        )
    if len(questions) == 0:
        raise pxt.RequestError(pxt.ErrorCode.INVALID_ARGUMENT, '`questions` must contain at least one question')
    if isinstance(input, list):
        input = _serialize_input_images(input)
    questions = _serialize_input_images(questions)
    if model_kwargs is None:
        model_kwargs = {}

    result = await _openai_client().decisions.create(input=input, model=model, questions=questions, **model_kwargs)
    result_dict = result.model_dump(mode='json')
    telemetry_schemas.record_token_usage(
        f'{__name__}.decisions', model, result_dict.get('usage'), 'input_tokens', 'output_tokens'
    )
    return cast(DecisionResponse, result_dict)


@speech.resource_pool
@transcriptions.resource_pool
@translations.resource_pool
@image_generations.resource_pool
@image_edits.resource_pool
@image_variations.resource_pool
@moderations.resource_pool
@decisions.resource_pool
def _(model: str) -> str:
    return f'request-rate:openai:{model}'


@chat_completions.resource_pool
@vision.resource_pool
@embeddings.resource_pool
@responses.resource_pool
def _(model: str) -> str:
    return _rate_limits_pool(model)


def invoke_tools(tools: Tools, response: exprs.Expr) -> exprs.InlineDict:
    """Converts an OpenAI response dict to Pixeltable tool invocation format and calls `tools._invoke()`."""
    return tools._invoke(_openai_response_to_pxt_tool_calls(response))


@pxt.udf
def _openai_response_to_pxt_tool_calls(response: dict) -> dict | None:
    # Auto-detect: Responses API has 'output', Chat Completions has 'choices'
    assert 'output' in response or 'choices' in response, (
        "Unexpected OpenAI response format: missing 'output' or 'choices'"
    )
    if 'output' in response:
        return _responses_output_to_pxt_tool_calls(response)
    return _chat_completions_to_pxt_tool_calls(response)


def _chat_completions_to_pxt_tool_calls(response: dict) -> dict | None:
    if 'tool_calls' not in response['choices'][0]['message'] or response['choices'][0]['message']['tool_calls'] is None:
        return None
    openai_tool_calls = response['choices'][0]['message']['tool_calls']
    pxt_tool_calls: dict[str, list[dict[str, Any]]] = {}
    for tool_call in openai_tool_calls:
        tool_name = tool_call['function']['name']
        if tool_name not in pxt_tool_calls:
            pxt_tool_calls[tool_name] = []
        pxt_tool_calls[tool_name].append({'args': json.loads(tool_call['function']['arguments'])})
    return pxt_tool_calls


def _responses_output_to_pxt_tool_calls(response: dict) -> dict | None:
    output = response.get('output', [])
    function_calls = [item for item in output if item.get('type') == 'function_call']
    if not function_calls:
        return None
    pxt_tool_calls: dict[str, list[dict[str, Any]]] = {}
    for fc in function_calls:
        tool_name = fc['name']
        if tool_name not in pxt_tool_calls:
            pxt_tool_calls[tool_name] = []
        pxt_tool_calls[tool_name].append({'args': json.loads(fc['arguments'])})
    return pxt_tool_calls


__all__ = [
    'chat_completions',
    'decisions',
    'embeddings',
    'image_edits',
    'image_generations',
    'image_variations',
    'invoke_tools',
    'moderations',
    'responses',
    'speech',
    'transcriptions',
    'translations',
    'vision',
]


def __dir__() -> list[str]:
    return __all__
