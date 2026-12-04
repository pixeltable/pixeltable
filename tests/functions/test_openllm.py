import json

import httpx
import numpy as np
import pytest

import pixeltable as pxt
from pixeltable.runtime import get_runtime
from tests.functions.tool_utils import run_tool_invocations_test

from ..conftest import SampleFileServer
from ..utils import (
    SAMPLE_IMAGE_FILE_PATH,
    rerun_on_network_error,
    skip_test_if_no_client,
    skip_test_if_not_installed,
    validate_update_status,
)

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


def skip_test_if_no_openllm() -> None:
    # The client needs no credentials, so check that the OpenLLM daemon is reachable
    skip_test_if_not_installed('openai')
    skip_test_if_no_client('openllm')

    try:
        httpx.get(f'{get_runtime().get_client("openllm").base_url}models', timeout=3)
    except httpx.TransportError:
        pytest.skip('OpenLLM daemon is not reachable.')


def test_embeddings(uses_db: None, monkeypatch: pytest.MonkeyPatch) -> None:
    skip_test_if_not_installed('openai')
    import httpx2
    import openai

    from pixeltable.functions import openllm

    requests: list[dict] = []
    vectors = {'red apple': [1.0, 0.0], 'blue sky': [0.0, 1.0]}

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == '/v1/embeddings'
        assert 'authorization' not in request.headers
        body = json.loads(request.content)
        requests.append(body)
        data = [{'index': i, 'embedding': vectors[text]} for i, text in reversed(list(enumerate(body['input'])))]
        return httpx2.Response(200, json={'data': data})

    client = openai.AsyncOpenAI(
        api_key='openllm-no-key',
        base_url='http://127.0.0.1:8787/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request)),
    )
    monkeypatch.setattr(openllm, '_openllm_client', lambda: client)
    t = pxt.create_table('test_embeddings', {'text': pxt.String | None})
    embedding = openllm.embeddings.using(model='test-embedding-model', dimensions=2)
    t.add_computed_column(vector=embedding(t.text))
    validate_update_status(t.insert([{'text': 'red apple'}, {'text': 'blue sky'}, {'text': None}]), 3)

    rows = {row['text']: row['vector'] for row in t.collect()}
    assert rows[None] is None
    for text, vector in vectors.items():
        np.testing.assert_array_equal(rows[text], np.array(vector, dtype=np.float64))
    assert len(requests) == 1
    assert set(requests[0]['input']) == set(vectors)
    assert requests[0]['model'] == 'test-embedding-model'
    assert requests[0]['dimensions'] == 2
    assert requests[0]['encoding_format'] == 'float'

    t.add_embedding_index('text', embedding=embedding)
    similarity = t.text.similarity(string='red apple')
    assert t.where(similarity > 0).order_by(similarity, asc=False).limit(1).collect()[0]['text'] == 'red apple'


@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestOpenLLM:
    def test_chat_completions(self, uses_db: None) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import chat_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        msgs = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': t.input}]
        t.add_computed_column(chat_output=chat_completions(messages=msgs, model='plus'))
        t.add_computed_column(
            chat_output_2=chat_completions(
                messages=msgs, model='plus', model_kwargs={'max_tokens': 300, 'temperature': 0.7}
            )
        )

        validate_update_status(t.insert(input='What is the capital of France?'), 1)
        result = t.collect()
        assert 'paris' in result['chat_output'][0]['choices'][0]['message']['content'].lower()
        assert 'paris' in result['chat_output_2'][0]['choices'][0]['message']['content'].lower()

    def test_vision(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import chat_completions

        t = pxt.create_table('test_tbl', {'image': pxt.Image | None})
        msgs = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': "What's in this image?"},
                    {'type': 'image_url', 'image_url': t.image},
                ],
            }
        ]
        t.add_computed_column(response=chat_completions(msgs, model='plus'))

        validate_update_status(t.insert(image=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), 1)
        result = t.collect()
        assert 'broccoli' in result['response'][0]['choices'][0]['message']['content'].lower()

    def test_tool_invocations(self, uses_db: None) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import invoke_tools, chat_completions

        def make_table(tools: pxt.func.Tools, tool_choice: pxt.func.ToolChoice) -> pxt.Table:
            t = pxt.create_table('test_tbl', {'prompt': pxt.String | None}, if_exists='replace')
            t.add_computed_column(
                response=chat_completions(
                    messages=[{'role': 'user', 'content': t.prompt}], model='plus', tools=tools, tool_choice=tool_choice
                )
            )
            t.add_computed_column(tool_calls=invoke_tools(tools, t.response))
            return t

        run_tool_invocations_test(make_table, test_tool_choice=True)

    def test_responses(self, uses_db: None) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import responses

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        msgs = [{'role': 'user', 'content': t.input}]
        t.add_computed_column(resp_output=responses(msgs, model='plus'))
        t.add_computed_column(
            resp_output_2=responses(
                msgs,
                model='plus',
                model_kwargs={'instructions': 'You are a helpful assistant.', 'max_output_tokens': 300},
            )
        )

        validate_update_status(t.insert(input='What is the capital of France?'), 1)
        result = t.collect()
        assert 'paris' in result['resp_output'][0]['output'][0]['content'][0]['text'].lower()
        assert 'paris' in result['resp_output_2'][0]['output'][0]['content'][0]['text'].lower()

    def test_responses_vision(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import responses

        t = pxt.create_table('test_tbl', {'image': pxt.Image | None})
        msgs = [
            {
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': "What's in this image?"},
                    {'type': 'input_image', 'image_url': t.image},
                ],
            }
        ]
        t.add_computed_column(response=responses(msgs, model='plus'))

        validate_update_status(t.insert(image=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), 1)
        result = t.collect()
        assert 'broccoli' in result['response'][0]['output'][0]['content'][0]['text'].lower()

    def test_responses_tool_invocations(self, uses_db: None) -> None:
        skip_test_if_no_openllm()
        from pixeltable.functions.openllm import invoke_tools, responses

        def make_table(tools: pxt.func.Tools, tool_choice: pxt.func.ToolChoice) -> pxt.Table:
            t = pxt.create_table('test_tbl', {'prompt': pxt.String | None}, if_exists='replace')
            t.add_computed_column(
                response=responses(
                    input=[{'role': 'user', 'content': t.prompt}], model='plus', tools=tools, tool_choice=tool_choice
                )
            )
            t.add_computed_column(tool_calls=invoke_tools(tools, t.response))
            return t

        run_tool_invocations_test(make_table, test_tool_choice=True)
