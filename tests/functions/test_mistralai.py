from types import SimpleNamespace
from typing import Any

import pytest

import pixeltable as pxt
import pixeltable.type_system as ts
from pixeltable.runtime import get_runtime, reset_runtime

from ..utils import rerun_on_network_error, skip_test_if_no_client, skip_test_if_not_installed, validate_update_status

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


class TestMistralClient:
    def test_client_closed_on_reset(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        skip_test_if_not_installed('mistralai')
        monkeypatch.setenv('MISTRAL_API_KEY', 'test-key')
        config = get_runtime().get_client('mistral').sdk_configuration
        http_clients = [config.client, config.async_client]
        reset_runtime()
        assert all(c.is_closed for c in http_clients)

    def test_embeddings_uses_async_client(self, uses_db: None, monkeypatch: pytest.MonkeyPatch) -> None:
        # `embeddings` is an async UDF; it must not call the blocking `create()` on the event loop
        skip_test_if_not_installed('mistralai')
        monkeypatch.setenv('MISTRAL_API_KEY', 'test-key')
        from pixeltable.functions.mistralai import embeddings

        client = get_runtime().get_client('mistral')

        def sync_create(**kwargs: Any) -> Any:
            raise AssertionError('sync embeddings.create() called from async UDF')

        async def async_create(*, inputs: list[str], model: str) -> Any:  # noqa: RUF029
            return SimpleNamespace(data=[SimpleNamespace(embedding=[float(len(s))] * 4) for s in inputs])

        monkeypatch.setattr(client.embeddings, 'create', sync_create)
        monkeypatch.setattr(client.embeddings, 'create_async', async_create)

        t = pxt.create_table('test_tbl', {'input': pxt.String})
        t.add_computed_column(embed=embeddings(t.input, model='mistral-embed'))
        validate_update_status(t.insert([{'input': 'a'}, {'input': 'abc'}]), 2)
        results = t.order_by(t.input).collect()
        assert results['embed'][0].tolist() == [1.0] * 4
        assert results['embed'][1].tolist() == [3.0] * 4


@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestMistral:
    def test_chat_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('mistralai')
        skip_test_if_no_client('mistral')
        from pixeltable.functions.mistralai import chat_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        msgs = [{'role': 'user', 'content': t.input}]
        t.add_computed_column(output=chat_completions(messages=msgs, model='mistral-small-latest'))
        t.add_computed_column(
            output2=chat_completions(
                messages=msgs,
                model='mistral-small-latest',
                model_kwargs={
                    'temperature': 0.8,
                    'top_p': 0.95,
                    'max_tokens': 300,
                    'stop': ['\n'],
                    'random_seed': 4171780,
                    'response_format': {'type': 'text'},
                    'safe_prompt': True,
                },
            )
        )
        validate_update_status(t.insert(input='What three species of fish have the highest mercury content?'), 1)
        results = t.collect()
        assert len(results['output'][0]['choices'][0]['message']['content']) > 0
        assert len(results['output2'][0]['choices'][0]['message']['content']) > 0

    def test_fim_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('mistralai')
        skip_test_if_no_client('mistral')
        from pixeltable.functions.mistralai import fim_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None, 'suffix': pxt.String | None})
        t.add_computed_column(output=fim_completions(prompt=t.input, model='codestral-latest'))
        t.add_computed_column(
            output2=fim_completions(
                prompt=t.input,
                model='codestral-latest',
                model_kwargs={
                    'temperature': 0.8,
                    'top_p': 0.95,
                    'max_tokens': 300,
                    'stop': ['def'],
                    'random_seed': 4171780,
                    'suffix': t.suffix,
                },
            )
        )
        status = t.insert(
            [
                {'input': 'def fibonacci(n: int):'},
                {
                    'input': 'def fibonacci(n: int):',
                    'suffix': 'n = int(input("Enter a number: "))\nprint(fibonacci(n))',
                },
            ]
        )
        validate_update_status(status, 2)
        results = t.collect()
        for out_col in ['output', 'output2']:
            for i in range(2):
                assert len(results[out_col][i]['choices'][0]['message']['content']) > 0

    def test_embeddings(self, uses_db: None) -> None:
        skip_test_if_not_installed('mistralai')
        skip_test_if_no_client('mistral')
        from pixeltable.functions.mistralai import embeddings

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        t.add_computed_column(embed=embeddings(t.input, model='mistral-embed'))
        validate_update_status(t.insert(input='A chunk of text that will be embedded.'), 1)
        assert isinstance(t.embed.col_type, ts.ArrayType)
        assert t.embed.col_type.shape == (1024,)
        assert len(t.collect()['embed'][0]) == 1024
