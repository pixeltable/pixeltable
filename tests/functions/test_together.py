import asyncio
import io
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import PIL.Image
import pytest

import pixeltable as pxt

from ..utils import rerun_on_network_error, skip_test_if_no_client, skip_test_if_not_installed, validate_update_status

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


def test_image_download_leaves_event_loop_responsive(monkeypatch: pytest.MonkeyPatch) -> None:
    from pixeltable.functions import together

    url = 'https://example.com/generated.png'
    with io.BytesIO() as image_bytes:
        PIL.Image.new('RGB', (2, 3)).save(image_bytes, format='PNG')
        response = SimpleNamespace(content=image_bytes.getvalue(), raise_for_status=lambda: None)
    generate = AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(url=url)]))
    monkeypatch.setattr(
        together, '_together_client', lambda: SimpleNamespace(images=SimpleNamespace(generate=generate))
    )

    async def generate_image() -> PIL.Image.Image:
        loop = asyncio.get_running_loop()
        callback_ran = threading.Event()

        def download(download_url: str, *, timeout: float) -> SimpleNamespace:
            assert download_url == url
            assert timeout == 60.0
            loop.call_soon_threadsafe(callback_ran.set)
            assert callback_ran.wait(timeout=2), 'The event loop was blocked during the image download'
            return response

        monkeypatch.setattr(together.requests, 'get', download)
        return await together.image_generations.aexec('a prompt', model='a model')

    assert asyncio.run(generate_image()).size == (2, 3)


@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestTogether:
    def test_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('together')
        skip_test_if_no_client('together')
        from pixeltable.functions.together import completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        t.add_computed_column(
            output=completions(prompt=t.input, model='Qwen/Qwen3.5-9B', model_kwargs={'stop': ['\n']})
        )
        t.add_computed_column(
            output_2=completions(
                prompt=t.input,
                model='Qwen/Qwen3.5-9B',
                model_kwargs={
                    'max_tokens': 300,
                    'stop': ['\n'],
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'top_k': 40,
                    'repetition_penalty': 1.1,
                    'logprobs': 1,
                    'n': 3,
                },
            )
        )
        validate_update_status(t.insert(input='I am going to the '), 1)
        result = t.collect()
        assert len(result['output'][0]['choices'][0]['text']) > 0
        assert len(result['output_2'][0]['choices'][0]['text']) > 0

    def test_chat_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('together')
        skip_test_if_no_client('together')
        from pixeltable.functions.together import chat_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        messages = [{'role': 'user', 'content': t.input}]
        t.add_computed_column(
            output=chat_completions(messages=messages, model='Qwen/Qwen3.5-9B', model_kwargs={'stop': ['\n']})
        )
        # TODO: the safety_model kwarg is untested: Together rejects every guard model id with
        # invalid_safety_model, and this account's model list has none. Restore coverage once one is
        # available, or deprecate the kwarg.
        t.add_computed_column(
            output_2=chat_completions(
                messages=messages,
                model='Qwen/Qwen3.5-9B',
                model_kwargs={
                    'max_tokens': 300,
                    'stop': ['\n'],
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'top_k': 40,
                    'repetition_penalty': 1.1,
                    'logprobs': True,
                    'n': 3,
                    'response_format': {'type': 'json_object'},
                },
            )
        )
        validate_update_status(t.insert(input='Give me a typical example of a JSON structure.'), 1)
        result = t.collect()
        assert len(result['output'][0]['choices'][0]['message']) > 0
        assert len(result['output_2'][0]['choices'][0]['message']) > 0

    @pytest.mark.skip(reason='Together AI offers no serverless embedding models (as of 2026-10-07)')
    def test_embeddings(self, uses_db: None) -> None:
        skip_test_if_not_installed('together')
        skip_test_if_no_client('together')
        from pixeltable.functions.together import embeddings

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        t.add_computed_column(embed=embeddings(input=t.input, model='intfloat/multilingual-e5-large-instruct'))
        validate_update_status(t.insert(input='Together AI provides a variety of embeddings models.'), 1)
        assert len(t.collect()['embed'][0]) > 0

    def test_image_generations(self, uses_db: None) -> None:
        skip_test_if_not_installed('together')
        skip_test_if_no_client('together')
        from pixeltable.functions.together import image_generations

        t = pxt.create_table('test_tbl', {'input': pxt.String | None, 'negative_prompt': pxt.String | None})
        t.add_computed_column(
            img=image_generations(t.input, model='Rundiffusion/Juggernaut-Lightning-Flux', model_kwargs={'steps': 5})
        )
        t.add_computed_column(
            img_2=image_generations(
                t.input,
                model='Rundiffusion/Juggernaut-Lightning-Flux',
                model_kwargs={
                    'steps': 5,
                    'width': 768,
                    'height': 1024,
                    'seed': 4171780,
                    'negative_prompt': t.negative_prompt,
                },
            )
        )
        validate_update_status(
            t.insert(
                [
                    {'input': 'A friendly dinosaur playing tennis in a cornfield'},
                    {'input': 'A friendly dinosaur playing tennis in a cornfield', 'negative_prompt': 'tennis court'},
                ]
            ),
            2,
        )
        assert t.collect()['img'][0].size == (1024, 768)
        assert t.collect()['img_2'][0].size == (768, 1024)
        assert t.collect()['img'][1].size == (1024, 768)
        assert t.collect()['img_2'][1].size == (768, 1024)
