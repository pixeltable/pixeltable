import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import pixeltable as pxt
from tests.functions.tool_utils import run_tool_invocations_test

from ..utils import (
    rerun,
    rerun_on_network_error,
    skip_test_if_no_client,
    skip_test_if_not_installed,
    validate_update_status,
)


@pytest.mark.parametrize('with_routing', [False, True])
def test_chat_completions_extra_body(monkeypatch: pytest.MonkeyPatch, with_routing: bool) -> None:
    from pixeltable.functions import openrouter

    create = AsyncMock(return_value=Mock(model_dump=Mock(return_value={'choices': []})))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openrouter, '_openrouter_client', lambda: client)
    monkeypatch.setattr(openrouter, 'Env', Mock())

    messages = [{'role': 'user', 'content': 'Hello'}]
    model_kwargs = {'extra_body': {'provider': {'require_parameters': True}, 'usage': {'include': True}}}
    routing = {'provider': {'order': ['OpenAI']}, 'transforms': ['middle-out']} if with_routing else {}
    expected_body = {**model_kwargs['extra_body'], **routing}

    result = asyncio.run(
        openrouter.chat_completions.py_fns[0](messages, model='test-model', model_kwargs=model_kwargs, **routing)
    )

    create.assert_awaited_once_with(messages=messages, model='test-model', extra_body=expected_body)
    assert model_kwargs == {'extra_body': {'provider': {'require_parameters': True}, 'usage': {'include': True}}}
    assert result == {'choices': []}


@pytest.mark.db_roots('local', reason='UDF/integration test')
@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestOpenRouter:
    def test_chat_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('openai')
        skip_test_if_no_client('openrouter')
        from pixeltable.functions.openrouter import chat_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})

        # Test basic chat completion
        msgs = [{'role': 'user', 'content': t.input}]
        t.add_computed_column(
            output=chat_completions(
                messages=msgs,
                model='openai/gpt-5.4-mini',  # Use a widely available model
            )
        )

        # Test with model kwargs
        t.add_computed_column(
            output2=chat_completions(
                messages=msgs,
                model='anthropic/claude-sonnet-4.5',
                model_kwargs={'temperature': 0.8, 'max_tokens': 300},
                provider={'order': ['Anthropic'], 'allow_fallbacks': True},
            )
        )

        validate_update_status(t.insert(input='What is the capital of France?'), 1)
        results = t.collect()

        # Check that all outputs contain responses
        assert 'Paris' in results['output'][0]['choices'][0]['message']['content']
        assert 'Paris' in results['output2'][0]['choices'][0]['message']['content']

    @rerun(reruns=6, reruns_delay=8)
    def test_tool_invocations(self, uses_db: None) -> None:
        skip_test_if_not_installed('openai')
        skip_test_if_no_client('openrouter')
        from pixeltable.functions.openai import invoke_tools
        from pixeltable.functions.openrouter import chat_completions

        def make_table(tools: pxt.func.Tools, tool_choice: pxt.func.ToolChoice) -> pxt.Table:
            t = pxt.create_table('test_tbl', {'prompt': pxt.String | None}, if_exists='replace')

            # Use a model that supports tools
            t.add_computed_column(
                response=chat_completions(
                    messages=[{'role': 'user', 'content': t.prompt}],
                    model='openai/gpt-4.1',
                    tools=tools,
                    tool_choice=tool_choice,
                )
            )
            t.add_computed_column(tool_calls=invoke_tools(tools, t.response))
            return t

        run_tool_invocations_test(make_table, test_tool_choice=True)

    def test_transforms(self, uses_db: None) -> None:
        skip_test_if_not_installed('openai')
        skip_test_if_no_client('openrouter')
        from pixeltable.functions.openrouter import chat_completions

        t = pxt.create_table('test_transforms', {'text': pxt.String | None})

        # Test with transforms
        t.add_computed_column(
            summary=chat_completions(
                messages=[{'role': 'user', 'content': 'Summarize: ' + t.text}],
                model='openai/gpt-5.4-mini',
                transforms=['middle-out'],
            )
            .choices[0]
            .message.content
        )

        # Insert a long text
        long_text = ' '.join([f'Sentence {i}.' for i in range(100)])
        validate_update_status(t.insert(text=long_text), 1)

        results = t.collect()
        summary = results['summary'][0]

        # Check that we got a summary
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert len(summary) < len(long_text)  # Summary should be shorter
