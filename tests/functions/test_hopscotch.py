import pytest

import pixeltable as pxt
from tests.functions.tool_utils import run_tool_invocations_test

from ..utils import rerun_on_network_error, skip_test_if_no_client, skip_test_if_not_installed, validate_update_status

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestHopscotch:
    def test_chat_completions(self, uses_db: None) -> None:
        skip_test_if_not_installed('openai')
        skip_test_if_no_client('hopscotch')
        from pixeltable.functions.hopscotch import chat_completions

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        msgs = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': t.input}]
        t.add_computed_column(
            chat_output=chat_completions(
                messages=msgs, model='google-aistudio/gemini-4-neon', model_kwargs={'max_tokens': 1024}
            )
        )
        t.add_computed_column(
            chat_output_2=chat_completions(messages=msgs, model='z-ai/glm-5.3', model_kwargs={'max_tokens': 1024})
        )

        validate_update_status(t.insert(input='What is the capital of France?'), 1)
        result = t.collect()
        assert 'paris' in result['chat_output'][0]['choices'][0]['message']['content'].lower()
        assert 'paris' in result['chat_output_2'][0]['choices'][0]['message']['content'].lower()

    def test_tool_invocations(self, uses_db: None) -> None:
        skip_test_if_not_installed('openai')
        skip_test_if_no_client('hopscotch')
        from pixeltable.functions.hopscotch import chat_completions
        from pixeltable.functions.openai import invoke_tools

        def make_table(tools: pxt.func.Tools, tool_choice: pxt.func.ToolChoice) -> pxt.Table:
            t = pxt.create_table('test_tbl', {'prompt': pxt.String | None}, if_exists='replace')
            t.add_computed_column(
                response=chat_completions(
                    messages=[{'role': 'user', 'content': t.prompt}],
                    model='moonshot-kimi/kimi-k3.1-pro',
                    model_kwargs={'max_tokens': 1024},
                    tools=tools,
                    tool_choice=tool_choice,
                )
            )
            t.add_computed_column(tool_calls=invoke_tools(tools, t.response))
            return t

        run_tool_invocations_test(make_table)
