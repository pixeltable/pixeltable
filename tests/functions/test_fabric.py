"""
Tests for Microsoft Fabric integration.

These tests only run in Microsoft Fabric notebook environments where the
synapse-ml-fabric package is available and Fabric authentication is configured.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pixeltable as pxt

from ..utils import rerun_on_network_error, skip_test_if_not_installed, validate_update_status

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


class TestFabricReasoningModels:
    """Unit tests for Fabric reasoning model detection and request payload construction."""

    @pytest.mark.parametrize(
        'model',
        [
            'gpt-5',
            'gpt-5-mini',
            'GPT-5',
            'o1',
            'o1-mini',
            'o1-preview',
            'o3',
            'o3-mini',
            'o4-mini',
            'o4-mini-2025-04-16',
            'O3-mini',
            'custom-reasoning-model',
        ],
    )
    def test_is_reasoning_model_true(self, model: str) -> None:
        from pixeltable.functions.fabric import _is_reasoning_model

        assert _is_reasoning_model(model) is True

    @pytest.mark.parametrize('model', ['gpt-4.1', 'gpt-4.1-mini', 'gpt-4o', 'gpt-4o-mini', 'open-model', 'o-custom'])
    def test_is_reasoning_model_false(self, model: str) -> None:
        from pixeltable.functions.fabric import _is_reasoning_model

        assert _is_reasoning_model(model) is False

    @pytest.mark.parametrize('model', ['o1', 'o3-mini', 'o4-mini'])
    def test_chat_completions_o_series_payload_and_api_version(self, model: str) -> None:
        from pixeltable.functions import fabric

        captured: dict = {}

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}

        def fake_post(url: str, *, headers: dict, json: dict, timeout: float) -> MagicMock:
            captured['url'] = url
            captured['json'] = json
            return mock_response

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.post.side_effect = fake_post

        fake_cfg = SimpleNamespace(ml_workload_endpoint='https://fabric.example/')

        with (
            patch.object(fabric, '_get_fabric_config', return_value=(fake_cfg, 'Bearer tok')),
            patch.object(fabric.httpx, 'AsyncClient', return_value=mock_client),
        ):
            asyncio.run(
                fabric.chat_completions.py_fn(
                    [{'role': 'user', 'content': 'hi'}],
                    model=model,
                    model_kwargs={'max_tokens': 256, 'temperature': 0.5},
                )
            )

        assert 'api-version=2025-04-01-preview' in captured['url']
        assert captured['json']['max_completion_tokens'] == 256
        assert 'max_tokens' not in captured['json']
        assert 'temperature' not in captured['json']

    def test_chat_completions_standard_model_defaults(self) -> None:
        from pixeltable.functions import fabric

        captured: dict = {}

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}

        def fake_post(url: str, *, headers: dict, json: dict, timeout: float) -> MagicMock:
            captured['url'] = url
            captured['json'] = json
            return mock_response

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.post.side_effect = fake_post

        fake_cfg = SimpleNamespace(ml_workload_endpoint='https://fabric.example/')

        with (
            patch.object(fabric, '_get_fabric_config', return_value=(fake_cfg, 'Bearer tok')),
            patch.object(fabric.httpx, 'AsyncClient', return_value=mock_client),
        ):
            asyncio.run(fabric.chat_completions.py_fn([{'role': 'user', 'content': 'hi'}], model='gpt-4.1'))

        assert 'api-version=2024-02-15-preview' in captured['url']
        assert captured['json']['max_tokens'] == 4000
        assert captured['json']['temperature'] == pytest.approx(0.0)
        assert 'max_completion_tokens' not in captured['json']


def _skip_if_not_fabric() -> None:
    """Skip test if not running in Fabric environment."""
    skip_test_if_not_installed('synapse.ml.fabric')
    # Try to get fabric config - will raise if not in Fabric
    try:
        from synapse.ml.fabric.service_discovery import get_fabric_env_config  # type: ignore[import-not-found]

        _ = get_fabric_env_config()
    except Exception as e:
        pytest.skip(f'Not running in Fabric environment: {e}')


@pytest.mark.skip(reason='Requires Microsoft Fabric environment with synapse-ml-fabric SDK')
@rerun_on_network_error()
class TestFabric:
    """Test suite for Microsoft Fabric Azure OpenAI integration."""

    def test_chat_completions_standard_model(self, uses_db: None) -> None:
        """Test chat completions with a standard model (gpt-4.1)."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        messages = [{'role': 'user', 'content': t.input}]
        t.add_computed_column(
            output=fabric.chat_completions(
                messages, model='gpt-4.1', model_kwargs={'max_tokens': 100, 'temperature': 0.7}
            )
        )
        validate_update_status(t.insert(input='What is 2+2?'), 1)
        results = t.collect()
        assert len(results['output']) > 0
        assert 'choices' in results['output'][0]
        assert len(results['output'][0]['choices']) > 0

    def test_chat_completions_reasoning_model(self, uses_db: None) -> None:
        """Test chat completions with a reasoning model (gpt-5)."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        messages = [{'role': 'user', 'content': t.input}]
        # Reasoning models use max_completion_tokens, not max_tokens
        t.add_computed_column(
            output=fabric.chat_completions(messages, model='gpt-5', model_kwargs={'max_completion_tokens': 100})
        )
        validate_update_status(t.insert(input='Explain the concept of recursion.'), 1)
        results = t.collect()
        assert len(results['output']) > 0
        assert 'choices' in results['output'][0]
        assert len(results['output'][0]['choices']) > 0

    def test_chat_completions_with_max_tokens_conversion(self, uses_db: None) -> None:
        """Test that max_tokens is converted to max_completion_tokens for reasoning models."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        messages = [{'role': 'user', 'content': t.input}]
        # Test that max_tokens in model_kwargs is automatically converted for reasoning models
        t.add_computed_column(
            output=fabric.chat_completions(
                messages,
                model='gpt-5',
                model_kwargs={'max_tokens': 100},  # Should be converted to max_completion_tokens
            )
        )
        validate_update_status(t.insert(input='What is AI?'), 1)
        results = t.collect()
        assert len(results['output']) > 0
        assert 'choices' in results['output'][0]

    def test_embeddings(self, uses_db: None) -> None:
        """Test embeddings generation."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        t.add_computed_column(embed=fabric.embeddings(t.text, model='text-embedding-3-small'))
        validate_update_status(
            t.insert([{'text': 'Hello, world!'}, {'text': 'Pixeltable is great for AI workflows.'}]), 2
        )
        results = t.collect()
        assert len(results['embed']) == 2
        # Check that embeddings are arrays
        assert all(hasattr(emb, '__len__') for emb in results['embed'])
        # Check that all embeddings have the same length
        assert len({len(emb) for emb in results['embed']}) == 1
        # text-embedding-3-small produces 1536-dimensional vectors by default
        assert len(results['embed'][0]) == 1536

    def test_embeddings_batching(self, uses_db: None) -> None:
        """Test that embeddings handle batching correctly."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        t.add_computed_column(embed=fabric.embeddings(t.text, model='text-embedding-3-small'))

        # Insert multiple rows to test batching (batch_size=32)
        texts = [{'text': f'Sample text number {i}'} for i in range(50)]
        validate_update_status(t.insert(texts), 50)

        results = t.collect()
        assert len(results['embed']) == 50
        # All embeddings should be valid arrays
        assert all(hasattr(emb, '__len__') for emb in results['embed'])

    def test_chat_completions_custom_api_version(self, uses_db: None) -> None:
        """Test chat completions with custom API version."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        messages = [{'role': 'user', 'content': t.input}]
        # Test with explicit API version
        t.add_computed_column(
            output=fabric.chat_completions(messages, model='gpt-4.1', api_version='2024-02-15-preview')
        )
        validate_update_status(t.insert(input='Hello'), 1)
        results = t.collect()
        assert len(results['output']) > 0
        assert 'choices' in results['output'][0]

    def test_embeddings_custom_api_version(self, uses_db: None) -> None:
        """Test embeddings with custom API version."""
        _skip_if_not_fabric()
        from pixeltable.functions import fabric

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        t.add_computed_column(
            embed=fabric.embeddings(t.text, model='text-embedding-3-small', api_version='2024-02-15-preview')
        )
        validate_update_status(t.insert(text='Test text'), 1)
        results = t.collect()
        assert len(results['embed']) == 1
        assert len(results['embed'][0]) == 1536
