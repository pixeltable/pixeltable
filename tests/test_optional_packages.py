"""A Pixeltable optional package that is not installed: the error that names it, and the CLI installing it into the
environment that @pixeltable/sdk's `npx pxt` sets up."""

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import PIL.Image
import pytest

import pixeltable as pxt
from pixeltable import type_system as ts
from pixeltable.catalog.model import schema
from pixeltable.env import Env
from pixeltable.functions import gemini
from pixeltable_cli.client import utils as cli_utils

from .utils import pxt_raises


@pxt.udf
def embed(text: str, *, model: str) -> pxt.Array[(None,), pxt.Float]:
    return np.zeros(4)


@embed.overload
def _(image: PIL.Image.Image, *, model: str) -> pxt.Array[(None,), pxt.Float]:
    return np.zeros(4)


@embed.conditional_return_type
def _(model: str) -> ts.ArrayType:
    # as huggingface.clip() works out its dimension
    Env.get().require_package('imagehash')
    return ts.ArrayType((4,), dtype=ts.FloatType(), nullable=False)


def hide_package(monkeypatch: pytest.MonkeyPatch, package: str = 'imagehash') -> None:
    """Makes require_package(package) find the package missing."""
    info = Env.get()._Env__optional_packages[package]  # type: ignore[attr-defined]
    monkeypatch.setattr(info, 'is_installed', False)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, 'find_spec', lambda name, *args: None if name == package else find_spec(name, *args)
    )


class TestOptionalPackages:
    def test_require_package(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """require_package() reports a missing package with its own error code and the pip command."""
        hide_package(monkeypatch)
        with pxt_raises(
            pxt.ErrorCode.PACKAGE_NOT_INSTALLED,
            match=r'requires the `imagehash` package\. To install it, run: `pip install -U imagehash`',
        ):
            Env.get().require_package('imagehash')

    def test_using_reports_a_missing_package(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """using() on an overloaded function whose return type needs a missing package reports the package, rather
        than a signature that does not match."""
        hide_package(monkeypatch)
        with pxt_raises(pxt.ErrorCode.PACKAGE_NOT_INSTALLED, match=r'requires the `imagehash` package'):
            embed.using(model='m')

    def test_gemini_embedding_type_reports_google_genai(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """gemini.embed_content()'s return type reports google-genai missing itself, since where no google package is
        installed at all, its import's error names only `google`, which is no registered package."""
        hide_package(monkeypatch, 'google.genai')
        with pxt_raises(pxt.ErrorCode.PACKAGE_NOT_INSTALLED, match=r'`pip install -U google-genai`'):
            gemini.embed_content('hello', model='gemini-embedding-2')

    def test_schema_names_a_missing_package(self, init_env: None) -> None:
        """A schema whose evaluation fails for a missing optional package reports that package, with the pip command,
        however deep the error that names it; any other failure stays as it is."""

        def chain(cause: BaseException) -> BaseException:
            # as the TypeScript replay wraps an index's error, inside the error of loading the file
            try:
                try:
                    raise cause
                except BaseException as e:
                    raise pxt.exceptions.RequestError(pxt.ErrorCode.INVALID_SCHEMA, f'indexes: {e}') from e
            except BaseException as e:
                return e

        missing = schema._missing_package('app.tsx', chain(ModuleNotFoundError(name='transformers')))
        assert missing is not None
        assert missing.error_code is pxt.ErrorCode.PACKAGE_NOT_INSTALLED
        assert missing.message == (
            'app.tsx calls a function that requires the `transformers` package. To install it, run: '
            '`pip install -U transformers`'
        )
        # a submodule of a registered package names the package
        missing = schema._missing_package('app.py', chain(ModuleNotFoundError(name='sentence_transformers.models')))
        assert missing is not None and missing.message.endswith('`pip install -U sentence-transformers`')
        # require_package()'s own error is reported as it is
        reported = pxt.exceptions.RequestError(pxt.ErrorCode.PACKAGE_NOT_INSTALLED, 'requires the `x` package')
        assert schema._missing_package('app.py', chain(reported)) is reported
        assert schema._missing_package('app.py', chain(ModuleNotFoundError(name='not_a_pixeltable_package'))) is None
        assert schema._missing_package('app.py', chain(ValueError('not a missing package'))) is None

    def test_cli_installs_a_reported_package_only_in_the_sdk_environment(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CLI installs a package that the daemon reports missing, as PACKAGE_NOT_INSTALLED, only in the environment
        that @pixeltable/sdk set up."""

        def error(code: str, detail: str) -> cli_utils.RequestFailedError:
            return cli_utils.RequestFailedError(detail, error_code=code, detail=detail)

        hint = 'requires the `transformers` package. To install it, run: `pip install -U {}`'
        assert cli_utils.missing_package(error('PACKAGE_NOT_INSTALLED', hint.format('transformers'))) == 'transformers'
        missing = cli_utils.missing_package(error('PACKAGE_NOT_INSTALLED', hint.format('sentence-transformers')))
        assert missing == 'sentence-transformers'
        assert cli_utils.missing_package(error('INVALID_SCHEMA', hint.format('transformers'))) is None
        # never a pip option
        assert cli_utils.missing_package(error('PACKAGE_NOT_INSTALLED', hint.format('--index-url=http://x'))) is None

        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        assert not cli_utils.in_ts_sdk_environment()
        (tmp_path / 'pixeltable-ts-sdk.json').write_text('{}', encoding='utf-8')
        assert cli_utils.in_ts_sdk_environment()

    def test_cli_client_loads_no_pixeltable(self) -> None:
        """The CLI client, its commands and its handling of a missing package load nothing of pixeltable, whose import
        takes about a second; `pxt functions` alone imports it, to list a project's functions."""
        script = """
import importlib, pkgutil, sys
import pixeltable_cli.client.main
from pixeltable_cli.client import commands, utils
for m in pkgutil.iter_modules(commands.__path__):
    if m.name != 'functions':
        importlib.import_module(f'pixeltable_cli.client.commands.{m.name}')
hint = 'To install it, run: `pip install -U transformers`'
error = utils.RequestFailedError(hint, error_code='PACKAGE_NOT_INSTALLED', detail=hint)
assert utils.missing_package(error) == 'transformers'
utils.in_ts_sdk_environment()
print(sorted(m for m in sys.modules if m == 'pixeltable' or m.startswith('pixeltable.')))
"""
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
        assert result.stdout.strip() == '[]', result.stdout
