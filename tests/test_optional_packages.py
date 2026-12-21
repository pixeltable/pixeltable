"""A Pixeltable optional package that is not installed: the error that names it, and the CLI installing it into the
environment that the TypeScript SDK's `npx pxt install` sets up."""

import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import urllib.error
from email.message import Message
from typing import Any

import numpy as np
import PIL.Image
import pytest

import pixeltable as pxt
from pixeltable import type_system as ts
from pixeltable.catalog.model import schema
from pixeltable.env import Env
from pixeltable.functions import gemini
from pixeltable_cli.client import utils as cli_utils
from pixeltable_cli.server.http_server import _error_body

from .utils import pxt_raises, reload_catalog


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
    """Makes require_package(package) find the package missing, along with the namespace package it is in, if any.

    Through Env's own registry, since most test environments have the packages, and Env recorded that when it started.
    typescript-sdk-installer.yml covers a package that really is missing, through `pxt schema check`.
    """
    info = Env.get()._Env__optional_packages[package]  # type: ignore[attr-defined]
    monkeypatch.setattr(info, 'is_installed', False)
    find_spec = importlib.util.find_spec

    def find_spec_without_package(name: str, *args: Any) -> Any:
        if name != package:
            return find_spec(name, *args)
        if '.' in name:
            # as find_spec() fails to import the parent
            raise ModuleNotFoundError(name=name.split('.', maxsplit=1)[0])
        return None

    monkeypatch.setattr(importlib.util, 'find_spec', find_spec_without_package)


class TestOptionalPackages:
    def test_require_package(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """require_package() reports a missing package with the pip command, and names it for the CLI: through the
        daemon's response, but not in to_dict(), which other releases read."""
        hide_package(monkeypatch)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'requires the `imagehash` package\. To install it, run: `pip install -U imagehash`',
        ) as exc_info:
            Env.get().require_package('imagehash')
        err = exc_info.value
        assert 'missing_package' not in err.to_dict()
        body = json.dumps(_error_body(err, err.error_code.name)).encode()
        response = urllib.error.HTTPError(
            'http://localhost', err.http_status, 'Bad Request', Message(), io.BytesIO(body)
        )
        assert cli_utils.RequestFailedError.from_response(response).missing_package == 'imagehash'

    def test_using_reports_a_missing_package(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """using() on an overloaded function whose return type needs a missing package reports the package, rather
        than a signature that does not match."""
        hide_package(monkeypatch)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'requires the `imagehash` package'):
            embed.using(model='m')

    def test_gemini_embedding_type_reports_google_genai(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """gemini.embed_content()'s return type reports google-genai missing where no google package is installed."""
        hide_package(monkeypatch, 'google.genai')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'`pip install -U google-genai`'):
            gemini.embed_content('hello', model='gemini-embedding-2')

    @pytest.mark.db_roots('local', reason='hides a package from this process, which has to load the table')
    def test_table_loads_without_the_package(self, uses_db: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A table whose column calls a function that needs a missing package for its return type still loads, with that
        column unusable."""
        with monkeypatch.context() as m:
            m.setattr(Env.get()._Env__optional_packages['imagehash'], 'is_installed', True)  # type: ignore[attr-defined]
            t = pxt.create_table('tbl', {'s': pxt.String})
            t.insert([{'s': 'a'}])
            t.add_computed_column(e=embed(t.s, model='m'))
        reload_catalog()
        hide_package(monkeypatch)
        with pytest.warns(pxt.PixeltableWarning, match='requires the `imagehash` package'):
            t = pxt.get_table('tbl')
            assert t.select(t.s).collect()['s'] == ['a']
        with pxt_raises(pxt.ErrorCode.INVALID_STATE, match='requires the `imagehash` package'):
            t.insert([{'s': 'b'}])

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
        assert missing.missing_package == 'transformers'
        assert missing.message == (
            'app.tsx calls a function that requires the `transformers` package. To install it, run: '
            '`pip install -U transformers`'
        )
        # a submodule of a registered package names the package
        missing = schema._missing_package('app.py', chain(ModuleNotFoundError(name='sentence_transformers.models')))
        assert missing is not None and missing.missing_package == 'sentence-transformers'
        # require_package()'s own error is reported as it is
        reported = pxt.exceptions.RequestError(pxt.ErrorCode.UNSUPPORTED_OPERATION, 'requires the `x` package')
        reported.missing_package = 'x'
        assert schema._missing_package('app.py', chain(reported)) is reported
        assert schema._missing_package('app.py', chain(ModuleNotFoundError(name='not_a_pixeltable_package'))) is None
        assert schema._missing_package('app.py', chain(ValueError('not a missing package'))) is None

    def test_cli_installs_missing_packages(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """In the environment that the TypeScript SDK set up, and only there, the CLI installs each package that the
        daemon reports missing, once, and sends the request again."""
        installed: list[str] = []

        def missing(package: str) -> cli_utils.RequestFailedError:
            return cli_utils.RequestFailedError(f'requires {package}', missing_package=package)

        def post(*responses: Any) -> Any:
            """post_request() where the daemon gives these responses in turn."""
            remaining = list(responses)

            def send(*_: Any) -> Any:
                response = remaining.pop(0)
                if isinstance(response, Exception):
                    raise response
                return response

            installed.clear()
            monkeypatch.setattr(cli_utils, '_send', send)
            return cli_utils.post_request('/api/schema/check', {}, raise_on_error=True, install_packages=True)

        monkeypatch.setattr(cli_utils, 'install_into_ts_sdk_environment', installed.append)
        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        with pytest.raises(cli_utils.RequestFailedError, match='requires transformers'):
            post(missing('transformers'))
        assert installed == []

        (tmp_path / 'pixeltable-ts-sdk.json').write_text('{}', encoding='utf-8')
        assert post(missing('transformers'), missing('google-genai'), 'valid') == 'valid'
        assert installed == ['transformers', 'google-genai']
        # reported again after its install
        with pytest.raises(cli_utils.RequestFailedError, match='requires transformers'):
            post(missing('transformers'), missing('transformers'))
        assert installed == ['transformers']
        with pytest.raises(cli_utils.RequestFailedError, match='another error'):
            post(cli_utils.RequestFailedError('another error'))
        assert installed == []

        # an install that fails is reported as the request's own error
        monkeypatch.undo()
        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        monkeypatch.setattr(subprocess, 'run', lambda *args, **_: subprocess.CompletedProcess(args, 1))
        with pytest.raises(cli_utils.RequestFailedError, match='Could not install the `transformers` package'):
            post(missing('transformers'))

    def test_cli_client_loads_no_pixeltable(self) -> None:
        """The CLI client and its commands load nothing of pixeltable, whose import takes about a second; only
        `pxt functions` imports it, to list a project's functions."""
        script = """
import importlib, pkgutil, sys
import pixeltable_cli.client.main
from pixeltable_cli.client import commands
for m in pkgutil.iter_modules(commands.__path__):
    if m.name != 'functions':
        importlib.import_module(f'pixeltable_cli.client.commands.{m.name}')
print(sorted(m for m in sys.modules if m == 'pixeltable' or m.startswith('pixeltable.')))
"""
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
        assert result.stdout.strip() == '[]', result.stdout
