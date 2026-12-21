"""A Pixeltable optional package that is not installed: the error that names it, and what still works without it."""

import importlib.util
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import PIL.Image
import pytest

import pixeltable as pxt
from pixeltable import type_system as ts
from pixeltable.env import Env
from pixeltable.functions import gemini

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
    typescript-sdk-installer.yml covers a package that really is missing.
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
    def test_require_package(self, init_env: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """require_package() reports a package that is missing, or too old, with the command that installs it into this
        environment: npx's in the one that the TypeScript SDK's `npx pxt install` creates, and pip's in any other."""
        too_old = Env.get()._Env__optional_packages['pydantic']  # type: ignore[attr-defined]
        monkeypatch.setattr(too_old, 'is_installed', True)
        monkeypatch.setattr(too_old, 'version', [1, 0])
        hide_package(monkeypatch)
        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        for command in ('pip install -U', 'npx pxt install'):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=rf'requires the `imagehash` package\. To install it, run: `{command} imagehash`',
            ) as exc_info:
                Env.get().require_package('imagehash')
            assert 'missing_package' not in exc_info.value.to_dict()
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=rf'To fix this, run: `{command} pydantic`'):
                Env.get().require_package('pydantic', min_version=[2])
            (tmp_path / 'pixeltable-ts-sdk.json').write_text('{}', encoding='utf-8')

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
