import importlib
import pathlib
import re
import shlex
import subprocess
import sys
import typing

import pytest

import pixeltable as pxt
import pixeltable_cli

pytestmark = pytest.mark.db_roots('local', reason='runs the examples of the agent guides against the local catalog')

GUIDES = sorted(
    path for path in (pathlib.Path(pxt.__file__).parent / 'agent_guides').glob('*.md') if path.name != 'README.md'
)


def code_blocks(guide: pathlib.Path, lang: str) -> list[str]:
    return re.findall(rf'^```{lang}\n(.*?)^```', guide.read_text(encoding='utf-8'), flags=re.MULTILINE | re.DOTALL)


def option_flags(help_text: str) -> set[str]:
    # the options list indents each entry by two spaces: '  -h, --help', '  --on TYPE'
    matches = re.findall(r'^  (-[^\s,]+)(?:, (-[^\s,]+))?', help_text, flags=re.MULTILINE)
    return {flag for match in matches for flag in match if flag != ''}


def pxt_help(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-m', 'pixeltable_cli.client.main', *args, '--help'],
        capture_output=True,
        text=True,
        check=False,
    )


class TestAgentGuides:
    @pytest.mark.parametrize('guide', GUIDES, ids=[path.stem for path in GUIDES])
    def test_examples(
        self, guide: pathlib.Path, uses_db: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The python blocks of a guide import as one module, and create_all() succeeds on each of its TableModel
        bases."""
        # a module, not exec(): a UDF needs a module path
        module_name = f'agent_guide_{guide.stem}'
        (tmp_path / f'{module_name}.py').write_text('\n\n'.join(code_blocks(guide, 'python')), encoding='utf-8')
        monkeypatch.syspath_prepend(str(tmp_path))
        # removed only at the end: create_all() looks up the module to load the UDFs of the new tables
        try:
            try:
                module = importlib.import_module(module_name)
                catalog_dir = f'guide_{guide.stem}'
                pxt.create_dir(catalog_dir, if_exists='ignore')
                for value in list(vars(module).values()):
                    if isinstance(value, type) and 'create_all' in vars(value):
                        vars(value)['create_all'](catalog_dir)
            except ModuleNotFoundError as e:
                if e.name is None or e.name.split('.')[0] == 'pixeltable':
                    raise
                pytest.skip(f'{guide.name} needs {e.name}')
            except pxt.Error as e:
                # Pixeltable's error for an optional package that is not installed
                missing = re.search(r'requires the `([\w.-]+)` package', str(e))
                if missing is None:
                    raise
                pytest.skip(f'{guide.name} needs {missing.group(1)}')
        finally:
            sys.modules.pop(module_name, None)

    def test_guide_references(self) -> None:
        """GuideTopic lists every guide except review.md, and each `pxt guide TOPIC` in pixeltable, pixeltable_cli
        and the guides refers to an existing guide."""
        topics = {path.stem for path in GUIDES}
        # review.md has the lint rules and is no error's guide
        assert set(typing.get_args(pxt.exceptions.GuideTopic)) == topics - {'review'}
        packages = (pathlib.Path(pxt.__file__).parent, pathlib.Path(pixeltable_cli.__file__).parent)
        for source in [*GUIDES, *(path for package in packages for path in package.rglob('*.py'))]:
            for topic in re.findall(r'pxt guide ([a-z_]+)', source.read_text(encoding='utf-8')):
                assert topic in topics, f'{source}: pxt guide {topic}'

    @pytest.mark.parametrize('guide', GUIDES, ids=[path.stem for path in GUIDES])
    def test_commands(self, guide: pathlib.Path) -> None:
        """Each pxt line in a bash block calls an existing command with flags from its options list."""
        for block in code_blocks(guide, 'bash'):
            for line in block.splitlines():
                args = shlex.split(line, comments=True)
                if len(args) == 0 or args[0] != 'pxt':
                    continue
                # the second argument is a verb (schema update), an operand (errors my_app/docs) or a flag
                result = pxt_help(args[1:2] if len(args) > 2 and args[2].startswith('-') else args[1:3])
                assert result.returncode == 0, f'{line}: {result.stderr}'
                flags = option_flags(result.stdout)
                for flag in (arg.split('=')[0] for arg in args[2:] if arg.startswith('-')):
                    assert flag in flags, f'{line}: no {flag}'
