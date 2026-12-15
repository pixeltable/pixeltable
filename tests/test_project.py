"""The project's file selection and its fingerprint."""

import hashlib
import os
import pathlib
import re
import shutil
from collections.abc import Iterator
from typing import Any

import pytest

from pixeltable import exceptions as excs
from pixeltable.config import ConfigSections, DatabaseConfig
from pixeltable.utils.project import (
    ProjectPart,
    _archive_files,
    _locked_pixeltable,
    archive_object_name,
    create_image_context,
    digest,
    image_object_name,
    member_hash,
    package_project_archive,
    project_fingerprint,
    pyproject_hash,
)

from .utils import pxt_raises

ARCHIVE, IMAGE, CONFIG = ProjectPart.ARCHIVE, ProjectPart.IMAGE, ProjectPart.CONFIG


def _some(files: dict[str, str], *paths: str) -> dict[str, str]:
    return {path: files[path] for path in paths}


def _cp1252_read_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Path.read_text() without an encoding decode as Windows' cp1252, so a test fails on any host."""
    real_read_text = pathlib.Path.read_text

    def read_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> str:
        if 'encoding' not in kwargs and not args:
            return self.read_bytes().decode('cp1252')
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, 'read_text', read_text)


def _bound(dest: str, **sections: dict[str, Any]) -> ConfigSections:
    """A project config that binds the var dest."""
    return {'pixeltable': {'database': [{'name': 'pxt://acme:main', 'vars': {'dest': dest}}]}, **sections}


class TestProject:
    @pytest.fixture
    def project(self, tmp_path: pathlib.Path) -> pathlib.Path:
        """A project holding a module, a lockfile, a gitignored artifact and an ignored cache."""
        (tmp_path / 'app.py').write_text('x = 1\n')
        (tmp_path / 'uv.lock').write_text('version = 1\n')
        (tmp_path / '.gitignore').write_text('build/\n*.log\n')
        (tmp_path / 'run.log').write_text('noise\n')
        (tmp_path / 'build').mkdir()
        (tmp_path / 'build' / 'out.bin').write_text('artifact\n')
        return tmp_path

    def _names(self, root: pathlib.Path, config: DatabaseConfig | None = None) -> list[str]:
        return sorted(p.relative_to(root).as_posix() for p in _archive_files(root, config))

    def test_gitignore(self, project: pathlib.Path) -> None:
        assert self._names(project) == ['.gitignore', 'app.py', 'uv.lock']

    def test_gitignore_utf8(self, project: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # git reads .gitignore as UTF-8 and skips a BOM; patterns with non-ASCII names still match
        _cp1252_read_text(monkeypatch)
        (project / '.gitignore').write_bytes('\ufeffbuild/\n*.log\n数据/\ncafé.txt\n'.encode())
        (project / '数据').mkdir()
        (project / '数据' / 'rows.csv').write_text('a\n')
        (project / 'café.txt').write_text('notes\n')
        assert self._names(project) == ['.gitignore', 'app.py', 'uv.lock']

    def test_excluded(self, project: pathlib.Path) -> None:
        """A virtual environment and a bytecode cache are dropped even when nothing ignores them."""
        for name, marker in (('.venv', 'pyvenv.cfg'), ('env', 'conda-meta/history')):
            venv = project / name
            (venv / 'lib').mkdir(parents=True)
            (venv / 'lib' / 'pkg.py').write_text('z = 1\n')
            (venv / marker).parent.mkdir(parents=True, exist_ok=True)
            (venv / marker).write_text('')
        assert self._names(project) == ['.gitignore', 'app.py', 'uv.lock']

        (project / 'pkg').mkdir()
        (project / 'pkg' / 'mod.py').write_text('y = 2\n')
        for parent in (project, project / 'pkg'):
            cache = parent / '__pycache__'
            cache.mkdir()
            (cache / 'mod.cpython-311.pyc').write_bytes(b'\x00')
        assert self._names(project) == ['.gitignore', 'app.py', 'pkg/mod.py', 'uv.lock']

    def test_patterns(self, project: pathlib.Path) -> None:
        assert self._names(project, DatabaseConfig(exclude=['*.py'])) == ['.gitignore', 'uv.lock']
        assert self._names(project, DatabaseConfig(include=['run.log'])) == [
            '.gitignore',
            'app.py',
            'run.log',
            'uv.lock',
        ]
        # include_only replaces the selection, and the lockfile is selected whatever the patterns say
        assert self._names(project, DatabaseConfig(include_only=['app.py'])) == ['app.py', 'uv.lock']

    def test_project_config_files(self, project: pathlib.Path) -> None:
        """pyproject.toml is an image input, so no pattern drops it; pixeltable.toml is never selected."""
        (project / 'pixeltable.toml').write_text("[[pixeltable.database]]\nname = 'pxt://acme:main'\n")
        (project / 'pyproject.toml').write_text('[project]\nname = "app"\n')
        assert self._names(project) == ['.gitignore', 'app.py', 'pyproject.toml', 'uv.lock']
        assert self._names(project, DatabaseConfig(include_only=['app.py'])) == ['app.py', 'pyproject.toml', 'uv.lock']
        assert self._names(project, DatabaseConfig(exclude=['*.toml'])) == [
            '.gitignore',
            'app.py',
            'pyproject.toml',
            'uv.lock',
        ]
        assert 'pixeltable.toml' not in self._names(project, DatabaseConfig(include=['pixeltable.toml']))

    def test_include_only_with_include(self, project: pathlib.Path) -> None:
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='include_only'):
            _archive_files(project, DatabaseConfig(include_only=['app.py'], exclude=['*.log']))

    def test_home_directory_is_refused(self, project: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        for home in (project, project / 'me'):
            # Path.home() reads HOME on POSIX and USERPROFILE on Windows
            monkeypatch.setenv('HOME', str(home))
            monkeypatch.setenv('USERPROFILE', str(home))
            with pxt_raises(
                excs.ErrorCode.INVALID_CONFIGURATION, match='would include every file in your home directory'
            ):
                project_fingerprint(project, None)

    def test_pixeltable_home_in_project(self, project: pathlib.Path, private_home: pathlib.Path) -> None:
        """A Pixeltable home inside the project is left out, even when a pattern selects it, and refused as the root."""
        (private_home / 'auth').mkdir(exist_ok=True)
        (private_home / 'auth' / 'sessions.json').write_text('{}\n')
        (private_home / 'config.toml').write_text('[openai]\napi_key = "sk-test"\n')
        assert private_home.parent == project

        assert sorted(project_fingerprint(project, None).files) == ['.gitignore', 'app.py', 'uv.lock']
        archive = package_project_archive(project)
        archive.path.unlink()
        assert sorted(archive.files) == ['.gitignore', 'app.py', 'uv.lock']
        for config in (DatabaseConfig(include=[f'{private_home.name}/**']), DatabaseConfig(include_only=['**'])):
            files = project_fingerprint(project, config).files
            assert 'app.py' in files, files
            assert not any(path.startswith(f'{private_home.name}/') for path in files), files

        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='is the Pixeltable home'):
            project_fingerprint(private_home, None)

    def test_removed_while_reading(self, project: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A path removed after its directory was listed is left out, as if it had never been there."""
        (project / 'tmp').mkdir()
        (project / 'tmp' / 'scratch.py').write_text('')
        (project / 'pkg').mkdir()
        (project / 'pkg' / '.gitignore').write_text('*.tmp\n')
        (project / 'pkg' / 'mod.py').write_text('')
        # only patching can place a removal between listing a path and reading it
        list_dir = pathlib.Path.iterdir
        read_text = pathlib.Path.read_text

        def remove_then_list(path: pathlib.Path) -> Iterator[pathlib.Path]:
            if path == project / 'tmp':
                shutil.rmtree(path)
            return list_dir(path)

        def remove_then_read(path: pathlib.Path, *args: Any, **kwargs: Any) -> str:
            if path == project / 'pkg' / '.gitignore':
                path.unlink()
            return read_text(path, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(pathlib.Path, 'iterdir', remove_then_list)
            m.setattr(pathlib.Path, 'read_text', remove_then_read)
            files = project_fingerprint(project, None).files
            assert sorted(files) == ['.gitignore', 'app.py', 'pkg/mod.py', 'uv.lock']

        def list_then_remove(root: pathlib.Path, config: DatabaseConfig | None) -> list[pathlib.Path]:
            files = _archive_files(root, config)
            (project / 'app.py').unlink()
            return files

        monkeypatch.setattr('pixeltable.utils.project._archive_files', list_then_remove)
        assert sorted(project_fingerprint(project, None).files) == ['.gitignore', 'pkg/mod.py', 'uv.lock']

    @pytest.mark.skipif(
        os.name == 'nt' or os.geteuid() == 0, reason='chmod(0) blocks reads only for a non-root POSIX user'
    )
    def test_unreadable_path(self, project: pathlib.Path) -> None:
        (project / 'secret.txt').write_text('')
        (project / 'data').mkdir()
        (project / 'data' / 'rows.csv').write_text('')
        (project / 'pkg').mkdir()
        (project / 'pkg' / '.gitignore').write_text('*.tmp\n')
        for path, mode, problem in (
            (project / 'secret.txt', 0, r'cannot be read: .*add it to \.gitignore'),
            (project / 'data', 0, r'cannot be listed: .*add it to \.gitignore'),
            # readable but not searchable: listing works, stat() on an entry fails
            (project / 'data', 0o644, r'cannot be listed: .*add it to \.gitignore'),
            (project / 'pkg' / '.gitignore', 0, 'cannot be read'),
        ):
            original_mode = path.stat().st_mode
            path.chmod(mode)
            try:
                with pxt_raises(excs.ErrorCode.INVALID_STATE, match=f'{re.escape(str(path))} {problem}'):
                    project_fingerprint(project, None)
            finally:
                path.chmod(original_mode)

        # an empty directory without search permission has no entry to stat
        (project / 'empty').mkdir(mode=0o644)
        assert 'app.py' in project_fingerprint(project, None).files

    def test_file_contents(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, None)
        assert set(before.files) == {'.gitignore', 'app.py', 'uv.lock'}
        assert before.compare(before) == set()

        (project / 'app.py').write_text('x = 2\n')
        after = project_fingerprint(project, None)
        # a source edit is sent as an archive and does not touch the environment the image holds
        assert after.compare(before) == {ARCHIVE}
        assert after.changes(before) == ['app.py changed']

    def test_added_and_removed_files(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, None)
        (project / 'helper.py').write_text('y = 1\n')
        (project / 'app.py').unlink()
        assert project_fingerprint(project, None).changes(before) == ['helper.py added', 'app.py removed']

    def test_lockfile(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, None)
        (project / 'uv.lock').write_text('version = 2\n')
        after = project_fingerprint(project, None)
        # the lockfile is a project file and the declaration of the environment, so it moves both artifacts
        assert after.compare(before) == {IMAGE, ARCHIVE}
        assert after.changes(before) == ['uv.lock changed']
        assert after.changes(before, {IMAGE}) == ['uv.lock changed']
        assert after.changes(before, {ARCHIVE}) == ['uv.lock changed']

    def test_requirements_pin_utf8(self, project: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # requirements.txt is read as UTF-8 here too; a non-ASCII comment must not hide or break the pin
        _cp1252_read_text(monkeypatch)
        (project / 'uv.lock').unlink()
        (project / 'requirements.txt').write_bytes('# 数据 pipeline, café\npixeltable==0.4.1\n'.encode())
        assert _locked_pixeltable(project) == ('version', '0.4.1')

    def test_pyproject(self, project: pathlib.Path) -> None:
        (project / 'pyproject.toml').write_text('[project]\ndependencies = ["pixeltable"]\n')
        before = project_fingerprint(project, None)
        (project / 'pyproject.toml').write_text('[project]\ndependencies = ["pixeltable", "torch"]\n')
        after = project_fingerprint(project, None)
        # 'uv sync' reads pyproject.toml alongside the lockfile, so it declares the environment too
        assert after.compare(before) == {IMAGE, ARCHIVE}
        assert after.image_digest() != before.image_digest()

        # [tool.pixeltable] reaches a pod through the fingerprint's config, so neither digest covers it
        (project / 'pyproject.toml').write_text(
            '[project]\ndependencies = ["pixeltable", "torch"]\n\n[tool.pixeltable]\noutput_media_dest = "s3://out"\n'
        )
        assert project_fingerprint(project, None).compare(after) == set()

        # a TOML date and a string with the same text are different values
        (project / 'pyproject.toml').write_text('[project]\nversion = "1979-05-27"\n')
        string = project_fingerprint(project, None)
        (project / 'pyproject.toml').write_text('[project]\nversion = 1979-05-27\n')
        assert project_fingerprint(project, None).compare(string) == {IMAGE, ARCHIVE}

    def test_local_requirement(self, project: pathlib.Path) -> None:
        """Replacing a local wheel moves the image digest, though requirements.txt is unchanged."""
        (project / 'wheels').mkdir()
        (project / 'wheels' / 'dep-1.0-py3-none-any.whl').write_bytes(b'first build')
        (project / 'requirements.txt').write_text('./wheels/dep-1.0-py3-none-any.whl\n')
        before = project_fingerprint(project, None)

        (project / 'wheels' / 'dep-1.0-py3-none-any.whl').write_bytes(b'second build')
        after = project_fingerprint(project, None)

        assert after.compare(before) == {IMAGE, ARCHIVE}
        assert after.image_digest() != before.image_digest()

        # the cloud builds the image from the archive, so the archive holds the wheel even under exclude
        excluded = DatabaseConfig(exclude=['wheels/**'])
        before = project_fingerprint(project, excluded)
        assert 'wheels/dep-1.0-py3-none-any.whl' in self._names(project, excluded)
        (project / 'wheels' / 'dep-1.0-py3-none-any.whl').write_bytes(b'third build')
        assert project_fingerprint(project, excluded).image_digest() != before.image_digest()

    def test_unbuildable_requirements(self, project: pathlib.Path) -> None:
        """A requirement naming a source tree is refused: an image build installs packages, it does not build them."""
        (project / 'vendor').mkdir()
        (project / 'vendor' / 'pkg.py').write_text('v = 1\n')
        for line in ('-e ./vendor', '-e./vendor', '--editable=./vendor'):
            (project / 'requirements.txt').write_text(f'{line}\n')
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='editable install'):
                project_fingerprint(project, None)

        for line in ('./vendor', 'pkg @ ./vendor'):
            (project / 'requirements.txt').write_text(f'{line}\n')
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='source directory'):
                project_fingerprint(project, None)

        # a package sharing a name with a directory in the project is still read as a package
        (project / 'requirements.txt').write_text('vendor\n--index-url https://example.invalid/simple\n')
        assert project_fingerprint(project, None).installed_from_project == {}

        # invalid references
        for line in ('-r more.txt', '  --requirement more.txt', '-c pins.txt', '\t--constraint pins.txt'):
            (project / 'requirements.txt').write_text(f'{line}\n')
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='reads another file'):
                project_fingerprint(project, None)

    def test_malformed_pyproject(self, project: pathlib.Path) -> None:
        (project / 'pyproject.toml').write_text('[project\nname = "x"\n')
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='not valid TOML'):
            create_image_context(project)
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='pyproject.toml is not valid TOML'):
            project_fingerprint(project, None)

    def test_object_names(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, None)
        (project / 'app.py').write_text('x = 2\n')
        edited = project_fingerprint(project, None)
        assert archive_object_name('org_1', edited.archive_digest()) != archive_object_name(
            'org_1', before.archive_digest()
        )
        # an edit that leaves the environment alone leaves the image context where it is
        assert image_object_name('org_1', edited.image_digest()) == image_object_name('org_1', before.image_digest())
        # one org's artifacts are never another's
        assert image_object_name('org_2', before.image_digest()) != image_object_name('org_1', before.image_digest())

    def test_environment(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, DatabaseConfig(python_version='3.11'))
        after = project_fingerprint(project, DatabaseConfig(python_version='3.12'))
        # the files are untouched, so the archive the pods fetch stays as it is
        assert after.compare(before) == {IMAGE}
        assert after.changes(before) == ['python_version 3.11 -> 3.12']
        assert after.changes(before, {ARCHIVE}) == []

        with_deps = project_fingerprint(project, DatabaseConfig(python_version='3.11', system_dependencies=['ffmpeg']))
        assert with_deps.compare(before) == {IMAGE}
        assert with_deps.changes(before, {IMAGE}) == ['system_dependencies changed']

    def test_digests(self, project: pathlib.Path) -> None:
        before = project_fingerprint(project, None, project_config=_bound('s3://one'))
        # a changed binding restarts a service without sending either artifact
        rebound = project_fingerprint(project, None, project_config=_bound('s3://two'))
        assert rebound.archive_digest() == before.archive_digest()
        assert rebound.image_digest() == before.image_digest()
        assert rebound.compare(before) == {CONFIG}
        assert rebound.changes(before) == ['var dest changed']
        limited = project_fingerprint(
            project, None, project_config=_bound('s3://one', openai={'rate_limits': {'gpt-4o': 100}})
        )
        assert limited.changes(before) == ['openai.rate_limits changed']

        (project / 'app.py').write_text('x = 2\n')
        edited = project_fingerprint(project, None, project_config=_bound('s3://one'))
        assert edited.archive_digest() != before.archive_digest()
        # one image serves every project declaring its environment, whatever their sources
        assert edited.image_digest() == before.image_digest()

        (project / 'app.py').write_text('x = 1\n')
        reverted = project_fingerprint(project, None, project_config=_bound('s3://one'))
        assert reverted.archive_digest() == before.archive_digest()

        with_deps = project_fingerprint(project, DatabaseConfig(system_dependencies=['ffmpeg']))
        assert with_deps.image_digest() != before.image_digest()
        assert with_deps.archive_digest() == before.archive_digest()

        # pixeltable.toml reaches a pod through the fingerprint's config, so neither digest covers it
        (project / 'pixeltable.toml').write_text('[openai]\nrate_limits = { gpt-4o = 100 }\n')
        configured = project_fingerprint(project, None, project_config=_bound('s3://one'))
        assert configured.archive_digest() == before.archive_digest()
        assert configured.image_digest() == before.image_digest()


def test_project_hashes_are_stable() -> None:
    """Stored fingerprints and digests depend on these values; a change breaks every one of them."""
    assert digest({'b': [1, 'x'], 'a': None}) == 'c22cb7b0353770e2b38094af641143ebf008ddf2d1f2dedb9d875996fcf245fa'
    assert (
        member_hash(hashlib.sha256(b'x = 1\n').hexdigest(), symlink=False)
        == 'e20f77d93b9cf670cd97a6cf7cb076e7882c6d92f6013f30ab65d6f8abcde4c6'
    )
    assert (
        member_hash(digest('target.py'), symlink=True)
        == '0d433800391ba2d5846f18f18df3461d2d947b36b37b608eb1d6fe0c60696970'
    )
    with_settings = b'[project]\nname = "app"\n\n[tool.pixeltable]\nx = 1\n'
    assert (
        pyproject_hash(with_settings)
        == pyproject_hash(b'[project]\nname = "app"\n')
        == '8bf4de8cd3304de12a29ba1da5b919985809af5e150aa853a4b592e23c4022ab'
    )
