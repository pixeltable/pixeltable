"""The files a project consists of, and the fingerprint describing them."""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import io
import json
import logging
import os
import re
import stat
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO, Literal

import pydantic
import toml
from pathspec import PathSpec
from tqdm import tqdm

import pixeltable
from pixeltable import exceptions as excs
from pixeltable.config import PROJECT_CONFIG_FILE, PYPROJECT_FILE, SECRET_KEYS, Config, ConfigSections, DatabaseConfig
from pixeltable.env import Env
from pixeltable_cli.utils import project_root_error

_logger = logging.getLogger('pixeltable')

# how an image build installs the project's packages
DepsType = Literal['uv', 'pip', 'none']

# a project declares its packages in one of these, each installed by the tool it names
LOCK_FILES: dict[str, DepsType] = {'uv.lock': 'uv', 'requirements.txt': 'pip'}

IMAGE_INPUT_FILES: tuple[str, ...] = (*LOCK_FILES, PYPROJECT_FILE)


def _resolve_patterns(project_dir: Path, patterns: list[str]) -> set[Path]:
    """Files under project_dir matching patterns, which use git wildmatch syntax (`*`, `**`, `!`, `dir/`)."""
    # 'gitignore' names the pattern dialect to parse `patterns` with; no .gitignore file is read here
    spec = PathSpec.from_lines('gitignore', patterns)
    return {p for p in project_dir.rglob('*') if p.is_file() and spec.match_file(p.relative_to(project_dir))}


def _gitignore_spec(dir_path: Path) -> PathSpec | None:
    """The PathSpec for dir_path's own .gitignore, or None if it has none."""
    gitignore = dir_path / '.gitignore'
    # os.path.isfile() returns False in a dir_path without search permission; Path.is_file() raises before 3.14
    if not os.path.isfile(gitignore):
        return None
    try:
        lines = gitignore.read_text().splitlines()
    except FileNotFoundError:
        return None  # removed after is_file()
    except OSError as e:
        raise _unreadable_error(gitignore, e) from e
    return PathSpec.from_lines('gitignore', lines)


def _is_gitignored(path: Path, is_dir: bool, specs: list[tuple[Path, PathSpec]]) -> bool:
    """Whether path is ignored by specs, a list of (directory, its .gitignore) ordered outermost first.

    The innermost .gitignore that has anything to say about path decides, since git lets a nested
    .gitignore override the directories above it. Patterns are matched relative to the directory the
    .gitignore lives in, and a trailing slash is what makes a directory-only pattern (`build/`) match.
    """
    for base, spec in reversed(specs):
        rel = path.relative_to(base).as_posix() + ('/' if is_dir else '')
        include = spec.check_file(rel).include
        if include is not None:
            return include
    return False


def _is_venv(dir_path: Path) -> bool:
    """Whether dir_path is a Python virtual environment."""
    # os.path returns False for an unreadable dir_path; Path.is_file() raises PermissionError before 3.14
    return os.path.isfile(dir_path / 'pyvenv.cfg') or os.path.isdir(dir_path / 'conda-meta')


def _collect_unignored_files(project_dir: Path) -> set[Path]:
    """All files under project_dir that git would not ignore, minus any virtual environment.

    Honors the .gitignore at every level of the tree, not just project_dir's: tools such as ruff, mypy and
    pytest keep their caches out of git by writing a `.gitignore` containing `*` into the cache directory
    itself, so a root-only scan bundles those caches even though `git status` reports a clean tree.

    An ignored directory is not descended into, matching git's rule that a nested negation cannot
    re-include a file whose parent directory is excluded. Directory symlinks are not followed (git stores
    them as symlinks rather than recursing).

    .git is skipped here, as git itself does, but only by default: an `include` pattern of `.git/**` still
    reaches it, which a project that derives its version from VCS metadata needs. A virtual environment is
    skipped whether or not a .gitignore covers it, since the pod installs the packages from the lockfile.
    __pycache__ is ignored: we don't want to ship bytecode

    A directory removed during the walk is skipped; one that cannot be listed raises.
    """
    files: set[Path] = set()

    def visit(dir_path: Path, specs: list[tuple[Path, PathSpec]]) -> None:
        try:
            entries: list[tuple[Path, bool]] = []
            for entry in dir_path.iterdir():
                try:
                    # lstat() raises in a dir_path without search permission; Path.is_dir() returns False on 3.14
                    is_dir = stat.S_ISDIR(entry.lstat().st_mode)
                except FileNotFoundError:
                    continue  # removed since dir_path was listed
                entries.append((entry, is_dir))
        except FileNotFoundError:
            return
        except OSError as e:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_STATE, f'{dir_path} cannot be listed: {e.strerror}; {_GITIGNORE_REMEDY}'
            ) from e
        spec = _gitignore_spec(dir_path)
        if spec is not None:
            specs = [*specs, (dir_path, spec)]
        for entry, is_dir in entries:
            if entry.name in ('.git', '__pycache__'):
                continue
            if _is_gitignored(entry, is_dir, specs):
                continue
            if is_dir and _is_venv(entry):
                continue
            if is_dir:
                visit(entry, specs)
            elif entry.is_file():
                files.add(entry)

    visit(project_dir, [])
    return files


def _archive_files(project_root: Path, config: DatabaseConfig | None) -> list[Path]:
    """Return the files that go into the archive and the fingerprint.

    - the files git does not ignore, adjusted by the entry's include/exclude patterns
    - the lockfile and pyproject.toml, whatever the patterns say
    - never pixeltable.toml
    - never a file in the Pixeltable home

    Raises if project_root is the user's home directory, a directory above it, or the Pixeltable home.
    """
    pixeltable_home = Config.get().home.resolve()
    error = project_root_error(project_root, pixeltable_home)
    if error is not None:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'{project_root} cannot be a project root: {error}; remove its {PROJECT_CONFIG_FILE} (or the '
            f'[tool.pixeltable] table of its {PYPROJECT_FILE}), then run pxt init in a directory made for the project',
        )
    exclude = config.exclude if config is not None else None
    include = config.include if config is not None else None
    include_only = config.include_only if config is not None else None

    if include_only is not None:
        if include is not None or exclude is not None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'Cannot specify both include_only and include/exclude in a [[pixeltable.database]] entry',
            )
        files = _resolve_patterns(project_root, include_only)

    else:
        # Apply .gitignore excludes, at every level of the tree
        files = _collect_unignored_files(project_root)
        # Apply explicit excludes
        if exclude is not None:
            files -= _resolve_patterns(project_root, exclude)
        # Apply explicit includes (which override excludes)
        if include is not None:
            files |= _resolve_patterns(project_root, include)

    # we always include the image inputs, which the pod needs, and the project files the lockfile installs from,
    # which the cloud needs to build the image
    files |= {project_root / name for name in IMAGE_INPUT_FILES if (project_root / name).is_file()}
    files |= set(_installed_from_project(project_root))
    files.discard(project_root / PROJECT_CONFIG_FILE)  # its settings are in the fingerprint's config
    if pixeltable_home.is_relative_to(project_root):
        # the Pixeltable home stores the local database and credentials, not project files
        files = {f for f in files if not f.is_relative_to(pixeltable_home)}
    return sorted(files)


class _HashingReader:
    """Hashes every byte it yields."""

    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        self._digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self._f.read(size)
        self._digest.update(data)
        return data

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


@dataclasses.dataclass
class PackagedContext:
    """Project files packaged for an image build or an upload, and the content hash of each one."""

    path: Path

    # path relative to the project root -> sha256 of the bytes written into the tar file
    files: dict[str, str]


def member_hash(content_hash: str, *, symlink: bool) -> str:
    """Return the hash a fingerprint records for one project file.

    content_hash is used as given, with no further hashing: the SHA-256 hex digest of the file's bytes,
    pyproject_hash() of its bytes for pyproject.toml, or digest() of its target path for a symlink. The output must
    not change for the same input.
    """
    return digest({'content': content_hash, 'symlink': symlink})


def _path_hashes(root: Path, paths: Iterable[Path]) -> dict[str, str]:
    """Hash each of paths as _path_hash() does, keyed by its path relative to root.

    A path removed since it was listed is left out; one that cannot be read raises.
    """
    result: dict[str, str] = {}
    for path in paths:
        relpath = path.relative_to(root).as_posix()
        try:
            result[relpath] = _path_hash(path, relpath)
        except FileNotFoundError:
            continue
        except OSError as e:
            raise _unreadable_error(path, e, f'; {_GITIGNORE_REMEDY}') from e
    return result


_GITIGNORE_REMEDY = 'add it to .gitignore to leave it out of the project'


def _unreadable_error(path: Path, e: OSError, remedy: str = '') -> excs.RequestError:
    reason = e.strerror if e.strerror is not None else e
    return excs.RequestError(excs.ErrorCode.INVALID_STATE, f'{path} cannot be read: {reason}{remedy}')


def _path_hash(path: Path, relpath: str) -> str:
    """Read the file at path and hash it the way _add_hashed() hashes an archive member."""
    if path.is_symlink():
        # a symlink stores a path, so that path identifies it; reading through it would hash the target
        return member_hash(digest(os.readlink(path)), symlink=True)
    if relpath == PYPROJECT_FILE:
        return member_hash(pyproject_hash(path.read_bytes()), symlink=False)
    return member_hash(_content_hash(path), symlink=False)


def _reproducible(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """info without the metadata that differs between checkouts of the same files."""
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    if info.isfile() or info.islnk():
        info.mode = 0o755 if info.mode & 0o111 else 0o644
    elif info.issym():
        info.mode = 0o777
    return info


def pyproject_hash(data: bytes) -> str:
    """Hash data, the contents of pyproject.toml, without the [tool.pixeltable] table.

    The settings in that table are in the fingerprint's config. The output must not change for the same input.
    """
    parsed = _parse_pyproject(data)
    tool = parsed.get('tool')
    if isinstance(tool, dict):
        tool.pop('pixeltable', None)
        if len(tool) == 0:
            del parsed['tool']  # [tool.pixeltable] alone creates the tool table
    return hashlib.sha256(json.dumps(parsed, sort_keys=True, default=_toml_datetime_json).encode()).hexdigest()


def _parse_pyproject(data: bytes) -> dict[str, Any]:
    """Parse data, the contents of pyproject.toml."""
    try:
        return tomllib.loads(data.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION, f'{PYPROJECT_FILE} is not valid TOML: {exc}'
        ) from exc


def _secret_path(value: Any) -> str | None:
    """Return the dotted path of the first key in SECRET_KEYS, searching value and its nested tables."""
    if not isinstance(value, dict):
        return None
    for key, item in value.items():
        if key in SECRET_KEYS:
            return key
        path = _secret_path(item)
        if path is not None:
            return f'{key}.{path}'
    return None


def _toml_datetime_json(value: datetime.date | datetime.time) -> dict[str, str]:
    """Encode a TOML date or time for json.dumps(), tagged with its type to keep it apart from a string."""
    return {f'toml:{type(value).__name__}': value.isoformat()}


def _add_hashed(tf: tarfile.TarFile, path: Path, relpath: str) -> str:
    """Write path into tf as project/relpath and return the hash of the member written."""
    info = _reproducible(tf.gettarinfo(path, arcname=f'project/{relpath}'))
    if info.issym():
        tf.addfile(info)
        return member_hash(digest(info.linkname), symlink=True)
    if info.islnk():
        # gettarinfo() writes a second path to one inode as a hard link, which extracts as a regular
        # file with the same bytes; the member itself carries no content
        # hash first, so a file removed since it was listed raises before its member is written
        path_hash = _path_hash(path, relpath)
        tf.addfile(info)
        return path_hash
    if relpath == PYPROJECT_FILE:
        data = path.read_bytes()
        # archives and image contexts go to Pixeltable Cloud, which gets secrets through pxt secret set only
        tool = _parse_pyproject(data).get('tool')
        secret_path = _secret_path(tool.get('pixeltable') if isinstance(tool, dict) else None)
        if secret_path is not None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f"'{secret_path}' in [tool.pixeltable] of {path} is a secret, and {PYPROJECT_FILE} goes to Pixeltable "
                'Cloud with the project. Remove it: Pixeltable Cloud gets secrets through `pxt secret set`.',
            )
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
        return member_hash(pyproject_hash(data), symlink=False)
    with path.open('rb') as raw:
        reader = _HashingReader(raw)
        try:
            tf.addfile(info, reader)
        except OSError as e:
            # tarfile raises when the file has fewer than info.size bytes
            if os.fstat(raw.fileno()).st_size >= info.size:
                raise
            raise excs.RequestError(
                excs.ErrorCode.INVALID_STATE,
                f'the project changed while it was being packaged ({relpath}); run the command again',
            ) from e
    return member_hash(reader.hexdigest(), symlink=False)


def create_project_archive(
    project_dir: Path | None = None, db_config: DatabaseConfig | None = None, show_progress: bool = False
) -> Path:
    """Produce an archive (tar file) of the project files, as selected by db_config."""
    return package_project_archive(project_dir, db_config, show_progress).path


def package_project_archive(
    project_dir: Path | None = None, db_config: DatabaseConfig | None = None, show_progress: bool = False
) -> PackagedContext:
    """Produce an archive of the project files, as selected by db_config, and say what went into it.

    Includes every git-recognized file below the project root, plus the lockfile. The returned hashes are
    taken from the bytes written, so they describe the archive rather than a later reading of the project.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    project_dir = project_dir.resolve()

    if not project_dir.is_dir():
        raise FileNotFoundError(f'Project directory does not exist: {project_dir}')

    files = _archive_files(project_dir, db_config)
    has_lockfile = any(file.parent == project_dir and file.name in LOCK_FILES for file in files)

    print(f'Packaging {len(files)} files from {project_dir}.')
    print(
        'By default, all files not ignored by .gitignore are included; '
        'you can adjust this behavior with include/exclude in pixeltable.toml.'
    )

    if not has_lockfile:
        Env.get().console_logger.warning(
            'No dependency lockfile (uv.lock, requirements.txt) was found in '
            f'{project_dir}.\nThe image will hold Pixeltable and nothing else, so it may not have the '
            'Python dependencies the project needs. An active conda environment is not a substitute: '
            "run 'uv lock', or write a requirements.txt."
        )

    fd, name = tempfile.mkstemp(suffix='.tar.bz2', prefix='pxt_project_')
    os.close(fd)
    archive_path = Path(name)

    max_pathlen = 40
    try:
        with (
            tarfile.open(archive_path, 'w:bz2') as tf,
            tqdm(desc='Packaging project', total=len(files), unit=' files', disable=not show_progress) as bar,
        ):
            hashes: dict[str, str] = {}
            for f in files:
                relpath = f.relative_to(project_dir).as_posix()
                abbrev_path = relpath if len(relpath) <= max_pathlen else '...' + relpath[-(max_pathlen - 3) :]
                # refresh=False: the postfix is drawn by the following update(), which respects tqdm's redraw interval
                bar.set_postfix_str(abbrev_path, refresh=False)
                try:
                    hashes[relpath] = _add_hashed(tf, f, relpath)
                except FileNotFoundError:
                    pass  # removed since it was listed
                bar.update(1)
            bar.set_postfix_str('', refresh=False)
    except BaseException:
        archive_path.unlink(missing_ok=True)
        raise

    _logger.info(f'Project archive created: {archive_path}')
    return PackagedContext(path=archive_path, files=hashes)


# what pip installs from a file rather than an index, named without a directory
_ARCHIVE_SUFFIXES = ('.whl', '.zip', '.tar.gz', '.tar.bz2', '.tar.xz', '.tgz')

# a PEP 508 distribution name
_DISTRIBUTION_NAME = r'[A-Za-z0-9][A-Za-z0-9._-]*'

# a PEP 508 name, optionally with extras: the text before a direct reference's '@'
_REQUIREMENT_NAME = re.compile(rf'{_DISTRIBUTION_NAME}(\[[^\]]*\])?$')

# a requirement from an index: a name and optional extras, then whitespace, a version, a marker or the end, so that
# the path 'openai/client-1.0-py3-none-any.whl' does not read as the package 'openai'
_INDEX_REQUIREMENT = re.compile(rf'({_DISTRIBUTION_NAME})(?:\s*\[[^\]]*\])?(?=[\s<>=!~;(]|$)')


def _direct_reference(requirement: str) -> str | None:
    """The target of a 'name @ target' requirement, or None if requirement names a package from an index.

    PEP 508 makes the whitespace around the '@' optional, and a filename may also contain an '@', so the
    text before the first '@' decides: only a package name makes what follows a target.
    """
    name, sep, target = requirement.partition('@')
    if sep == '' or _REQUIREMENT_NAME.match(name.strip()) is None:
        return None
    return target.strip()


def _local_index_locations(parsed: dict[str, Any]) -> list[str]:
    """The package locations in pyproject.toml that lie on this machine."""
    found = parsed.get('tool', {}).get('uv', {}).get('find-links', [])
    return [entry for entry in found if isinstance(entry, str) and (entry.startswith('file:') or '://' not in entry)]


def _requirement_lines(text: str) -> list[str]:
    """Return the entries of a requirements file as pip reads them: continued lines joined, comments removed and
    blank lines dropped."""
    joined: list[str] = []
    pending = ''
    for raw in text.splitlines():
        stripped = raw.rstrip()
        if stripped.endswith('\\'):
            pending += stripped[:-1]
            continue
        joined.append(pending + stripped)
        pending = ''
    if pending != '':
        joined.append(pending)
    # a comment starts the line or follows whitespace, so that the '#' of a url fragment stays part of the url
    entries = [re.sub(r'(^|\s)#.*$', '', line).strip() for line in joined]
    return [entry for entry in entries if entry != '']


def declared_requirements(project_dir: Path) -> list[tuple[str, str]]:
    """Return the entries of requirements.txt and of [project].dependencies in pyproject.toml, as (file name, entry).

    An option line of requirements.txt counts as an entry.
    """
    declared: list[tuple[str, str]] = []
    requirements = project_dir / 'requirements.txt'
    if requirements.is_file():
        # raise on a line that an image build refuses, such as `-e .`: `pxt db update` would refuse the project too
        _local_requirement_files(project_dir, requirements)
        declared += [
            (requirements.name, entry) for entry in _requirement_lines(requirements.read_text(encoding='utf-8'))
        ]
    pyproject = project_dir / PYPROJECT_FILE
    if pyproject.is_file():
        try:
            parsed = tomllib.loads(pyproject.read_text(encoding='utf-8'))
        except tomllib.TOMLDecodeError as exc:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION, f'{pyproject.name} is not valid TOML: {exc}'
            ) from exc
        dependencies = parsed.get('project', {}).get('dependencies', [])
        declared.extend((pyproject.name, entry.strip()) for entry in dependencies if isinstance(entry, str))
    return declared


def requirement_name(entry: str) -> str | None:
    """Return the normalized name of the distribution that entry installs from an index.

    Returns None if entry installs from a location (a url or a path) or is an option.
    """
    if entry.startswith('-') or _direct_reference(entry) is not None:
        return None
    match = _INDEX_REQUIREMENT.match(entry)
    if match is None:
        return None
    return _normalized_name(match.group(1))


def _normalized_name(name: str) -> str:
    """Return name in its PEP 503 normalized form."""
    return re.sub(r'[-_.]+', '-', name).lower()


def _find_links_target(line: str) -> str | None:
    """Where a --find-links option points, or None if line sets another option."""
    for name in ('--find-links', '-f'):
        if not line.startswith(name):
            continue
        rest = line[len(name) :]
        if rest == '':
            return ''
        if rest[0] in '= ':
            return rest[1:].strip()
        # optparse accepts '-fVALUE'; the '--' guard keeps '--find-links' and other long options out
        if name == '-f' and not line.startswith('--'):
            return rest.strip()
    return None


def _local_requirement_files(project_dir: Path, requirements: Path) -> list[Path]:
    """The files requirements.txt installs from a path in the project, rather than from an index or a url."""
    files: list[Path] = []
    for line in _requirement_lines(requirements.read_text(encoding='utf-8')):
        if line.startswith(('-r', '--requirement', '-c', '--constraint')):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} reads another file ({line}), which is not supported; '
                'write one file naming every dependency',
            )
        if line.startswith(('-e', '--editable')):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} declares {line!r}, an editable install, which a hosted image does not '
                'support; publish the package to an index and depend on the published version',
            )
        find_links = _find_links_target(line)
        if find_links is not None and (find_links.startswith('file:') or '://' not in find_links):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} looks for packages in {find_links}, a location on this machine; '
                'instead, publish the packages to an index and depend on the published versions, so that '
                'they can get picked up by the hosted image build',
            )
        if line.startswith('-'):
            continue
        # an environment marker decides whether pip installs the line
        requirement = line.split(';', 1)[0].strip()
        if requirement == '':
            continue

        target = _direct_reference(requirement)
        if target is None:
            target = requirement
            # pip reads a bare name as a package, not a path, unless it carries an archive suffix
            if '/' not in target and not target.startswith('.') and not target.endswith(_ARCHIVE_SUFFIXES):
                continue
        if target.startswith('file:'):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target}, a file: url naming this machine; write the path '
                'relative to the project root instead',
            )
        if '://' in target:
            continue
        if Path(target).is_absolute():
            # the context holds the file under a path relative to the project, so pip in the build
            # container would look for this one where nothing is
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target}, an absolute path naming this machine; write it '
                'relative to the project root instead',
            )

        root = project_dir.resolve()
        path = (root / target).resolve()
        if path != Path(os.path.normpath(root / target)):
            # resolving follows the symlink, so the context holds the target's name; pip reads the spelling
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target} through a symlink; write the path of the file '
                'itself, since pip reads the path as spelled',
            )
        if path.is_dir():
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target}, a source directory, which a hosted image build '
                'cannot compile; publish the package to an index and depend on the published version',
            )
        if not path.is_relative_to(project_dir):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target}, which is outside the project; an image build '
                'sends the project alone, so a file above it cannot be installed',
            )
        if not path.is_file():
            # this path doesn't exist
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{requirements.name} installs {target}, which cannot be resolved relative to the project root',
            )
        files.append(path)
    return files


def create_image_context(project_dir: Path | None = None) -> Path:
    """Return the path to a tarfile containing the manifests needed for an image build."""
    return package_image_context(project_dir).path


def _parse_lockfile(lock: Path) -> dict[str, Any]:
    try:
        with lock.open('rb') as f:
            return tomllib.load(f)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'{lock.name} is not valid TOML: {exc}') from exc


def _lock_source_files(parsed: dict[str, Any], project_dir: Path) -> list[Path]:
    """Files under project_dir belonging to a package uv.lock installs from a path source.

    uv resolves a path, directory or editable source relative to the lockfile, and `uv sync --frozen`
    reads that source out of the image context, so the context has to carry it. The project root is
    excluded: uv records the project's own package there. A source outside the project stays behind,
    and the build reports it missing.
    """
    files: list[Path] = []
    for package in parsed.get('package', []):
        source = package.get('source', {}) if isinstance(package, dict) else {}
        if not isinstance(source, dict):
            continue
        for key in ('path', 'directory', 'editable'):
            target = source.get(key)
            if not isinstance(target, str):
                continue
            path = (project_dir / target).resolve()
            if path == project_dir or not path.is_relative_to(project_dir) or not path.exists():
                continue
            if path.is_file():
                files.append(path)
            else:
                files.extend(
                    f
                    for f in sorted(path.rglob('*'))
                    if f.is_file()
                    and '__pycache__' not in f.parts
                    and not any(
                        _is_venv(path / parent) for parent in f.relative_to(path).parents if parent != Path('.')
                    )
                )
    return files


def _lock_sources(project_dir: Path) -> list[Path]:
    """Files under project_dir belonging to a package its uv.lock installs from a path source."""
    lock = project_dir / 'uv.lock'
    if not lock.is_file():
        return []
    return _lock_source_files(_parse_lockfile(lock), project_dir)


def _installed_from_project(project_dir: Path) -> list[Path]:
    """The project files that requirements.txt or uv.lock installs from."""
    requirements = project_dir / 'requirements.txt'
    local_requirements = _local_requirement_files(project_dir, requirements) if requirements.is_file() else []
    return [*local_requirements, *_lock_sources(project_dir)]


_REQUIREMENT_PIN = re.compile(r'^pixeltable(?:\[[^\]]*\])?\s*==\s*([^\s;#]+)', re.IGNORECASE)
_REQUIREMENT_GIT = re.compile(r'^pixeltable(?:\[[^\]]*\])?\s*@\s*git\+\S+?@([0-9a-fA-F]{7,40})', re.IGNORECASE)
# a wheel the project carries: its filename holds its exact version
_REQUIREMENT_WHEEL = re.compile(r'^(?:\S*/)?pixeltable-([^-\s]+)-[^\s]*\.whl(?:\s|$|;|#)', re.IGNORECASE)


_REQUIREMENT_NAMED = re.compile(r'^pixeltable(?:\[[^\]]*\])?\s*(?:[<>=!~;@#]|$)', re.IGNORECASE)
_COMMIT = re.compile(r'[0-9a-f]{7,40}(?![0-9a-z])')


def _locked_pixeltable(project_dir: Path) -> tuple[str, str] | None:
    """How the project's lockfile pins pixeltable, as the control plane reads it: ('version', V), ('git', commit),
    or ('project', '') when the project is pixeltable itself; None when nothing pins it."""
    lock = project_dir / 'uv.lock'
    if lock.is_file():
        entries = [p for p in _parse_lockfile(lock).get('package', []) if p.get('name') == 'pixeltable']
        sources = [p.get('source') or {} for p in entries]
        if any('.' in source.values() for source in sources):
            return 'project', ''
        # a git source records its commit after '#'; the version uv computed in its own checkout may differ
        commits = {
            str(source['git']).rpartition('#')[2].lower() for source in sources if '#' in str(source.get('git', ''))
        }
        if len(commits) == 1:
            return 'git', commits.pop()
        versions = sorted({str(p['version']) for p in entries if p.get('version')})
        return ('version', ', '.join(versions)) if versions else None
    requirements = project_dir / 'requirements.txt'
    if requirements.is_file():
        for line in requirements.read_text().splitlines():
            stripped = line.strip()
            if (match := _REQUIREMENT_PIN.match(stripped) or _REQUIREMENT_WHEEL.match(stripped)) is not None:
                return 'version', match.group(1)
            if (match := _REQUIREMENT_GIT.match(stripped)) is not None:
                return 'git', match.group(1).lower()
            if _REQUIREMENT_NAMED.match(stripped):
                return None
    return None


def _check_locked_pixeltable(project_dir: Path) -> None:
    """A hosted image runs the pixeltable this CLI runs: the control plane takes this CLI's metadata version as
    the release's, and refuses a project whose lockfile pins another pixeltable."""
    locked = _locked_pixeltable(project_dir)
    if locked is None or locked[0] == 'project':
        return
    kind, value = locked
    version = pixeltable.__version__
    # a git build's local version segment starts with its commit; a dirty tree appends more after it
    commit_match = _COMMIT.match(version.partition('+')[2].lower())
    commit = commit_match.group(0) if commit_match else ''
    if kind == 'git':
        matches = bool(commit) and (value.startswith(commit) or commit.startswith(value))
    else:
        matches = value.lower() == version.lower()
    if not matches:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'the project locks pixeltable {value}, but this pxt runs pixeltable {version}; run pxt from the '
            'project environment, or update the lock to the pixeltable you deploy with',
        )


def check_hosted_pixeltable(project_dir: Path) -> None:
    """Refuse what the control plane would refuse before anything is uploaded: a lock pinning another pixeltable,
    or no pin while this pxt is a development build, which a hosted image cannot install."""
    project_dir = project_dir.resolve()
    _check_locked_pixeltable(project_dir)
    version = pixeltable.__version__
    if _locked_pixeltable(project_dir) is None and '+' in version:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'this pxt runs a development build of pixeltable ({version}), which a hosted image cannot install; '
            'pin pixeltable in the project to a pushed commit, for example in requirements.txt: '
            'pixeltable @ git+https://github.com/pixeltable/pixeltable@<full commit hash>',
        )


def image_input_files(project_dir: Path) -> list[Path]:
    """The manifests an image build reads, and the project files they install from.

    Raises if a manifest names something a hosted image build cannot reach, or pins another pixeltable than this one.
    """
    project_dir = project_dir.resolve()
    files = [project_dir / name for name in IMAGE_INPUT_FILES if (project_dir / name).is_file()]
    installed_from_project: list[Path] = _lock_sources(project_dir)
    # validate the input files
    for f in files:
        if f.name == PYPROJECT_FILE:
            try:
                parsed = toml.load(f)
            except toml.TomlDecodeError as exc:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION, f'{f.name} is not valid TOML: {exc}'
                ) from exc
            for location in _local_index_locations(parsed):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'{f.name} looks for packages in {location}, a location on this machine; instead, '
                    'publish the packages to an index and depend on the published versions, so that they '
                    'can get picked up by the hosted image build',
                )
            continue
        if f.name == 'requirements.txt':
            # pip runs in the context, so a requirement naming a path needs that file alongside the manifests
            installed_from_project.extend(_local_requirement_files(project_dir, f))

    _check_locked_pixeltable(project_dir)
    files.extend(installed_from_project)
    return files


def package_image_context(project_dir: Path | None = None) -> PackagedContext:
    """Create a tarfile containing the manifests needed for an image build.

    The returned hashes are taken from the bytes written, so they describe the context rather than a
    later reading of the project.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    project_dir = project_dir.resolve()
    files = image_input_files(project_dir)

    fd, name = tempfile.mkstemp(suffix='.tar', prefix='pxt_image_')
    os.close(fd)
    context_path = Path(name)
    hashes: dict[str, str] = {}
    with tarfile.open(context_path, 'w') as tf:
        for f in files:
            relpath = f.relative_to(project_dir).as_posix()
            hashes[relpath] = _add_hashed(tf, f, relpath)
    _logger.info(f'Image context created: {context_path}')
    return PackagedContext(path=context_path, files=hashes)


def archive_object_name(org_id: str, archive_digest: str) -> str:
    """The object name of the project archive with this digest."""
    return f'archives/{org_id}/{archive_digest}.tar.bz2'


def image_object_name(org_id: str, image_digest: str) -> str:
    """The object name of the image context with this digest."""
    return f'images/{org_id}/{image_digest}/context.tar'


class ProjectPart(enum.StrEnum):
    """The parts that make up a project's fingerprint."""

    IMAGE = 'image'

    ARCHIVE = 'archive'

    CONFIG = 'config'


class ProjectFingerprint(pydantic.BaseModel):
    """
    Captures the environment that affects a Pixeltable process started from a project, for the purpose of comparison.
    """

    model_config = pydantic.ConfigDict(extra='ignore')

    # path relative to the project root -> sha256 of the file's contents
    files: dict[str, str]

    python_version: str
    system_dependencies: list[str]
    pixeltable_version: str
    uv_options: str | None = None

    # path -> sha256 for the files in requirements.txt that install from a path in the project itself; separate
    # from files, which are affected by DatabaseConfig.exclude
    installed_from_project: dict[str, str] = {}

    # produced by Config.create_project_config(); its vars are bindings, never resolved values
    config: ConfigSections = {}

    def compare(self, other: ProjectFingerprint, *, own_files_only: bool = False) -> set[ProjectPart]:
        """The parts that differ from other.

        own_files_only compares only the files in this fingerprint and excludes files that exist only in other.
        """
        parts: set[ProjectPart] = set()
        if self._image_inputs() != other._image_inputs():
            parts.add(ProjectPart.IMAGE)
        files_differ = len(self._added_or_changed(other)) > 0 if own_files_only else self.files != other.files
        if files_differ:
            parts.add(ProjectPart.ARCHIVE)
        if self.config != other.config:
            parts.add(ProjectPart.CONFIG)
        return parts

    def image_digest(self) -> str:
        """The image identity."""
        return digest(self._image_inputs())

    def archive_digest(self) -> str:
        """The archive identity."""
        return digest(self.files)

    def changes(self, other: ProjectFingerprint, parts: set[ProjectPart] | None = None) -> list[str]:
        """What differs from other in the given parts, one printable line each; defaults to every part."""
        if parts is None:
            parts = set(ProjectPart)
        lines: list[str] = []
        if ProjectPart.ARCHIVE in parts:
            lines += self._added_or_changed(other)
            lines += [f'{path} removed' for path in sorted(set(other.files) - set(self.files))]
        if ProjectPart.IMAGE in parts:
            if ProjectPart.ARCHIVE not in parts:
                # make sure to include the manifests
                lines += _changed_paths(self.image_files(), other.image_files())
            for field in ('python_version', 'pixeltable_version'):
                was, now = getattr(other, field), getattr(self, field)
                if was != now:
                    lines.append(f'{field} {was} -> {now}')
            if self.system_dependencies != other.system_dependencies:
                lines.append('system_dependencies changed')
            if self.uv_options != other.uv_options:
                lines.append('uv_options changed')
        if ProjectPart.CONFIG in parts:
            now, was = config_settings(self.config), config_settings(other.config)
            lines += [f'{name} changed' for name in _changed_keys(now, was)]
        return lines

    def _added_or_changed(self, other: ProjectFingerprint) -> list[str]:
        """The files in this fingerprint that are changed or absent in other."""
        return _changed_paths(self.files, other.files) + [
            f'{path} added' for path in sorted(set(self.files) - set(other.files))
        ]

    def deps_type(self) -> DepsType:
        """The tool that installs the project's packages."""
        return next((tool for name, tool in LOCK_FILES.items() if name in self.files), 'none')

    def _image_inputs(self) -> tuple:
        return (
            self.image_files(),
            self.python_version,
            self.system_dependencies,
            self.pixeltable_version,
            self.uv_options,
        )

    def image_files(self) -> dict[str, str]:
        """The manifests an image build reads, plus the project files they install from."""
        manifests = {path: content_hash for path, content_hash in self.files.items() if path in IMAGE_INPUT_FILES}
        return {**manifests, **self.installed_from_project}


def digest(value: Any) -> str:
    """Return the SHA-256 of value's canonical JSON (sorted keys, no whitespace).

    The output must not change for the same input.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _changed_paths(now: dict[str, str], was: dict[str, str]) -> list[str]:
    """One line per path both hold with different contents."""
    return [f'{path} changed' for path in sorted(set(now) & set(was)) if now[path] != was[path]]


def _changed_keys(now: dict[str, Any], was: dict[str, Any]) -> list[str]:
    return sorted({name for name in set(now) | set(was) if now.get(name) != was.get(name)})


def config_settings(config: ConfigSections) -> dict[str, Any]:
    """Return the settings in config as a dict of setting name -> value.

    A setting name is '<section>.<key>' for a section's setting, 'var <name>' for a var of the database entry, and
    'db_<key>' for a db_* setting of the database entry.
    """
    result: dict[str, Any] = {}
    for section, options in config.items():
        for key, value in options.items():
            if section != 'pixeltable' or key != 'database':
                result[f'{section}.{key}'] = value
                continue
            for entry in value:
                result.update({f'var {name}': binding for name, binding in entry.get('vars', {}).items()})
                result.update({name: setting for name, setting in entry.items() if name not in ('name', 'vars')})
    return result


def unpacked_digest(project_dir: Path) -> str:
    """The archive digest of every file under project_dir, as ProjectFingerprint.archive_digest() computes it."""
    files = _path_hashes(
        project_dir,
        # a symlink counts even where its target is missing: is_file() follows the link, and dropping it
        # would make a correctly unpacked project look like a different one
        (p for p in project_dir.rglob('*') if p.is_symlink() or p.is_file()),
    )
    return digest(files)


def project_fingerprint(
    project_root: Path, config: DatabaseConfig | None, *, project_config: ConfigSections | None = None
) -> ProjectFingerprint:
    """Fingerprint the project files for project_root, together with project_config, if given."""
    return _fingerprint(
        _archive_files(project_root, config), project_root, config, project_config if project_config is not None else {}
    )


# Where this interpreter keeps the standard library and installed packages.
_ENV_DIRS = tuple(
    Path(sysconfig.get_paths()[name]).resolve()
    for name in ('stdlib', 'purelib', 'platlib')
    if name in sysconfig.get_paths()
)


def in_environment(path: Path) -> bool:
    """Returns True if path is a file of this interpreter's standard library or installed packages."""
    return any(path.is_relative_to(env_dir) for env_dir in _ENV_DIRS)


def _content_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        # chunked reads: limit buffering
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _fingerprint(
    files: Iterable[Path], project_root: Path, config: DatabaseConfig | None, project_config: ConfigSections
) -> ProjectFingerprint:
    from_project = _path_hashes(project_root, _installed_from_project(project_root))
    files = _path_hashes(project_root, files)
    declared_python = config.python_version if config is not None else None
    return ProjectFingerprint(
        files=files,
        installed_from_project=from_project,
        # the version an image would use: the entry's, or the running interpreter's
        python_version=declared_python or f'{sys.version_info.major}.{sys.version_info.minor}',
        system_dependencies=(config.system_dependencies if config is not None else None) or [],
        pixeltable_version=pixeltable.__version__,
        uv_options=config.uv_options if config is not None else None,
        config=project_config,
    )
