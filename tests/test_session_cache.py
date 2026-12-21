"""The on-disk session cache: what it keeps apart, what it refuses to leak, what it survives."""

import json
import os
import pathlib
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from pixeltable import exceptions as excs
from pixeltable.config import Config
from pixeltable.service import management_client, session_cache

from .utils import pxt_raises

_PROD = 'https://api.pixeltable.com'
_DEV = 'https://api.dev.pxt.run'


@pytest.fixture(autouse=True)
def _home(private_home: pathlib.Path) -> pathlib.Path:
    """Each test gets a cache file of its own, and no configured API key."""
    return private_home


def _session(**kw: Any) -> session_cache.Session:
    base = {'access_token': 'at', 'expires_at': time.time() + 3600, 'refresh_token': 'rt', 'client_id': 'client_01TEST'}
    return session_cache.Session(**{**base, **kw})


def _trial(**kw: Any) -> session_cache.Trial:
    base = {
        'api_key': 'sk-trial',
        'org': 'trial-org',
        'org_id': 'org_01TRIAL',
        'db': 'main',
        'claim_url': 'https://pixeltable.com/claim?org=trial-org&token=t',
        'expires_at': time.time() + 3600,
    }
    return session_cache.Trial(**{**base, **kw})


# a valid trial record, which each invalid one in TestTrial differs from
_TRIAL_RECORD = {
    'kind': 'trial',
    'api_key': 'sk',
    'org': 'o',
    'org_id': 'id',
    'db': 'main',
    'claim_url': 'u',
    'expires_at': 0,
}


def _cache_file() -> pathlib.Path:
    return Config.get().home / 'auth' / 'sessions.json'


def _write_cache_file(content: bytes) -> None:
    """Replace the cache file with content, private to this user so that only the content is at fault."""
    path = _cache_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o600)


class TestRoundTrip:
    def test_no_session(self) -> None:
        assert session_cache.load(_PROD) is None

    def test_round_trip(self) -> None:
        session_cache.save(_PROD, _session(email='a@b.c'))
        loaded = session_cache.load(_PROD)

        assert loaded is not None
        assert (loaded.access_token, loaded.refresh_token, loaded.email) == ('at', 'rt', 'a@b.c')

    def test_keying_by_control_plane(self) -> None:
        """A prod token presented to a sandbox is the failure this keying exists to prevent."""
        session_cache.save(_PROD, _session(access_token='prod-token'))
        session_cache.save(_DEV, _session(access_token='dev-token'))

        assert session_cache.load(_PROD).access_token == 'prod-token'
        assert session_cache.load(_DEV).access_token == 'dev-token'

    def test_replace_on_second_save(self) -> None:
        session_cache.save(_PROD, _session(access_token='first'))
        session_cache.save(_PROD, _session(access_token='second'))

        assert session_cache.load(_PROD).access_token == 'second'


class TestTrial:
    """A `pxt new` trial is the other credential a control plane's record can have."""

    def test_round_trip(self) -> None:
        trial = _trial()
        session_cache.save(_PROD, trial)

        assert session_cache.load_credential(_PROD) == trial
        # load() and load_for_sign_out() are for sessions
        assert session_cache.load(_PROD) is None
        assert session_cache.load_for_sign_out(_PROD) is None

    def test_record(self) -> None:
        """A trial's record says so under 'kind'; a session's record has none, as earlier versions wrote it."""
        session_cache.save(_PROD, _trial())
        session_cache.save(_DEV, _session())

        records = json.loads(_cache_file().read_text())
        assert records[_PROD]['kind'] == 'trial'
        assert 'kind' not in records[_DEV]

    def test_expiry(self) -> None:
        assert not _trial().is_expired()
        assert _trial(expires_at=time.time() - 1).is_expired()

    @pytest.mark.parametrize(
        'record',
        [
            {'kind': 'trial'},
            {k: v for k, v in _TRIAL_RECORD.items() if k != 'expires_at'},
            {**_TRIAL_RECORD, 'api_key': 7},
            {**_TRIAL_RECORD, 'expires_at': 'soon'},
            {**_TRIAL_RECORD, 'expires_at': True},
            {**_TRIAL_RECORD, 'kind': 'workload'},
            {'kind': None, 'access_token': 'at', 'expires_at': 0},
        ],
    )
    def test_invalid_record(self, record: Any) -> None:
        """A record that is neither a session nor a trial is refused like an unreadable one.

        Signing out removes it.
        """
        _write_cache_file(json.dumps({_PROD: record, _DEV: {'access_token': 'dev', 'expires_at': 0}}).encode())

        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='is unreadable'):
            session_cache.load_credential(_PROD)
        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='is unreadable'):
            session_cache.reuse_or_create_trial(_PROD, _trial)
        assert session_cache.load(_DEV).access_token == 'dev'

        assert session_cache.clear(_PROD) is True
        assert session_cache.load_credential(_PROD) is None

    def test_not_renewed(self) -> None:
        """renew() is for sessions: a trial in the record is never passed to refresh()."""
        trial = _trial()
        session_cache.save(_PROD, trial)

        assert session_cache.renew(_PROD, lambda _s: True, lambda _s: pytest.fail('refreshed a trial')) is None
        assert session_cache.load_credential(_PROD) == trial

    def test_reuse_or_create(self) -> None:
        """A session or an unexpired trial is returned as it is; create() replaces only an expired trial, or none.

        The expired trial it replaces is returned too: once claimed, its organization outlives the expiry.
        """
        created = _trial(api_key='sk-created')

        assert session_cache.reuse_or_create_trial(_PROD, lambda: created) == (created, True, None)
        assert session_cache.reuse_or_create_trial(_PROD, lambda: pytest.fail('created twice')) == (
            created,
            False,
            None,
        )

        expired = _trial(org='expired-org', expires_at=time.time() - 1)
        session_cache.save(_PROD, expired)
        assert session_cache.reuse_or_create_trial(_PROD, lambda: created) == (created, True, expired)
        assert session_cache.load_credential(_PROD) == created

        session = _session()
        session_cache.save(_DEV, session)
        assert session_cache.reuse_or_create_trial(_DEV, lambda: pytest.fail('replaced a session')) == (
            session,
            False,
            None,
        )

    def test_create_holds_no_cache_lock(self) -> None:
        """create() waits on the network, so a sign-in meanwhile does not wait for it, and is not replaced by it."""
        session = _session()

        def create() -> session_cache.Trial:
            signing_in = threading.Thread(target=session_cache.save, args=(_PROD, session))
            signing_in.start()
            signing_in.join(timeout=10)
            assert not signing_in.is_alive(), 'the sign-in waited for create()'
            return _trial()

        assert session_cache.reuse_or_create_trial(_PROD, create) == (session, False, None)
        assert session_cache.load_credential(_PROD) == session

    def test_concurrent_callers_create_one_trial(self) -> None:
        """The site hands out a trial's API key once, so a second trial would replace the first one's record."""
        callers = 4
        barrier = threading.Barrier(callers)
        created: list[session_cache.Trial] = []

        def create() -> session_cache.Trial:
            # long enough for every caller to arrive while the first creation is in flight
            time.sleep(0.3)
            created.append(_trial(api_key=f'sk-{len(created)}'))
            return created[-1]

        def call(_i: int) -> session_cache.Session | session_cache.Trial:
            barrier.wait(timeout=10)
            return session_cache.reuse_or_create_trial(_PROD, create)[0]

        with ThreadPoolExecutor(max_workers=callers) as pool:
            answers = list(pool.map(call, range(callers)))

        assert len(created) == 1
        assert answers == created * callers

    def test_create_fails(self) -> None:
        """A failed create() leaves the cache as it was."""
        expired = _trial(expires_at=time.time() - 1)
        session_cache.save(_PROD, expired)

        def create() -> session_cache.Trial:
            raise excs.ExternalServiceError(excs.ErrorCode.RATE_LIMITED, 'none left')

        with pxt_raises(excs.ErrorCode.RATE_LIMITED, match='none left'):
            session_cache.reuse_or_create_trial(_PROD, create)
        assert session_cache.load_credential(_PROD) == expired


class TestExpiry:
    def test_usable(self) -> None:
        assert _session(expires_at=time.time() + 3600).is_usable()

    def test_expired(self) -> None:
        assert not _session(expires_at=time.time() - 1).is_usable()

    def test_skew(self) -> None:
        """It would likely expire in flight, and a 401 mid-command is worse than refreshing."""
        assert not _session(expires_at=time.time() + session_cache.EXPIRY_SKEW_S / 2).is_usable()

    def test_expires_in(self) -> None:
        now = time.time()
        assert _session(expires_at=now + 120).expires_in(now) == pytest.approx(120, abs=1)

    def test_can_refresh(self) -> None:
        assert not _session(refresh_token=None).can_refresh()
        assert not _session(client_id='').can_refresh()
        assert _session().can_refresh()


class TestClear:
    def test_clear_one(self) -> None:
        session_cache.save(_PROD, _session())
        session_cache.save(_DEV, _session())

        assert session_cache.clear(_PROD) is True
        assert session_cache.load(_PROD) is None
        assert session_cache.load(_DEV) is not None

    def test_clear_all(self) -> None:
        session_cache.save(_PROD, _session())
        session_cache.save(_DEV, _session())

        assert session_cache.clear() is True
        assert session_cache.load(_PROD) is None
        assert session_cache.load(_DEV) is None

    def test_clear_absent(self) -> None:
        assert session_cache.clear(_PROD) is False


class TestFileSafety:
    @pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX permissions')
    def test_private_on_posix(self) -> None:
        session_cache.save(_PROD, _session())

        assert stat.S_IMODE(_cache_file().stat().st_mode) == 0o600
        assert stat.S_IMODE(_cache_file().parent.stat().st_mode) == 0o700

    @pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX permissions')
    def test_refuses_readable_by_others(self) -> None:
        """A token another user could have copied is not sent, and signing out and in again replaces it.

        Signing out still reads it, for the session id that signs the browser out.
        """
        session_cache.save(_PROD, _session())
        _cache_file().chmod(0o644)

        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='other users'):
            session_cache.load(_PROD)
        assert session_cache.load_for_sign_out(_PROD).access_token == 'at'
        assert session_cache.clear() is True

        session_cache.save(_PROD, _session())
        assert stat.S_IMODE(_cache_file().stat().st_mode) == 0o600
        assert session_cache.load(_PROD) is not None

    @pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX permissions')
    def test_readable_by_others_keeps_no_session(self) -> None:
        """Signing in or out of one control plane carries no other session out of a file other users can read.

        Another user could have copied those tokens; rewritten into a private file, they would be usable again.
        """
        session_cache.save(_PROD, _session())
        session_cache.save(_DEV, _session(access_token='dev'))
        _cache_file().chmod(0o644)

        session_cache.save(_PROD, _session(access_token='new'))
        assert stat.S_IMODE(_cache_file().stat().st_mode) == 0o600
        assert session_cache.load(_PROD).access_token == 'new'
        assert session_cache.load(_DEV) is None

        session_cache.save(_DEV, _session(access_token='dev'))
        _cache_file().chmod(0o644)
        assert session_cache.clear(_PROD) is True
        assert not _cache_file().exists()

    @pytest.mark.parametrize('content', [b'{not json', b'["a list"]', b'', b'\xff\xfe\x00'])
    def test_corrupt_file(self, content: bytes) -> None:
        """An unreadable file is reported, a new sign-in replaces it, and signing out deletes it."""
        _write_cache_file(content)

        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='is unreadable'):
            session_cache.load(_PROD)
        assert session_cache.load_for_sign_out(_PROD) is None

        session_cache.save(_PROD, _session(access_token='new'))
        assert session_cache.load(_PROD).access_token == 'new'

        _write_cache_file(content)
        assert session_cache.clear(_PROD) is True
        assert not _cache_file().exists()
        assert session_cache.load(_PROD) is None

    @pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX permissions')
    @pytest.mark.skipif(os.name == 'posix' and os.geteuid() == 0, reason='root can read a file whatever its mode')
    def test_unreadable_file(self) -> None:
        """A file its owner cannot read is reported like a corrupt one.

        A new sign-in replaces it, and signing out deletes it.
        """
        session_cache.save(_PROD, _session())
        _cache_file().chmod(0o000)

        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='is unreadable'):
            session_cache.load(_PROD)
        assert session_cache.load_for_sign_out(_PROD) is None

        session_cache.save(_PROD, _session(access_token='new'))
        assert session_cache.load(_PROD).access_token == 'new'

        _cache_file().chmod(0o000)
        assert session_cache.clear(_PROD) is True
        assert not _cache_file().exists()

    @pytest.mark.parametrize(
        'record',
        [
            'not a record',
            {'access_token': 'at'},
            {'access_token': 'at', 'expires_at': 'tomorrow'},
            {'access_token': 'at', 'expires_at': True},
            {'access_token': 7, 'expires_at': 0},
            {'access_token': 'at', 'expires_at': 0, 'refresh_token': 7},
            {'access_token': 'at', 'expires_at': 0, 'email': ['a@b.c']},
        ],
    )
    def test_invalid_record(self, record: Any) -> None:
        """A record that is not a session is reported like an unreadable file, and leaves the others readable.

        Signing out removes it, and a new sign-in replaces it.
        """
        _write_cache_file(json.dumps({_PROD: record, _DEV: {'access_token': 'dev', 'expires_at': 0}}).encode())

        with pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='is unreadable'):
            session_cache.load(_PROD)
        assert session_cache.load_for_sign_out(_PROD) is None
        assert session_cache.load(_DEV).access_token == 'dev'

        assert session_cache.clear(_PROD) is True
        assert session_cache.load(_PROD) is None

        _write_cache_file(json.dumps({_PROD: record}).encode())
        session_cache.save(_PROD, _session(access_token='new'))
        assert session_cache.load(_PROD).access_token == 'new'

    def test_windows_mode_semantics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Windows reports a writable file as 0o666, and before Python 3.13 has no os.fchmod()."""
        monkeypatch.setattr(session_cache, '_POSIX', False)
        monkeypatch.delattr(os, 'fchmod', raising=False)

        session_cache.save(_PROD, _session(access_token='first'))
        _cache_file().chmod(0o666)
        assert session_cache.load(_PROD).access_token == 'first'

        session_cache.save(_PROD, _session(access_token='second'))
        _cache_file().chmod(0o666)
        assert session_cache.load(_PROD).access_token == 'second'

        assert session_cache.clear(_PROD) is True
        assert session_cache.load(_PROD) is None


class TestCredentialChoice:
    """Which credential a command sends, and where it came from."""

    def test_api_key_outranks_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Setting a key is the explicit choice, and what CI runs on."""
        monkeypatch.setenv('PIXELTABLE_API_KEY', 'sk-test')
        session_cache.save(management_client.api_url(), _session())

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value) == ('api_key', 'sk-test')
        assert 'PIXELTABLE_API_KEY' in cred.source

    def test_api_key_from_config_file(self) -> None:
        """The source says "the Pixeltable config file" rather than its path, which is under the Pixeltable home."""
        Config.get().config_file.write_text('[pixeltable]\napi_key = "sk-file"\n', encoding='utf-8')
        Config.init(reinit=True, project_root=Config.get().project_root)

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value, cred.source) == ('api_key', 'sk-file', 'api_key in the Pixeltable config file')

    @pytest.mark.parametrize('env_key', ['sk-env', 'sk-init'])
    def test_api_key_from_pxt_init(self, monkeypatch: pytest.MonkeyPatch, env_key: str) -> None:
        """A pxt.init() override outranks the environment variable, so the source names it, not the variable,
        even when both hold the same key: removing the variable would change nothing."""
        monkeypatch.setenv('PIXELTABLE_API_KEY', env_key)
        Config.init({'pixeltable.api_key': 'sk-init'}, reinit=True, project_root=Config.get().project_root)

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value, cred.source) == ('api_key', 'sk-init', 'pxt.init()')

    def test_session_without_key(self) -> None:
        session_cache.save(management_client.api_url(), _session(access_token='session-token'))

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value) == ('session', 'session-token')

    def test_session_with_wrong_types(self) -> None:
        """A string in expires_at is reported as an unreadable sign-in, with the way out, and not as a TypeError."""
        record = {'access_token': 'at', 'expires_at': 'tomorrow', 'refresh_token': 'rt', 'client_id': 'client_01TEST'}
        _write_cache_file(json.dumps({management_client.api_url(): record}).encode())

        with pxt_raises(
            excs.ErrorCode.MISSING_CREDENTIALS, match=r'is unreadable, so it was not used\. Run `pxt logout`, then'
        ):
            management_client.resolve('reach Pixeltable Cloud')

    def test_trial_without_key(self) -> None:
        session_cache.save(management_client.api_url(), _trial(api_key='sk-trial'))

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value, cred.header()) == ('trial', 'sk-trial', {'X-api-key': 'sk-trial'})
        assert cred.source == f'your `pxt new` trial for {management_client.api_url()}'

    def test_api_key_outranks_trial(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('PIXELTABLE_API_KEY', 'sk-test')
        session_cache.save(management_client.api_url(), _trial())

        cred = management_client.configured_credential()

        assert cred is not None
        assert (cred.kind, cred.value) == ('api_key', 'sk-test')

    def test_neither(self) -> None:
        assert management_client.configured_credential() is None

    def test_no_credential(self) -> None:
        """The error says what the credential was for, and every way to provide one, without a home path."""
        with pxt_raises(
            excs.ErrorCode.MISSING_CREDENTIALS,
            match=r'API key or sign-in is required to reach the home bucket\.',
            guide='cloud',
        ) as info:
            management_client.resolve('reach the home bucket')
        message = info.value.message
        assert str(Config.get().home) not in message, message
        for way_out in ('pxt login', 'pxt new', 'PIXELTABLE_API_KEY', 'api_key'):
            assert way_out in message, message
        assert 'os.environ' not in message, message
