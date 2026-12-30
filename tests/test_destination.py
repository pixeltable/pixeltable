from __future__ import annotations

import errno
import io
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import PIL.Image
import pytest
import requests

import pixeltable as pxt
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.exec import CellMaterializationNode, cell_reconstruction_node
from pixeltable.functions.net import presigned_url
from pixeltable.functions.video import extract_frame
from pixeltable.utils.filecache import FileCache
from pixeltable.utils.local_store import LocalStore, TempStore
from pixeltable.utils.object_stores import FileDestination, ObjectOps, ObjectPath, StorageTarget

from .utils import (
    DatabaseRoot,
    check_media_store_count,
    get_audio_files,
    get_image_files,
    get_video_files,
    home_bucket_uri,
    pxt_raises,
    rerun_on_network_error,
    skip_test_if_not_installed,
    validate_update_status,
)


@rerun_on_network_error()
class TestDestination:
    # The destinations exercised below, each mapped to its parametrization. Every target other than
    # LOCAL_STORE talks to an external object store, so those params are marked skip_merge_queue.
    TESTED_DESTINATIONS: ClassVar[dict[StorageTarget, object]] = {
        StorageTarget.AZURE_STORE: pytest.param(StorageTarget.AZURE_STORE, marks=pytest.mark.skip_merge_queue),
        StorageTarget.B2_STORE: pytest.param(StorageTarget.B2_STORE, marks=pytest.mark.skip_merge_queue),
        StorageTarget.GCS_STORE: pytest.param(StorageTarget.GCS_STORE, marks=pytest.mark.skip_merge_queue),
        StorageTarget.LOCAL_STORE: pytest.param(StorageTarget.LOCAL_STORE),
        StorageTarget.PIXELTABLE_STORE: pytest.param(
            StorageTarget.PIXELTABLE_STORE, marks=pytest.mark.skip_merge_queue
        ),
        StorageTarget.R2_STORE: pytest.param(StorageTarget.R2_STORE, marks=pytest.mark.skip_merge_queue),
        StorageTarget.S3_STORE: pytest.param(StorageTarget.S3_STORE, marks=pytest.mark.skip_merge_queue),
        StorageTarget.TIGRIS_STORE: pytest.param(StorageTarget.TIGRIS_STORE, marks=pytest.mark.skip_merge_queue),
    }

    @classmethod
    def resolve_destination_uri(cls, dest_id: StorageTarget, skip_on_failure: bool = True) -> str | None:
        assert dest_id in cls.TESTED_DESTINATIONS
        uri: str
        match dest_id:
            case StorageTarget.AZURE_STORE:
                uri = 'https://pixeltable1.blob.core.windows.net/pytest'
            case StorageTarget.B2_STORE:
                uri = 'https://s3.us-east-005.backblazeb2.com/pixeltable/pytest'
            case StorageTarget.GCS_STORE:
                if 'GOOGLE_APPLICATION_CREDENTIALS' not in os.environ:
                    if skip_on_failure:
                        pytest.skip('GOOGLE_APPLICATION_CREDENTIALS is not set')
                    return None
                uri = 'gs://pxt-gs-test/pytest'
            case StorageTarget.LOCAL_STORE:
                base_path = Config.get().home / 'test-dest'
                for i in range(1, 5):
                    (base_path / f'bucket{i}').mkdir(parents=True, exist_ok=True)
                uri = base_path.as_uri()
            case StorageTarget.S3_STORE:
                uri = 's3://pxt-test/pytest'
            case StorageTarget.R2_STORE:
                uri = 'https://ae60fad96d33636287c3b2e76b88241f.r2.cloudflarestorage.com/pxt-test/pytest'
            case StorageTarget.PIXELTABLE_STORE:
                uri = 'pxt://pixeltable:main/buckets/home/pytest'
            case StorageTarget.TIGRIS_STORE:
                uri = 'https://t3.storage.dev/pxt-test/pytest'

        try:
            ObjectOps.validate_destination(uri)
            return uri
        except Exception as exc:
            if skip_on_failure:
                pytest.skip(f'Destination {str(dest_id)!r} not reachable or not configured properly: {exc}')
            return None

    def test_dest_errors(self, db_root: DatabaseRoot, request: pytest.FixtureRequest) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_dest_errors'), schema={'img': pxt.Image | None})

        # destination type and scheme are checked regardless of the catalog kind
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='must be a string, a path, or a ConfigVar'):
            t.add_computed_column(img_rot=t.img.rotate(90), destination=27)
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be a valid reference to a supported'):
            t.add_computed_column(img_rot=t.img.rotate(90), destination='https://anything/')

        if db_root.id != 'local':
            # a hosted table has no client-accessible local store, so any local-filesystem destination is rejected
            # (before the more specific local-path checks below would apply)
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='not supported for a hosted table'):
                t.add_computed_column(img_rot=t.img.rotate(90), destination='tests/data/')
            return

        valid_dest = self.resolve_destination_uri(StorageTarget.LOCAL_STORE)
        assert valid_dest is not None
        # destination only applies to stored computed columns
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='only applies to stored computed columns'):
            t.add_computed_column(img_rot=t.img.rotate(90), stored=False, destination=valid_dest)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='only applies to stored computed columns'):
            _ = pxt.create_table(
                p('test_dest_bad'), schema={'img': {'type': pxt.Image | None, 'destination': f'{valid_dest}'}}
            )

        # a local destination inside the project directory is not allowed
        project_root: Path = request.getfixturevalue('project_env')
        in_project = project_root / 'media'
        in_project.mkdir()
        for dest in (str(in_project), in_project.as_uri(), project_root.as_uri(), str(project_root / 'missing')):
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='is inside the project directory'):
                t.add_computed_column(img_rot=t.img.rotate(90), destination=dest)
        # Yet a sibling directory to the project root is acceptable
        sibling = project_root.parent / f'{project_root.name}-media'
        sibling.mkdir()
        t.add_computed_column(img_sibling=t.img.rotate(90), destination=str(sibling))
        t.add_computed_column(img_dotdot=t.img.rotate(90), destination=str(project_root / '..' / sibling.name))

        # Test destination with a non-existent directory
        with pxt_raises(pxt.ErrorCode.STORAGE_NOT_FOUND, match='does not exist'):
            t.add_computed_column(img_rot=t.img.rotate(90), destination='non_existent_dir/img_rot')

        # Test destination with a file path instead of a directory
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be a directory, not a file'):
            t.add_computed_column(
                img_rot=t.img.rotate(90), destination='tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'
            )

    @pytest.mark.skip_merge_queue
    def test_invalid_bucket(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_invalid_dest'), schema={'img': pxt.Image | None})

        with pxt_raises(
            pxt.ErrorCode.STORAGE_NOT_FOUND,
            match="Client error while validating destination for column 'img_rot': "
            "Bucket 'pxt-test-not-a-bucket' not found",
        ):
            t.add_computed_column(img_rot=t.img.rotate(90), destination='s3://pxt-test-not-a-bucket/pytest')

        # The error message on this next one appears to vary by environment.
        msg1 = (
            r'Connection error while validating destination '
            r"'https://a711169187abcf395c01dca4390ee0ea.r2.cloudflarestorage.com/pxt-test/pytest/' "
            r"for column 'img_rot':"
        )
        msg2 = (
            r"Client error while validating destination for column 'img_rot': "
            r"Access denied to bucket 'pxt-test': Forbidden"
        )
        try:
            t.add_computed_column(
                img_rot=t.img.rotate(90),
                destination='https://a711169187abcf395c01dca4390ee0ea.r2.cloudflarestorage.com/pxt-test/pytest',
            )
            pytest.fail('Exception expected')
        except pxt.Error as e:
            assert e.error_code in (pxt.ErrorCode.PROVIDER_ERROR, pxt.ErrorCode.INSUFFICIENT_PRIVILEGES), (
                f'Unexpected error code: {e.error_code.name}'
            )
            assert re.search(f'{msg1}|{msg2}', str(e)), f'Unexpected message: {e}'

    def test_dest_parser(self, db_root: DatabaseRoot) -> None:
        a_name = 'acct-name'
        o_name = 'obj-name'
        p_name1 = 'path-name'
        p_name2 = 'path-name/path2-name'
        for s in (
            's3://container',
            f'wasb://container@{a_name}.blob.core.windows.net',
            f'https://{a_name}.blob.core.windows.net/container',
            f'https://{a_name}.r2.cloudflarestorage.com/container',
            'https://s3.us-east-005.backblazeb2.com/container',
            'https://t3.storage.dev/container',
            'https://raw.github.com',
            'file://dir1/dir2/dir3',
            'dir1/dir2/dir3',
        ):
            for allow_obj_name in (False, True):
                ObjectPath.parse_object_storage_addr(s, allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/', allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + p_name1, allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + p_name1 + '/', allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + p_name2, allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + p_name2 + '/', allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + o_name, allow_obj_name)
                ObjectPath.parse_object_storage_addr(s + '/' + p_name2 + '/' + o_name, allow_obj_name)

        ObjectPath.parse_object_storage_addr(
            'https://raw.github.com/pixeltable/pixeltable/main/docs/resources/images/000000000030.jpg',
            allow_obj_name=True,
        )

        ObjectPath.parse_object_storage_addr('file://dir1/dir2/dir3', allow_obj_name=False)
        ObjectPath.parse_object_storage_addr(f'file://dir1/dir2/dir3/{o_name}', allow_obj_name=True)
        ObjectPath.parse_object_storage_addr(f'dir2/dir3/{o_name}', allow_obj_name=True)

        # pxtfs:// home bucket URIs
        soa = ObjectPath.parse_object_storage_addr('pxtfs://myorg:mydb/home', allow_obj_name=False)
        assert soa.storage_target == StorageTarget.PIXELTABLE_STORE
        assert soa.account == 'myorg'
        assert soa.account_extension == 'mydb'
        assert soa.container == 'home'

        soa = ObjectPath.parse_object_storage_addr('pxtfs://myorg:mydb/home/media/images', allow_obj_name=False)
        assert soa.storage_target == StorageTarget.PIXELTABLE_STORE
        assert soa.container == 'home'

        soa = ObjectPath.parse_object_storage_addr(f'pxtfs://org:db/home/{p_name2}/{o_name}', allow_obj_name=True)
        assert soa.storage_target == StorageTarget.PIXELTABLE_STORE
        assert soa.container == 'home'
        assert soa.has_object
        assert soa.object_name == o_name
        assert soa.prefix == f'{p_name2}/'
        assert soa.account == 'org'
        assert soa.account_extension == 'db'

        # Negative cases for pxtfs:// uris
        with pytest.raises(ValueError, match='Invalid pxtfs:// store URI'):
            ObjectPath.parse_object_storage_addr('pxtfs://orgonly/home', allow_obj_name=False)

        with pytest.raises(ValueError, match='Invalid pxtfs:// store URI'):
            ObjectPath.parse_object_storage_addr('pxtfs://:db/home', allow_obj_name=False)

        with pytest.raises(ValueError, match='Invalid pxtfs:// store URI'):
            ObjectPath.parse_object_storage_addr('pxtfs://org:/home', allow_obj_name=False)

        with pytest.raises(ValueError, match='Invalid pxtfs:// store URI'):
            ObjectPath.parse_object_storage_addr('pxtfs://org:db/notbucket', allow_obj_name=False)

        with pytest.raises(ValueError, match='Invalid pxtfs:// store URI'):
            ObjectPath.parse_object_storage_addr('pxtfs://org:db/homebucket', allow_obj_name=False)

    def test_dest_parser_pxt_buckets(self) -> None:
        """pxt://org:db/buckets/home[/key] is the address pxtfs://org:db/home[/key] names, and both spellings give the
        pxt:// one."""
        # keys are opaque: an object key may hold colons and dots, which a catalog path would read as a version
        # and a dotted path
        for path in (
            '',
            '/',
            '/media/images',
            '/media/images/',
            '/media/images/img.jpg',
            '/9f3a/2026-09-01T10:30:00Z.mp4',
        ):
            for allow_obj_name in (False, True):
                pxtfs = ObjectPath.parse_object_storage_addr(f'pxtfs://org:db/home{path}', allow_obj_name)
                pxt = ObjectPath.parse_object_storage_addr(f'pxt://org:db/buckets/home{path}', allow_obj_name)
                assert pxt == pxtfs, path

        soa = ObjectPath.parse_object_storage_addr(
            'pxt://org:db/buckets/home/9f3a/2026-09-01T10:30:00Z.mp4', allow_obj_name=True
        )
        assert soa.storage_target == StorageTarget.PIXELTABLE_STORE
        assert soa.scheme == 'pxt'
        assert (soa.account, soa.account_extension, soa.container) == ('org', 'db', 'home')
        assert soa.key == '9f3a/2026-09-01T10:30:00Z.mp4'
        assert soa.prefix == '9f3a/'
        assert soa.object_name == '2026-09-01T10:30:00Z.mp4'

        # the uris a store writes start from the pxt:// spelling, whichever spelling named the store
        for uri in ('pxtfs://org:db/home/media', 'pxt://org:db/buckets/home/media'):
            soa = ObjectPath.parse_object_storage_addr(uri, allow_obj_name=False)
            assert soa.container_free_uri == 'pxt://org:db/buckets/'
            assert soa.prefix_free_uri == 'pxt://org:db/buckets/home/'
            assert soa.prefix == 'media/'

        # catalog paths share the scheme, so any pxt:// path outside buckets/home is refused
        for uri, match in (
            ('pxt://org:db/dir/tbl', 'other pxt:// paths are catalog paths'),
            ('pxt://org:db', 'other pxt:// paths are catalog paths'),
            ('pxt://org:db/home', 'other pxt:// paths are catalog paths'),
            ('pxt://org:db/buckets:1', 'other pxt:// paths are catalog paths'),
            ('pxt://org:db/buckets', 'bucket segment is required'),
            ('pxt://org:db/buckets/notbucket', "only 'home' bucket is supported"),
            ('pxt://org:db/buckets/homebucket/x.jpg', "only 'home' bucket is supported"),
            ('pxt://orgonly/buckets/home', "netloc must be 'org:db'"),
        ):
            for allow_obj_name in (False, True):
                with pytest.raises(ValueError, match=f'Invalid pxt:// store URI .*{match}'):
                    ObjectPath.parse_object_storage_addr(uri, allow_obj_name)

    def test_canonical_uri(self) -> None:
        """A home-bucket address in either spelling comes back as pxt://; any other uri comes back as given."""
        for uri, expected in (
            ('pxtfs://org:db/home', 'pxt://org:db/buckets/home'),
            ('pxtfs://org:db/home/', 'pxt://org:db/buckets/home'),
            ('pxtfs://org:db/home/media/', 'pxt://org:db/buckets/home/media/'),
            (
                'PXTFS://org:db/home/9f3a/2026-09-01T10:30:00Z.mp4',
                'pxt://org:db/buckets/home/9f3a/2026-09-01T10:30:00Z.mp4',
            ),
            ('pxt://org:db/buckets/home/media', 'pxt://org:db/buckets/home/media'),
            ('pxtfs://orgonly/home', 'pxtfs://orgonly/home'),
            ('pxt://org:db/dir/tbl', 'pxt://org:db/dir/tbl'),
            ('s3://bucket/media', 's3://bucket/media'),
            ('$media_dest', '$media_dest'),
        ):
            assert ObjectPath.canonical_uri(uri) == expected, uri

    @pytest.mark.parametrize('dest_id', TESTED_DESTINATIONS.values())
    def test_destination(self, db_root: DatabaseRoot, dest_id: StorageTarget) -> None:
        """Test various media destinations."""
        if db_root.id != 'local' and dest_id == StorageTarget.LOCAL_STORE:
            pytest.skip(
                'a local-filesystem destination is not valid for a hosted table: the daemon keeps media in '
                'its media dir or an external store, never a local path'
            )
        p = db_root.make_catalog_path
        from pixeltable.utils.pxt_store import PxtStore
        from pixeltable.utils.s3_store import S3Store

        dest_uri = self.resolve_destination_uri(dest_id)

        dest1_uri = f'{dest_uri}/bucket1'
        dest2_uri = f'{dest_uri}/bucket2'

        t = pxt.create_table(p('test_dest'), schema={'img': pxt.Image | None})
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        t.add_computed_column(img_rot1=t.img.rotate(90), destination=None)
        t.add_computed_column(img_rot2=t.img.rotate(180), destination=dest1_uri)
        t.add_computed_column(img_rot3=t.img.rotate(270), destination=dest2_uri)
        print(t.collect())
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        r = t.collect()
        print(r)

        r_dest = t.select(t.img.fileurl, t.img_rot1.fileurl, t.img_rot2.fileurl, t.img_rot3.fileurl).collect()
        print(r_dest)

        # img_rot1 (destination=None) goes to the catalog's default store; img_rot2/3 to the explicit (shared) dests.
        # img is inserted from local file paths: referenced in place locally, but over the proxy each insert ships
        # the file and persists it in the daemon's default store, so the default store also holds one img per row.
        shipped_per_insert = 1 if db_root.id == 'proxy' else 0
        check_media_store_count(t, 2 + 2 * shipped_per_insert, db_root, default_output_dest=True)
        assert ObjectOps.count(t._id, dest=dest1_uri) == 2
        assert ObjectOps.count(t._id, dest=dest2_uri) == 2

        check_media_store_count(t, 1, db_root, tbl_version=2, default_output_dest=True)
        assert ObjectOps.count(t._id, 3, dest=dest1_uri) == 1
        assert ObjectOps.count(t._id, 4, dest=dest2_uri) == 1

        check_media_store_count(t, 1 + shipped_per_insert, db_root, tbl_version=5, default_output_dest=True)
        assert ObjectOps.count(t._id, 5, dest=dest1_uri) == 1
        assert ObjectOps.count(t._id, 5, dest=dest2_uri) == 1

        # Test that we can list objects in the destination
        uris = ObjectOps.list_uris(dest1_uri, n_max=10)
        assert len(uris) >= 2

        # Verify Content-Type is set correctly for S3-compatible stores
        if dest_id in (
            StorageTarget.S3_STORE,
            StorageTarget.R2_STORE,
            StorageTarget.B2_STORE,
            StorageTarget.TIGRIS_STORE,
            StorageTarget.PIXELTABLE_STORE,
        ):
            res = t.select(dest1=t.img_rot2.fileurl, dest2=t.img_rot3.fileurl).collect()
            for dest_uri, col_name in ((dest1_uri, 'dest1'), (dest2_uri, 'dest2')):
                store = ObjectOps.get_store(dest_uri, allow_obj_name=False)
                if dest_id == StorageTarget.PIXELTABLE_STORE:
                    assert isinstance(store, PxtStore)
                    store = store._store
                assert isinstance(store, S3Store)
                for d in res[col_name]:
                    addr = ObjectPath.parse_object_storage_addr(d, allow_obj_name=True)
                    content_type = store.get_object_content_type(addr.key)
                    assert content_type == 'image/jpeg', content_type

        # Ensure that all media is removed when the table is dropped
        save_id = t._id
        pxt.drop_table(t)

        check_media_store_count(t, 0, db_root, default_output_dest=True)
        assert ObjectOps.count(save_id, dest=dest1_uri) == 0
        assert ObjectOps.count(save_id, dest=dest2_uri) == 0

    @pytest.mark.parametrize('dest_id', TESTED_DESTINATIONS.values())
    def test_dest_two_copies(self, db_root: DatabaseRoot, dest_id: StorageTarget) -> None:
        """Test destination with two Stores receiving copies of the same computed image"""
        if db_root.id != 'local' and dest_id == StorageTarget.LOCAL_STORE:
            pytest.skip(
                'a local-filesystem destination is not valid for a hosted table: the daemon keeps media in '
                'its media dir or an external store, never a local path'
            )
        p = db_root.make_catalog_path
        dest_uri = self.resolve_destination_uri(dest_id)

        dest1_uri = f'{dest_uri}/bucket1'
        dest2_uri = f'{dest_uri}/bucket2'

        t = pxt.create_table(p('test_dest'), schema={'img': pxt.Image | None})
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        t.add_computed_column(img_rot1=t.img.rotate(90), destination=None)
        t.add_computed_column(img_rot2=t.img.rotate(90), destination=dest1_uri)
        t.add_computed_column(img_rot3=t.img.rotate(90), destination=dest2_uri)
        t.add_computed_column(img_rot4=t.img.rotate(90), destination=dest2_uri)  # Try to copy twice to the same dest
        print(t.collect())
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        r = t.collect()
        print(r)

        r_dest = t.select(t.img_rot1.fileurl, t.img_rot2.fileurl, t.img_rot3.fileurl, t.img_rot4.fileurl).collect()
        print(r_dest)

        assert len(r) == 2
        # img_rot1 (destination=None) goes to the default store, one per row; over the proxy that store also holds
        # each input img, shipped and persisted there (local references the source files in place)
        shipped_imgs = len(r) if db_root.id == 'proxy' else 0
        check_media_store_count(t, len(r) + shipped_imgs, db_root, default_output_dest=True)
        assert len(r) == ObjectOps.count(t._id, dest=dest1_uri)

        # The outcome of this test is unusual:
        # When the column img_rot4 is ADDED, the computed result for existing rows is not identified
        # as a duplicate, so it is double copied to the destination.
        # When new rows are INSERTED, the results and destinations for img_rot3 and img_rot4 are identified
        # as duplicates, so they are not double copied to the destination.
        assert len(r) + 1 == ObjectOps.count(t._id, dest=dest2_uri)

    @pytest.mark.db_roots('local', reason='media destination/object-store internals')
    def test_dest_local_copy(self, uses_db: None) -> None:
        """Test destination attempting to copy a local file to another destination"""

        # Create valid local file Paths and URIs for images
        dest_uri = self.resolve_destination_uri(StorageTarget.LOCAL_STORE)
        dest1_uri = f'{dest_uri}/bucket1'

        # The intent of this test is to copy the same image to two different destinations
        t = pxt.create_table('test_dest', schema={'img': pxt.Image | None})
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        t.add_computed_column(img_rot1=t.img, destination=None)
        t.add_computed_column(img_rot2=t.img, destination=dest1_uri)
        print(t.collect())
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        r = t.collect()
        print(r)

        r_dest = t.select(t.img.fileurl, t.img_rot1.fileurl, t.img_rot2.fileurl).collect()
        print(r_dest)

        assert len(r) == 2

        if Env.get().default_output_media_dest is None:
            # Copying a local file to the LocalStore is not allowed
            assert ObjectOps.count(t._id, default_output_dest=True) == 0
        else:
            assert ObjectOps.count(t._id, default_output_dest=True) == len(r)

        # Ensure that local file is copied to a specified destination
        assert ObjectOps.count(t._id, dest=dest1_uri) == len(r)

    @staticmethod
    def _fail_local_puts(monkeypatch: pytest.MonkeyPatch, delayed_dest: str | None = None) -> None:
        def fail_put(self: LocalStore, src_path: Path, dest: FileDestination) -> str:
            if delayed_dest is not None and dest.url.startswith(delayed_dest):
                time.sleep(0.3)
            raise OSError('injected put failure')

        monkeypatch.setattr(LocalStore, 'move_local_file', fail_put)
        monkeypatch.setattr(LocalStore, 'copy_local_file', fail_put)

    @pytest.mark.db_roots('local', reason='monkeypatches LocalStore in-process')
    def test_dest_put_failure(self, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        """A failed persist aborts under on_error='abort' and becomes a cell error under on_error='ignore'."""
        dest_uri = f'{self.resolve_destination_uri(StorageTarget.LOCAL_STORE)}/bucket1'
        t = pxt.create_table('test_dest_put_failure', schema={'img': pxt.Image | None})
        t.add_computed_column(img_rot=t.img.rotate(90), destination=dest_uri)
        self._fail_local_puts(monkeypatch)

        rows = [{'img': get_image_files()[0]}]
        msg = "Error while saving column 'img_rot': OSError"
        with pxt_raises(pxt.ErrorCode.STORE_UNAVAILABLE, match=re.escape(msg)) as exc_info:
            t.insert(rows)
        assert exc_info.value.message == msg
        assert exc_info.value.detail == 'injected put failure'

        status = t.insert(rows, on_error='ignore')
        assert status.num_rows == 1
        assert status.num_excs >= 1
        assert 'test_dest_put_failure.img_rot' in status.cols_with_excs

        res = t.select(msg=t.img_rot.errormsg, url=t.img_rot.fileurl).collect()
        assert len(res) == 1
        assert res[0]['msg'] == f'{msg}\ninjected put failure'
        assert res[0]['url'] is None
        assert ObjectOps.count(t._id, dest=dest_uri) == 0
        assert TempStore.count(t._id) == 0

    @pytest.mark.db_roots('local', reason='monkeypatches LocalStore in-process')
    def test_dest_put_failure_shared_dependent(self, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        """Two persists failing in one row propagate to their common dependent without colliding."""
        dest_uri = f'{self.resolve_destination_uri(StorageTarget.LOCAL_STORE)}/bucket1'
        t = pxt.create_table('test_dest_put_failure_shared', schema={'img': pxt.Image | None})
        t.add_computed_column(rot90=t.img.rotate(90), destination=dest_uri)
        t.add_computed_column(rot180=t.img.rotate(180), destination=dest_uri)
        t.add_computed_column(widths=t.rot90.width + t.rot180.width)
        self._fail_local_puts(monkeypatch)

        status = t.insert([{'img': get_image_files()[0]}], on_error='ignore')
        assert status.num_rows == 1
        assert set(status.cols_with_excs) == {
            'test_dest_put_failure_shared.rot90',
            'test_dest_put_failure_shared.rot180',
            'test_dest_put_failure_shared.widths',
        }
        assert t.where(t.widths.errortype != None).count() == 1

    @pytest.mark.db_roots('local', reason='monkeypatches LocalStore in-process')
    def test_dest_put_failure_chained(self, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        """A column that already has an exception from its dependency can still fail its own persist."""
        base_uri = self.resolve_destination_uri(StorageTarget.LOCAL_STORE)
        t = pxt.create_table('test_dest_put_failure_chained', schema={'img': pxt.Image | None})
        t.add_computed_column(rot1=t.img.rotate(90), destination=f'{base_uri}/bucket1')
        t.add_computed_column(rot2=t.rot1.rotate(90), destination=f'{base_uri}/bucket2')
        # delaying the put for rot2 lets the exception from rot1 reach rot2 first
        self._fail_local_puts(monkeypatch, delayed_dest=f'{base_uri}/bucket2')

        status = t.insert([{'img': get_image_files()[0]}], on_error='ignore')
        assert status.num_rows == 1
        assert set(status.cols_with_excs) == {
            'test_dest_put_failure_chained.rot1',
            'test_dest_put_failure_chained.rot2',
        }
        assert t.where(t.rot2.errortype != None).count() == 1

    @pytest.mark.db_roots('local', reason='media destination/object-store internals')
    def test_dest_cross_device_move(self, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        """A destination on another filesystem than the TempStore falls back from rename to copy."""
        dest_uri = self.resolve_destination_uri(StorageTarget.LOCAL_STORE)
        store = ObjectOps.get_store(f'{dest_uri}/bucket1', False)

        src_path = TempStore.create_path(extension='.bin')
        src_path.write_bytes(b'cross-device payload')
        dest = store.resolve_destination(uuid.uuid4(), 0, 0, ext=src_path.suffix)

        def rename_exdev(self: Path, target: object) -> None:
            raise OSError(errno.EXDEV, 'Invalid cross-device link')

        monkeypatch.setattr(Path, 'rename', rename_exdev)
        url = ObjectOps.put_file_resolved(store, src_path, dest, relocate_or_delete=True)

        assert url == dest.url
        assert dest.local_path.read_bytes() == b'cross-device payload'
        assert not src_path.exists()

    @pytest.mark.skip_merge_queue
    def test_dest_all(self, db_root: DatabaseRoot) -> None:
        """Test destination with all available storage targets"""
        p = db_root.make_catalog_path
        dest_uris = tuple(self.resolve_destination_uri(dest_id) + '/bucket1' for dest_id in self.TESTED_DESTINATIONS)

        t = pxt.create_table(p('test_dest'), schema={'img': pxt.Image | None})
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        for i, (dest_id, dest_uri) in enumerate(zip(self.TESTED_DESTINATIONS, dest_uris, strict=True)):
            t.add_computed_column(**{f'img_rot_{dest_id}': t.img.rotate(30 * i)}, destination=dest_uri)
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])

        assert t.count() == 2

        # Query: verify original fileurls
        r_dest = t.select(
            t.img.fileurl, *[t[f'img_rot_{dest_id}'].fileurl for dest_id in self.TESTED_DESTINATIONS]
        ).collect()

        # Verify r_dest structure
        assert len(r_dest) == 2, f'Expected 2 rows, got {len(r_dest)}'

        # Validate that files belong to their destinations
        # Column 0 is input fileurl, columns 1+ are destination fileurls in TESTED_DESTINATIONS order
        dest_id_to_uri = dict(zip(self.TESTED_DESTINATIONS, dest_uris, strict=True))
        num_rows = len(r_dest)

        for row_idx in range(num_rows):
            # Column 0 is input fileurl (skip validation for input)
            # Columns 1+ correspond to destinations in TESTED_DESTINATIONS order
            for col_idx, dest_id in enumerate(self.TESTED_DESTINATIONS, start=1):
                expected_dest_uri = dest_id_to_uri[dest_id]
                # Access column by index: col_idx corresponds to dest_id
                col_name = list(r_dest.schema.keys())[col_idx]
                rotated_image_destination_url = r_dest[col_name][row_idx]

                # Parse the destination URL to verify it belongs to the expected destination
                destination_soa = ObjectPath.parse_object_storage_addr(
                    rotated_image_destination_url, allow_obj_name=True
                )

                # Verify the destination URL belongs to the expected destination
                assert destination_soa.storage_target == dest_id, (
                    f'Destination URL for {dest_id} should have storage_target {dest_id}, '
                    f'got {destination_soa.storage_target}'
                )

                # Check that the container/bucket matches the expected destination
                if destination_soa.container:
                    # Extract container from expected_dest_uri for comparison
                    expected_soa = ObjectPath.parse_object_storage_addr(expected_dest_uri, allow_obj_name=False)
                    assert destination_soa.container == expected_soa.container, (
                        f'Container {destination_soa.container} does not match expected container '
                        f'{expected_soa.container} for {dest_id}'
                    )

                # For local store, verify it's a file: URL
                if dest_id == StorageTarget.LOCAL_STORE:
                    assert rotated_image_destination_url.startswith('file:'), (
                        f'Local store URL should start with file:, got {rotated_image_destination_url}'
                    )

        for uri in dest_uris:
            assert ObjectOps.count(t._id, dest=uri) == 2

        for uri in dest_uris:
            object_list = ObjectOps.list_uris(uri, n_max=20)
            assert len(object_list) >= 2

        pxt.drop_table(t)
        for uri in dest_uris:
            assert ObjectOps.count(t._id, dest=uri) == 0

    @pytest.mark.db_roots('cloud', reason='the home bucket default applies to a hosted database only')
    def test_home_bucket_default(self, db_root: DatabaseRoot) -> None:
        """Media that names no destination lands in the hosted database's home bucket; a column that names one goes
        there instead."""
        p = db_root.make_catalog_path
        home = home_bucket_uri(db_root.base_uri)
        elsewhere = f'{home}/elsewhere'
        t = pxt.create_table(
            p('home_default'), {'img': pxt.Image, 'video': pxt.Video | None, 'audio': pxt.Audio | None}
        )
        t.add_computed_column(rot=t.img.rotate(90))
        t.add_computed_column(frame=extract_frame(t.video, timestamp=0.0))
        t.add_computed_column(rot_elsewhere=t.img.rotate(180), destination=elsewhere)
        rows = [
            {'img': get_image_files()[0], 'video': get_video_files()[0], 'audio': get_audio_files()[0]},
            {'img': PIL.Image.new('RGB', (8, 6), color=(1, 2, 3))},
        ]
        validate_update_status(t.insert(rows), expected_rows=2)

        # the inserted files, the in-memory image and the computed media all sit under the table's prefix in the
        # bucket, so none of them is left under uploads/, whose objects expire
        tbl_prefix = ObjectPath.table_prefix(t._id)
        urls = t.select(t.img.fileurl, t.video.fileurl, t.audio.fileurl, t.rot.fileurl, t.frame.fileurl).collect()
        home_urls = [url for row in urls for url in row.values() if url is not None]
        assert len(home_urls) == 7, home_urls
        assert all(url.startswith(f'{home}/{tbl_prefix}/') for url in home_urls), home_urls
        elsewhere_urls = t.select(t.rot_elsewhere.fileurl).collect()['rot_elsewhere_fileurl']
        assert all(url.startswith(f'{elsewhere}/{tbl_prefix}/') for url in elsewhere_urls), elsewhere_urls
        assert ObjectOps.count(t._id, dest=home) == 7
        assert ObjectOps.count(t._id, dest=elsewhere) == 2

        # the cells read back from the bucket
        read = t.select(t.img, t.rot, t.rot_elsewhere, t.video, t.audio).collect()
        assert all(isinstance(row[col], PIL.Image.Image) for row in read for col in ('img', 'rot', 'rot_elsewhere'))
        assert (8, 6) in {row['img'].size for row in read}
        assert all(
            Path(row[col]).stat().st_size > 0 for row in read for col in ('video', 'audio') if row[col] is not None
        )

        save_id = t._id
        pxt.drop_table(t)
        assert ObjectOps.count(save_id, dest=home) == 0
        assert ObjectOps.count(save_id, dest=elsewhere) == 0

    CELL_FILES_SCHEMA: ClassVar[dict[str, Any]] = {
        'id': pxt.Int,
        'ar': pxt.Array | None,
        'bin': pxt.Binary | None,
        'j': pxt.Json | None,
    }

    @classmethod
    def check_cell_files(cls, t: pxt.Table, dest: str) -> None:
        """Insert array, binary and json values too large for the db column, and check that dest stores them."""
        rng = np.random.default_rng(0)

        def small_row(i: int) -> dict[str, Any]:
            return {
                'id': i,
                'ar': rng.random(1000, dtype=np.float32),
                'bin': rng.bytes(2**10),
                'j': {
                    'img': PIL.Image.new('RGB', (16, 8), color=(i, 2, 3)),
                    'ar': rng.random(100),
                    'bin': rng.bytes(600),
                },
            }

        large_ar = rng.random(CellMaterializationNode.MIN_FILE_SIZE // 4, dtype=np.float32)
        rows = [small_row(0), {'id': 1, 'ar': large_ar}, small_row(2)]
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        # the large array gets a file of its own, between those of its neighbors
        assert ObjectOps.count(t._id, dest=dest) == 3

        res = t.order_by(t.id).collect()
        for row, expected in zip(res, rows):
            assert np.array_equal(row['ar'], expected['ar'])
            assert row['bin'] == expected.get('bin')
            if expected.get('j') is None:
                assert row['j'] is None
                continue
            assert np.array_equal(row['j']['ar'], expected['j']['ar'])
            assert row['j']['bin'] == expected['j']['bin']
            assert isinstance(row['j']['img'], PIL.Image.Image) and row['j']['img'].size == (16, 8)
        # a json path reconstructs the objects it selects
        res = t.where(t.id != 1).order_by(t.id).select(ar=t.j.ar, img=t.j.img).collect()
        assert all(np.array_equal(row['ar'], expected['j']['ar']) for row, expected in zip(res, rows[::2]))
        assert all(isinstance(row['img'], PIL.Image.Image) for row in res)

    @pytest.mark.db_roots('cloud', reason='the home bucket default applies to a hosted database only')
    def test_home_bucket_cell_files(self, db_root: DatabaseRoot) -> None:
        """A hosted database keeps large array, binary and json values in its home bucket, not on its pod's disk."""
        home = home_bucket_uri(db_root.base_uri)
        t = pxt.create_table(db_root.make_catalog_path('home_cell_files'), self.CELL_FILES_SCHEMA)
        self.check_cell_files(t, home)

        tbl_id = t._id
        pxt.drop_table(t)
        assert ObjectOps.count(tbl_id, dest=home) == 0

    @pytest.mark.db_roots('local', reason='sets the cell materialization destination in-process')
    @pytest.mark.parametrize('dest_id', TESTED_DESTINATIONS.values())
    def test_cell_materialization_dest(
        self, monkeypatch: pytest.MonkeyPatch, uses_db: None, dest_id: StorageTarget
    ) -> None:
        """Large array, binary and json values go to Env.cell_materialization_dest, as they do for a hosted database."""
        dest = self.resolve_destination_uri(dest_id)
        assert dest is not None
        monkeypatch.setattr(Env.get(), '_cell_materialization_dest', dest)
        # reading a chunk doesn't depend on the file cache, which is smaller than the large array's chunk
        FileCache.get().set_capacity(2**20)
        num_tmp_files = TempStore.count()
        t = pxt.create_table('cell_files', self.CELL_FILES_SCHEMA)
        self.check_cell_files(t, dest)
        assert LocalStore(Env.get().media_dir).count(t._id) == 0
        # neither the uploads nor the downloads leave files behind
        assert TempStore.count() == num_tmp_files

        tbl_id = t._id
        pxt.drop_table(t)
        assert ObjectOps.count(tbl_id, dest=dest) == 0

    @pytest.mark.db_roots('local', reason='treats a local destination as remote in-process')
    def test_cell_files_remote_reads(self, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        """Queries download the chunks in a remote destination, and delete the downloads when done with them."""
        dest = self.resolve_destination_uri(StorageTarget.LOCAL_STORE)
        assert dest is not None
        monkeypatch.setattr(Env.get(), '_cell_materialization_dest', dest)

        # treat the chunks in dest as remote: reads download them instead of opening them in place
        parse_local_file_path = cell_reconstruction_node.parse_local_file_path
        download_threads: list[str] = []

        def parse_unless_dest(url: str) -> Path | None:
            return None if url.startswith(dest) else parse_local_file_path(url)

        def download(src_uri: str, dest_path: Path) -> None:
            src_path = parse_local_file_path(src_uri)
            assert src_path is not None
            shutil.copyfile(src_path, dest_path)
            download_threads.append(threading.current_thread().name)

        monkeypatch.setattr(cell_reconstruction_node, 'parse_local_file_path', parse_unless_dest)
        monkeypatch.setattr(ObjectOps, 'copy_object_to_local_file', staticmethod(download))
        FileCache.get().set_capacity(2**20)
        num_tmp_files = TempStore.count()

        t = pxt.create_table('cell_files', self.CELL_FILES_SCHEMA)
        self.check_cell_files(t, dest)
        # every download, including those for json paths, ran concurrently off the event loop
        assert len(download_threads) > 0
        assert all(name.startswith('pxt-chunk-download') for name in download_threads), download_threads
        assert TempStore.count() == num_tmp_files
        pxt.drop_table(t)

    @pytest.mark.db_roots('local', reason='media destination/object-store internals')
    @pytest.mark.skip_merge_queue
    def test_presigned_url_all_destinations(self, uses_db: None) -> None:
        """Test presigned_url UDF for all cloud storage destinations"""
        # Exclude LOCAL_STORE as it doesn't support presigned URLs
        cloud_destinations = [d for d in self.TESTED_DESTINATIONS if d != StorageTarget.LOCAL_STORE]

        # Filter out destinations that aren't configured or fail to resolve
        available_destinations: list[StorageTarget] = []
        dest_uris: list[str] = []
        for dest_id in cloud_destinations:
            uri = self.resolve_destination_uri(dest_id, skip_on_failure=False)
            if uri is not None:
                available_destinations.append(dest_id)
                dest_uris.append(uri + '/bucket1')
        print('available_destinations: ', available_destinations)
        if not available_destinations:
            pytest.skip('No cloud destinations are configured or reachable')

        t = pxt.create_table('test_presigned_url', schema={'img': pxt.Image | None})
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])
        for i, (dest_id, dest_uri) in enumerate(zip(available_destinations, dest_uris, strict=True)):
            t.add_computed_column(**{f'img_rot_{dest_id}': t.img.rotate(30 * i)}, destination=dest_uri)
        t.insert([{'img': 'tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG'}])

        assert t.count() == 2

        # Query with presigned URLs
        expiration_seconds = 300
        r_dest_with_presigned = t.select(
            t.img.fileurl,
            *[presigned_url(t[f'img_rot_{dest_id}'].fileurl, expiration_seconds) for dest_id in available_destinations],
        ).collect()

        # Validate presigned URLs - same structure as first query in test_dest_all
        # Column 0 is input fileurl, columns 1+ are presigned URLs in available_destinations order
        num_rows = len(r_dest_with_presigned)

        # Track download failures for presigned URLs
        download_failures: list[tuple[StorageTarget, str]] = []

        for row_idx in range(num_rows):
            # Column 0 is input fileurl (skip validation for input)
            # Columns 1+ correspond to destinations in available_destinations order
            for col_idx, dest_id in enumerate(available_destinations, start=1):
                col_name = list(r_dest_with_presigned.schema.keys())[col_idx]
                presigned_url_str = r_dest_with_presigned[col_name][row_idx]

                # Presigned URLs should be HTTP/HTTPS
                assert presigned_url_str.startswith('http://') or presigned_url_str.startswith('https://'), (
                    f'Presigned URL for {dest_id} should be HTTP/HTTPS, got {presigned_url_str}'
                )

                # Download and verify the presigned URL
                success, error_msg = self._download_presigned_urls(presigned_url_str, dest_id)
                if not success:
                    download_failures.append((dest_id, error_msg))

        # Fail test at the end if any downloads failed
        if download_failures:
            failure_summary = '\n'.join([f'{dest_id}: {error_msg}' for dest_id, error_msg in download_failures])
            pytest.fail(
                f'Failed to download presigned URLs for {len(download_failures)} destination(s):\n{failure_summary}'
            )

        pxt.drop_table(t)

    def _download_presigned_urls(self, presigned_url_str: str, dest_id: StorageTarget) -> tuple[bool, str]:
        """Download and verify a presigned URL using requests.get

        Returns:
            Tuple of (success: bool, error_message: str)
        """
        try:
            response = requests.get(presigned_url_str, timeout=10)
            if response.status_code != 200:
                error_msg = f'HTTP {response.status_code}'
                if response.text:
                    error_msg += f'\nResponse: {response.text}'
                return False, error_msg
            downloaded_data = response.content
            if len(downloaded_data) == 0:
                return False, 'Downloaded file is empty'
            return True, ''
        except requests.exceptions.RequestException as e:
            return False, f'Request exception: {e}'

    def __download_object(self, src_base: str, src_obj: str) -> None:
        """Test downloading a media object from a public Store"""
        src_uri = src_base + src_obj
        # Download a media object from Azure Blob Storage
        temp_path = TempStore.create_path()
        ObjectOps.copy_object_to_local_file(src_uri, temp_path)

        # Check that the file was downloaded successfully
        assert temp_path.exists()
        assert temp_path.stat().st_size > 0
        print(f'\nDownloaded: {temp_path}, {temp_path.stat().st_size}')

        # Clean up the temporary file
        temp_path.unlink()

        r = ObjectOps.list_objects(src_base, return_uri=True, n_max=20)
        print(f'List of objects in {src_base}:')
        for item in r:
            print(item)
        assert len(r) > 2

    PUBLIC_TEST_OBJECTS: ClassVar[dict[StorageTarget, tuple[str | None, str, str]]] = {
        # StorageTarget -> (optional module_name, src_base, src_obj)
        StorageTarget.AZURE_STORE: (
            'azure.storage.blob',
            'https://azureopendatastorage.blob.core.windows.net/mnist/',
            'train-images-idx3-ubyte.gz',
        ),
        StorageTarget.GCS_STORE: (
            'google.cloud.storage',
            'gs://hdrplusdata/',
            '20171106_subset/gallery_20171023/c483_20150901_105412_265.jpg',
        ),
        StorageTarget.S3_STORE: (None, 's3://open-images-dataset/validation/', '3c02ca9ec9b2b77b.jpg'),
    }

    @pytest.mark.db_roots('local', reason='media destination/object-store internals')
    @pytest.mark.skip_merge_queue
    @pytest.mark.parametrize('dest_id', PUBLIC_TEST_OBJECTS.keys())
    def test_public_download(self, uses_db: None, dest_id: StorageTarget) -> None:
        """Test downloading a media object from a public Store"""
        module_name, src_base, src_obj = self.PUBLIC_TEST_OBJECTS[dest_id]
        if module_name is not None:
            skip_test_if_not_installed(module_name)
        self.__download_object(src_base, src_obj)

    def test_http_download_retry(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        url = 'https://example.com/media/img.jpg'
        error_codes: list[int] = []
        attempts = 0

        def fake_urlopen(req: urllib.request.Request) -> io.BytesIO:
            nonlocal attempts
            attempts += 1
            if attempts <= len(error_codes):
                raise urllib.error.HTTPError(url, error_codes[attempts - 1], 'error', None, None)
            return io.BytesIO(b'payload')

        monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
        monkeypatch.setattr('time.sleep', lambda _: None)
        dest_path = tmp_path / 'img.jpg'

        # transient 429s followed by success: retried until the download succeeds
        error_codes = [429, 429]
        ObjectOps.copy_object_to_local_file(url, dest_path)
        assert attempts == 3
        assert dest_path.read_bytes() == b'payload'

        # persistent 429s: gives up after 4 attempts and reraises the original error
        error_codes = [429] * 10
        attempts = 0
        with pytest.raises(urllib.error.HTTPError):
            ObjectOps.copy_object_to_local_file(url, dest_path)
        assert attempts == 4

        # permanent error: not retried
        error_codes = [404]
        attempts = 0
        with pytest.raises(urllib.error.HTTPError):
            ObjectOps.copy_object_to_local_file(url, dest_path)
        assert attempts == 1

    def test_local_store_path_prefix(self, tmp_path: Path) -> None:
        base_dir = tmp_path / 'media'
        base_dir.mkdir()
        sibling_dir = tmp_path / 'media_src'
        sibling_dir.mkdir()

        inside = base_dir / 'sub' / 'img.jpg'
        sibling = sibling_dir / 'img.jpg'
        escaped = base_dir / '..' / 'media_src' / 'img.jpg'

        store = LocalStore(base_dir)
        assert store.contains_path(inside)
        assert not store.contains_path(sibling)
        assert not store.contains_path(escaped)

        assert store.resolve_url(inside.as_uri()) == inside
        assert store.resolve_url(sibling.as_uri()) is None
        assert store.resolve_url(escaped.as_uri()) is None
        assert store.resolve_url(None) is None
        assert store.resolve_url('https://example.com/img.jpg') is None
