import os
import platform
import re
import warnings
from collections import OrderedDict
from pathlib import Path

import pytest

import pixeltable as pxt
from pixeltable.env import Env
from pixeltable.utils.filecache import FileCache
from pixeltable.utils.local_store import TempStore

from .conftest import SampleFileServer
from .utils import get_image_files, pxt_raises

pytestmark = pytest.mark.db_roots('local', reason='inspects local FileCache internals')


class TestFileCache:
    # TODO: Understand why this test is flaky on Windows. (It appears to be a timing issue
    #     related to the Windows filesystem.)
    @pytest.mark.skipif(platform.system() == 'Windows', reason='Test is flaky on Windows')
    def test_eviction(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        # Set a very small cache size of 200 kiB for this test (the imagenette images are ~5-10 kiB each)
        fc = FileCache.get()
        test_capacity = 200 << 10
        fc.clear()
        fc.set_capacity(test_capacity)
        # disable the eviction lease so freshly-inserted files evict immediately, exercising pure LRU accounting
        fc.set_lease_seconds(0)

        # Construct image URLs
        image_files = get_image_files()[:50]
        image_urls = [sample_file_server.url(file) for file in image_files]

        # Initialize a table and a dict to separately track the LRU order
        t = pxt.create_table('images', {'index': pxt.Int | None, 'image': pxt.Image | None})
        lru_tracker: OrderedDict[int, tuple[str, int]] = OrderedDict()  # index -> (url, size)
        expected_cache_size = 0
        expected_num_evictions = 0

        for index, (file, url) in enumerate(zip(image_files, image_urls)):
            if index % 5 == 2:  # Arbitrary points in time at which to adjust the LRU order
                # Every so often, query the (expected) eldest item in the cache to adjust the (expected) eviction order
                eldest_index = next(iter(lru_tracker.keys()))
                _ = t.where(t.index == eldest_index).select(t.image.rotate(180)).collect()
                lru_tracker.move_to_end(eldest_index)
            t.insert(index=index, image=url)
            file_info = os.stat(file)
            lru_tracker[index] = (url, file_info.st_size)
            expected_cache_size += file_info.st_size
            while expected_cache_size > test_capacity:
                _, (_, size) = lru_tracker.popitem(last=False)
                expected_cache_size -= size
                expected_num_evictions += 1
            assert fc.num_files() == len(lru_tracker)
            assert fc.total_size == expected_cache_size
            assert fc.num_evictions == expected_num_evictions

        assert fc.num_evictions > 0  # Sanity check that the test actually did something

        # Inspect the physical cache directory and ensure that its contents match the cache state
        files = list(Env.get().file_cache_dir.glob('*.JPEG'))
        assert len(files) == len(lru_tracker)
        assert sum(f.stat().st_size for f in files) == expected_cache_size

        # The file cache uses last modified time to track recency. If we order the directory contents by last
        # modified time, we should get an exact match vs. the LRU tracker.
        files.sort(key=lambda f: f.stat().st_mtime)
        assert [f.stat().st_size for f in files] == [size for _, size in lru_tracker.values()]

        # Re-insert some images and check that we get a "previously evicted" warning
        with pytest.warns(
            pxt.PixeltableWarning, match='10 media file\\(s\\) had to be downloaded multiple times'
        ) as record:
            t.insert({'index': len(image_files) + n, 'image': image_urls[n]} for n in range(10))
        # Check that we saw the warning exactly once
        assert sum(r.category is pxt.PixeltableWarning for r in record) == 1

        # Re-insert some more files and check that we get another warning (we should get one per top-level operation),
        # and that the new warning reflects cumulative session eviction stats.
        with pytest.warns(
            pxt.PixeltableWarning, match='15 media file\\(s\\) had to be downloaded multiple times'
        ) as record:
            t.insert({'index': len(image_files) + n, 'image': image_urls[n]} for n in range(10, 15))
        # Check that we saw the warning exactly once
        assert sum(r.category is pxt.PixeltableWarning for r in record) == 1

    def test_batch_update_full_cache(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        """An update whose files don't fit into the cache fails and leaves no temporary files."""
        fc = FileCache.get()
        fc.clear()
        t = pxt.create_table('images', {'id': pxt.Int, 'image': pxt.Image | None}, primary_key='id')
        t.insert({'id': i} for i in range(5))
        num_tmp_files = TempStore.count()
        fc.set_capacity(1)
        with pxt_raises(pxt.ErrorCode.FILE_CACHE_FULL, match='The file cache .* is too small'):
            t.batch_update(
                {'id': i, 'image': sample_file_server.url(file)} for i, file in enumerate(get_image_files()[:5])
            )
        assert TempStore.count() == num_tmp_files
        assert t.where(t.image != None).count() == 0

    def test_relative_cache_dir(
        self, uses_db: None, sample_file_server: SampleFileServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error for an invalid file contains its URL, even if PIXELTABLE_HOME is a relative path."""
        FileCache.get().clear()
        url = sample_file_server.url(get_image_files(include_bad_image=True)[0])
        t = pxt.create_table('images', {'id': pxt.Int, 'image': pxt.Image | None}, primary_key='id')
        t.insert([{'id': 0}])
        cache_dir = Env.get().file_cache_dir
        monkeypatch.chdir(cache_dir.parent)
        monkeypatch.setattr(Env.get(), '_file_cache_dir', Path(cache_dir.name))
        msg = f"Column 'image': Not a valid image: {re.escape(url)}"
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.insert([{'id': 1, 'image': url}])
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.update({'image': url})
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.batch_update([{'id': 0, 'image': url}])

    def test_eviction_warning_as_error(self, uses_db: None) -> None:
        """With warnings as errors, a re-download warning fails only the operation that triggered it."""
        fc = FileCache.get()
        fc.new_redownload_witnessed = True
        with warnings.catch_warnings():
            warnings.simplefilter('error', pxt.PixeltableWarning)
            with pytest.raises(pxt.PixeltableWarning, match='had to be downloaded multiple times'):
                fc.emit_eviction_warnings()
            fc.emit_eviction_warnings()
