import _thread
import asyncio
import contextlib
import math
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Callable, Literal

import PIL.Image
import psutil
import pytest

import pixeltable as pxt
import pixeltable.functions as pxtf
from pixeltable.env import Env
from pixeltable.functions.video import (
    VideoSegment,
    concat_videos_agg,
    frame_iterator,
    legacy_frame_iterator,
    video_splitter,
)
from pixeltable.utils import av as av_utils

from .utils import (
    DatabaseRoot,
    check_media_store_count,
    generate_color_video,
    generate_test_video,
    get_audio_files,
    get_image_files,
    get_test_video_files,
    get_video_files,
    pxt_raises,
    reload_catalog,
    rerun_on_network_error,
    sigint_at_pos,
    skip_test_if_not_installed,
    validate_update_status,
)


@pxt.udf
def fail_at_pos_5(pos: int) -> int:
    if pos == 5:
        raise ValueError('pos 5')
    return pos


@pxt.udf
async def slow_from_pos(pos: int, first_slow_pos: int) -> int:
    if pos >= first_slow_pos:
        await asyncio.sleep(60)
    return pos


@pxt.udf
async def interrupt_at_pos(pos: int, interrupt_pos: int, num_interrupts: int = 1) -> int:
    if pos == interrupt_pos:
        for _ in range(num_interrupts):
            _thread.interrupt_main()
        await asyncio.sleep(60)
    return pos


class TestVideo:
    def _validate_videos(self, videos: list[str]) -> None:
        t = pxt.create_table('validated_videos', schema={'v': pxt.Video | None}, if_exists='ignore')
        validate_update_status(t.insert(({'v': v} for v in videos), on_error='abort'), expected_rows=len(videos))

    def create_tbls(
        self,
        base_name: str = 'video_tbl',
        view_name: str = 'frame_view',
        use_legacy_schema: bool = False,
        p: Callable[[str], str] = lambda s: s,
    ) -> tuple[pxt.Table, pxt.Table]:
        pxt.drop_table(p(view_name), if_not_exists='ignore')
        pxt.drop_table(p(base_name), if_not_exists='ignore')
        base_t = pxt.create_table(p(base_name), {'video': pxt.Video | None})
        iterator = legacy_frame_iterator if use_legacy_schema else frame_iterator
        view_t = pxt.create_view(p(view_name), base_t, iterator=iterator(base_t.video, fps=1))
        return base_t, view_t

    def create_and_insert(
        self, stored: bool | None, paths: list[str], p: Callable[[str], str] = lambda s: s
    ) -> tuple[pxt.Table, pxt.Table]:
        base_t, view_t = self.create_tbls(p=p)

        view_t.add_computed_column(transform=view_t.frame.rotate(90), stored=stored)
        base_t.insert({'video': p} for p in paths)
        total_num_rows = view_t.count()
        # TODO: uncomment when we support to_sql_expr() for JsonPathExpr
        # num_key_frames = view_t.where(view_t.frame_attrs.key_frame.astype(pxt.Bool)).count()
        # assert num_key_frames > 0
        frame_attrs = view_t.where(view_t.pos == 0).select(view_t.frame_attrs).collect()[0, 0]
        assert isinstance(frame_attrs['key_frame'], bool) and frame_attrs['key_frame']
        result = (
            view_t.where(view_t.pos >= 3)
            .select(view_t.video, view_t.frame_attrs['index'], view_t.frame, view_t.transform)
            .collect()
        )
        assert len(result) == total_num_rows - len(paths) * 3
        result = view_t.select(view_t.frame, view_t.transform).show(3)
        assert len(result) == 3
        result = view_t.select(view_t.frame, view_t.transform).collect()
        assert len(result) == total_num_rows
        # Try inserting a row with a `None` video; confirm that it produces no additional rows in the view
        base_t.insert(video=None)
        result = view_t.select(view_t.frame, view_t.transform).collect()
        assert len(result) == total_num_rows
        return base_t, view_t

    @pytest.mark.xfail(
        platform.system() == 'Windows',
        reason='PXT-1295: TestVideo.test_basic[proxy] consistently fails on Windows in CI',
        strict=False,
    )
    def test_basic(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        video_filepaths = get_video_files()

        # computed images are not stored
        _, view = self.create_and_insert(False, video_filepaths, p=p)
        check_media_store_count(view, 0, db_root, default_output_dest=True)

        # computed images are stored
        tbl, view = self.create_and_insert(True, video_filepaths, p=p)
        check_media_store_count(view, view.count(), db_root, default_output_dest=True)

        # revert() also removes computed images
        tbl.insert({'video': path} for path in video_filepaths)
        tbl.revert()
        check_media_store_count(view, view.count(), db_root, default_output_dest=True)

    @rerun_on_network_error()
    def test_query(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        video_filepaths = get_video_files()
        base_t, view_t = self.create_tbls(p=p)
        # also include an external file, to make sure that prefetching works
        url = 's3://multimedia-commons/data/videos/mp4/ffe/ff3/ffeff3c6bf57504e7a6cecaff6aefbc9.mp4'
        video_filepaths.append(url)
        status = base_t.insert({'video': path} for path in video_filepaths)
        assert status.num_excs == 0
        # make sure that we can get the frames back
        res = view_t.select(view_t.frame).collect().to_pandas()
        assert res['frame'].notnull().all()
        # make sure we can select a specific video
        all_rows = view_t.select(url=view_t.video.fileurl).collect().to_pandas()
        res = view_t.where(view_t.video == url).collect()
        assert len(res) == len(all_rows[all_rows.url == url])

    def test_fps(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        path = get_video_files()[0]
        videos = pxt.create_table(p('videos'), {'video': pxt.Video | None})
        frames_all = pxt.create_view(p('frames_all'), videos, iterator=frame_iterator(videos.video))
        frames_1_0 = pxt.create_view(p('frames_1_0'), videos, iterator=frame_iterator(videos.video, fps=1))
        frames_0_5 = pxt.create_view(p('frames_0_5'), videos, iterator=frame_iterator(videos.video, fps=1 / 2))
        frames_0_33 = pxt.create_view(p('frames_0_33'), videos, iterator=frame_iterator(videos.video, fps=1 / 3))
        frames_1000 = pxt.create_view(p('frames_1000'), videos, iterator=frame_iterator(videos.video, fps=1000))
        num_frames_10 = pxt.create_view(
            p('num_frames_10'), videos, iterator=frame_iterator(videos.video, num_frames=10)
        )
        num_frames_50 = pxt.create_view(
            p('num_frames_50'), videos, iterator=frame_iterator(videos.video, num_frames=50)
        )
        num_frames_1000 = pxt.create_view(
            p('num_frames_1000'), videos, iterator=frame_iterator(videos.video, num_frames=1000)
        )
        videos.insert(video=path)
        assert frames_all.count() == 449
        assert frames_1_0.count() == 15
        assert frames_0_5.count() == 8
        assert frames_0_33.count() == 5
        assert frames_1000.count() == 449
        assert num_frames_10.count() == 10
        assert num_frames_50.count() == 50
        assert num_frames_1000.count() == 449

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='At most one of'):
            _ = pxt.create_view(
                p('invalid_args'), videos, iterator=frame_iterator(videos.video, fps=1 / 2, num_frames=10)
            )
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`fps` must be a positive number'):
            _ = pxt.create_view(p('invalid_fps'), videos, iterator=frame_iterator(videos.video, fps=0))
        for num_frames in (0, -1):
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`num_frames` must be a positive integer'):
                _ = pxt.create_view(
                    p('invalid_num_frames'), videos, iterator=frame_iterator(videos.video, num_frames=num_frames)
                )

    def test_frame_counts(self, db_root: DatabaseRoot, tmp_path: Path) -> None:
        p = db_root.make_catalog_path
        videos = pxt.create_table(p('videos'), {'video': pxt.Video | None, 'name': pxt.String})
        all_frames = pxt.create_view(p('all_frames'), videos, iterator=frame_iterator(videos.video))
        # in test_13_frames.mp4, the last of the 7 extraction times falls after the start of the last frame
        num_frames_7 = pxt.create_view(p('num_frames_7'), videos, iterator=frame_iterator(videos.video, num_frames=7))
        # in the .mpg files, the header duration ends before the last frame
        num_frames_50 = pxt.create_view(
            p('num_frames_50'), videos, iterator=frame_iterator(videos.video, num_frames=50)
        )
        # in 1s.mp4, the extraction time for pos 10 (1.0 s) equals the end of the video
        fps_10 = pxt.create_view(p('fps_10'), videos, iterator=frame_iterator(videos.video, fps=10))
        paths = get_test_video_files() + get_video_files(extension='.mpg')
        videos.insert({'video': path, 'name': Path(path).name} for path in paths)
        videos.insert(video=generate_color_video(tmp_path, [('red', 25)]), name='1s.mp4')
        # vfr.flv records no frame durations, stream duration or average frame rate; its last frame lasts as long as the
        # interval before it
        vfr_videos = pxt.create_table(p('vfr_videos'), {'video': pxt.Video | None, 'name': pxt.String})
        fps_5 = pxt.create_view(p('fps_5'), vfr_videos, iterator=frame_iterator(vfr_videos.video, fps=5))
        vfr_videos.insert(
            video=generate_color_video(tmp_path, [('red', 25), ('red', 5)], extension='flv'), name='vfr.flv'
        )
        for view, expected in (
            (
                all_frames,
                {
                    'test_13_frames.mp4': 13,
                    'test_462_frames.mp4': 462,
                    'v_shooting_01_01.mpg': 108,
                    'v_shooting_01_02.mpg': 141,
                    '1s.mp4': 25,
                },
            ),
            (
                num_frames_7,
                {
                    'test_13_frames.mp4': 7,
                    'test_462_frames.mp4': 7,
                    'v_shooting_01_01.mpg': 7,
                    'v_shooting_01_02.mpg': 7,
                    '1s.mp4': 7,
                },
            ),
            (
                num_frames_50,
                {
                    'test_13_frames.mp4': 13,
                    'test_462_frames.mp4': 50,
                    'v_shooting_01_01.mpg': 50,
                    'v_shooting_01_02.mpg': 50,
                    '1s.mp4': 25,
                },
            ),
            (
                fps_10,
                {
                    'test_13_frames.mp4': 13,
                    'test_462_frames.mp4': 185,
                    'v_shooting_01_01.mpg': 37,
                    'v_shooting_01_02.mpg': 48,
                    '1s.mp4': 10,
                },
            ),
            (fps_5, {'vfr.flv': 10}),
        ):
            res = view.group_by(view.name).select(view.name, num_frames=pxtf.count(view.pos)).collect()
            assert {row['name']: row['num_frames'] for row in res} == expected

    def test_seek_last_frame(self, db_root: DatabaseRoot, tmp_path: Path) -> None:
        p = db_root.make_catalog_path
        # the last frame of test_13_frames.mp4 comes from the decoder flush; the .flv file has a single keyframe
        mp4_path = next(path for path in get_test_video_files() if Path(path).name == 'test_13_frames.mp4')
        flv_path = generate_color_video(tmp_path, [('red', 25), ('blue', 1)], extension='flv')
        videos = pxt.create_table(p('videos'), {'video': pxt.Video | None, 'name': pxt.String})
        frames = pxt.create_view(p('frames'), videos, iterator=frame_iterator(videos.video))
        videos.insert([{'video': mp4_path, 'name': 'mp4'}, {'video': flv_path, 'name': 'flv'}])
        for name in ('mp4', 'flv'):
            frames_in_order = frames.where(frames.name == name).order_by(frames.pos).select(frames.frame).collect()
            # a separate query seeks to the last frame
            last = len(frames_in_order) - 1
            res = frames.where((frames.name == name) & (frames.pos == last)).select(frames.frame).collect()
            assert res['frame'] == [frames_in_order['frame'][last]]

    def test_start_offset(self, db_root: DatabaseRoot, tmp_path: Path) -> None:
        p = db_root.make_catalog_path
        # 2 s at 25 fps, starting at 0.5 s; mp4 records a duration, mkv an end time
        videos = pxt.create_table(p('videos'), {'video': pxt.Video | None, 'container': pxt.String})
        frames = pxt.create_view(p('frames'), videos, iterator=frame_iterator(videos.video, num_frames=4))
        videos.insert(
            {
                'video': generate_color_video(tmp_path, [('red', 25), ('red', 25)], extension=c, start_time=0.5),
                'container': c,
            }
            for c in ('mp4', 'mkv')
        )

        durations = videos.select(duration=videos.video.get_duration()).collect()
        assert list(durations['duration']) == pytest.approx([2.0, 2.0])
        for container in ('mp4', 'mkv'):
            times = (
                frames.where(frames.container == container)
                .order_by(frames.pos)
                .select(time=frames.frame_attrs.time)
                .collect()
            )
            # the frames nearest to 0.75, 1.25, 1.75 and 2.25 s
            assert list(times['time']) == pytest.approx([0.74, 1.26, 1.74, 2.26])

    def test_frame_iterator_seek(self, db_root: DatabaseRoot) -> None:
        """
        Test that we can seek to specific frames in the video iterator and get consistent results.

        Loads the first 20 frames of a video with various fps and num_frames settings, then queries for frames at
        specific positions and checks that the output is pixel-identical.
        """
        # It's important to run this test for all videos and for many kwargs combinations, since there are so many
        # edge cases when working with video data.
        p = db_root.make_catalog_path
        for path in get_video_files():
            for kwargs in (
                {},
                {'fps': 0.5},
                {'fps': 3},
                {'fps': 1000},
                {'num_frames': 10},
                {'num_frames': 50},
                {'num_frames': 10000},
            ):
                videos = pxt.create_table(p('videos'), {'video': pxt.Video | None}, if_exists='replace_force')
                view = pxt.create_view(p('frames'), videos, iterator=frame_iterator(videos.video, **kwargs))
                videos.insert(video=path)
                # Load the first 20 frames sequentially
                frames = view.select(view.frame).where(view.pos < 20).order_by(view.pos).collect()['frame']
                # A range that starts after the first frame returns the same frames as the sequential load
                res = view.where((view.pos >= 3) & (view.pos < 20)).order_by(view.pos).select(view.frame).collect()
                assert res['frame'] == frames[3:]
                # Now load them one at a time (we intentionally do this in separate queries)
                for pos in (11, 7, 3, 15):
                    print(f'test_frame_iterator_seek: {path=}, {kwargs=}, {pos=}')
                    res = view.where(view.pos == pos).select(view.frame).collect()['frame']
                    if len(res) == 0:
                        assert len(frames) <= pos
                    else:
                        selected_frame = res[0]
                        assert isinstance(selected_frame, PIL.Image.Image)
                        # Ensure we get the bitmap-identical frame
                        assert selected_frame == frames[pos]

    @pytest.mark.db_roots('local', reason='checks the open files of this process; a proxy query runs in the server')
    def test_frame_view_open_files(self, uses_db: None) -> None:
        """Queries and computed columns over frames leave no video file open, also when they stop early or fail."""
        video_paths = get_video_files(extension='.mp4')
        videos = pxt.create_table('videos', {'video': pxt.Video})
        frames = pxt.create_view('frames', videos, iterator=frame_iterator(videos.video, fps=1))
        videos.insert({'video': path} for path in video_paths)
        resolved_paths = {Path(path).resolve() for path in video_paths}

        def open_videos() -> list[str]:
            # on Windows, open_files() kills its helper threads with TerminateThread() and can leave the heap locked
            if platform.system() == 'Windows':
                return []
            return [f.path for f in psutil.Process().open_files() if Path(f.path).resolve() in resolved_paths]

        assert len(frames.where(frames.pos == 3).select(frames.frame).collect()) == len(video_paths)
        assert open_videos() == []

        num_frames = frames.count()
        assert len(frames.select(frames.frame).collect()) == num_frames
        assert open_videos() == []

        query = frames.select(frames.frame)
        query.collect()
        query.collect()
        assert open_videos() == []

        assert len(frames.where(frames.frame.width > 0).select(frames.frame).limit(2).collect()) == 2
        assert open_videos() == []

        assert len(frames.group_by(videos).select(pxtf.max(frames.frame.width)).limit(1).collect()) == 1
        assert open_videos() == []

        @pxt.query
        def first_frames(video: pxt.Video) -> pxt.Query:
            return frames.where((frames.video == video) & (frames.pos < 3)).select(frames.frame)

        res = videos.select(first_frames(videos.video)).collect()
        assert [len(frame_rows) for frame_rows in res['first_frames']] == [3] * len(video_paths)
        assert open_videos() == []

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='pos 5'):
            frames.select(frames.frame, fail_at_pos_5(frames.pos)).collect()
        assert open_videos() == []

        validate_update_status(frames.add_computed_column(width=frames.frame.width), expected_rows=num_frames)
        assert open_videos() == []

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='pos 5'):
            frames.add_computed_column(x=fail_at_pos_5(frames.pos) + frames.frame.width, on_error='abort')
        assert open_videos() == []

        with frames.select(frames.frame).cursor() as cursor:
            for _ in cursor:
                break
        assert open_videos() == []

        for _ in frames.select(frames.frame).cursor():
            break
        assert open_videos() == []

        # with all frames of a video, a cursor stops while the query is still producing rows
        one_video = pxt.create_table('one_video', {'video': pxt.Video})
        one_video.insert(video=video_paths[0])
        all_frames = pxt.create_view('all_frames', one_video, iterator=frame_iterator(one_video.video))

        async def query_from_a_running_loop() -> None:  # noqa: RUF029
            assert len(frames.select(frames.frame).collect()) == num_frames
            for _ in all_frames.select(all_frames.frame).cursor():
                break
            # the first batch completes; the cursor stops while the next one waits for slow_from_pos()
            first_slow_pos = pxt.exec.ExprEvalNode.BATCH_SIZE
            for _ in all_frames.select(all_frames.frame, slow_from_pos(all_frames.pos, first_slow_pos)).cursor():
                break

        asyncio.run(query_from_a_running_loop())
        assert open_videos() == []

        # all_frames has one row with each pos, so each query gets one interrupt: in the first batch or a later one
        for interrupt_pos in (5, 3 * pxt.exec.ExprEvalNode.BATCH_SIZE):
            with pytest.raises(KeyboardInterrupt):
                all_frames.select(all_frames.frame, interrupt_at_pos(all_frames.pos, interrupt_pos)).collect()
            assert open_videos() == []

        # a second Ctrl-C while the query stops
        with pytest.raises(KeyboardInterrupt):
            all_frames.select(all_frames.frame, interrupt_at_pos(all_frames.pos, 5, num_interrupts=2)).collect()
        assert open_videos() == []

        if platform.system() != 'Windows':  # signal.pthread_kill() is POSIX only

            async def collect_from_a_running_loop() -> None:  # noqa: RUF029
                all_frames.select(all_frames.frame, sigint_at_pos(all_frames.pos, 5)).collect()

            # asyncio.run() would turn the first SIGINT into a cancellation of its main task
            with contextlib.closing(asyncio.new_event_loop()) as loop, pytest.raises(KeyboardInterrupt):
                loop.run_until_complete(collect_from_a_running_loop())
            assert open_videos() == []

    def test_keyframes_only(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        path = get_video_files()[0]
        videos = pxt.create_table(p('videos'), {'video': pxt.Video | None})

        # Test keyframes_only=True extracts all keyframes
        keyframes = pxt.create_view(p('keyframes'), videos, iterator=frame_iterator(videos.video, keyframes_only=True))
        frames = pxt.create_view(p('frames'), videos, iterator=frame_iterator(videos.video, fps=None))

        videos.insert(video=path)

        # Verify keyframes were extracted
        keyframes_count = keyframes.count()
        res = frames.order_by(frames.pos).collect()
        assert keyframes_count == sum(attrs['key_frame'] for attrs in res['frame_attrs'])

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='At most one of'):
            _ = pxt.create_view(p('invalid'), videos, iterator=frame_iterator(videos.video, keyframes_only=True, fps=1))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='At most one of'):
            _ = pxt.create_view(
                p('invalid'), videos, iterator=frame_iterator(videos.video, keyframes_only=True, num_frames=10)
            )

    def test_computed_cols(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        video_filepaths = get_video_files()
        base_t, view_t = self.create_tbls(p=p)
        base_t.insert({'video': path} for path in video_filepaths)
        _ = view_t.select(view_t.video, view_t.frame).collect()
        # c2 and c4 depend directly on c1, c3 depends on it indirectly
        view_t.add_computed_column(c1=view_t.frame.resize([224, 224]))
        view_t.add_computed_column(c2=view_t.c1.rotate(10))
        view_t.add_computed_column(c3=view_t.c2.rotate(20))
        view_t.add_computed_column(c4=view_t.c1.rotate(30))
        columns = view_t.get_metadata()['columns']
        assert all(columns[name]['is_stored'] for name in ['c1', 'c2', 'c3', 'c4'])
        base_t.insert({'video': path} for path in video_filepaths)
        _ = view_t.select(view_t.frame, view_t.c1, view_t.c2, view_t.c3, view_t.c4).collect()

    def test_frame_attrs(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        video_filepaths = get_video_files()
        base_t, view_t = self.create_tbls(use_legacy_schema=False, p=p)
        base_t.insert([{'video': video_filepaths[0]}])
        all_attrs = set(view_t.limit(1).select(view_t.frame_attrs).collect()[0, 0].keys())
        assert all_attrs == {'index', 'pts', 'dts', 'time', 'is_corrupt', 'key_frame', 'pict_type', 'interlaced_frame'}
        _, view_t = self.create_tbls(use_legacy_schema=True, p=p)
        default_attrs = set(view_t.get_metadata()['columns'].keys())
        assert default_attrs == {'frame', 'pos', 'frame_idx', 'pos_msec', 'pos_frame', 'video'}

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_get_metadata(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        base_t = pxt.create_table('video_tbl', {'video': pxt.Video | None})
        base_t.add_computed_column(metadata=base_t.video.get_metadata())
        validate_update_status(base_t.insert({'video': p} for p in video_filepaths), expected_rows=len(video_filepaths))
        result = base_t.where(base_t.metadata.size == 2234371).select(base_t.metadata).collect()['metadata'][0]
        # av 18 no longer reports the stream's vendor_id; earlier versions do
        assert result['streams'][0]['metadata'].pop('vendor_id', '[0][0][0][0]') == '[0][0][0][0]'
        assert result == {
            'bit_exact': False,
            'bit_rate': 967260,
            'size': 2234371,
            'metadata': {
                'encoder': 'Lavf60.16.100',
                'major_brand': 'isom',
                'minor_version': '512',
                'compatible_brands': 'isomiso2avc1mp41',
            },
            'streams': [
                {
                    'type': 'video',
                    'width': 640,
                    'height': 360,
                    'frames': 462,
                    'time_base': 1.0 / 12800,
                    'duration': 236544,
                    'duration_seconds': 236544.0 / 12800,
                    'average_rate': 25.0,
                    'base_rate': 25.0,
                    'guessed_rate': 25.0,
                    'metadata': {
                        'language': 'und',
                        'handler_name': 'L-SMASH Video Handler',
                        'encoder': 'Lavc60.31.102 libx264',
                    },
                    'codec_context': {'name': 'h264', 'codec_tag': 'avc1', 'profile': 'High', 'pix_fmt': 'yuv420p'},
                }
            ],
        }
        # Test a video with an audio stream and a bunch of other edge cases
        result = base_t.where(base_t.metadata.size == 980192).select(base_t.metadata).collect()['metadata'][0]
        assert result == {
            'bit_exact': False,
            'bit_rate': 521864,
            'size': 980192,
            'metadata': {'ENCODER': 'Lavf60.16.100'},
            'streams': [
                {
                    'type': 'video',
                    'duration': None,
                    'time_base': 0.001,
                    'duration_seconds': None,
                    'frames': 0,
                    'metadata': {
                        'language': 'eng',
                        'ENCODER': 'Lavc60.31.102 libvpx-vp9',
                        'DURATION': '00:00:14.981000000',
                    },
                    'average_rate': 30000.0 / 1001,
                    'base_rate': 30000.0 / 1001,
                    'guessed_rate': 30000.0 / 1001,
                    'width': 640,
                    'height': 360,
                    'codec_context': {
                        'name': 'vp9',
                        'codec_tag': '\\x00\\x00\\x00\\x00',
                        'profile': 'Profile 0',
                        'pix_fmt': 'yuv420p',
                    },
                },
                {
                    'type': 'audio',
                    'duration': None,
                    'time_base': 0.001,
                    'duration_seconds': None,
                    'frames': 0,
                    'metadata': {
                        'language': 'eng',
                        'ENCODER': 'Lavc60.31.102 libopus',
                        'DURATION': '00:00:15.026000000',
                    },
                    'codec_context': {
                        'name': 'opus',
                        'codec_tag': '\\x00\\x00\\x00\\x00',
                        'profile': None,
                        'channels': 2,
                    },
                },
            ],
        }

        # get_metadata() can also be used in a where() clause
        inline_res = (
            base_t.where(base_t.video.get_metadata().size == 2234371)
            .select(md=base_t.video.get_metadata())
            .collect()['md']
        )
        assert len(inline_res) == 1
        assert inline_res[0]['size'] == 2234371
        assert inline_res[0]['streams'][0]['width'] == 640

        # get_metadata() returns correct type information
        expr = base_t.video.get_metadata().streams[0].frames
        assert expr.col_type.is_int_type()
        # metadata dicts are open, so a key that the schema doesn't declare resolves to untyped Json
        assert repr(base_t.video.get_metadata().streams[0].not_an_attr.col_type) == 'Json | None'

    # window function that simply passes through the frame
    @pxt.uda(requires_order_by=True, allows_std_agg=False, allows_window=True)
    class agg_fn(pxt.Aggregator):
        img: PIL.Image.Image | None

        def __init__(self) -> None:
            self.img = None

        def update(self, frame: PIL.Image.Image) -> None:
            self.img = frame

        def value(self) -> PIL.Image.Image:
            return self.img

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_make_video(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        base_t, view_t = self.create_tbls()
        base_t.insert({'video': p} for p in video_filepaths)
        # reference to the frame col requires ordering by base, pos
        from pixeltable.functions.video import make_video

        _ = view_t.select(view_t.pos, view_t.frame).show()
        _ = view_t.select(make_video(view_t.pos, view_t.frame)).group_by(base_t).show()
        # the same without frame col
        view_t.add_computed_column(transformed=view_t.frame.rotate(30), stored=True)
        _ = view_t.select(make_video(view_t.pos, view_t.transformed)).group_by(base_t).show()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            # make_video() doesn't allow windows
            _ = view_t.select(make_video(view_t.pos, view_t.frame, group_by=base_t)).show()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            # make_video() requires ordering
            _ = view_t.select(make_video(view_t.frame, order_by=view_t.pos)).show()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            # incompatible ordering requirements
            _ = (
                view_t.select(make_video(view_t.pos, view_t.frame), make_video(view_t.pos - 1, view_t.transformed))
                .group_by(base_t)
                .show()
            )

        # make sure it works
        _ = view_t.select(self.agg_fn(view_t.pos, view_t.frame, group_by=base_t)).show()
        status = view_t.add_computed_column(agg=self.agg_fn(view_t.pos, view_t.frame, group_by=base_t))
        assert status.num_excs == 0
        _ = view_t.select(make_video(view_t.pos, view_t.agg)).group_by(base_t).show()

        # image cols computed with a window function currently need to be stored
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            view_t.add_computed_column(agg2=self.agg_fn(view_t.pos, view_t.frame, group_by=base_t), stored=False)

        # reload from store
        reload_catalog()
        base_t, view_t = pxt.get_table(base_t.get_metadata()['path']), pxt.get_table(view_t.get_metadata()['path'])
        _ = view_t.select(self.agg_fn(view_t.pos, view_t.frame, group_by=base_t)).show()

    # TODO: Not working with VFR sample video or .mpg samples (PXT-986, PXT-987)
    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('mode', ['fast', 'accurate'])
    def test_clip(self, mode: Literal['fast', 'accurate'], uses_db: None) -> None:
        t = pxt.create_table('get_clip_test', {'video': pxt.Video | None}, media_validation='on_write')
        video_filepaths = get_video_files(include_vfr=False, include_mpgs=False)
        t.insert({'video': p} for p in video_filepaths)

        clip_5_10 = t.video.clip(start_time=5.0, end_time=10.0, mode=mode)
        clip_0_5 = t.video.clip(start_time=0.0, duration=5.0, mode=mode)
        clip_10_end = t.video.clip(start_time=10.0, mode=mode)
        result = t.select(
            clip_5_10=clip_5_10,
            clip_5_10_duration=clip_5_10.get_metadata().streams[0].duration_seconds,
            clip_0_5=clip_0_5,
            clip_0_5_duration=clip_0_5.get_metadata().streams[0].duration_seconds,
            clip_10_end=clip_10_end,
        ).collect()
        assert len(result) == len(video_filepaths)
        df = result.to_pandas()
        assert df['clip_5_10'].notnull().all()
        assert df['clip_0_5'].notnull().all()
        assert df['clip_10_end'].notnull().all()
        assert df['clip_5_10_duration'].between(5.0, 6.0).all()
        assert df['clip_0_5_duration'].between(5.0, 6.0).all()

        # validate generated clips
        self._validate_videos(result['clip_5_10'] + result['clip_0_5'] + result['clip_10_end'])

        # requesting a time range past the end of the video returns None
        duration = t.video.get_metadata().streams[0].duration_seconds
        result_df = (
            t.where(duration != None).select(clip=t.video.clip(start_time=1000.0, mode=mode)).collect().to_pandas()
        )
        assert result_df['clip'].isnull().all(), result_df['clip']

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_clip_errors(self, uses_db: None) -> None:
        t = pxt.create_table('clip_err_test', {'video': pxt.Video | None})
        t.insert({'video': p} for p in get_video_files(include_vfr=False, include_mpgs=False))

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='start_time must be non-negative'):
            _ = t.select(invalid_clip=t.video.clip(start_time=-1.0)).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=r'end_time \(5.0\) must be greater than start_time \(10.0\)'
        ):
            _ = t.select(invalid_clip=t.video.clip(start_time=10.0, end_time=5.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='duration must be positive'):
            _ = t.select(invalid_clip=t.video.clip(start_time=10.0, duration=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='end_time and duration cannot both be specified'):
            _ = t.select(invalid_clip=t.video.clip(start_time=10.0, end_time=20.0, duration=10.0)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="video_encoder is not supported for mode='fast'"):
            _ = t.select(invalid_clip=t.video.clip(start_time=0.0, mode='fast', video_encoder='libx264')).collect()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match="video_encoder_args is not supported for mode='fast'"
        ):
            _ = t.select(
                invalid_clip=t.video.clip(start_time=0.0, mode='fast', video_encoder_args={'crf': 18})
            ).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_extract_frame(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('video_tbl', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': p} for p in video_filepaths), expected_rows=len(video_filepaths))

        status = t.add_computed_column(frame_at_1s=t.video.extract_frame(timestamp=1.0))
        assert status.num_excs == 0
        status = t.add_computed_column(
            frame_at_minus_1s=t.video.extract_frame(timestamp=t.video.get_metadata().streams[0].duration_seconds - 1.0)
        )
        assert status.num_excs == 0
        _ = t.select(t.video.get_metadata()).collect()
        result = t.select(
            width=t.video.get_metadata().streams[0].width,
            height=t.video.get_metadata().streams[0].height,
            at_1s_width=t.frame_at_1s.width,
            at_1s_height=t.frame_at_1s.height,
        ).collect()
        assert len(result) == len(video_filepaths)
        result_df = result.to_pandas()
        assert result_df['width'].eq(result_df['at_1s_width']).all()
        assert result_df['height'].eq(result_df['at_1s_height']).all()

        # get frame close to the end of the video
        result = (
            t.where(t.video.get_metadata().streams[0].duration_seconds != None)
            .select(
                width=t.video.get_metadata().streams[0].width,
                height=t.video.get_metadata().streams[0].height,
                at_minus_1s_width=t.frame_at_minus_1s.width,
                at_minus_1s_height=t.frame_at_minus_1s.height,
            )
            .collect()
        )
        result_df = result.to_pandas()
        assert result_df['width'].eq(result_df['at_minus_1s_width']).all()
        assert result_df['height'].eq(result_df['at_minus_1s_height']).all()

        # get frame past the end of the video
        result_df = t.select(frame=t.video.extract_frame(timestamp=1000.0)).collect().to_pandas()
        assert result_df['frame'].isnull().all()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_extract_frame_errors(self, uses_db: None) -> None:
        t = pxt.create_table('extract_frame_err_test', {'video': pxt.Video | None})
        t.insert({'video': p} for p in get_video_files())

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='timestamp must be non-negative'):
            _ = t.select(invalid=t.video.extract_frame(timestamp=-1.0)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_extract_audio_errors(self, uses_db: None) -> None:
        t = pxt.create_table('extract_audio_err_test', {'video': pxt.Video | None})
        t.insert({'video': p} for p in get_video_files())

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='unsupported audio format'):
            _ = t.select(invalid=t.video.extract_audio(format='not_a_format')).collect()

    def _validate_segments(
        self,
        segments: list[VideoSegment],
        total_duration: float,
        duration: float | None = None,
        durations: list[float] | None = None,
        eps: float | None = None,
    ) -> None:
        assert duration is None or durations is None
        assert all(s['video_segment'] is not None for s in segments)
        assert all(s['segment_start_pts'] is not None for s in segments)
        assert all(s['segment_end_pts'] is not None for s in segments)
        assert all(s['segment_end'] > s['segment_start'] for s in segments)
        t = pxt.create_table('validate_segments', {'segment': pxt.Video | None}, media_validation='on_write')
        t.insert({'segment': s['video_segment']} for s in segments)
        duration_expr = t.segment.get_metadata().streams[0].duration_seconds
        result = t.select(duration=duration_expr).head(n=len(segments))  # make sure output is ordered chronologically
        assert len(result) == len(segments)
        assert sum(result['duration']) == pytest.approx(total_duration, abs=0.01)
        if duration is not None:
            df = result.to_pandas()
            # :-1: omit last row since it typically contains the remainder and may be shorter
            assert df.iloc[:-1]['duration'].between(duration - eps, duration + eps).all()
        if durations is not None:
            # strict=False: we don't know how many segments got created
            assert all(
                expected - eps <= actual and expected + eps >= actual
                for expected, actual in zip(durations, result['duration'][:-1], strict=False)
            )
        pxt.drop_table('validate_segments')

    # TODO: Not working with VFR sample video or .mpg samples (PXT-986, PXT-987)
    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('mode', ['fast', 'accurate'])
    def test_segment_video_duration(self, mode: Literal['fast', 'accurate'], uses_db: None, tmp_path: Path) -> None:
        t = pxt.create_table('test_segments', {'video': pxt.Video | None})
        video_files = [
            *get_video_files(include_vfr=False, include_mpgs=False),
            generate_test_video(tmp_path, duration=12.0, fps=30),
        ]
        t.insert({'video': f} for f in video_files)

        duration = t.video.get_metadata().streams[0].duration_seconds
        result = (
            t.where(duration != None)
            .select(duration=duration, segments=t.video.segment_video(duration=3.0, mode=mode))
            .collect()
        )
        eps = 1.0 if mode == 'fast' else 0.0
        for row in result:
            total_duration = row['duration']
            segments = row['segments']
            assert len(segments) >= 1
            self._validate_segments(segments, total_duration, duration=3.0, eps=eps)

        # split at midpoint
        result = (
            t.where(duration != None)
            .select(duration=duration, segments=t.video.segment_video(duration=duration / 2 + 0.1, mode=mode))
            .collect()
        )
        for row in result:
            total_duration = row['duration']
            segments = row['segments']
            assert len(segments) >= 1
            self._validate_segments(segments, total_duration)

    # TODO: Not working with .mpg samples (PXT-987)
    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('mode', ['fast', 'accurate'])
    def test_segment_video_segment_times(
        self, mode: Literal['fast', 'accurate'], uses_db: None, tmp_path: Path
    ) -> None:
        t = pxt.create_table('test_segments', {'video': pxt.Video | None})
        video_files = [*get_video_files(include_mpgs=False), generate_test_video(tmp_path, duration=12.0, fps=30)]
        t.insert([{'video': f} for f in video_files])

        duration = t.video.get_metadata().streams[0].duration_seconds
        segment_times = [6.0, 11.0, 16.0]
        result = (
            t.where(duration != None)
            .select(duration=duration, segments=t.video.segment_video(segment_times=segment_times, mode=mode))
            .collect()
        )
        start_times = [0.0, *segment_times]
        durations = [start_times[i + 1] - start_times[i] for i in range(len(start_times) - 1)]
        for row in result:
            total_duration = row['duration']
            segments = row['segments']
            assert len(segments) >= 1
            eps = 1.0 if mode == 'fast' else 0.0
            self._validate_segments(segments, total_duration, durations=durations, eps=eps)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_segment_video_errors(self, uses_db: None) -> None:
        t = pxt.create_table('test_segments', {'video': pxt.Video | None})
        t.insert([{'video': f} for f in get_video_files()])

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='duration must be positive'):
            _ = t.select(invalid=t.video.segment_video(duration=0.0)).collect()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='video_encoder is not supported'):
            _ = t.select(invalid=t.video.segment_video(duration=5.0, mode='fast', video_encoder='libx264')).collect()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='video_encoder_args is not supported'):
            _ = t.select(
                invalid=t.video.segment_video(duration=5.0, mode='fast', video_encoder_args={'crf': 18})
            ).collect()

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='segment_times cannot be empty'):
            _ = t.select(invalid=t.video.segment_video(segment_times=[])).collect()

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match='duration and segment_times cannot both be specified'
        ):
            _ = t.select(invalid=t.video.segment_video(duration=1.0, segment_times=[1.0, 2.0])).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_concat_videos(self, uses_db: None) -> None:
        video_filepaths = get_video_files()[:3]  # Use first 3 videos
        from pixeltable.functions.video import concat_videos

        t = pxt.create_table('concat_videos_test', {'video': pxt.Video | None})
        t.insert({'video': p} for p in video_filepaths)

        # basic test: reassemble segments into original video
        t.add_computed_column(segments=t.video.segment_video(duration=5.0))
        t.add_computed_column(concat=concat_videos(t.segments.video_segment))
        res_df = (
            t.select(
                url=t.video.fileurl,
                segments=t.segments,
                duration=t.video.get_duration(),
                concat_duration=t.concat.get_duration(),
            )
            .collect()
            .to_pandas()
        )
        print(res_df)
        assert res_df['duration'].between(res_df['concat_duration'] - 0.1, res_df['concat_duration'] + 0.1).all()

        # assemble videos of different origin into a single video
        u = pxt.create_table(
            'concat_videos_test2', {'v1': pxt.Video | None, 'v2': pxt.Video | None, 'v3': pxt.Video | None}
        )
        u.insert([{'v1': video_filepaths[0], 'v2': video_filepaths[1], 'v3': video_filepaths[2]}])
        status = u.add_computed_column(concat=concat_videos([u.v1, u.v2, u.v3]))
        assert status.num_excs == 0
        res = u.select(
            d1=u.v1.get_duration(), d2=u.v2.get_duration(), d3=u.v3.get_duration(), d_concat=u.concat.get_duration()
        ).collect()[0]
        input_duration = res['d1'] + res['d2'] + res['d3']
        concat_duration = res['d_concat']
        assert pytest.approx(input_duration, abs=0.1) == concat_duration

        # empty inputs
        validate_update_status(u.insert([{'v1': None, 'v2': None, 'v3': None}]), expected_rows=1)
        res = u.where(u.v1 == None).select(u.concat).collect()
        assert res[0]['concat'] is None

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_concat_videos_mixed_formats(self, uses_db: None, tmp_path: Path) -> None:
        from pixeltable.functions.video import concat_videos

        # mixed audio
        no_audio = generate_test_video(tmp_path, duration=1.0, has_audio=False)
        with_audio = generate_test_video(tmp_path, duration=1.5, has_audio=True)

        t = pxt.create_table(
            'test_mixed_audio', {'v1': pxt.Video | None, 'v2': pxt.Video | None, 'v3': pxt.Video | None}
        )
        t.insert([{'v1': no_audio, 'v2': with_audio, 'v3': no_audio}])
        status = t.add_computed_column(concat=concat_videos([t.v1, t.v2, t.v3]))
        assert status.num_excs == 0
        res = t.select(t.concat.get_metadata().streams[0].duration_seconds).collect()
        duration = res[0, 0]
        assert abs(duration - (1.0 + 1.5 + 1.0)) < 0.1

        short_video = generate_test_video(tmp_path, duration=0.2, has_audio=False)
        yuv422_video = generate_test_video(tmp_path, duration=0.5, pix_fmt='yuv422p', has_audio=False)

        t = pxt.create_table(
            'test_edge_cases', {'v1': pxt.Video | None, 'v2': pxt.Video | None, 'v3': pxt.Video | None}
        )
        t.insert([{'v1': short_video, 'v2': yuv422_video, 'v3': no_audio}])
        status = t.add_computed_column(concat=concat_videos([t.v1, t.v2, t.v3]))
        assert status.num_excs == 0
        # verify that we got a video
        res = t.select(fileurl=t.concat.fileurl, md=t.concat.get_metadata()).collect()
        assert len(res) == 1
        assert res[0]['fileurl'] is not None
        assert res[0]['md']['streams'][0]['type'] == 'video'

        # error case: mixed resolutions
        low_res = generate_test_video(tmp_path, duration=0.5, size='176x144', has_audio=False)
        high_res = generate_test_video(tmp_path, duration=0.5, size='1920x1080', has_audio=False)
        mid_res = generate_test_video(tmp_path, duration=0.5, size='640x360', has_audio=False)

        t = pxt.create_table(
            'test_resolution', {'v1': pxt.Video | None, 'v2': pxt.Video | None, 'v3': pxt.Video | None}
        )
        t.insert([{'v1': low_res, 'v2': high_res, 'v3': mid_res}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='requires that all videos have the same resolution'):
            _ = t.add_computed_column(concat=concat_videos([t.v1, t.v2, t.v3]))

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_concat_videos_agg(self, uses_db: None) -> None:
        video_filepaths = get_video_files()[:3]
        t = pxt.create_table('concat_agg_test', {'id': pxt.Int | None, 'video': pxt.Video | None})
        t.insert({'id': i, 'video': p} for i, p in enumerate(video_filepaths))

        # split each video into segments, then reassemble with group_by
        segments = pxt.create_view('segments', t, iterator=video_splitter(t.video, duration=5.0))
        result = (
            segments.select(segments.id, video=concat_videos_agg(segments.pos, segments.video_segment))
            .group_by(segments.id)
            .collect()
        )
        assert len(result) == len(video_filepaths)

        # verify reassembled durations match the originals
        u = pxt.create_table('concat_results', {'id': pxt.Int | None, 'video': pxt.Video | None})
        u.insert(list(result))
        u.add_computed_column(duration=u.video.get_duration())
        orig_durations = t.select(duration=t.video.get_duration()).order_by(t.id).collect()
        concat_durations = u.select(u.duration).order_by(u.id).collect()
        assert all(
            abs(orig - concat) < 0.1 for orig, concat in zip(orig_durations['duration'], concat_durations['duration'])
        )

        # empty group: all-None videos should produce None
        e = pxt.create_table('concat_empty', {'id': pxt.Int | None, 'video': pxt.Video | None, 'pos': pxt.Int | None})
        e.insert(
            [
                {'id': 0, 'video': video_filepaths[0], 'pos': 0},
                {'id': 1, 'video': None, 'pos': 0},
                {'id': 1, 'video': None, 'pos': 1},
            ]
        )
        result = e.select(e.id, video=concat_videos_agg(e.pos, e.video)).group_by(e.id).order_by(e.id).collect()
        assert len(result) == 2
        assert result[0]['video'] is not None  # id 0: has a video
        assert result[1]['video'] is None  # id 1: empty group returns None

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_concat_videos_agg_mixed_formats(self, uses_db: None, tmp_path: Path) -> None:
        # mixed audio
        no_audio = generate_test_video(tmp_path, duration=1.0, has_audio=False)
        with_audio = generate_test_video(tmp_path, duration=1.5, has_audio=True)

        t = pxt.create_table('test_agg_mixed_audio', {'id': pxt.Int | None, 'video': pxt.Video | None})
        t.insert([{'id': 0, 'video': no_audio}, {'id': 1, 'video': with_audio}, {'id': 2, 'video': no_audio}])
        concat_output = concat_videos_agg(t.id, t.video)
        result = t.select(output=concat_output, duration=concat_output.get_duration()).collect()
        assert len(result) == 1
        concat_duration = result[0]['duration']
        assert abs(concat_duration - (1.0 + 1.5 + 1.0)) < 0.2

        # error case: mixed resolutions
        low_res = generate_test_video(tmp_path, duration=0.5, size='176x144', has_audio=False)
        high_res = generate_test_video(tmp_path, duration=0.5, size='1920x1080', has_audio=False)

        t2 = pxt.create_table('test_agg_resolution', {'id': pxt.Int | None, 'video': pxt.Video | None})
        t2.insert([{'id': 0, 'video': low_res}, {'id': 1, 'video': high_res}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='requires that all videos have the same resolution'):
            t2.select(concat_videos_agg(t2.id, t2.video)).collect()

    def _validate_splitter_segments(
        self,
        base: pxt.Table,
        segments_view: pxt.Table,
        overlap: float | None,
        min_segment_duration: float | None,
        expected_durations: list[float] | None = None,
        eps: float = 0.0,  # epsilon used in pytest.approx()
    ) -> None:
        t = base
        s = segments_view
        if overlap is None:
            overlap = 0.0
        if min_segment_duration is None:
            min_segment_duration = 0.0

        # we cannot directly verify the number of segments, because they can diverge from the target duration;
        res = t.select(t.video, time_base=t.video.get_metadata().streams[0].time_base).collect()
        time_bases = {row['video']: row['time_base'] for row in res}
        res = t.select(t.video, duration=t.video.get_duration()).collect()
        video_durations = {row['video']: row['duration'] for row in res}
        segments_md = (
            s.select(s.video, s.pos, s.segment_start, s.segment_end, s.segment_start_pts, s.segment_end_pts)
            .order_by(s.video, s.pos)
            .collect()
        )
        last_pos: dict[str, int] = {}
        for row in segments_md:
            last_pos[row['video']] = row['pos']

        for i in range(len(segments_md)):
            assert segments_md[i]['segment_end'] >= segments_md[i]['segment_start']
            assert segments_md[i]['segment_end_pts'] >= segments_md[i]['segment_start_pts']
            if segments_md[i]['pos'] > 0:
                # verify segment_end/start are consecutive, minus overlap
                assert segments_md[i]['segment_start'] == pytest.approx(
                    segments_md[i - 1]['segment_end'] - overlap, abs=eps
                )
                assert segments_md[i]['segment_start_pts'] == pytest.approx(
                    segments_md[i - 1]['segment_end_pts'] - round(overlap / time_bases[segments_md[i]['video']]), abs=1
                )
                assert segments_md[i]['segment_end'] - segments_md[i]['segment_start'] >= min_segment_duration

            # compare segment lengths, except for the last one, which can be shorter
            if expected_durations is not None and segments_md[i]['pos'] < last_pos[segments_md[i]['video']]:
                pos = segments_md[i]['pos']
                # abs=eps + 0.01: we're seeing some deviation even for accurate segmentation
                assert segments_md[i]['segment_end'] - segments_md[i]['segment_start'] == pytest.approx(
                    expected_durations[pos], abs=eps + 0.01
                )

            if min_segment_duration == 0.0 and i > 0 and segments_md[i]['pos'] == 0:
                # verify that the last segment's segment_end matches video duration
                # abs=0.1: for some reason, even accurate segmentation doesn't quite match the final length
                assert segments_md[i - 1]['segment_end'] == pytest.approx(
                    video_durations[segments_md[i - 1]['video']], abs=0.1
                )
        if min_segment_duration == 0.0:
            # abs=0.1: for some reason, even accurate segmentation doesn't quite match the final length
            assert segments_md[-1]['segment_end'] == pytest.approx(video_durations[segments_md[-1]['video']], abs=0.1)

        # Verify segments are valid videos by inserting them into a table with validation
        segments = s.select(url=s.video_segment.fileurl).collect()
        if len(segments) > 0:
            validation_t = pxt.create_table(
                'segment_validation', {'segment': pxt.Video | None}, media_validation='on_write'
            )
            validation_t.insert([{'segment': row['url']} for row in segments], on_error='abort')
            pxt.drop_table('segment_validation')

    # TODO: Not working with .mpg samples (PXT-987)
    @pytest.mark.parametrize(
        'segment_duration,mode',
        [(5.0, 'fast'), (5.0, 'accurate'), (10.0, 'fast'), (10.0, 'accurate'), (100.0, 'fast'), (100.0, 'accurate')],
    )
    @pytest.mark.db_roots('local', reason='TODO: convert; video-splitter view')
    def test_video_splitter_duration(
        self, segment_duration: float, mode: Literal['fast', 'accurate'], uses_db: None, tmp_path: Path
    ) -> None:
        video_filepaths = [*get_video_files(include_mpgs=False), generate_test_video(tmp_path, duration=12.0, fps=30)]
        overlaps = [0.0, 1.0, 4.0] if mode == 'fast' else [None]
        eps = 0.1 if mode == 'fast' else 0.0
        for min_segment_duration in [None, 0.0, segment_duration]:
            for overlap in overlaps:
                t = pxt.create_table('videos', {'video': pxt.Video | None})
                t.insert([{'video': p} for p in video_filepaths])
                s = pxt.create_view(
                    'segments',
                    t,
                    iterator=video_splitter(
                        t.video,
                        duration=segment_duration,
                        mode=mode,
                        overlap=overlap,
                        min_segment_duration=min_segment_duration,
                    ),
                )
                self._validate_splitter_segments(t, s, overlap, min_segment_duration, eps=eps)
                pxt.drop_table('videos', force=True)

    # TODO: Not working with .mpg samples (PXT-987)
    @pytest.mark.db_roots('local', reason='TODO: convert; video-splitter view')
    @pytest.mark.parametrize(
        'segment_times,mode',
        [
            ([6.0, 11.0, 16.0], 'fast'),
            ([6.0, 11.0, 16.0], 'accurate'),
            ([16.0, 6.0, 11.0], 'fast'),
            ([16.0, 6.0, 11.0], 'accurate'),
        ],
    )
    def test_video_splitter_segment_times(
        self, segment_times: list[float], mode: Literal['fast', 'accurate'], uses_db: None, tmp_path: Path
    ) -> None:
        eps = 0.1 if mode == 'fast' else 0.0
        video_filepaths = [*get_video_files(include_mpgs=False), generate_test_video(tmp_path, duration=12.0, fps=30)]
        t = pxt.create_table('videos', {'video': pxt.Video | None, 'cuts': pxt.Json})
        t.insert({'video': p, 'cuts': segment_times} for p in video_filepaths)
        start_times = [0.0, *sorted(segment_times)]
        durations = [start_times[i + 1] - start_times[i] for i in range(len(start_times) - 1)]
        s = pxt.create_view('segments', t, iterator=video_splitter(t.video, segment_times=segment_times, mode=mode))
        self._validate_splitter_segments(t, s, 0.0, 0.0, expected_durations=durations, eps=eps)
        s = pxt.create_view('row_segments', t, iterator=video_splitter(t.video, segment_times=t.cuts, mode=mode))
        self._validate_splitter_segments(t, s, 0.0, 0.0, expected_durations=durations, eps=eps)

    @pytest.mark.db_roots('local', reason='TODO: convert; video-splitter view')
    @pytest.mark.parametrize('mode', ['fast', 'accurate'])
    def test_video_splitter_empty_segment_times(self, mode: Literal['fast', 'accurate'], uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('videos', {'video': pxt.Video | None})
        t.insert({'video': p} for p in video_filepaths)
        v = pxt.create_view('s', t, iterator=video_splitter(t.video, segment_times=[], mode=mode))
        res = v.select(video=v.video.fileurl, segment=v.video_segment.fileurl).collect()
        assert all(row['video'] == row['segment'] for row in res)

    @pytest.mark.db_roots('local', reason='TODO: convert; video-splitter view')
    def test_video_splitter_errors(self, uses_db: None) -> None:
        t = pxt.create_table('videos', {'video': pxt.Video | None})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Must specify either duration or segment_times'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='duration must be a positive number'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, duration=-1))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='overlap must be less than duration'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, duration=1, overlap=1))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='duration must be at least min_segment_duration'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, duration=1, min_segment_duration=2))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot specify overlap'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, duration=10, mode='accurate', overlap=5))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot specify video_encoder'):
            _ = pxt.create_view(
                's', t, iterator=video_splitter(t.video, duration=10, mode='fast', video_encoder='libx264')
            )
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot specify video_encoder_args'):
            _ = pxt.create_view(
                's', t, iterator=video_splitter(t.video, duration=10, mode='fast', video_encoder_args={'crf': 18})
            )
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match='duration and segment_times cannot both be specified'
        ):
            _ = pxt.create_view(
                's', t, iterator=video_splitter(t.video, duration=10, segment_times=[1, 2], mode='fast')
            )
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot specify overlap'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, mode='accurate', duration=3, overlap=1))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='overlap cannot be specified with segment_times'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, segment_times=[1, 2], overlap=1))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="mode must be 'fast' or 'accurate': 'quick'"):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, duration=2.0, mode='quick'))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='segment_times must be non-negative: -1.0'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, segment_times=[3.0, -1.0]))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='segment_times must not contain duplicates'):
            _ = pxt.create_view('s', t, iterator=video_splitter(t.video, segment_times=[6.0, 3.0, 6.0]))

        video = get_video_files(include_mpgs=False)[0]
        rows = pxt.create_table('row_cuts', {'video': pxt.Video, 'cuts': pxt.Json})
        v = pxt.create_view('row_segments', rows, iterator=video_splitter(rows.video, segment_times=rows.cuts))
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='segment_times must be non-negative: -1.0'):
            rows.insert([{'video': video, 'cuts': [3.0, -1.0]}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='segment_times must be a list of numbers'):
            rows.insert([{'video': video, 'cuts': {'a': 1.0}}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='segment_times must not contain duplicates'):
            rows.insert([{'video': video, 'cuts': [6.0, 3.0, 6.0]}])
        assert rows.count() == 0
        assert v.count() == 0

    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.skipif('t4' in os.environ.get('PXTTEST_CI_OS', ''), reason='Fonts not available on t4 CI instances')
    def test_overlay_text(self, uses_db: None, tmp_path: Path) -> None:
        t = pxt.create_table('videos', {'video': pxt.Video | None})
        t.add_computed_column(clip_5s=t.video.clip(start_time=0, duration=5))

        text = "Line 1\nLine2: 'quoted text'"
        t.add_computed_column(
            o1=t.clip_5s.overlay_text(
                text,
                color='black',
                opacity=0.5,
                horizontal_align='left',
                horizontal_margin=10,
                vertical_align='top',
                box=False,
            )
        )
        t.add_computed_column(
            o2=t.clip_5s.overlay_text(
                text,
                color='red',
                opacity=0.8,
                line_spacing=8,
                horizontal_align='center',
                vertical_margin=10,
                vertical_align='bottom',
                box=True,
                box_color='blue',
                box_opacity=0.5,
                box_border=[10, 20, 30, 40],
            )
        )
        t.add_computed_column(
            o3=t.clip_5s.overlay_text(
                text,
                color='yellow',
                opacity=1.0,
                line_spacing=-2,
                horizontal_align='right',
                vertical_margin=10,
                vertical_align='center',
                box=True,
                box_color='red',
                box_opacity=0.8,
                box_border=[10, 20, 30],
            )
        )
        t.add_computed_column(
            o4=t.clip_5s.overlay_text(
                text,
                color='red',
                opacity=0.8,
                horizontal_align='center',
                vertical_margin=10,
                vertical_align='bottom',
                box=True,
                box_color='blue',
                box_opacity=0.5,
                box_border=[10, 20],
            )
        )
        t.add_computed_column(
            o5=t.clip_5s.overlay_text(
                text,
                color='yellow',
                opacity=1.0,
                horizontal_align='right',
                vertical_margin=10,
                vertical_align='center',
                box=True,
                box_color='red',
                box_opacity=0.8,
                box_border=[10],
            )
        )
        # timed text overlay: start_time + end_time
        t.add_computed_column(
            o6=t.clip_5s.overlay_text(text, start_time=1.0, end_time=3.0, color='white', font_size=24)
        )
        # start_time only
        t.add_computed_column(o7=t.clip_5s.overlay_text(text, start_time=2.0))
        # end_time only
        t.add_computed_column(o8=t.clip_5s.overlay_text(text, end_time=2.0))

        rows = [{'video': v} for v in get_video_files()]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        # timed overlays: verify not-None, duration preserved, and valid output
        md = t.clip_5s.get_metadata()
        for col_ref in [t.o6, t.o7, t.o8]:
            result = (
                t.where(md.streams[0].duration_seconds != None)
                .select(col=col_ref, orig_duration=md.streams[0].duration_seconds, col_duration=col_ref.get_duration())
                .collect()
            )
            assert all(row['col'] is not None for row in result)
            assert all(row['col_duration'] == pytest.approx(row['orig_duration'], abs=0.5) for row in result)
            self._validate_videos(result['col'])

        # also check the generated drawtext commands
        assert pxtf.video.filters._create_drawtext_params(
            text,
            font=None,
            font_size=24,
            line_spacing=0,
            color='black',
            opacity=0.5,
            horizontal_align='left',
            horizontal_margin=10,
            vertical_align='top',
            vertical_margin=0,
            box=False,
            box_color='black',
            box_opacity=1.0,
            box_border=None,
        ) == ["text='Line 1\nLine2\\: \\'quoted text\\''", 'fontsize=24', 'fontcolor=black@0.5', 'x=10', 'y=0']
        assert pxtf.video.filters._create_drawtext_params(
            text,
            font=None,
            font_size=24,
            line_spacing=8,
            color='red',
            opacity=0.8,
            horizontal_align='center',
            horizontal_margin=0,
            vertical_align='bottom',
            vertical_margin=10,
            box=True,
            box_color='blue',
            box_opacity=0.5,
            box_border=[10, 20, 30, 40],
        ) == [
            "text='Line 1\nLine2\\: \\'quoted text\\''",
            'fontsize=24',
            'fontcolor=red@0.8',
            'line_spacing=8',
            'x=(w-text_w)/2',
            'y=h-text_h-10',
            'box=1',
            'boxcolor=blue@0.5',
            'boxborderw=10|20|30|40',
        ]
        assert pxtf.video.filters._create_drawtext_params(
            text,
            font=None,
            font_size=24,
            line_spacing=-2,
            color='yellow',
            opacity=1.0,
            horizontal_align='right',
            horizontal_margin=0,
            vertical_align='center',
            vertical_margin=10,
            box=True,
            box_color='red',
            box_opacity=0.8,
            box_border=[10, 20, 30],
        ) == [
            "text='Line 1\nLine2\\: \\'quoted text\\''",
            'fontsize=24',
            'fontcolor=yellow',
            'line_spacing=-2',
            'x=w-text_w',
            'y=(h-text_h)/2',
            'box=1',
            'boxcolor=red@0.8',
            'boxborderw=10|20|30',
        ]
        assert pxtf.video.filters._create_drawtext_params(
            text,
            font=None,
            font_size=24,
            line_spacing=0,
            color='red',
            opacity=0.8,
            horizontal_align='center',
            horizontal_margin=0,
            vertical_align='bottom',
            vertical_margin=10,
            box=True,
            box_color='blue',
            box_opacity=0.5,
            box_border=[10, 20],
        ) == [
            "text='Line 1\nLine2\\: \\'quoted text\\''",
            'fontsize=24',
            'fontcolor=red@0.8',
            'x=(w-text_w)/2',
            'y=h-text_h-10',
            'box=1',
            'boxcolor=blue@0.5',
            'boxborderw=10|20',
        ]
        assert pxtf.video.filters._create_drawtext_params(
            text,
            font=None,
            font_size=24,
            line_spacing=0,
            color='yellow',
            opacity=1.0,
            horizontal_align='right',
            horizontal_margin=0,
            vertical_align='center',
            vertical_margin=10,
            box=True,
            box_color='red',
            box_opacity=0.8,
            box_border=[10],
        ) == [
            "text='Line 1\nLine2\\: \\'quoted text\\''",
            'fontsize=24',
            'fontcolor=yellow',
            'x=w-text_w',
            'y=(h-text_h)/2',
            'box=1',
            'boxcolor=red@0.8',
            'boxborderw=10',
        ]

        # This doesn't work, because ffmpeg might add a few frames, due to re-encoding.
        # TODO: is this worth fixing?
        # # make sure the clips are still the same length
        # res = t.select(
        #     d=t.clip_5s.get_duration(),
        #     d_o1=t.o1.get_duration(),
        #     d_o2=t.o2.get_duration(),
        #     d_o3=t.o3.get_duration(),
        #     d_o4=t.o4.get_duration(),
        #     d_o5=t.o5.get_duration(),
        # ).collect()
        # df = res.to_pandas()
        # assert df['d'].eq(df['d_o1']).all()
        # assert df['d'].eq(df['d_o2']).all()
        # assert df['d'].eq(df['d_o3']).all()
        # assert df['d'].eq(df['d_o4']).all()
        # assert df['d'].eq(df['d_o5']).all()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_overlay_text_errors(self, uses_db: None, tmp_path: Path) -> None:
        import re

        t = pxt.create_table('videos_errors', {'video': pxt.Video | None})
        t.insert([{'video': v} for v in get_video_files()])

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='font_size must be positive'):
            t.select(t.video.overlay_text('Test', font_size=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='font_size must be positive'):
            t.select(t.video.overlay_text('Test', font_size=-10)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('opacity must be between 0.0 and 1.0')):
            t.select(t.video.overlay_text('Test', opacity=-0.1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('opacity must be between 0.0 and 1.0')):
            t.select(t.video.overlay_text('Test', opacity=1.1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('horizontal_margin must be non-negative')):
            t.select(t.video.overlay_text('Test', horizontal_margin=-5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('vertical_margin must be non-negative')):
            t.select(t.video.overlay_text('Test', vertical_margin=-10)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('box_opacity must be between 0.0 and 1.0')):
            t.select(t.video.overlay_text('Test', box=True, box_opacity=-0.5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('box_opacity must be between 0.0 and 1.0')):
            t.select(t.video.overlay_text('Test', box=True, box_opacity=2.0)).collect()
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=re.escape('box_border must be a list or tuple of 1-4 non-negative ints')
        ):
            t.select(t.video.overlay_text('Test', box=True, box_border=[1, 2, 3, 4, 5])).collect()
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=re.escape('box_border must be a list or tuple of 1-4 non-negative ints')
        ):
            t.select(t.video.overlay_text('Test', box=True, box_border=[-5, 10])).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be non-negative'):
            t.select(t.video.overlay_text('x', start_time=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'end_time must be non-negative'):
            t.select(t.video.overlay_text('x', end_time=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be less than end_time'):
            t.select(t.video.overlay_text('x', start_time=3.0, end_time=1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be less than end_time'):
            t.select(t.video.overlay_text('x', start_time=2.0, end_time=2.0)).collect()

    @pytest.mark.parametrize(
        'bbox_format,bbox',
        [
            ('xywh', [0, 0, 160, 80]),  # x, y, width, height
            ('xyxy', [0, 0, 160, 80]),  # x1, y1, x2, y2
            ('cxcywh', [80, 40, 160, 80]),  # center_x, center_y, width, height
        ],
    )
    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('encoder_args', [None, {'crf': '18'}])
    def test_crop(
        self,
        uses_db: None,
        tmp_path: Path,
        bbox_format: Literal['xywh', 'xyxy', 'cxcywh'],
        bbox: list[int],
        encoder_args: dict[str, Any] | None,
    ) -> None:
        t = pxt.create_table('crop_test', {'video': pxt.Video | None})
        videos = get_video_files()
        validate_update_status(t.insert({'video': f} for f in videos), expected_rows=len(videos))

        crop = t.video.crop(bbox, bbox_format=bbox_format, video_encoder_args=encoder_args)
        result = t.select(md=t.video.get_metadata(), cropped=crop, cropped_md=crop.get_metadata()).collect()

        # validate output dimensions
        assert all(md['streams'][0]['width'] == 160 for md in result['cropped_md'])
        assert all(md['streams'][0]['height'] == 80 for md in result['cropped_md'])

        # validate output videos
        self._validate_videos(result['cropped'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_crop_with_column(self, uses_db: None) -> None:
        """Test crop() with bbox values from a table column."""
        t = pxt.create_table('crop_column_test', {'video': pxt.Video | None, 'bbox': pxt.Json | None})
        videos = get_video_files()
        validate_update_status(
            t.insert({'video': f, 'bbox': [0, 0, 160, 80]} for f in videos), expected_rows=len(videos)
        )

        # Test with bbox from column
        result = t.select(
            cropped=t.video.crop(t.bbox, bbox_format='xywh'),
            cropped_md=t.video.crop(t.bbox, bbox_format='xywh').get_metadata(),
        ).collect()

        assert all(md['streams'][0]['width'] == 160 for md in result['cropped_md'])
        assert all(md['streams'][0]['height'] == 80 for md in result['cropped_md'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_crop_errors(self, uses_db: None) -> None:
        t = pxt.create_table('crop_error_test', {'video': pxt.Video | None})
        t.insert({'video': f} for f in get_video_files()[:1])

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='bbox must have exactly 4 non-negative integers'):
            t.select(t.video.crop([0, 0, 100])).collect()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='bbox must have exactly 4 non-negative integers'):
            t.select(t.video.crop([0, 0, 100, 100, 50])).collect()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='bbox_format must be one of'):
            t.select(t.video.crop([0, 0, 100, 100], bbox_format='invalid')).collect()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='bbox must have exactly 4 non-negative integers'):
            t.select(t.video.crop([-1, 0, 100, 100], bbox_format='xywh')).collect()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='bbox must have exactly 4 non-negative integers'):
            t.select(t.video.crop([0, -1, 100, 100], bbox_format='xywh')).collect()

        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='x2 must be greater than x1 and y2 must be greater than y1'
        ):
            t.select(t.video.crop([100, 0, 50, 100], bbox_format='xyxy')).collect()

        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='x2 must be greater than x1 and y2 must be greater than y1'
        ):
            t.select(t.video.crop([0, 100, 100, 50], bbox_format='xyxy')).collect()

        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='x2 must be greater than x1 and y2 must be greater than y1'
        ):
            t.select(t.video.crop([50, 0, 50, 100], bbox_format='xyxy')).collect()

        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='x2 must be greater than x1 and y2 must be greater than y1'
        ):
            t.select(t.video.crop([0, 50, 100, 50], bbox_format='xyxy')).collect()

    # TODO: Not working with VFR sample video or .mpg samples (PXT-986, PXT-987)
    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_with_audio(self, uses_db: None) -> None:
        from pixeltable.functions.video import with_audio

        video_filepaths = get_video_files(include_vfr=False, include_mpgs=False)
        audio_filepaths = get_audio_files()
        num_rows = min(len(video_filepaths), len(audio_filepaths))

        t = pxt.create_table('test_add_audio', {'video': pxt.Video | None, 'audio': pxt.Audio | None})
        validate_update_status(
            t.insert({'video': video_filepaths[i], 'audio': audio_filepaths[i]} for i in range(num_rows)),
            expected_rows=num_rows,
        )

        validate_update_status(t.add_computed_column(with_audio=with_audio(t.video, t.audio)))
        result = t.select(reference=t.video.get_duration(), duration=t.with_audio.get_duration()).collect()
        assert len(result) == num_rows
        assert all(row['reference'] == row['duration'] for row in result)

        # test with offsets
        validate_update_status(
            t.add_computed_column(with_offset=with_audio(t.video, t.audio, video_start_time=1.0, audio_start_time=0.5))
        )
        result = t.select(reference=t.video.get_duration() - 1.0, duration=t.with_offset.get_duration()).collect()
        assert all(math.isclose(row['reference'], row['duration'], abs_tol=0.05) for row in result)

        # test with offsets and duration
        validate_update_status(
            t.add_computed_column(
                with_duration=with_audio(
                    t.video, t.audio, video_duration=5.0, video_start_time=1.0, audio_duration=4.0, audio_start_time=0.5
                )
            )
        )
        result = t.select(duration=t.with_duration.get_duration()).collect()
        assert all(math.isclose(5.0, row['duration'], abs_tol=0.25) for row in result)

        # error conditions
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='video_start_time must be non-negative'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, video_start_time=-1.0))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='audio_start_time must be non-negative'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, audio_start_time=-1.0))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='video_duration must be positive'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, video_duration=0.0))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='video_duration must be positive'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, video_duration=-1.0))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='audio_duration must be positive'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, audio_duration=0.0))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='audio_duration must be positive'):
            t.add_computed_column(invalid=with_audio(t.video, t.audio, audio_duration=-1.0))

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_resize(self, uses_db: None, tmp_path: Path) -> None:
        videos = get_video_files()
        videos.append(generate_test_video(tmp_path, duration=1.0, size='640x360'))
        t = pxt.create_table('resize_test', {'video': pxt.Video | None})
        t.insert([{'video': v} for v in videos])

        md = t.video.get_metadata()

        def _even(x: float) -> int:
            """Round to nearest even integer, matching ffmpeg's -2 behavior."""
            return round(x / 2) * 2

        # resize with width only
        t.add_computed_column(resized_w=t.video.resize(width=320))
        res = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            w=t.resized_w.get_metadata().streams[0].width,
            h=t.resized_w.get_metadata().streams[0].height,
        ).collect()
        assert all(row['w'] == 320 for row in res)
        assert all(row['h'] == _even(row['orig_h'] * 320 / row['orig_w']) for row in res)

        # resize with height only
        t.add_computed_column(resized_h=t.video.resize(height=180))
        res = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            w=t.resized_h.get_metadata().streams[0].width,
            h=t.resized_h.get_metadata().streams[0].height,
        ).collect()
        assert all(row['w'] == _even(row['orig_w'] * 180 / row['orig_h']) for row in res)
        assert all(row['h'] == 180 for row in res)

        # resize with both width and height
        t.add_computed_column(resized_wh=t.video.resize(width=400, height=300))
        res = t.select(
            w=t.resized_wh.get_metadata().streams[0].width, h=t.resized_wh.get_metadata().streams[0].height
        ).collect()
        assert all(row['w'] == 400 for row in res)
        assert all(row['h'] == 300 for row in res)

        # resize with scale
        t.add_computed_column(resized_s=t.video.resize(scale=0.5))
        res = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            w=t.resized_s.get_metadata().streams[0].width,
            h=t.resized_s.get_metadata().streams[0].height,
        ).collect()
        assert all(row['w'] == _even(row['orig_w'] * 0.5) for row in res)
        assert all(row['h'] == _even(row['orig_h'] * 0.5) for row in res)

        # check that resize() produces valid video files
        res = t.collect()
        resized_videos = res['resized_w'] + res['resized_h'] + res['resized_s'] + res['resized_wh']
        self._validate_videos(resized_videos)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_resize_errors(self, uses_db: None, tmp_path: Path) -> None:
        videos = get_video_files()
        t = pxt.create_table('resize_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert([{'video': v} for v in videos]))

        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='`scale` is mutually exclusive with `width` and `height`'
        ):
            t.select(t.video.resize(width=320, scale=0.5)).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='`scale` is mutually exclusive with `width` and `height`'
        ):
            t.select(t.video.resize(height=240, scale=0.5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`width` must be positive'):
            t.select(t.video.resize(width=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`width` must be positive'):
            t.select(t.video.resize(width=-180)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`height` must be positive'):
            t.select(t.video.resize(height=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`height` must be positive'):
            t.select(t.video.resize(height=-180)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`scale` must be positive'):
            t.select(t.video.resize(scale=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`scale` must be positive'):
            t.select(t.video.resize(scale=-1.0)).collect()
        with pxt_raises(
            pxt.ErrorCode.MISSING_REQUIRED, match='At least one of `width`, `height`, or `scale` must be specified'
        ):
            t.select(t.video.resize()).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('audio_mode', ['drop', 'reverse', 'keep'])
    def test_reverse(self, audio_mode: Literal['drop', 'reverse', 'keep'], uses_db: None, tmp_path: Path) -> None:
        videos = get_video_files()
        t = pxt.create_table('reverse_test', {'video': pxt.Video | None})
        validate_update_status(t.insert([{'video': v} for v in videos]))

        reversed = t.video.reverse(audio=audio_mode)
        _ = t.select(t.video, d=t.video.get_duration()).collect()
        result = (
            t.select(
                orig_duration=t.video.get_duration(),
                reversed=reversed,
                reversed_duration=reversed.get_duration(),
                orig_md=t.video.get_metadata(),
                reversed_md=reversed.get_metadata(),
            )
            .where(t.video.get_duration() != None)
            .collect()
        )
        assert len(result) == len(videos)
        # reversed video should have approximately the same duration as the original
        assert all(row['reversed_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        def has_audio(md: dict) -> bool:
            return any(info['type'] == 'audio' for info in md['streams'])

        # if we're not dropping audio and the original video has audio, the reversed one should have it as well
        if audio_mode != 'drop':
            assert all(has_audio(row['orig_md']) == has_audio(row['reversed_md']) for row in result)

        self._validate_videos(result['reversed'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_scroll(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('scroll_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # scroll rightward with a 160px-wide viewport
        scrolled = t.video.scroll(w=160, x_speed=50)
        result = t.select(orig_h=md.streams[0].height, scrolled=scrolled, scrolled_md=scrolled.get_metadata()).collect()

        assert all(row['scrolled'] is not None for row in result)
        assert all(row['scrolled_md']['streams'][0]['width'] == 160 for row in result)
        assert all(row['scrolled_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        # validate output videos
        self._validate_videos(result['scrolled'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_scroll_errors(self, uses_db: None, tmp_path: Path) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('scroll_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        with pxt_raises(
            pxt.ErrorCode.MISSING_REQUIRED, match=r'at least one of .x_speed. or .y_speed. must be non-zero'
        ):
            t.select(t.video.scroll(w=160)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'viewport.*must not exceed input dimensions'):
            t.select(t.video.scroll(w=99999, x_speed=10)).collect()
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='at least one of `w` or `h`'):
            t.select(t.video.scroll(x_speed=10)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'`w` must be positive'):
            t.select(t.video.scroll(w=0, x_speed=10)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'`h` must be positive'):
            t.select(t.video.scroll(h=-10, y_speed=10)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'x_start must be between'):
            t.select(t.video.scroll(w=160, x_speed=10, x_start=9999)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'y_start must be between'):
            t.select(t.video.scroll(w=160, x_speed=10, y_start=9999)).collect()

        # a viewport equal to the input dimensions leaves nothing to scroll
        known_size = pxt.create_table('scroll_known_size', {'video': pxt.Video | None})
        validate_update_status(known_size.insert(video=generate_test_video(tmp_path, size='640x360')), expected_rows=1)
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='equals input dimensions'):
            known_size.select(known_size.video.scroll(w=640, h=360, x_speed=10)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_zoom(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('zoom_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # zoom in (default)
        zoomed_in = t.video.zoom()
        # zoom out
        zoomed_out = t.video.zoom(start_scale=1.3, end_scale=1.0)
        # zoom with custom center
        zoomed_corner = t.video.zoom(end_scale=1.5, center=[0.25, 0.25])

        result = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            zoomed_in=zoomed_in,
            zoomed_in_md=zoomed_in.get_metadata(),
            zoomed_out=zoomed_out,
            zoomed_corner=zoomed_corner,
        ).collect()

        assert all(row['zoomed_in'] is not None for row in result)
        assert all(row['zoomed_out'] is not None for row in result)
        assert all(row['zoomed_corner'] is not None for row in result)
        assert all(row['zoomed_in_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['zoomed_in_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        # validate output videos
        self._validate_videos(result['zoomed_in'] + result['zoomed_out'] + result['zoomed_corner'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_zoom_errors(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('zoom_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_scale must be >= 1\.0'):
            t.select(t.video.zoom(start_scale=0.5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'end_scale must be >= 1\.0'):
            t.select(t.video.zoom(end_scale=0.5)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'center must be'):
            t.select(t.video.zoom(center=[0.5])).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'center must be'):
            t.select(t.video.zoom(center=[0.5, 1.5])).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('fade_fn', [pxtf.video.fade_in, pxtf.video.fade_out])
    def test_fade(self, fade_fn: pxt.Function, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('fade_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()
        faded = fade_fn(t.video, duration=0.5)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_duration=md.streams[0].duration_seconds,
                faded=faded,
                faded_duration=faded.get_metadata().streams[0].duration_seconds,
            )
            .collect()
        )
        assert len(result) > 0

        assert all(row['faded'] is not None for row in result)
        assert all(row['faded_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        self._validate_videos(result['faded'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_fade_errors(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('fade_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(t.video.fade_in(duration=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(t.video.fade_in(duration=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(t.video.fade_out(duration=0)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_speed(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('speed_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # 2x speed: duration should halve
        fast = t.video.speed(factor=2.0)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_duration=md.streams[0].duration_seconds,
                fast=fast,
                fast_duration=fast.get_metadata().streams[0].duration_seconds,
            )
            .collect()
        )
        assert len(result) > 0

        assert all(row['fast'] is not None for row in result)
        assert all(row['fast_duration'] == pytest.approx(row['orig_duration'] / 2, abs=0.2) for row in result)

        self._validate_videos(result['fast'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_speed_errors(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('speed_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'factor must be positive'):
            t.select(t.video.speed(factor=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'factor must be positive'):
            t.select(t.video.speed(factor=-1.0)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_mirror(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('mirror_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()
        mx = t.video.mirror_x()
        my = t.video.mirror_y()
        result = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            mx=mx,
            mx_md=mx.get_metadata(),
            my=my,
            my_md=my.get_metadata(),
        ).collect()

        assert all(row['mx'] is not None for row in result)
        assert all(row['my'] is not None for row in result)
        assert all(row['mx_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['mx_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        assert all(row['my_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['my_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        self._validate_videos(result['mx'] + result['my'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_rotate(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('rotate_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # rotate without expand: dimensions unchanged
        rotated = t.video.rotate(angle=45)
        result = t.select(
            orig_w=md.streams[0].width, orig_h=md.streams[0].height, rotated=rotated, rotated_md=rotated.get_metadata()
        ).collect()

        assert all(row['rotated'] is not None for row in result)
        assert all(row['rotated_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['rotated_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        # rotate with expand: dimensions should grow
        expanded = t.video.rotate(angle=45, expand=True)
        result2 = t.select(
            orig_w=md.streams[0].width,
            orig_h=md.streams[0].height,
            expanded=expanded,
            expanded_md=expanded.get_metadata(),
        ).collect()

        assert all(row['expanded'] is not None for row in result2)
        assert all(row['expanded_md']['streams'][0]['width'] >= row['orig_w'] for row in result2)
        assert all(row['expanded_md']['streams'][0]['height'] >= row['orig_h'] for row in result2)

        self._validate_videos(result['rotated'] + result2['expanded'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_grayscale(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('grayscale_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()
        gray = t.video.grayscale()
        result = t.select(
            orig_w=md.streams[0].width, orig_h=md.streams[0].height, gray=gray, gray_md=gray.get_metadata()
        ).collect()

        assert all(row['gray'] is not None for row in result)
        assert all(row['gray_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['gray_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        self._validate_videos(result['gray'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    @pytest.mark.parametrize('x_sign,y_sign,axis', [(-1, 0, 'x'), (+1, 0, 'x'), (0, -1, 'y'), (0, +1, 'y')])
    def test_pan(self, x_sign: int, y_sign: int, axis: str, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('pan_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()
        panned = t.video.pan(x_sign=x_sign, y_sign=y_sign, crop_pct=0.2)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width, orig_h=md.streams[0].height, panned=panned, panned_md=panned.get_metadata()
            )
            .collect()
        )
        assert len(result) > 0

        assert all(row['panned'] is not None for row in result)
        if axis == 'x':
            # width should be ~80% of original, height unchanged
            assert all(row['panned_md']['streams'][0]['height'] == row['orig_h'] for row in result)
            assert all(row['panned_md']['streams'][0]['width'] < row['orig_w'] for row in result)
        else:
            # height should be ~80% of original, width unchanged
            assert all(row['panned_md']['streams'][0]['width'] == row['orig_w'] for row in result)
            assert all(row['panned_md']['streams'][0]['height'] < row['orig_h'] for row in result)

        self._validate_videos(result['panned'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_pan_by_column(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('pan_col_test', {'video': pxt.Video | None, 'pan_sign': pxt.Int | None})
        rows = [{'video': f, 'pan_sign': +1 if i % 2 == 0 else -1} for i, f in enumerate(video_filepaths)]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        md = t.video.get_metadata()
        panned = t.video.pan(x_sign=t.pan_sign, crop_pct=0.2)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(orig_w=md.streams[0].width, orig_h=md.streams[0].height, panned_md=panned.get_metadata())
            .collect()
        )
        assert len(result) > 0
        # both signs crop horizontally to ~80% of width and leave height unchanged
        assert all(row['panned_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        assert all(row['panned_md']['streams'][0]['width'] < row['orig_w'] for row in result)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_pan_errors(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('pan_err_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        # both signs zero degenerates to scroll() with x_speed=y_speed=0, which scroll rejects
        with pytest.raises(pxt.Error, match=r'at least one of `x_speed` or `y_speed` must be non-zero'):
            t.select(t.video.pan()).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_scene_detect(self, uses_db: None) -> None:
        skip_test_if_not_installed('scenedetect')
        video_filepaths = get_video_files()

        test_params: list[tuple[pxt.Function, dict[str, Any]]] = [
            (pxtf.video.scene_detect_adaptive, {}),
            (pxtf.video.scene_detect_content, {}),
            (pxtf.video.scene_detect_threshold, {}),
            (pxtf.video.scene_detect_histogram, {}),
            (pxtf.video.scene_detect_hash, {}),
            (
                pxtf.video.scene_detect_adaptive,
                {
                    'adaptive_threshold': 4.0,
                    'min_scene_len': 20,
                    'window_width': 3,
                    'min_content_val': 15.0,
                    'delta_hue': 2.0,
                    'delta_sat': 2.0,
                    'delta_lum': 2.0,
                    'delta_edges': 1.0,
                    'luma_only': True,
                    'kernel_size': None,
                },
            ),
            (
                pxtf.video.scene_detect_content,
                {
                    'threshold': 27.0,
                    'min_scene_len': 15,
                    'delta_hue': 2.0,
                    'delta_sat': 2.0,
                    'delta_lum': 2.0,
                    'delta_edges': 1.0,
                    'luma_only': True,
                    'kernel_size': None,
                    'filter_mode': 'suppress',
                },
            ),
            (
                pxtf.video.scene_detect_threshold,
                {
                    'threshold': 12.0,
                    'min_scene_len': 15,
                    'fade_bias': 1.0,
                    'add_final_scene': True,
                    'method': 'ceiling',
                },
            ),
            (pxtf.video.scene_detect_histogram, {'threshold': 0.1, 'bins': 256, 'min_scene_len': 15}),
            (pxtf.video.scene_detect_hash, {'threshold': 0.595, 'size': 24, 'lowpass': 3, 'min_scene_len': 15}),
        ]
        for udf, params in test_params:
            t = pxt.create_table('videos', {'video': pxt.Video | None}, if_exists='replace')
            t.insert({'video': p} for p in video_filepaths)
            status = t.add_computed_column(scenes=udf(t.video, fps=2.0, **params))
            assert status.num_excs == 0
            res = t.select(t.scenes).collect()
            assert len(res) == len(video_filepaths)
            assert all(len(row['scenes']) > 0 for row in res)

            all_scenes = [scene for row in res for scene in row['scenes']]
            assert all(s['start_time'] is not None for s in all_scenes)
            assert all(s['start_pts'] is not None for s in all_scenes)
            assert all(s['duration'] is not None for s in all_scenes)
            assert all(s['start_time'] >= 0.0 for s in all_scenes)
            assert all(s['start_pts'] >= 0 for s in all_scenes)
            assert all(s['duration'] > 0.0 for s in all_scenes)
            # scenes are ordered chronologically
            assert all(
                row['scenes'][i]['start_time'] <= row['scenes'][i + 1]['start_time']
                for row in res
                for i in range(len(row['scenes']) - 1)
            )

        # make sure the output is usable for video_splitter()
        v = pxt.create_view(
            'scenes_view', t, iterator=video_splitter(t.video, segment_times=t.scenes[1:].start_time, mode='accurate')
        )
        _ = v.collect()

        for scene_detect in (
            pxtf.video.scene_detect_adaptive,
            pxtf.video.scene_detect_content,
            pxtf.video.scene_detect_threshold,
            pxtf.video.scene_detect_histogram,
            pxtf.video.scene_detect_hash,
        ):
            for fps in (0.0, -1.0):
                with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`fps` must be a positive number'):
                    _ = t.select(scene_detect(t.video, fps=fps)).collect()

    def test_scene_detect_cut_at_scene_start(self, init_env: None) -> None:
        skip_test_if_not_installed('scenedetect')
        from scenedetect import FrameTimecode  # type: ignore[import-untyped]

        from pixeltable.functions.video.scene_detect import _scene_detect

        class StubDetector:
            """Reports cuts at given positions in the sequence of sampled frames."""

            frame_cuts: set[int]  # positions at which process_frame() reports a cut at the current frame
            final_cuts: list[int]  # positions of the cuts that post_process() reports
            timecodes: list[FrameTimecode]  # of the frames passed to process_frame()

            def __init__(self, frame_cuts: set[int], final_cuts: list[int]) -> None:
                self.frame_cuts = frame_cuts
                self.final_cuts = final_cuts
                self.timecodes = []

            def process_frame(self, timecode: FrameTimecode, frame_img: Any) -> list[FrameTimecode]:
                self.timecodes.append(timecode)
                return [timecode] if len(self.timecodes) - 1 in self.frame_cuts else []

            def post_process(self, timecode: FrameTimecode) -> list[FrameTimecode]:
                return [self.timecodes[i] for i in self.final_cuts]

        video = get_video_files()[0]

        # scenedetect >= 0.7.2 reports a cut at the first frame of a video that starts faded out: the cut doesn't
        # produce a zero-duration scene, and without other cuts the whole video is one scene
        scenes = _scene_detect(video, 2.0, StubDetector(frame_cuts=set(), final_cuts=[0]))
        assert len(scenes) == 1
        assert scenes[0]['duration'] > 0.0

        # the cut at the first frame is skipped; the cuts at the next two frames end the scenes that start at the first
        # and second frame, and the third scene runs to the end of the video
        scenes = _scene_detect(video, 2.0, StubDetector(frame_cuts={0, 1, 2}, final_cuts=[]))
        assert len(scenes) == 3
        assert all(s['duration'] > 0.0 for s in scenes)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_scene_detect_spans_video(self, uses_db: None, tmp_path: Path) -> None:
        skip_test_if_not_installed('scenedetect')
        # 1 s of red at 25 fps, then a single red frame lasting 1 s
        vfr = [('red', 25), ('red', 1)]
        # (video, expected (start_time, duration) of each scene)
        scenarios: list[tuple[str, list[tuple[float, float]]]] = [
            (generate_color_video(tmp_path, [('red', 25), ('red', 25)]), [(0.0, 2.0)]),
            (generate_color_video(tmp_path, [('red', 25), ('blue', 25)]), [(0.0, 1.0), (1.0, 1.0)]),
            (
                generate_color_video(tmp_path, [('red', 25), ('blue', 25), ('red', 25)]),
                [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)],
            ),
            (generate_color_video(tmp_path, vfr), [(0.0, 2.0)]),
            # the frames have no durations, and the DURATION tag records the end
            (generate_color_video(tmp_path, vfr, extension='mkv'), [(0.0, 2.0)]),
            (generate_color_video(tmp_path, vfr, extension='mkv', start_time=0.5), [(0.5, 2.0)]),
            # neither the frames nor the headers record the end; the last frame lasts 1/25 s (nominal frame rate)
            (generate_color_video(tmp_path, vfr, extension='flv'), [(0.08, 1.04)]),
        ]
        t = pxt.create_table('videos', {'video': pxt.Video | None, 'expected': pxt.Json})
        t.insert({'video': video, 'expected': expected} for video, expected in scenarios)
        res = t.select(
            t.expected, all_frames=t.video.scene_detect_content(), fps_2=t.video.scene_detect_content(fps=2.0)
        ).collect()
        for row in res:
            for scenes in (row['all_frames'], row['fps_2']):
                assert [s['start_time'] for s in scenes] == pytest.approx([start for start, _ in row['expected']])
                assert [s['duration'] for s in scenes] == pytest.approx([duration for _, duration in row['expected']])

        t = pxt.create_table('fixtures', {'video': pxt.Video | None})
        # get_duration() doesn't match the frame timestamps of the .mpg files
        t.insert({'video': p} for p in get_video_files(include_mpgs=False))
        res = t.select(duration=t.video.get_duration(), scenes=t.video.scene_detect_content(fps=2.0)).collect()
        for row in res:
            scenes = row['scenes']
            ends = [s['start_time'] + s['duration'] for s in scenes]
            assert scenes[0]['start_time'] == 0.0
            assert ends[:-1] == pytest.approx([s['start_time'] for s in scenes[1:]])
            assert ends[-1] == pytest.approx(row['duration'])

    @pytest.mark.db_roots('local', reason='reads Env default video encoder config')
    def test_default_video_codec(self, uses_db: None) -> None:
        result = av_utils.run_ffmpeg(['-version'])
        print(f'ffmpeg -version:\n{result.stdout}')

        default_encoder = Env.get().default_video_encoder
        assert default_encoder == 'libx264'

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_to_video(self, uses_db: None, tmp_path: Path) -> None:
        image_filepaths = get_image_files()[:3]
        t = pxt.create_table('to_video_test', {'image': pxt.Image | None})
        validate_update_status(t.insert({'image': f} for f in image_filepaths), expected_rows=len(image_filepaths))

        # 5-second video at default fps
        t.add_computed_column(vid=t.image.to_video(duration=5.0))
        result = t.select(vid=t.vid, duration=t.vid.get_duration()).collect()
        assert all(row['vid'] is not None for row in result)
        assert all(row['duration'] == pytest.approx(5.0, abs=0.2) for row in result)

        # different fps
        t.add_computed_column(vid30=t.image.to_video(duration=2.0, fps=30))
        result = t.select(vid30=t.vid30, duration=t.vid30.get_duration()).collect()
        assert all(row['vid30'] is not None for row in result)
        assert all(row['duration'] == pytest.approx(2.0, abs=0.2) for row in result)

        self._validate_videos(t.select(t.vid).collect()['vid'])
        self._validate_videos(t.select(t.vid30).collect()['vid30'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_to_video_errors(self, uses_db: None) -> None:
        image_filepaths = get_image_files()[:1]
        t = pxt.create_table('to_video_err', {'image': pxt.Image | None})
        validate_update_status(t.insert({'image': f} for f in image_filepaths), expected_rows=1)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(t.image.to_video(duration=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(t.image.to_video(duration=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'fps must be positive'):
            t.select(t.image.to_video(duration=1.0, fps=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'fps must be positive'):
            t.select(t.image.to_video(duration=1.0, fps=-5)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_mix_audio(self, uses_db: None, tmp_path: Path) -> None:
        # generate videos with audio so we have a known baseline
        video = generate_test_video(tmp_path, duration=3.0, has_audio=True)
        audio_filepaths = get_audio_files()
        assert len(audio_filepaths) > 0

        t = pxt.create_table('mix_audio_test', {'video': pxt.Video | None, 'audio': pxt.Audio | None})
        validate_update_status(t.insert([{'video': video, 'audio': audio_filepaths[0]}]), expected_rows=1)

        # basic mix: output duration should match the original video
        t.add_computed_column(mixed=t.video.mix_audio(t.audio, audio_volume=0.3))
        result = t.select(orig_duration=t.video.get_duration(), mixed_duration=t.mixed.get_duration()).collect()
        assert all(row['mixed_duration'] == pytest.approx(row['orig_duration'], abs=0.1) for row in result)

        # mix with delayed audio
        t.add_computed_column(delayed=t.video.mix_audio(t.audio, audio_start_time=1.0, audio_volume=0.5))
        result = t.select(orig_duration=t.video.get_duration(), delayed_duration=t.delayed.get_duration()).collect()
        assert all(row['delayed_duration'] == pytest.approx(row['orig_duration'], abs=0.1) for row in result)

        self._validate_videos(t.select(t.mixed).collect()['mixed'])
        self._validate_videos(t.select(t.delayed).collect()['delayed'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_mix_audio_errors(self, uses_db: None, tmp_path: Path) -> None:
        video = generate_test_video(tmp_path, duration=2.0, has_audio=True)
        audio_filepaths = get_audio_files()

        t = pxt.create_table('mix_audio_err', {'video': pxt.Video | None, 'audio': pxt.Audio | None})
        validate_update_status(t.insert([{'video': video, 'audio': audio_filepaths[0]}]), expected_rows=1)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'audio_volume must be non-negative'):
            t.select(t.video.mix_audio(t.audio, audio_volume=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'original_volume must be non-negative'):
            t.select(t.video.mix_audio(t.audio, original_volume=-0.5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'audio_start_time must be non-negative'):
            t.select(t.video.mix_audio(t.audio, audio_start_time=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'dropout_transition must be non-negative'):
            t.select(t.video.mix_audio(t.audio, dropout_transition=-0.1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'mix_duration must be one of'):
            t.select(t.video.mix_audio(t.audio, mix_duration='bogus')).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'align_to_video must be one of'):
            t.select(t.video.mix_audio(t.audio, align_to_video='bogus')).collect()

        # silent video should raise a clear error
        silent_video = generate_test_video(tmp_path, duration=2.0, has_audio=False)
        t2 = pxt.create_table('mix_audio_silent_err', {'video': pxt.Video | None, 'audio': pxt.Audio | None})
        validate_update_status(t2.insert([{'video': silent_video, 'audio': audio_filepaths[0]}]), expected_rows=1)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'requires a video with an audio stream'):
            t2.select(t2.video.mix_audio(t2.audio)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_mix_audio_duration_modes(self, uses_db: None, tmp_path: Path) -> None:
        def make_audio(duration: float, name: str) -> str:
            out = tmp_path / f'{name}.m4a'
            av_utils.run_ffmpeg(
                ['-f', 'lavfi', '-i', f'sine=frequency=220:duration={duration}', '-c:a', 'aac', '-y', str(out)]
            )
            return str(out)

        video_duration = 3.0
        video = generate_test_video(tmp_path, duration=video_duration, has_audio=True)
        long_audio = make_audio(5.0, 'long')
        short_audio = make_audio(1.0, 'short')

        t = pxt.create_table(
            'mix_audio_durations',
            {'video': pxt.Video | None, 'long_audio': pxt.Audio | None, 'short_audio': pxt.Audio | None},
        )
        validate_update_status(
            t.insert([{'video': video, 'long_audio': long_audio, 'short_audio': short_audio}]), expected_rows=1
        )

        # mix_duration='longest' with align_to_video='none': mixed audio runs to the longer track (5s)
        t.add_computed_column(longest=t.video.mix_audio(t.long_audio, mix_duration='longest', align_to_video='none'))
        # mix_duration='shortest' with align_to_video='none': cut to the shorter track (3s, the original audio)
        t.add_computed_column(shortest=t.video.mix_audio(t.long_audio, mix_duration='shortest', align_to_video='none'))
        # align_to_video='trim' caps a long mix at the video stream duration
        t.add_computed_column(trimmed=t.video.mix_audio(t.long_audio, mix_duration='longest', align_to_video='trim'))
        # align_to_video='pad' extends a short mix up to the video stream duration
        t.add_computed_column(padded=t.video.mix_audio(t.short_audio, mix_duration='shortest', align_to_video='pad'))
        # dropout_transition=0 should produce a valid mix
        t.add_computed_column(
            no_dropout=t.video.mix_audio(t.long_audio, mix_duration='longest', dropout_transition=0.0)
        )
        # normalize=False keeps audio_volume=1.0 + original_volume=1.0 at full level;
        t.add_computed_column(no_norm=t.video.mix_audio(t.long_audio, normalize=False, align_to_video='none'))
        # normalize=True halves each contribution by the input count, so peak is ~6 dB lower.
        t.add_computed_column(normed=t.video.mix_audio(t.long_audio, normalize=True, align_to_video='none'))

        rows = t.select(t.longest, t.shortest, t.trimmed, t.padded, t.no_dropout, t.no_norm, t.normed).collect()
        assert len(rows) == 1
        row = rows[0]

        assert all(row[col] is not None for col in ('longest', 'shortest', 'trimmed', 'padded', 'no_dropout'))

        longest_dur = av_utils.get_audio_duration(row['longest'])
        shortest_dur = av_utils.get_audio_duration(row['shortest'])
        trimmed_dur = av_utils.get_audio_duration(row['trimmed'])
        padded_dur = av_utils.get_audio_duration(row['padded'])
        assert longest_dur is not None
        assert shortest_dur is not None
        assert trimmed_dur is not None
        assert padded_dur is not None

        # 'longest' runs to the end of the longer added-audio track (5s), past the video duration.
        assert longest_dur == pytest.approx(5.0, abs=0.2)
        assert longest_dur > video_duration + 1.0
        # 'shortest' truncates to the end of the shorter input. ffmpeg's amix has an idiosyncrasy
        # that lands the muxed audio stream measurably below the nominal shorter duration, so
        # assert the semantic ordering rather than an exact value.
        assert shortest_dur < longest_dur
        assert shortest_dur <= video_duration + 0.2
        # 'trim' caps a long mix at the video stream duration; 'pad' extends a short mix up to it.
        assert trimmed_dur == pytest.approx(video_duration, abs=0.2)
        assert padded_dur == pytest.approx(video_duration, abs=0.2)

        # normalize=False should be measurably louder than normalize=True (~6 dB delta in theory).
        # Use a conservative 3 dB threshold to absorb encoder variation.
        peak_no_norm = av_utils.get_max_volume_db(row['no_norm'])
        peak_normed = av_utils.get_max_volume_db(row['normed'])
        assert peak_no_norm is not None
        assert peak_normed is not None
        assert peak_no_norm - peak_normed > 3.0

        self._validate_videos([row[col] for col in ('longest', 'shortest', 'trimmed', 'padded', 'no_dropout')])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_mix_audio_pad_with_slow_video_encoder(self, uses_db: None, tmp_path: Path) -> None:
        # ffmpeg 7.1.1 deadlocked on every run of this input while mix_audio() read the original audio through the
        # video's demuxer: the slow encoder keeps the video behind the padded audio, and the 5 seconds of original audio
        # after the short track ends fill the paused filtergraph's input queues
        video_duration = 6.0
        video = generate_test_video(tmp_path, duration=video_duration, size='320x180')
        short_audio = str(tmp_path / 'short.m4a')
        av_utils.run_ffmpeg(['-f', 'lavfi', '-i', 'sine=frequency=220:duration=1', '-c:a', 'aac', short_audio])

        t = pxt.create_table('mix_audio_slow_encoder', {'video': pxt.Video | None, 'audio': pxt.Audio | None})
        validate_update_status(t.insert([{'video': video, 'audio': short_audio}]), expected_rows=1)
        padded = t.video.mix_audio(
            t.audio,
            mix_duration='shortest',
            align_to_video='pad',
            video_encoder='libx264',
            video_encoder_args={'preset': 'veryslow'},
        )
        t.add_computed_column(padded=padded)

        padded_path = t.select(t.padded).collect()[0]['padded']
        assert av_utils.get_audio_duration(padded_path) == pytest.approx(video_duration, abs=0.2)
        self._validate_videos([padded_path])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_overlay_image(self, uses_db: None, tmp_path: Path) -> None:
        video_filepaths = get_video_files()
        image_filepaths = get_image_files()[:1]

        t = pxt.create_table('overlay_image_test', {'video': pxt.Video | None, 'logo': pxt.Image | None})
        validate_update_status(
            t.insert([{'video': video, 'logo': image_filepaths[0]} for video in video_filepaths]),
            expected_rows=len(video_filepaths),
        )

        # basic overlay: centered, full opacity
        t.add_computed_column(basic=t.video.overlay_image(t.logo))
        result = t.select(
            basic=t.basic, orig_duration=t.video.get_duration(), basic_duration=t.basic.get_duration()
        ).collect()
        assert all(row['basic'] is not None for row in result)
        assert all(row['basic_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        # positioned overlay with scale and opacity
        t.add_computed_column(
            styled=t.video.overlay_image(t.logo, horizontal_align='right', vertical_align='top', scale=0.1, opacity=0.5)
        )
        result = t.select(
            t.styled, orig_duration=t.video.get_duration(), styled_duration=t.styled.get_duration()
        ).collect()
        assert all(row['styled'] is not None for row in result)
        assert all(row['styled_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        # left/bottom alignment with margins
        t.add_computed_column(
            corner=t.video.overlay_image(
                t.logo, horizontal_align='left', horizontal_margin=10, vertical_align='bottom', vertical_margin=20
            )
        )
        result = t.select(
            t.corner, orig_duration=t.video.get_duration(), corner_duration=t.corner.get_duration()
        ).collect()
        assert all(row['corner'] is not None for row in result)
        assert all(row['corner_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        # timed overlay
        t.add_computed_column(timed=t.video.overlay_image(t.logo, start_time=0.5, end_time=2.0))
        result = t.select(
            t.timed, orig_duration=t.video.get_duration(), timed_duration=t.timed.get_duration()
        ).collect()
        assert all(row['timed'] is not None for row in result)
        assert all(row['timed_duration'] == pytest.approx(row['orig_duration'], abs=0.2) for row in result)

        self._validate_videos(t.select(t.basic).collect()['basic'])
        self._validate_videos(t.select(t.styled).collect()['styled'])
        self._validate_videos(t.select(t.corner).collect()['corner'])
        self._validate_videos(t.select(t.timed).collect()['timed'])

        # overlay should preserve audio when present
        video_with_audio = generate_test_video(tmp_path, duration=2.0, has_audio=True)
        t2 = pxt.create_table('overlay_image_audio', {'video': pxt.Video | None, 'logo': pxt.Image | None})
        validate_update_status(t2.insert([{'video': video_with_audio, 'logo': image_filepaths[0]}]), expected_rows=1)
        t2.add_computed_column(overlaid=t2.video.overlay_image(t2.logo))
        result_paths = t2.select(t2.overlaid).collect()['overlaid']
        assert all(av_utils.has_audio_stream(str(p)) for p in result_paths)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_overlay_image_errors(self, uses_db: None, tmp_path: Path) -> None:
        video = generate_test_video(tmp_path, duration=2.0)
        image_filepaths = get_image_files()[:1]

        t = pxt.create_table('overlay_image_err', {'video': pxt.Video | None, 'logo': pxt.Image | None})
        validate_update_status(t.insert([{'video': video, 'logo': image_filepaths[0]}]), expected_rows=1)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'opacity must be between'):
            t.select(t.video.overlay_image(t.logo, opacity=1.5)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'opacity must be between'):
            t.select(t.video.overlay_image(t.logo, opacity=-0.1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'scale must be positive'):
            t.select(t.video.overlay_image(t.logo, scale=0.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'scale must be positive'):
            t.select(t.video.overlay_image(t.logo, scale=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'horizontal_margin must be non-negative'):
            t.select(t.video.overlay_image(t.logo, horizontal_margin=-1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'vertical_margin must be non-negative'):
            t.select(t.video.overlay_image(t.logo, vertical_margin=-1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be non-negative'):
            t.select(t.video.overlay_image(t.logo, start_time=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'end_time must be non-negative'):
            t.select(t.video.overlay_image(t.logo, end_time=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be less than end_time'):
            t.select(t.video.overlay_image(t.logo, start_time=3.0, end_time=1.0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'start_time must be less than end_time'):
            t.select(t.video.overlay_image(t.logo, start_time=2.0, end_time=2.0)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_adjust_brightness(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('brightness_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # dim to 50%: should preserve duration and resolution
        dimmed = t.video.adjust_brightness(factor=0.5)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width, orig_h=md.streams[0].height, dimmed=dimmed, dimmed_md=dimmed.get_metadata()
            )
            .collect()
        )
        assert len(result) > 0
        assert all(row['dimmed'] is not None for row in result)
        assert all(row['dimmed_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['dimmed_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        dimmed_result = result

        # brighten: should also preserve resolution
        bright = t.video.adjust_brightness(factor=1.5)
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width, orig_h=md.streams[0].height, bright=bright, bright_md=bright.get_metadata()
            )
            .collect()
        )
        assert all(row['bright'] is not None for row in result)
        assert all(row['bright_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['bright_md']['streams'][0]['height'] == row['orig_h'] for row in result)

        self._validate_videos(dimmed_result['dimmed'])
        self._validate_videos(result['bright'])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_adjust_brightness_errors(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('brightness_err', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'factor must be non-negative'):
            t.select(t.video.adjust_brightness(factor=-0.5)).collect()

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_transition(self, uses_db: None, tmp_path: Path) -> None:
        from pixeltable.functions.video import transition

        # generate two videos with known durations for predictable output
        v1 = generate_test_video(tmp_path, duration=3.0, size='640x360')
        v2 = generate_test_video(tmp_path, duration=3.0, size='640x360')

        t = pxt.create_table('transition_test', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(t.insert([{'v1': v1, 'v2': v2}]), expected_rows=1)

        # crossfade: output duration = 3 + 3 - 1 = 5 seconds
        t.add_computed_column(faded=transition(t.v1, t.v2, effect='fade', duration=1.0))
        result = t.select(
            d1=t.v1.get_duration(), d2=t.v2.get_duration(), faded_duration=t.faded.get_duration()
        ).collect()
        expected_duration = result[0]['d1'] + result[0]['d2'] - 1.0
        assert result[0]['faded_duration'] == pytest.approx(expected_duration, abs=0.3)
        self._validate_videos(t.select(t.faded).collect()['faded'])

        # wipe transition
        t.add_computed_column(wiped=transition(t.v1, t.v2, effect='wipeleft', duration=0.5))
        result = t.select(
            d1=t.v1.get_duration(), d2=t.v2.get_duration(), wiped_duration=t.wiped.get_duration()
        ).collect()
        expected_duration = result[0]['d1'] + result[0]['d2'] - 0.5
        assert result[0]['wiped_duration'] == pytest.approx(expected_duration, abs=0.3)
        self._validate_videos(t.select(t.wiped).collect()['wiped'])

        # asymmetric audio: only v1 has audio
        v1_audio = generate_test_video(tmp_path, duration=2.0, size='640x360', has_audio=True)
        v2_silent = generate_test_video(tmp_path, duration=2.0, size='640x360', has_audio=False)
        u = pxt.create_table('transition_audio1', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(u.insert([{'v1': v1_audio, 'v2': v2_silent}]), expected_rows=1)
        u.add_computed_column(out=transition(u.v1, u.v2, duration=0.5))
        result = u.select(
            d1=u.v1.get_duration(), d2=u.v2.get_duration(), out=u.out, out_duration=u.out.get_duration()
        ).collect()
        assert result[0]['out'] is not None
        assert result[0]['out_duration'] == pytest.approx(result[0]['d1'] + result[0]['d2'] - 0.5, abs=0.3)
        self._validate_videos([result[0]['out']])

        # asymmetric audio: only v2 has audio
        u2 = pxt.create_table('transition_audio2', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(u2.insert([{'v1': v2_silent, 'v2': v1_audio}]), expected_rows=1)
        u2.add_computed_column(out=transition(u2.v1, u2.v2, duration=0.5))
        result = u2.select(
            d1=u2.v1.get_duration(), d2=u2.v2.get_duration(), out=u2.out, out_duration=u2.out.get_duration()
        ).collect()
        assert result[0]['out'] is not None
        assert result[0]['out_duration'] == pytest.approx(result[0]['d1'] + result[0]['d2'] - 0.5, abs=0.3)
        self._validate_videos([result[0]['out']])

        # no audio on either clip
        v2_silent2 = generate_test_video(tmp_path, duration=2.0, size='640x360', has_audio=False)
        u3 = pxt.create_table('transition_noaudio', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(u3.insert([{'v1': v2_silent, 'v2': v2_silent2}]), expected_rows=1)
        u3.add_computed_column(out=transition(u3.v1, u3.v2, duration=0.5))
        result = u3.select(
            d1=u3.v1.get_duration(), d2=u3.v2.get_duration(), out=u3.out, out_duration=u3.out.get_duration()
        ).collect()
        assert result[0]['out'] is not None
        assert result[0]['out_duration'] == pytest.approx(result[0]['d1'] + result[0]['d2'] - 0.5, abs=0.3)
        self._validate_videos([result[0]['out']])

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_transition_errors(self, uses_db: None, tmp_path: Path) -> None:
        from pixeltable.functions.video import transition

        v1 = generate_test_video(tmp_path, duration=2.0, size='640x360')
        v2 = generate_test_video(tmp_path, duration=2.0, size='640x360')

        t = pxt.create_table('transition_err', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(t.insert([{'v1': v1, 'v2': v2}]), expected_rows=1)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(transition(t.v1, t.v2, duration=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'duration must be positive'):
            t.select(transition(t.v1, t.v2, duration=-1.0)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'transition duration.*exceeds duration'):
            t.select(transition(t.v1, t.v2, duration=10.0)).collect()

        # mismatched resolutions
        v_small = generate_test_video(tmp_path, duration=2.0, size='320x240')
        v_large = generate_test_video(tmp_path, duration=2.0, size='640x360')
        u = pxt.create_table('transition_res_err', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(u.insert([{'v1': v_small, 'v2': v_large}]), expected_rows=1)
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'must have the same resolution'):
            u.select(transition(u.v1, u.v2, duration=0.5)).collect()

        # duration exceeds video2
        v_long = generate_test_video(tmp_path, duration=2.0, size='640x360')
        v_short = generate_test_video(tmp_path, duration=0.5, size='640x360')
        u2 = pxt.create_table('transition_video2_err', {'v1': pxt.Video | None, 'v2': pxt.Video | None})
        validate_update_status(u2.insert([{'v1': v_long, 'v2': v_short}]), expected_rows=1)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'transition duration.*exceeds duration'):
            u2.select(transition(u2.v1, u2.v2, duration=1.0)).collect()

    def test_run_ffmpeg_ignores_stdin(self, init_env: None, tmp_path: Path) -> None:
        """ffmpeg's overwrite prompt must neither read nor wait on the caller's stdin."""
        output_path = tmp_path / 'existing.mp4'
        output_path.touch()
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b'y\n')
        os.close(write_fd)
        saved_stdin = os.dup(0)
        os.dup2(read_fd, 0)
        try:
            # a refused overwrite exits with status 1 before ffmpeg 6.1 and 0 from 6.1 on
            stderr = av_utils.run_ffmpeg(['-i', get_video_files()[0], '-c', 'copy', str(output_path)]).stderr
        except subprocess.CalledProcessError as e:
            stderr = e.stderr
        finally:
            os.dup2(saved_stdin, 0)
            os.close(saved_stdin)
        assert 'already exists' in stderr
        assert output_path.stat().st_size == 0
        assert os.read(read_fd, 2) == b'y\n'
        os.close(read_fd)

    @pytest.mark.db_roots('local', reason='patches the stall window in the test process')
    def test_ffmpeg_stall(self, uses_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # a 2 s stall window instead of 60 s
        monkeypatch.setattr(av_utils, '_STALL_POLL_SECONDS', 0.5)
        monkeypatch.setattr(av_utils, '_STALL_POLLS', 4)
        video = generate_test_video(tmp_path, duration=4.0, size='320x180')
        t = pxt.create_table('ffmpeg_stall', {'video': pxt.Video})
        validate_update_status(t.insert([{'video': video}]), expected_rows=1)

        # at speed=0.001, realtime holds the second frame for 40 s, without CPU time or progress
        stalled = t.video.ffmpeg_filter(vf='realtime=limit=3600:speed=0.001')
        assert t.add_computed_column(stalled=stalled, on_error='ignore').num_excs == 1
        res = t.select(t.stalled.errortype, t.stalled.errormsg).collect()
        assert res['stalled_errortype'] == ['InternalError']
        assert 'ffmpeg made no progress for 2 seconds' in res['stalled_errormsg'][0]

        # realtime paces the 4 s video with little CPU time, but the frame count rises; zerolatency makes x264 emit
        # each frame right away instead of after its lookahead
        paced = t.video.ffmpeg_filter(
            vf='realtime', video_encoder='libx264', video_encoder_args={'tune': 'zerolatency'}
        )
        validate_update_status(t.add_computed_column(paced=paced), expected_rows=1)

    @pytest.mark.db_roots('local', reason='pure UDF test')
    def test_ffmpeg_filter(self, uses_db: None) -> None:
        video_filepaths = get_video_files()
        t = pxt.create_table('ffmpeg_filter_test', {'video': pxt.Video | None})
        validate_update_status(t.insert({'video': f} for f in video_filepaths), expected_rows=len(video_filepaths))

        md = t.video.get_metadata()

        # simple video filter: hue shift
        filtered = t.video.ffmpeg_filter(vf='hue=h=90')
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width,
                orig_h=md.streams[0].height,
                filtered=filtered,
                filtered_md=filtered.get_metadata(),
            )
            .collect()
        )
        assert len(result) > 0
        assert all(row['filtered'] is not None for row in result)
        # resolution should be preserved
        assert all(row['filtered_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['filtered_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        self._validate_videos(result['filtered'])

        # chained filters: should also preserve resolution
        chained = t.video.ffmpeg_filter(vf='hue=s=0,eq=brightness=0.1')
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width,
                orig_h=md.streams[0].height,
                chained=chained,
                chained_md=chained.get_metadata(),
            )
            .collect()
        )
        assert len(result) > 0
        assert all(row['chained'] is not None for row in result)
        assert all(row['chained_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['chained_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        self._validate_videos(result['chained'])

        # video + audio filter combined
        with_af = t.video.ffmpeg_filter(vf='hue=h=45', af='volume=0.5')
        result = (
            t.where(md.streams[0].duration_seconds != None)
            .select(
                orig_w=md.streams[0].width,
                orig_h=md.streams[0].height,
                with_af=with_af,
                with_af_md=with_af.get_metadata(),
            )
            .collect()
        )
        assert len(result) > 0
        assert all(row['with_af'] is not None for row in result)
        assert all(row['with_af_md']['streams'][0]['width'] == row['orig_w'] for row in result)
        assert all(row['with_af_md']['streams'][0]['height'] == row['orig_h'] for row in result)
        self._validate_videos(result['with_af'])
