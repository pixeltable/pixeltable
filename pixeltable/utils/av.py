# TODO: get_video_duration() and get_audio_duration() fall back to the container's duration when the stream headers
#     don't record one; for .flv files, and Matroska files without DURATION tags, that value is not the length and
#     needs to be converted to one

import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, NoReturn

import av
import psutil

import pixeltable as pxt
from pixeltable import exceptions as excs
from pixeltable.env import Env

_logger = logging.getLogger(__name__)

# format -> (codec, extension)
AUDIO_FORMATS: dict[str, tuple[str, str]] = {
    'wav': ('pcm_s16le', 'wav'),
    'mp3': ('libmp3lame', 'mp3'),
    'flac': ('flac', 'flac'),
    'mp4': ('aac', 'm4a'),
}


def get_stream_duration(stream: av.stream.Stream) -> float | None:
    """Return the stream's duration in seconds from the container headers."""
    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    # FFmpeg's Matroska muxer writes the end timestamp as DURATION, formatted HH:MM:SS.nnnnnnnnn
    duration_tag = stream.metadata.get('DURATION')
    if duration_tag is None:
        return None
    try:
        hours, minutes, seconds = duration_tag.split(':')
        end_time = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except ValueError:
        # an unreadable tag counts as missing
        return None
    return end_time - float((stream.start_time or 0) * stream.time_base)


def get_video_duration(path: str) -> float | None:
    """Return video duration in seconds."""
    with av.open(path) as container:
        if len(container.streams.video) == 0:
            return None
        video_stream = container.streams.video[0]

        # Prefer stream-level duration from the header
        duration = get_stream_duration(video_stream)
        if duration is not None:
            return duration

        # use container duration if we don't have audio streams (which might be longer than the video stream)
        if len(container.streams.audio) == 0 and container.duration is not None:
            return container.duration / 1_000_000

        # Fall back to scanning packets to find the latest presentation timestamp.
        # We track the maximum PTS rather than the last packet's PTS because B-frame reordering
        # (common in h264/h265) means packets are demuxed in decode order, not presentation order.
        # The last demuxed packet may be a B-frame that presents before the final I/P frame.
        max_pts: int | None = None  # max observed packet.pts
        max_pts_duration: int | None = None  # duration of that packet
        for packet in container.demux(video_stream):
            if packet.pts is not None and (max_pts is None or packet.pts > max_pts):
                max_pts = packet.pts
                max_pts_duration = packet.duration
        if max_pts is not None:
            end_pts = max_pts + (max_pts_duration or 0)
            result = float((end_pts - (video_stream.start_time or 0)) * video_stream.time_base)
            # the video stream can't be longer than the container, but some demuxers
            # (e.g. MPEG) emit trailing packets past the real end
            if container.duration is not None:
                result = min(result, container.duration / 1_000_000)
            return result

        return None


def get_audio_duration(path: str) -> float | None:
    """
    Return audio duration in seconds, or None if there is no audio stream or the duration cannot be determined.
    """
    with av.open(path) as container:
        if len(container.streams.audio) == 0:
            return None
        audio_stream = container.streams.audio[0]

        # prefer stream-level duration from the header
        duration = get_stream_duration(audio_stream)
        if duration is not None:
            return duration

        # use container duration if we have no video streams that might be longer than the audio
        if len(container.streams.video) == 0 and container.duration is not None:
            return container.duration / 1_000_000

        # Fall back to decoding all audio frames and counting samples. This handles formats like
        # FLAC that don't always expose duration in the stream header.
        sample_rate = audio_stream.codec_context.sample_rate
        if sample_rate is None or sample_rate == 0:
            return None
        n_samples = 0
        for frame in container.decode(audio=0):
            n_samples += frame.samples
        return n_samples / sample_rate if n_samples > 0 else None


_MAX_VOLUME_PATTERN = re.compile(r'max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB')


def get_max_volume_db(path: str) -> float | None:
    """
    Measure the peak amplitude of an audio clip in dBFS.

    Returns the max volume as a non-positive number (0 dBFS = full scale), or None if the clip
    is silent or has no audio stream.
    """
    Env.get().require_binary('ffmpeg')
    # -vn/-sn/-dn: ignore non-audio streams; -f null -: discard the output, we only want stderr.
    # Explicit -loglevel info so volumedetect's report reaches us regardless of the build default.
    args = ['-i', path, '-vn', '-sn', '-dn', '-af', 'volumedetect', '-f', 'null', '-loglevel', 'info', '-']
    try:
        result = run_ffmpeg(args)
    except subprocess.CalledProcessError as e:
        handle_ffmpeg_error(e)
    # Stderr lines look like: "[Parsed_volumedetect_0 @ 0x...] max_volume: -6.0 dB"
    m = re.search(_MAX_VOLUME_PATTERN, result.stderr)
    return float(m.group(1)) if m is not None else None


def has_audio_stream(path: str) -> bool:
    """Check if video has audio stream using PyAV."""
    with av.open(path) as container:
        assert isinstance(container, av.container.InputContainer)
        return any(stream.type == 'audio' for stream in container.streams)


# bytes of memory per pixel of decoded frames, by pixel format
BYTES_PER_PIXEL = {
    # 8-bit 4:2:0: chroma planes are quarter size
    'yuv420p': 1.5,
    'yuvj420p': 1.5,
    # 8-bit 4:2:2: chroma planes are half size
    'yuv422p': 2.0,
    'yuvj422p': 2.0,
    # 8-bit 4:4:4: all planes full size
    'yuv444p': 3.0,
    'yuvj444p': 3.0,
    # packed 4:2:0 variants (Android/camera common)
    'nv12': 1.5,
    'nv21': 1.5,
    # 10-bit variants (HDR content)
    'yuv420p10le': 3.0,
    'yuv420p10be': 3.0,
    'yuv422p10le': 4.0,
    'yuv422p10be': 4.0,
    'yuv444p10le': 6.0,
    'yuv444p10be': 6.0,
    'p010le': 3.0,
    'p010be': 3.0,
    # 12-bit variants
    'yuv420p12le': 3.0,
    'yuv420p12be': 3.0,
    'yuv422p12le': 4.0,
    'yuv422p12be': 4.0,
    'yuv444p12le': 6.0,
    'yuv444p12be': 6.0,
    # RGB/RGBA
    'rgb24': 3.0,
    'bgr24': 3.0,
    'rgba': 4.0,
    'bgra': 4.0,
    'rgb48le': 6.0,
    'rgb48be': 6.0,
    'rgba64le': 8.0,
    'rgba64be': 8.0,
}

DEFAULT_BYTES_PER_PIXEL = 3.0  # a conservative fallback for unknown formats


def estimate_segment_duration(path: str, approx_decoded_bytes: int) -> float | None:
    """
    Return the length of a segment for which the combined in-memory size of all its decoded frames is roughly
    approx_decoded_bytes.

    Returns None f the frame rate or dimensions cannot be determined.
    """

    with av.open(path) as container:
        if len(container.streams.video) == 0:
            return None
        video_stream = container.streams.video[0]
        width = video_stream.width
        height = video_stream.height
        pix_fmt = video_stream.codec_context.pix_fmt

        if width <= 0 or height <= 0:
            return None

        if video_stream.average_rate is None or video_stream.average_rate == 0:
            return None
        fps = float(video_stream.average_rate)

    bpp = BYTES_PER_PIXEL.get(pix_fmt, DEFAULT_BYTES_PER_PIXEL)
    bytes_per_frame = width * height * bpp
    frames_per_segment = approx_decoded_bytes / bytes_per_frame
    return frames_per_segment / fps


def run_ffmpeg(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """
    Run ffmpeg with args and capture its output; raises subprocess.CalledProcessError on a nonzero exit status.

    By default ffmpeg polls stdin for keyboard commands and prompts there before overwriting an output file; with an
    inherited stdin that is a terminal or an open pipe, it can consume another reader's input or block forever.
    -nostdin turns both off (ffmpeg then refuses to overwrite and writes nothing), and DEVNULL keeps the caller's stdin
    out of the child.

    ffmpeg 7.1 and 8.0 have scheduler deadlocks, so an ffmpeg process that for a minute neither uses CPU time nor
    advances the frame count, output time or output size of its -progress reports is killed, and InternalError reports
    its state and its last -progress report. timeout bounds the total running time; exceeding it raises
    subprocess.TimeoutExpired.
    """
    fd, progress_file = tempfile.mkstemp(prefix='ffmpeg-progress-', suffix='.txt')
    os.close(fd)
    progress_path = Path(progress_file)
    cmd = ['ffmpeg', '-nostdin', '-progress', progress_file, *args]
    _logger.debug(f'running ffmpeg commandline: {" ".join(cmd)}')
    try:
        with subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as proc:
            try:
                stdout, stderr = _communicate(proc, cmd, timeout, progress_path)
            except BaseException:
                # Popen.__exit__() waits for the process
                proc.kill()
                raise
    finally:
        progress_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, stdout, stderr)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# An ffmpeg process that makes progress uses CPU time or advances its -progress counters, even when a filter such as
# realtime paces it to the clock; one that uses less than _STALL_CPU_SECONDS and leaves the counters unchanged in each
# of _STALL_POLLS consecutive polls is stuck. Counting polls rather than wall time keeps a suspended machine from
# looking like a stall.
_STALL_POLL_SECONDS = 5.0
_STALL_POLLS = 12
_STALL_CPU_SECONDS = 0.05
_PROGRESS_COUNTERS = ('frame=', 'out_time_us=', 'total_size=')
# room for the last two reports, a few hundred bytes each
_PROGRESS_TAIL_BYTES = 8192


def _communicate(
    proc: subprocess.Popen[str], cmd: list[str], timeout: float | None, progress_path: Path
) -> tuple[str, str]:
    """Return proc's stdout and stderr like Popen.communicate(); kill proc once it exceeds timeout or stalls."""
    deadline = None if timeout is None else time.monotonic() + timeout
    cpu_seconds = 0.0
    counters: list[str] = []
    stalled_polls = 0
    while True:
        poll_seconds = _STALL_POLL_SECONDS
        if deadline is not None:
            poll_seconds = max(0.0, min(poll_seconds, deadline - time.monotonic()))
        try:
            return proc.communicate(timeout=poll_seconds)
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() >= deadline:
                proc.kill()
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout, stdout, stderr) from None
        try:
            ps_proc = psutil.Process(proc.pid)
            with ps_proc.oneshot():
                last_cpu_seconds, cpu_seconds = cpu_seconds, sum(ps_proc.cpu_times()[:2])
                num_threads = ps_proc.num_threads()
        except psutil.Error:
            # the process exited after the last poll
            continue
        last_counters, counters = (
            counters,
            [line for line in _last_progress_report(progress_path) if line.startswith(_PROGRESS_COUNTERS)],
        )
        idle = cpu_seconds - last_cpu_seconds < _STALL_CPU_SECONDS and counters == last_counters
        stalled_polls = stalled_polls + 1 if idle else 0
        if stalled_polls == _STALL_POLLS:
            proc.kill()
            _, stderr = proc.communicate()
            report = ' '.join(_last_progress_report(progress_path)) or 'none'
            msg = (
                f'ffmpeg made no progress for {_STALL_POLLS * _STALL_POLL_SECONDS:.0f} seconds and was killed; it had '
                f'{num_threads} threads and had used {cpu_seconds:.1f}s of CPU time. Its last progress report: '
                f'{report}\nCommand line: {" ".join(cmd)}'
            )
            if stderr.strip() != '':
                msg += f'\n{stderr.strip()}'
            raise excs.InternalError(pxt.ErrorCode.INTERNAL_ERROR, msg)


def _last_progress_report(progress_path: Path) -> list[str]:
    """Return the lines of the last complete report that ffmpeg -progress wrote to progress_path."""
    try:
        with open(progress_path, 'rb') as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - _PROGRESS_TAIL_BYTES))
            lines = f.read().decode('utf-8', errors='replace').splitlines()
    except OSError:
        return []
    # each report ends with a progress=continue line, or with progress=end once ffmpeg has written the outputs
    ends = [i for i, line in enumerate(lines) if line.startswith('progress=')]
    if len(ends) == 0:
        return []
    start = ends[-2] + 1 if len(ends) > 1 else 0
    return lines[start : ends[-1] + 1]


def handle_ffmpeg_error(e: subprocess.CalledProcessError) -> NoReturn:
    error_msg = f'ffmpeg failed with return code {e.returncode}'
    if e.stderr is not None:
        error_msg += f':\n{e.stderr.strip()}'
    raise pxt.RequestError(pxt.ErrorCode.INVALID_DATA_FORMAT, error_msg) from e


def run_ffmpeg_cmdline(
    ffmpeg_args: list[str],
    output_path: str,
    encode_video: bool = False,
    video_encoder: str | None = None,
    video_encoder_args: dict[str, Any] | None = None,
) -> str:
    """
    Create and run an ffmpeg commandline, verify the output file, and return its path.

    If encode_video==True, command is expected to encode video and requires video encoder args
    """
    args = list(ffmpeg_args)
    if encode_video:
        append_video_encoder(args, video_encoder, video_encoder_args)
    # loglevel=error: avoid excessive logging
    args += ['-loglevel', 'error', output_path]

    try:
        result = run_ffmpeg(args)
        output_file = Path(output_path)
        if not output_file.exists() or output_file.stat().st_size == 0:
            stderr_output = result.stderr.strip() if result.stderr is not None else ''
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_DATA_FORMAT,
                f'ffmpeg failed to create output file for commandline: {" ".join(result.args)}\n{stderr_output}',
            )
        return output_path
    except subprocess.CalledProcessError as e:
        handle_ffmpeg_error(e)


def append_video_encoder(
    cmd: list[str], video_encoder: str | None = None, video_encoder_args: dict[str, Any] | None = None
) -> None:
    """Append video encoder-related args to ffmpeg cmdline."""
    if video_encoder is None:
        video_encoder = Env.get().default_video_encoder
    if video_encoder is not None:
        cmd.extend(['-c:v', video_encoder])
    if video_encoder_args is not None:
        for k, v in video_encoder_args.items():
            cmd.extend([f'-{k}', str(v)])


def ffmpeg_clip_args(
    input_path: str,
    start_time: float,
    duration: float | None = None,
    fast: bool = True,
    video_encoder: str | None = None,
    video_encoder_args: dict[str, Any] | None = None,
) -> list[str]:
    """Construct args for an ffmpeg commandline that creates a clip."""
    cmd: list[str] = []
    if fast:
        # fast: -ss before -i
        cmd.extend(
            [
                '-ss',
                str(start_time),
                '-i',
                input_path,
                '-map',
                '0',  # Copy all streams from input
                '-c',
                'copy',  # Stream copy (no re-encoding)
            ]
        )
    else:
        if video_encoder is None:
            video_encoder = Env.get().default_video_encoder

        # accurate: -ss after -i
        cmd.extend(
            [
                '-i',
                input_path,
                '-ss',
                str(start_time),
                '-map',
                '0',  # Copy all streams from input
                '-c:a',
                'copy',  # audio copy
                '-c:s',
                'copy',  # subtitle copy
                '-c:v',
                video_encoder,  # re-encode video
            ]
        )
        if video_encoder_args is not None:
            for k, v in video_encoder_args.items():
                cmd.extend([f'-{k}', str(v)])

    # critical: duration is added *after* encoding flags
    if duration is not None:
        cmd.extend(['-t', str(duration)])
    return cmd


def ffmpeg_clip_output_args(
    input_path: str,
    output_path: str,
    start_time: float,
    duration: float | None = None,
    fast: bool = True,
    video_encoder: str | None = None,
    video_encoder_args: dict[str, Any] | None = None,
) -> list[str]:
    return [
        *ffmpeg_clip_args(input_path, start_time, duration, fast, video_encoder, video_encoder_args),
        '-loglevel',
        'error',
        output_path,
    ]


def ffmpeg_segment_args(
    input_path: str,
    output_pattern: str,
    segment_duration: float | None = None,
    segment_times: list[float] | None = None,
    video_encoder: str | None = None,
    video_encoder_args: dict[str, Any] | None = None,
) -> list[str]:
    """ffmpeg arguments for frame-accurate segmentation"""
    assert (segment_duration is None) != (segment_times is None)
    if video_encoder is None:
        video_encoder = Env.get().default_video_encoder

    cmd = [
        '-i',
        input_path,
        '-map',
        '0',  # Copy all streams from input
        '-c:a',
        'copy',  # don't re-encode audio
        '-c:v',
        video_encoder,  # re-encode video
    ]
    if video_encoder_args is not None:
        for k, v in video_encoder_args.items():
            cmd.extend([f'-{k}', str(v)])

    # -force_key_frames must precede -f segment
    if segment_duration is not None:
        cmd.extend(
            [
                '-force_key_frames',
                f'expr:gte(t,n_forced*{segment_duration})',  # Force keyframe at each segment boundary
                '-f',
                'segment',
                '-segment_time',
                str(segment_duration),
            ]
        )
    else:
        assert segment_times is not None
        times_str = ','.join([str(t) for t in segment_times])
        cmd.extend(['-force_key_frames', times_str, '-f', 'segment', '-segment_times', times_str])

    cmd.extend(
        [
            # the segment muxer rounds cut times to the nearest microsecond and can skip a keyframe exactly at the cut
            '-segment_time_delta',
            '0.001',
            '-reset_timestamps',
            '1',  # Reset timestamps for each segment
            '-loglevel',
            'error',  # Only show errors
            output_pattern,
        ]
    )
    return cmd
