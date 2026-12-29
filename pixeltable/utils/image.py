import base64
import threading
from io import BytesIO
from pathlib import Path
from typing import IO

import PIL.Image

from pixeltable import exceptions as excs

_WEBP_MODES = frozenset(['RGBA', 'RGBa'])
_JPEG_MODES = frozenset(['L', 'RGB', 'RGBX', 'CMYK', 'YCbCr'])
# PNG round-trips these modes, including their transparency; it would store mode I as I;16
PNG_MODES = frozenset(['1', 'L', 'LA', 'P', 'RGB', 'RGBA', 'I;16'])


def default_format(img: PIL.Image.Image) -> str:
    """Return a format that can encode img in its mode; RGBX and YCbCr images come back as RGB, RGBa images as RGBA."""
    if img.mode in _WEBP_MODES:
        # WebP drops a fully opaque alpha channel, so such an image comes back as RGB
        return 'webp'
    if img.mode in _JPEG_MODES and not img.has_transparency_data:
        return 'jpeg'
    if img.mode in PNG_MODES:
        return 'png'
    return 'tiff'


def load(path: str, validate: bool = False) -> PIL.Image.Image:
    """Return the decoded image stored in the file at path.

    If validate is True, raise a RequestError for invalid content instead of Pillow's own exception.
    """
    try:
        img = PIL.Image.open(path)
        try:
            # PIL.Image.open() reads only the file header. load() decodes the pixels now, on the calling thread.
            img.load()
        except Exception:
            # load() leaves the file open when it fails, and Windows can't move or delete an open file
            img.close()
            raise
        return img
    except Exception as e:
        # an OSError with an errno means that the file can't be read, which says nothing about its content
        if not validate or (isinstance(e, OSError) and e.errno is not None):
            raise
        msg = f'Not a valid image: {path}'
        if not isinstance(e, PIL.UnidentifiedImageError):
            msg += f': {e}. Check that the file is complete, or re-encode it.'
        raise excs.RequestError(excs.ErrorCode.INVALID_DATA_FORMAT, msg) from None


def save(image: PIL.Image.Image, fp: str | Path | IO[bytes], format: str | None = None) -> None:
    """Save image to fp. Without a format, Pillow derives it from the path.

    Image.save() keeps its encoder settings on the image while it runs. Two threads that save the same image at the
    same time would use each other's settings, so save() holds a lock per image.
    """
    # The lock is stored on the image, because a PIL image is not hashable and cannot be the key of a dict of locks.
    # dict.setdefault() is atomic, so two threads get the same lock.
    save_lock = image.__dict__.setdefault('_pxt_save_lock', threading.Lock())
    with save_lock:
        image.save(fp, format=format)


def to_base64(image: PIL.Image.Image | str, format: str | None = None) -> str:
    return base64.b64encode(to_bytes(image, format)).decode('utf-8')


def to_bytes(image: PIL.Image.Image | str, format: str | None = None) -> bytes:
    if isinstance(image, str):
        with open(image, 'rb') as f:
            return f.read()
    if image.width == 0 or image.height == 0:
        # Pillow's error for an empty image depends on the format and version, e.g. MemoryError for WebP in Pillow 12;
        # we want a more informative error here
        raise ValueError('cannot write empty image')
    buffer = BytesIO()
    save(image, buffer, format or default_format(image))
    return buffer.getvalue()
