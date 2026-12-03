"""Python UDFs for the TypeScript example. `pxt db update` deploys them with the project, and app.tsx refers to each
by its path, such as `udfs.title_embedding`."""

import hashlib

import numpy as np
import PIL.Image

import pixeltable as pxt

_DIM = 64


@pxt.udf
def title_embedding(text: str) -> pxt.Array[(_DIM,), np.float32]:
    """A small text embedding that needs no model or API key: character trigrams hashed into 64 dimensions."""
    v = np.zeros(_DIM, dtype=np.float32)
    t = f'  {text.lower()}  '
    for i in range(len(t) - 2):
        v[int.from_bytes(hashlib.sha1(t[i : i + 3].encode()).digest()[:4], 'big') % _DIM] += 1.0
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


@pxt.udf
def poster_embedding(img: PIL.Image.Image) -> pxt.Array[(48,), np.float32]:
    """A small image embedding that needs no model: a 16-bin histogram of each RGB channel."""
    hist = np.asarray(img.convert('RGB').resize((64, 64)).histogram(), dtype=np.float32).reshape(3, 16, 16).sum(axis=2)
    v = hist.reshape(-1)
    return v / float(np.linalg.norm(v))
