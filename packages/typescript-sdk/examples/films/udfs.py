"""A Python UDF for the TypeScript example. `pxt db update` deploys it with the project, and app.tsx refers to it by
its path, `udfs.title_embedding`."""

import hashlib

import numpy as np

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
