"""UDFs for the random ops workloads"""

import zlib

import numpy as np

import pixeltable as pxt


@pxt.udf
def hash_embedding(text: str) -> pxt.Array[(16,), np.float32]:
    """Return a deterministic 16-float embedding of text."""
    return np.random.default_rng(zlib.crc32(text.encode())).random(16, dtype=np.float32)
