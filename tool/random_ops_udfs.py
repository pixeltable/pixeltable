"""UDFs for random_ops.py. random_ops.py runs as __main__, so a UDF defined there has no importable module path."""

import zlib

import numpy as np

import pixeltable as pxt


@pxt.udf
def hash_embedding(text: str) -> pxt.Array[(16,), np.float32]:
    """A deterministic stand-in for an embedding model"""
    return np.random.default_rng(zlib.crc32(text.encode())).random(16, dtype=np.float32)
