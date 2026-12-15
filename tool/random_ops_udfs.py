"""UDFs for the random ops workloads"""

import time
import zlib

import numpy as np

import pixeltable as pxt


@pxt.udf
def hash_embedding(text: str) -> pxt.Array[(16,), np.float32]:
    """A deterministic stand-in for an embedding model"""
    return np.random.default_rng(zlib.crc32(text.encode())).random(16, dtype=np.float32)


@pxt.udf
def slow_scale(x: int, factor: float, delay_us: int) -> float:
    """Returns x * factor after sleeping for delay_us microseconds, which imitates an expensive computation"""
    if delay_us > 0:
        time.sleep(delay_us / 1_000_000)
    return x * factor
