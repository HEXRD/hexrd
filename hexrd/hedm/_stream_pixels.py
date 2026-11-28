"""Extract above-threshold EIGER counts directly from LZ4-compressed bit planes."""

from ctypes import CDLL, c_int, c_void_p
from ctypes.util import find_library
from functools import lru_cache
from collections.abc import Callable

import numpy as np
from numba import njit


@lru_cache(maxsize=1)
def block_decoder() -> Callable[[int, int, int, int], int] | None:
    """The public LZ4 block API. Use the DECTRIS decoder when unavailable."""
    name = find_library('lz4')
    if name:
        try:
            function = CDLL(name).LZ4_decompress_safe
        except (OSError, AttributeError):
            return None
        function.argtypes = (c_void_p, c_void_p, c_int, c_int)
        function.restype = c_int
        return function
    return None


@njit(cache=True, nogil=True)
def sparse_bslz4(
    packet: np.ndarray,
    size: int,
    itemsize: int,
    block_bytes: int,
    threshold: int,
    masked: bool,
    decompress: Callable[[int, int, int, int], int],
) -> tuple[np.ndarray, np.ndarray]:
    """Bitshuffle stores one bit from eight successive pixels in each byte."""
    block = np.empty(block_bytes, np.uint8)
    ids = np.empty(max(16, size // 128), np.int32)
    counts = np.empty(len(ids), np.uint32)
    invalid = (1 << (8 * itemsize)) - 1 if masked else -1
    lowest = 0
    while 1 << (lowest + 1) <= threshold + 1:
        lowest += 1
    pos, base, used = 12, 0, 0
    while size - base >= 8:
        if pos + 4 > len(packet):
            raise ValueError('Truncated bitshuffle block header')
        length = 0
        for j in range(4):
            length = (length << 8) | int(packet[pos + j])
        pos += 4
        n = min(block_bytes // itemsize, (size - base) // 8 * 8)
        if not 0 < length <= len(packet) - pos:
            raise ValueError('Invalid bitshuffle block length')
        if (
            decompress(
                packet.ctypes.data + pos, block.ctypes.data, length, n * itemsize
            )
            != n * itemsize
        ):
            raise ValueError('Invalid LZ4 block')
        pos += length
        groups = n // 8
        # Locate nonzero high planes once per block, then visit just candidate pixels.
        bits = itemsize * 8
        while bits > lowest and not np.any(block[(bits - 1) * groups : bits * groups]):
            bits -= 1
        if bits > lowest:
            candidates = block[lowest * groups : (lowest + 1) * groups].copy()
            for bit in range(lowest + 1, bits):
                for j in range(groups):
                    candidates[j] |= block[bit * groups + j]
            for j in range(groups):
                mask = candidates[j]
                if mask:
                    for k in range(8):
                        if mask & (1 << k):
                            value = 0
                            for bit in range(bits):
                                value |= ((block[bit * groups + j] >> k) & 1) << bit
                            if value > threshold and value != invalid:
                                if used == len(ids):
                                    ids = np.concatenate((ids, np.empty_like(ids)))
                                    counts = np.concatenate(
                                        (counts, np.empty_like(counts))
                                    )
                                ids[used], counts[used] = base + 8 * j + k, value
                                used += 1
        base += n
    if len(packet) - pos != (size - base) * itemsize:
        raise ValueError('Invalid bitshuffle uncompressed tail')
    for pixel in range(base, size):
        value = 0
        for j in range(itemsize):
            value |= int(packet[pos + j]) << (8 * j)
        pos += itemsize
        if value > threshold and value != invalid:
            if used == len(ids):
                ids = np.concatenate((ids, np.empty_like(ids)))
                counts = np.concatenate((counts, np.empty_like(counts)))
            ids[used], counts[used] = pixel, value
            used += 1
    return ids[:used], counts[:used]
