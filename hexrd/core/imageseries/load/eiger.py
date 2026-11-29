from io import BytesIO

import numpy as np
from dectris.compression import decompress
from scipy.sparse import load_npz, sparray, spmatrix


def unpack_frame(entry: dict) -> np.ndarray | sparray | spmatrix:
    """Decode an archived exposure in its stored dense or sparse representation."""
    codec, data = entry['compression_type'], entry['data']
    if codec == 'csrnpz':
        # The embedded NPZ follows an eight-byte uncompressed-length prefix.
        view = memoryview(data)
        payload = BytesIO(view if view.c_contiguous else view.tobytes())
        payload.seek(8)
        return load_npz(payload)
    if codec in ('lz4', 'bslz4'):
        data = decompress(data, codec, elem_size=entry['elem_size'])
    elif codec is not None:
        raise ValueError(f'Unsupported compression type: {codec}')
    return np.frombuffer(data, dtype=entry['dtype']).reshape(entry['shape'])


def dense(frame: np.ndarray | sparray | spmatrix) -> np.ndarray:
    return frame if isinstance(frame, np.ndarray) else frame.toarray()


def decompress_frame(d: dict) -> np.ndarray:
    return dense(unpack_frame(d))


__all__ = ['decompress_frame']
