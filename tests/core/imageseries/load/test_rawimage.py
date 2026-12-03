import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml

from hexrd.core.imageseries.load.rawimage import RawImageSeriesAdapter


def raw_config(tmp_path: Path, endian: str, skip: int, data: bytes) -> Path:
    binary = tmp_path / 'data.bin'
    binary.write_bytes(bytes(skip) + data)
    spec = tmp_path / 'raw.yml'
    spec.write_text(yaml.safe_dump({
        'filename': str(binary), 'shape': '10 10', 'skip': skip,
        'scalar': {'type': 'i', 'bytes': 2, 'signed': False, 'endian': endian},
    }))
    return spec


@pytest.mark.parametrize('endian, dtype', [('little', '<u2'), ('big', '>u2')])
@pytest.mark.parametrize('skip', [0, 100, 512])
def test_raw_reads(tmp_path: Path, endian: str, dtype: str, skip: int) -> None:
    frames = np.arange(300).astype(dtype).reshape(3, 10, 10)
    reader = RawImageSeriesAdapter(raw_config(tmp_path, endian, skip, frames.tobytes()))
    assert len(reader) == 3 and reader.shape == (10, 10)
    assert reader.dtype == frames.dtype and reader.skipbytes == skip and reader.metadata == {}
    assert '_data' not in vars(reader)
    for index, frame in enumerate(reader):
        np.testing.assert_array_equal(frame, frames[index], strict=True)
    assert reader[1, 3, 4] == frames[1, 3, 4]
    np.testing.assert_array_equal(reader[1, :5], frames[1, :5], strict=True)
    reader[0][:] = 0  # An image returned to the caller is independently writable.
    with ThreadPoolExecutor(3) as pool:
        for i, frame in zip([2, 0, 1], pool.map(reader.__getitem__, [2, 0, 1])):
            np.testing.assert_array_equal(frame, frames[i], strict=True)
    copy = pickle.loads(pickle.dumps(reader))
    assert '_data' not in vars(copy)
    np.testing.assert_array_equal(copy[2], frames[2], strict=True)


@pytest.mark.parametrize('endian, nbytes, error', [
    ('mixed', 200, 'endian must be "big"'), ('little', 201, 'Total number of bytes'),
])
def test_invalid_raw_config(tmp_path: Path, endian: str, nbytes: int, error: str) -> None:
    path = raw_config(tmp_path, endian, 100, bytes(nbytes))
    with pytest.raises(ValueError, match=error):
        RawImageSeriesAdapter(path)


@pytest.mark.parametrize('kind, size, signed, little, expected', [
    ('i', 1, True, True, '<b'), ('i', 2, False, False, '>H'),
    ('i', 4, True, True, '<i'), ('i', 8, True, True, '<l'),
    ('f', 4, True, True, '<f'), ('d', 8, True, True, '<d'), ('b', 1, True, True, '<?'),
])
def test_typechars(kind: str, size: int, signed: bool, little: bool, expected: str) -> None:
    assert RawImageSeriesAdapter.typechars(kind, size, signed, little) == expected
