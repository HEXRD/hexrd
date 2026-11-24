import pytest
from unittest.mock import MagicMock, patch, mock_open, ANY
import numpy as np
from scipy.sparse import csr_array
import pickle
import os
from pathlib import Path

from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter

# --- Fixtures ---


@pytest.fixture
def mock_npz():
    return {
        'nframes': 2,
        'shape': (10, 10),
        'dtype': np.array('float32'),
        '0_row': np.array([0]),
        '0_col': np.array([0]),
        '0_data': np.array([10.0]),
        '1_row': np.array([1]),
        '1_col': np.array([1]),
        '1_data': np.array([20.0]),
        'meta_key': 'val',
    }


@pytest.fixture
def mock_h5():
    f = MagicMock()
    f.attrs = {'HEXRD_FRAMECACHE_VERSION': 1}
    f.__enter__.return_value = f
    data = {
        'shape': np.array([10, 10]),
        'nframes': np.array(2),
        'frame_ids': np.array([0, 1, 1, 2]),
        'data': np.array([[10.0], [20.0]]),
        'indices': np.array([[0, 0], [1, 1]]),
        'dtype': MagicMock(),
        'metadata': MagicMock(),
    }
    f.__getitem__.side_effect = lambda k: data.get(k, MagicMock())
    return f


# --- Tests ---


@patch('hexrd.core.imageseries.load.framecache.np.load')
def test_init_npz(mock_load, mock_npz):
    mock_load.return_value.__enter__.return_value = mock_npz
    a = FrameCacheImageSeriesAdapter("t.npz", style="npz")
    assert len(a) == 2 and a.shape == (10, 10) and a.metadata['meta_key'] == 'val'


@patch('hexrd.core.imageseries.load.framecache.h5py.File')
@patch(
    'hexrd.core.imageseries.load.framecache.h5py_read_string',
    return_value='float32',
)
@patch('hexrd.core.imageseries.load.framecache.unwrap_h5_to_dict')
def test_init_fch5(mock_unwrap, mock_read, mock_file, mock_h5):
    mock_file.return_value = mock_h5
    a = FrameCacheImageSeriesAdapter("t.h5", style="fch5")
    assert len(a) == 2 and tuple(a.shape) == (10, 10)


@patch('hexrd.core.imageseries.load.framecache.yaml.load')
@patch('builtins.open', new_callable=mock_open)
def test_init_yml(mock_open, mock_yaml):
    mock_yaml.return_value = {
        'data': {
            'file': 'c.npz',
            'nframes': 5,
            'shape': [10, 10],
            'dtype': 'f4',
        },
        'meta': {},
    }
    a = FrameCacheImageSeriesAdapter("t.yml", style="yml")
    assert len(a) == 5 and a._from_yml


def test_init_error():
    with pytest.raises(TypeError):
        FrameCacheImageSeriesAdapter("t", style="bad")


@patch('hexrd.core.imageseries.load.framecache._load_framecache_npz')
@patch('hexrd.core.imageseries.load.framecache.np.load')
def test_data_access(mock_load, mock_cache, mock_npz):
    mock_load.return_value.__enter__.return_value = mock_npz
    a = FrameCacheImageSeriesAdapter("t.npz", style="npz")

    # Mock Cache Return
    f = csr_array(np.ones((10, 10)))
    mock_cache.return_value = [f, f]

    # 1. Standard Access
    assert np.array_equal(a[0], f.toarray())
    # 2. Fancy Indexing (tuple)
    assert a[0, np.array([0]), np.array([0])][0] == 1.0
    # 3. Slicing
    assert a[0, 0:5].shape == (5, 10)
    # 4. Get Region
    assert a.get_region(0, ((0, 5), (0, 5))).shape == (5, 5)


@patch('hexrd.core.imageseries.load.framecache.np.load')
def test_metadata_parsing(mock_load, mock_npz):
    mock_load.return_value.__enter__.return_value = mock_npz
    a = FrameCacheImageSeriesAdapter("t.npz", style="npz")
    meta = {'k-array': [1], 'k': '++np.array', 'std': 1}
    res = a.load_metadata(meta)
    assert isinstance(res['k'], np.ndarray) and res['std'] == 1


@patch('hexrd.core.imageseries.load.framecache._load_framecache_npz')
@patch('hexrd.core.imageseries.load.framecache.yaml.load')
@patch('builtins.open', new_callable=mock_open)
def test_yml_paths(mock_open, mock_yaml, mock_loader):
    mock_yaml.return_value = {
        'data': {'file': 'c.npz', 'nframes': 1, 'shape': [1], 'dtype': 'f4'},
        'meta': {},
    }
    # FIX: Return a dummy frame so adapter[0] doesn't raise IndexError
    mock_loader.return_value = [MagicMock()]

    # Relative
    FrameCacheImageSeriesAdapter("d/t.yml", style="yml")[0]
    mock_loader.assert_called_with(
        filepath=os.path.join("d", "c.npz"),
        num_frames=1,
        shape=(1,),
        dtype=np.dtype('f4'),
        mtime_ns=ANY,
        size=ANY,
    )

    # Absolute
    mock_yaml.return_value['data']['file'] = '/abs/c.npz'
    FrameCacheImageSeriesAdapter("d/t.yml", style="yml")[0]
    mock_loader.assert_called_with(
        filepath='/abs/c.npz',
        num_frames=1,
        shape=(1,),
        dtype=np.dtype('f4'),
        mtime_ns=ANY,
        size=ANY,
    )


@patch('hexrd.core.imageseries.load.framecache.h5py.File')
def test_internal_loaders(mock_file, mock_h5, mock_npz):
    # Test FCH5 Loader + Threading logic via actual execution
    from hexrd.core.imageseries.load.framecache import (
        _load_framecache_fch5,
        _load_framecache_npz,
    )

    _load_framecache_fch5.cache_clear()

    mock_file.return_value = mock_h5
    fl = _load_framecache_fch5("p.h5", 2, (10, 10), np.dtype('float32'), 2)
    assert fl[0][0, 0] == 10.0

    # Test NPZ Loader
    _load_framecache_npz.cache_clear()
    with patch('hexrd.core.imageseries.load.framecache.np.load') as ml:
        ml.return_value.__enter__.return_value = mock_npz
        fl = _load_framecache_npz("p.npz", 2, (10, 10), np.dtype('float32'))
        assert fl[0][0, 0] == 10.0


@patch('hexrd.core.imageseries.load.framecache.h5py.File')
def test_fch5_errors(mock_file):
    f = MagicMock()
    f.attrs = {}
    f.__enter__.return_value = f
    mock_file.return_value = f
    with pytest.raises(NotImplementedError):
        FrameCacheImageSeriesAdapter("t.h5", style="fch5")
    f.attrs = {'HEXRD_FRAMECACHE_VERSION': 99}
    with pytest.raises(NotImplementedError):
        FrameCacheImageSeriesAdapter("t.h5", style="fch5")


def test_pickle(mock_npz):
    with patch('hexrd.core.imageseries.load.framecache.np.load') as ml:
        ml.return_value.__enter__.return_value = mock_npz
        a = FrameCacheImageSeriesAdapter("t.npz", style="npz")
        assert hasattr(pickle.loads(pickle.dumps(a)), '_load_framelist_lock')


def test_fch5_group_roundtrip(tmp_path: Path) -> None:
    # Round-trip the new capability: write an fch5 frame cache into a group
    # within an already-open HDF5 file, then read it back from that group.
    import h5py
    from hexrd.core import imageseries

    data = np.zeros((4, 16, 16), dtype=np.uint16)
    data[:, ::4, ::4] = 7  # sparse, non-negative
    ims = imageseries.open(None, 'array', data=data)

    path = tmp_path / 'state.h5'
    with h5py.File(path, 'w') as f:
        imageseries.write(
            ims, f, 'frame-cache', style='fch5', threshold=0, path='images/det'
        )
        assert 'HEXRD_FRAMECACHE_VERSION' in f['images/det'].attrs

    with h5py.File(path, 'r') as f:
        loaded = imageseries.open(f, 'frame-cache', style='fch5', path='images/det')
        assert len(loaded) == len(data)
        for i in range(len(data)):
            assert np.array_equal(np.asarray(loaded[i]), data[i])


@pytest.mark.parametrize('in_group', [False, True])
def test_bounded_fch5_matches_eager_and_evicts(tmp_path: Path, in_group: bool) -> None:
    import h5py
    from hexrd.core import imageseries

    frames = np.zeros((4, 16, 16), dtype=np.uint16)
    frames[:, ::4, ::4] = np.arange(1, 5)[:, None, None]
    source = imageseries.open(None, 'array', data=frames)
    path = tmp_path / 'bounded.h5'
    if in_group:
        with h5py.File(path, 'w') as file:
            imageseries.write(
                source, file, 'frame-cache', style='fch5', threshold=0, path='det'
            )
    else:
        imageseries.write(source, str(path), 'frame-cache', style='fch5', threshold=0)
    budget = 350  # Enough for two sparse frames, not three.
    with h5py.File(path) as file:
        filename = file if in_group else str(path)
        kwargs = {'path': 'det'} if in_group else {}
        lazy = FrameCacheImageSeriesAdapter(
            filename, style='fch5', cache_size_mb=budget / 1024**2, **kwargs
        )
        eager = FrameCacheImageSeriesAdapter(filename, style='fch5', **kwargs)
        for i in (0, 1, 0, 2, 3, -1):
            np.testing.assert_array_equal(lazy[i], eager[i])
            np.testing.assert_array_equal(
                lazy.get_region(i, ((1, 8), (2, 9))), frames[i, 1:8, 2:9]
            )
            rows, cols = np.array([[0, 4]]), np.array([[0, 4]])
            np.testing.assert_array_equal(lazy[i, rows, cols], frames[i][rows, cols])
            assert lazy._frame_cache_bytes <= budget
            assert not lazy._framelist_was_loaded and lazy._framelist == []
        np.testing.assert_array_equal(lazy[::-1], frames[::-1])
        lazy[0]
        lazy[1]
        lazy[0]
        lazy[2]
        assert list(lazy._frame_cache) == [0, 2]
        assert not lazy.get_sparse_frame(0).data.flags.writeable
        with pytest.raises(IndexError):
            lazy[len(frames)]
        if not in_group:
            restored = pickle.loads(pickle.dumps(lazy))
            assert restored._frame_cache_bytes == 0 and not restored._frame_cache
            np.testing.assert_array_equal(restored[0], frames[0])


def test_fch5_frame_larger_than_budget_is_not_retained(tmp_path: Path) -> None:
    from hexrd.core import imageseries

    frames = np.ones((2, 4, 5), dtype=np.uint16)
    source = imageseries.open(None, 'array', data=frames)
    path = tmp_path / 'uncached.h5'
    imageseries.write(source, str(path), 'frame-cache', style='fch5', threshold=0)
    adapter = FrameCacheImageSeriesAdapter(str(path), style='fch5', cache_size_mb=0.0)
    np.testing.assert_array_equal(adapter[0], frames[0])
    assert adapter._frame_cache_bytes == 0 and not adapter._frame_cache


def test_hedm_fch5_view_pickles_without_materializing_frames(tmp_path: Path) -> None:
    from hexrd.core import imageseries
    from hexrd.hedm.experiment import _AdapterImageSeries

    frames = np.zeros((2, 4, 5), dtype=np.uint16)
    frames[:, 2, 1] = 17
    source = imageseries.open(None, 'array', data=frames)
    source.metadata['omega'] = np.array([[0.0, 1.0], [1.0, 2.0]])
    path = tmp_path / 'hedm.h5'
    imageseries.write(source, str(path), 'frame-cache', style='fch5', threshold=0)
    series = _AdapterImageSeries(
        'det', str(path), 'frame-cache', {'style': 'fch5', 'cache_size_mb': 1.0}
    )
    np.testing.assert_array_equal(series[0].toarray(), frames[0])
    restored = pickle.loads(pickle.dumps(series))
    assert series._images is None and restored._images is None
    assert restored._series._adapter._frame_cache_bytes == 0
    np.testing.assert_array_equal(restored[1].toarray(), frames[1])


@pytest.mark.parametrize('budget', [0.0, 1.0])
def test_fch5_regions_match_eager_with_duplicates_and_unordered_indices(
    tmp_path, budget
) -> None:
    import h5py

    path = tmp_path / 'regions.h5'
    # Canonical, duplicate/column-unordered, then row-unordered frames.
    indices = np.array(
        [
            [0, 0],
            [0, 3],
            [2, 1],
            [3, 4],
            [0, 3],
            [0, 1],
            [0, 1],
            [0, 1],
            [2, 2],
            [3, 4],
            [0, 0],
            [2, 2],
        ]
    )
    values = np.array(
        [1.0, np.nan, 3.0, 4.0, 9.0, 1e16, -1e16, 1.0, 5.0, 6.0, 7.0, 8.0]
    )
    with h5py.File(path, 'w') as file:
        file.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        file['shape'], file['nframes'], file['dtype'] = [4, 5], 3, b'float64'
        file.create_group('metadata')['omega'] = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
        file['frame_ids'] = [0, 4, 4, 9, 9, 12]
        file['indices'], file['data'] = indices, values[:, None]
    lazy = FrameCacheImageSeriesAdapter(str(path), style='fch5', cache_size_mb=budget)
    eager = FrameCacheImageSeriesAdapter(str(path), style='fch5')
    for i in range(3):
        expected = eager[i]
        for region in (
            ((0, 4), (0, 5)),
            ((0, 2), (1, 4)),
            ((-3, -1), (0, 4)),
            ((2, 1), (0, 3)),
        ):
            actual = lazy.get_region(i, region)
            np.testing.assert_array_equal(
                actual, expected[slice(*region[0]), slice(*region[1])]
            )
        rows, cols = np.array([[0, 2, -1]]), np.array([[3, 1, -1]])
        np.testing.assert_array_equal(lazy[i, rows, cols], expected[rows, cols])
        assert lazy._frame_cache_bytes <= int(budget * 1024**2)
    assert lazy._framelist == [] and not lazy._framelist_was_loaded
    if budget:
        assert isinstance(lazy._frame_cache[0], np.ndarray)
        assert isinstance(lazy._frame_cache[1], csr_array)
        assert isinstance(lazy._frame_cache[2], csr_array)


def test_hedm_fancy_patches_use_region_reads(tmp_path, monkeypatch) -> None:
    from hexrd.core import imageseries
    from hexrd.hedm.experiment import _AdapterImageSeries

    frames = np.zeros((2, 8, 9), dtype=np.uint16)
    frames[:, 2, 3] = 17
    source = imageseries.open(None, 'array', data=frames)
    source.metadata['omega'] = np.array([[0.0, 1.0], [1.0, 2.0]])
    path = tmp_path / 'patches.h5'
    imageseries.write(source, str(path), 'frame-cache', style='fch5', threshold=0)
    view = _AdapterImageSeries(
        'det', str(path), 'frame-cache', {'style': 'fch5', 'cache_size_mb': 1.0}
    )
    adapter = view._series._adapter
    monkeypatch.setattr(
        adapter,
        'get_sparse_frame',
        lambda *a: pytest.fail('patch read decoded the entire frame'),
    )
    rows, cols = np.array([[2, 3]]), np.array([[3, 4]])
    np.testing.assert_array_equal(view[0, rows, cols], frames[0][rows, cols])
    monkeypatch.undo()
    restored = pickle.loads(pickle.dumps(view))
    assert restored._series._adapter._frame_cache_bytes == 0
