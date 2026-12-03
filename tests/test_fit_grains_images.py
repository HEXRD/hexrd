"""Lazy HEDM readers must preserve detector pixels and bound retained frames."""
import pickle
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.sparse import issparse

from hexrd.core import imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm import fitgrains
from hexrd.hedm._images import lazy_images
from hexrd.hedm.experiment import _AdapterImageSeries, FitGrains


@pytest.fixture(params=['float64', 'complex128'])
def cache_file(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / 'frames.fch5'
    with h5py.File(path, 'w') as f:
        f.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        f['shape'], f['nframes'], f['dtype'] = [4, 5], 3, request.param.encode()
        f.create_group('metadata')['omega'] = [[0, 1], [1, 2], [2, 3]]
        # Sorted rows with cancellation-sensitive duplicates, then unsorted, then empty.
        f['frame_ids'] = np.array([0, 21, 21, 24, 24, 24], dtype=np.uint64)
        pixels = [(0, 2)] + [(1, 2)] * 17 + [(2, 3), (2, 0), (3, 4), (3, 2), (0, 4), (1, 1)]
        values = [5, 1e16, -1e16] + [1.] * 15 + [np.nan, 3, -0., 9, 7, 11]
        if request.param == 'complex128':
            values[0] = complex(5, -0.)
        f['indices'] = np.array(pixels, dtype=np.uint16)
        f['data'] = np.array(values, dtype=request.param)[:, None]
    return path


@pytest.mark.parametrize('view', ['yaml', 'roi', 'registered'])
def test_fit_fch5_matches_eager(cache_file: Path, view: str) -> None:
    if view == 'registered':
        series = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    else:
        series = _AdapterImageSeries('p', str(cache_file), 'frame-cache', {'style': 'fch5'})
        if view == 'roi':
            series = RoiImageSeries('crop', series, [1, 1], (3, 4))
    eager = OmegaImageSeries(series)
    lazy = lazy_images(eager, 1024)
    assert lazy is not eager
    np.testing.assert_array_equal(lazy.omega, eager.omega)
    rows = np.array([[0, 1, -1], [1, 1, 0]])
    cols = np.array([[1, 2, -1], [3, 2, 3]])
    for i in range(-len(eager), 0):
        frame, actual = eager[i], lazy[i]
        assert issparse(frame) == issparse(actual)
        if issparse(frame):
            np.testing.assert_array_equal(actual.indptr, frame.indptr)
            np.testing.assert_array_equal(actual.indices, frame.indices)
            assert actual.data.tobytes() == frame.data.tobytes()
            frame, actual = frame.toarray(), actual.toarray()
        assert actual.dtype == frame.dtype and actual.tobytes() == frame.tobytes()
        assert lazy[i, rows, cols].tobytes() == eager[i, rows, cols].tobytes()
        for row in range(frame.shape[0]):
            actual = lazy.get_region(i, ((row, row + 1), (0, frame.shape[1])))
            assert actual.tobytes() == frame[row:row + 1].tobytes()
        for region in (((1, 3), (1, 4)), ((-1, 0), (0, 3))):
            np.testing.assert_array_equal(lazy.get_region(i, region),
                                          frame[slice(*region[0]), slice(*region[1])])
    with pytest.raises(IndexError):
        lazy[len(lazy)]
    assert lazy_images(eager, 1024) is eager  # Respect materialized input.


@pytest.mark.parametrize('budget', [0, 80])
def test_fit_fch5_reads_only_requested_rows(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    reads = []
    original = h5py.Dataset.__getitem__

    def record(dataset: h5py.Dataset, key):
        if dataset.name in ('/data', '/indices'):
            reads.append((dataset.name, key))
        return original(dataset, key)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', record)
    source = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    lazy = lazy_images(OmegaImageSeries(source), budget)
    assert not reads
    window = ((0, 1), (2, 3))
    for _ in range(2):
        np.testing.assert_array_equal(lazy.get_region(0, window), [[5.]])
    assert [k for name, k in reads if name == '/data'] == [(slice(0, 1), 0)] * 2
    assert reads.count(('/indices', (slice(0, 21), 0))) == (1 if budget else 2)
    # One row table fills this budget. Visiting another frame evicts the first.
    lazy.get_region(1, window)
    lazy.get_region(0, window)
    assert reads.count(('/indices', (slice(0, 21), 0))) == (2 if budget else 3)
    copy = pickle.loads(pickle.dumps(lazy))
    np.testing.assert_array_equal(copy.get_region(0, window), [[5.]])
    assert not source._adapter._framelist_was_loaded


def test_fit_fch5_preserves_borrowed_and_processed_inputs(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with h5py.File(cache_file) as group:
        source = imageseries.open(group, 'frame-cache', style='fch5')
        lazy = lazy_images(OmegaImageSeries(source), 1024)
        with monkeypatch.context() as patch:
            patch.setattr(imageseries, 'open', lambda *a, **kw: pytest.fail('reopened borrowed file'))
            assert lazy[1, 0, 4] == 7
        assert pickle.loads(pickle.dumps(lazy))[1, 0, 4] == 7
        processed = OmegaImageSeries(imageseries.process.ProcessedImageSeries(
            source, [('rectangle', ((0, 3), (1, 5))), ('flip', 'v'), ('add', 3)],
            frame_list=[1, 2]))
        lazy = lazy_images(processed, 1024)
        actual = pickle.loads(pickle.dumps(lazy))[0]
        assert group.id.valid and not source._adapter._framelist_was_loaded
        np.testing.assert_array_equal(actual, processed[0])
        np.testing.assert_array_equal(lazy.omega, processed.omega)


def _sample_fit_pixel(grain: np.ndarray) -> tuple[float, int | None]:
    series = fitgrains.paramMP['imgser_dict']['left']
    value = series[0, np.array([[0]]), np.array([[2]])].item()
    return value.real, getattr(series._adapter, '_budget', None)


@pytest.mark.parametrize('mode, workers', [('lazy', 1), ('lazy', 2), ('eager', 1)])
def test_fit_passes_cache_to_workers(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch, mode: str, workers: int
) -> None:
    raw = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    series = OmegaImageSeries(raw)
    config = FitGrains.from_dict({'image_cache': {'mode': mode, 'max_size_mb': 1}}, str)
    experiment = SimpleNamespace(image_series={'left': series, 'right': series},
                                 max_workers=workers, fit_grains=config, instrument=None,
                                 eta_ranges=[], analysis_dir=cache_file.parent)
    monkeypatch.setattr(fitgrains, 'fit_grain_FF_reduced', _sample_fit_pixel)
    material = SimpleNamespace(_material=SimpleNamespace(planeData=None))
    results = fitgrains.fit_grains(experiment, np.array([[0], [1]]), material)
    budget = 1024**2 // (2 * workers) if mode == 'lazy' else None
    assert results == [(5., budget)] * 2
    assert raw._adapter._framelist_was_loaded == (mode == 'eager')


def test_fit_cache_configuration() -> None:
    def cache(**options):
        return FitGrains.from_dict({'image_cache': options}, str).image_cache

    assert FitGrains.from_dict({}, str).image_cache == cache()
    assert cache().mode == 'lazy' and cache().max_size_mb == 8192
    assert cache(mode='eager').mode == 'eager' and cache(mode='eager').max_size_mb == 8192
    assert cache(max_size_mb=0).max_size_mb == 0
    for options in ({'mode': 'unknown'}, {'max_size_mb': -1}, {'max_size_mb': np.inf}):
        with pytest.raises(ValueError):
            cache(**options)


@pytest.mark.parametrize('fmt', ['npz', 'yaml', 'registered-npz', 'fch5', 'hdf5'])
@pytest.mark.parametrize('dtype', ['?', 'i1', 'u2', '>i4', 'i8', 'u8', 'f2', 'f4', 'f8', 'c8', 'c16'])
def test_lazy_file_formats(tmp_path: Path, fmt: str, dtype: str) -> None:
    import yaml

    frames = np.arange(36).reshape(3, 3, 4).astype(dtype)
    if frames.dtype.kind == 'i':
        frames -= 20
    elif frames.dtype.kind == 'u':
        frames[2, 1, 1] = np.iinfo(frames.dtype).max
    elif frames.dtype.kind == 'c':
        frames += 2j
    frames[:, 0, 0] = 0
    omega = np.array([[0, 1], [1, 2], [2, 3]])
    path = tmp_path / fmt
    if fmt == 'hdf5':
        with h5py.File(path, 'w') as file:
            file['entry/images'] = frames
            file['entry'].attrs['omega'] = omega
        source = _AdapterImageSeries('p', str(path), 'hdf5', {'path': 'entry'})
    elif fmt == 'fch5':
        with h5py.File(path, 'w') as file:
            file.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
            file['shape'], file['dtype'], file['nframes'] = (3, 4), dtype.encode(), 3
            file['metadata/omega'] = omega
            file['frame_ids'] = [0, 12, 12, 24, 24, 36]
            file['indices'] = np.tile(np.indices((3, 4)).reshape(2, -1).T, (3, 1))
            file['data'] = frames.reshape(-1, 1)
        source = _AdapterImageSeries('p', str(path), 'frame-cache', {'style': fmt})
    else:
        archive = tmp_path / 'frames.npz'
        members = {}
        for index, frame in enumerate(frames):
            row, col = np.nonzero(frame)
            members.update({f'{index}_row': row, f'{index}_col': col,
                            f'{index}_data': frame[row, col]})
        np.savez_compressed(archive, shape=(3, 4), dtype=dtype, nframes=3, omega=omega, **members)
        if fmt == 'npz':
            source = NpzImages('p', str(archive))
        elif fmt == 'yaml':
            path.write_text(yaml.safe_dump(dict(
                data=dict(file=archive.name, shape=[3, 4], dtype=dtype, nframes=3),
                meta={'omega': '++np.array', 'omega-array': omega.tolist()})))
            source = imageseries.open(str(path), 'frame-cache', style='yaml')
        else:
            source = imageseries.open(str(archive), 'frame-cache')

    eager = OmegaImageSeries(source)
    lazy = lazy_images(eager, 4096)
    region = ((1, 3), (0, 3))
    for series in (lazy, pickle.loads(pickle.dumps(lazy))):
        values = series.get_region(2, region)
        assert values.dtype == frames.dtype
        np.testing.assert_array_equal(values, frames[2, 1:3, :3])
    if hasattr(source, '_images'):
        assert source._images is None
    else:
        assert not source._adapter._framelist_was_loaded
    np.testing.assert_array_equal(eager[2, 1:3, :3], values)


@pytest.mark.parametrize('budget, expected', [(0, [3, 3, 2, 3]), (64, [3, 2, 3]), (128, [3, 2])])
def test_custom_reader_cache_and_indexing(budget: int, expected: list[int]) -> None:
    calls = []
    omega = np.column_stack((np.arange(5), np.arange(1, 6)))

    def read(index: int) -> np.ndarray:
        calls.append(index)
        return np.full((4, 4), index, dtype='f4')

    raw = imageseries.open(None, 'function', func=read, num_frames=5, meta={'omega': omega})
    calls.clear()  # The function adapter probes the first frame on construction.
    lazy = lazy_images(OmegaImageSeries(raw), budget)
    for index in (3, 3, 2, 3):
        assert lazy[index, 1, 0] == index
    assert calls == expected
    view = _AdapterImageSeries.__new__(_AdapterImageSeries)
    view._initialize('panel', raw, 1)
    crop = RoiImageSeries('panel', view, [1, 2], (2, 2))
    calls.clear()
    ids, values, _, _ = next(crop.pixel_chunks(np.arange(5), max_pixels=2))
    assert calls == [0, 1]  # One frame of lookahead to pack the next chunk.
    assert not len(ids) and not len(values)
    assert crop._images is None and view._images is None


@pytest.mark.parametrize('fmt', ['raw-image', 'image-files'])
def test_file_series_with_omega_in_yaml(tmp_path: Path, fmt: str) -> None:
    import yaml
    from fabio.edfimage import EdfImage

    frames = np.arange(36, dtype=np.uint16).reshape(3, 3, 4)
    spec = {'meta': {'omega': [[0, 1], [1, 2], [2, 3]]}}
    if fmt == 'image-files':
        for i, frame in enumerate(frames):
            EdfImage(data=frame).write(str(tmp_path / f'{i}.edf'))
        spec['image-files'] = {'directory': str(tmp_path), 'files': '*.edf'}
    else:
        raw = tmp_path / 'scan.bin'
        raw.write_bytes(frames.astype('>u2').tobytes())
        spec.update(filename=str(raw), shape='3 4', skip=0,
                    scalar={'type': 'i', 'bytes': 2, 'signed': False, 'endian': 'big'})
    path = tmp_path / 'scan.yml'
    path.write_text(yaml.safe_dump(spec))
    source = _AdapterImageSeries('p', str(path), fmt, {})
    reader = lazy_images(OmegaImageSeries(source), 1024)
    for view in (reader, pickle.loads(pickle.dumps(reader))):
        np.testing.assert_array_equal(view[2, 1:, :3], frames[2, 1:, :3])
        np.testing.assert_array_equal(view.omega, spec['meta']['omega'])
    assert source._images is None
