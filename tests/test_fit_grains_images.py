"""Lazy HEDM readers must preserve detector pixels and bound retained frames."""
import pickle
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml
from scipy.sparse import csr_array, issparse

from hexrd.core import constants, imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm import fitgrains
from hexrd.hedm._images import LazyImages, lazy_images
from hexrd.hedm.experiment import _AdapterImageSeries, FitGrains

OMEGA = np.array([[0, 1], [1, 2], [2, 3]])
COUNTS = np.arange(36).reshape(3, 3, 4)
COUNTS[:, 0, 0] = 0
COUNTS[2, 1, 1] = -1  # The maximum count when cast to an unsigned dtype.


def hdf5_panel(path: Path, frames: np.ndarray) -> _AdapterImageSeries:
    with h5py.File(path, 'w') as file:
        file['entry/images'] = frames
        file['entry'].attrs['omega'] = OMEGA[:1] if frames.ndim == 2 else OMEGA
    return _AdapterImageSeries('p', str(path), 'hdf5', {'path': 'entry'})


def assert_window(reader: imageseries.ImageSeries | LazyImages, index: int,
                  region: tuple, expected: np.ndarray) -> None:
    rows, cols = region
    for actual in (reader.get_region(index, region), reader[index, slice(*rows), slice(*cols)]):
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert actual.tobytes() == expected.tobytes()


def write_fch5(path: Path, shape: tuple, indices: np.ndarray, values: np.ndarray, bounds: list) -> None:
    with h5py.File(path, 'w') as f:
        f.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        f['shape'], f['nframes'], f['dtype'] = shape, len(OMEGA), values.dtype.str.encode()
        f['metadata/omega'], f['frame_ids'] = OMEGA, np.asarray(bounds, dtype=np.uint64)
        f['indices'], f['data'] = indices, values.reshape(-1, 1)


@pytest.fixture(params=['float64', 'complex128'])
def cache_file(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / 'frames.fch5'
    # Sorted rows with cancellation-sensitive duplicates, then unsorted, then empty.
    pixels = [(0, 2)] + [(1, 2)] * 17 + [(2, 3), (2, 0), (3, 4), (3, 2), (0, 4), (1, 1)]
    values = np.array([5, 1e16, -1e16] + [1.] * 15 + [np.nan, 3, -0., 9, 7, 11], dtype=request.param)
    if np.iscomplexobj(values):
        values[0] = complex(5, -0.)
    write_fch5(path, (4, 5), np.asarray(pixels, dtype=np.uint16), values, [0, 21, 21, 24, 24, 24])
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
    assert lazy.shape == tuple(eager.shape) and lazy.dtype == eager.dtype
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
        regions = [((r, r + 1), (0, frame.shape[1])) for r in range(frame.shape[0])]
        for region in regions + [((1, 3), (1, 4)), ((-1, 0), (0, 3))]:
            expected = frame[slice(*region[0]), slice(*region[1])]
            assert_window(lazy, i, region, expected)
    with pytest.raises(IndexError):
        lazy[len(lazy)]
    assert len(lazy[-1:]) == 1
    assert lazy_images(eager, 1024) is eager  # Respect materialized input.


@pytest.mark.parametrize('offsets', [[], [1], [1, 1, 99]])
def test_lazy_crop_requires_two_offsets(cache_file: Path, offsets: list[int]) -> None:
    parent = _AdapterImageSeries('panel', str(cache_file), 'frame-cache', {'style': 'fch5'})
    with pytest.raises(ValueError):
        lazy_images(RoiImageSeries('crop', parent, offsets, (1, 2)))


@pytest.fixture
def hdf5_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    reads = defaultdict(list)
    original = h5py.Dataset.__getitem__

    def record(dataset: h5py.Dataset, key):
        reads[dataset.name].append(key)
        return original(dataset, key)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', record)
    return reads


@pytest.mark.parametrize('budget', [0, 80])
def test_fit_fch5_reads_only_requested_rows(cache_file: Path, hdf5_reads: dict, budget: int) -> None:
    source = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    lazy = lazy_images(OmegaImageSeries(source), budget)
    assert not hdf5_reads['/data'] and not hdf5_reads['/indices']
    window = ((0, 1), (2, 3))
    for _ in range(2):
        np.testing.assert_array_equal(lazy.get_region(0, window), [[5.]])
    assert hdf5_reads['/data'] == [(slice(0, 1), 0)] * 2
    assert hdf5_reads['/indices'].count((slice(0, 21), 0)) == (1 if budget else 2)
    # One row table fills this budget. Visiting another frame evicts the first.
    lazy.get_region(1, window)
    lazy.get_region(0, window)
    assert hdf5_reads['/indices'].count((slice(0, 21), 0)) == (2 if budget else 3)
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
        worker = pickle.loads(pickle.dumps(lazy))._adapter
        assert worker[1, 0, 4] == 7
        # Earlier worker snapshots stored the frame range instead of its length.
        state = worker.__getstate__()
        state['_indices'] = range(state.pop('_length'))
        worker = type(worker).__new__(type(worker))
        worker.__setstate__(state)
        assert len(worker) == len(source)
        ops = [('rectangle', ((0, 3), (1, 5))), ('flip', 'v'), ('add', 3), ('scale', 2)]
        frames = imageseries.process.ProcessedImageSeries(source, ops, frame_list=[1, 2])
        frames.addop('scale', np.multiply)
        view = _AdapterImageSeries.__new__(_AdapterImageSeries)
        view._initialize('p', frames, max_workers=1)
        assert view.shape == (3, 4)
        dtype = view.dtype
        processed = OmegaImageSeries(frames)
        lazy = lazy_images(processed, 1024)
        worker_input = pickle.dumps(lazy)
        assert group.id.valid and not source._adapter._framelist_was_loaded
        expected = processed[0]
        assert dtype == expected.dtype
        np.testing.assert_array_equal(worker[-2], source[1], strict=True)
        np.testing.assert_array_equal(lazy.omega, processed.omega)
    np.testing.assert_array_equal(pickle.loads(worker_input)[0], expected)


class _CustomOmegaSeries(OmegaImageSeries):
    """An application-defined view must retain its own frame reader."""


def _sample_fit_pixel(grain: np.ndarray) -> tuple[float, float, int | None]:
    panels = fitgrains.paramMP['imgser_dict']
    pixel = (0, np.array([[0]]), np.array([[2]]))
    return (panels['left'][pixel].item().real, panels['right'][pixel].item().real,
            getattr(panels['left']._adapter, '_budget', None))


@pytest.mark.parametrize('mode', ['lazy', 'eager'])
@pytest.mark.parametrize('workers', [1, 2])
def test_fit_passes_cache_to_workers(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch, mode: str, workers: int
) -> None:
    raw = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    fallback = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    panels = {'left': OmegaImageSeries(raw), 'right': _CustomOmegaSeries(fallback)}
    config = FitGrains.from_dict({'image_cache': {'mode': mode, 'max_size_mb': 1}}, str)
    experiment = SimpleNamespace(image_series=panels,
                                 max_workers=workers, fit_grains=config, instrument=None,
                                 eta_ranges=[], analysis_dir=cache_file.parent)
    monkeypatch.setattr(fitgrains, 'fit_grain_FF_reduced', _sample_fit_pixel)
    material = SimpleNamespace(_material=SimpleNamespace(planeData=None))
    results = fitgrains.fit_grains(experiment, np.array([[0], [1]]), material)
    budget = 1024**2 // (2 * workers) if mode == 'lazy' else None
    assert results == [(5., 5., budget)] * 2
    parent_reads = workers == 1 or constants.mp_context.get_start_method() == 'fork'
    assert fallback._adapter._framelist_was_loaded == parent_reads
    assert raw._adapter._framelist_was_loaded == (parent_reads and mode == 'eager')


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


def check_lazy_frames(source: NpzImages | imageseries.ImageSeries, frames: np.ndarray) -> None:
    sources = (source, source._series) if isinstance(source, _AdapterImageSeries) else (source,)
    expected = frames[2, 1:3, :3]
    for original in sources:
        lazy = lazy_images(OmegaImageSeries(original), 4096)
        for reader in (lazy, pickle.loads(pickle.dumps(lazy))):
            assert_window(reader, 2, ((1, 3), (0, 3)), expected)
            np.testing.assert_array_equal(reader.omega, OMEGA)
    if isinstance(source, NpzImages):
        assert source._images is None
    else:
        assert not source._adapter._framelist_was_loaded


@pytest.mark.parametrize('fmt', ['npz', 'yaml', 'registered-npz', 'fch5', 'hdf5'])
@pytest.mark.parametrize('dtype', ['?', 'i1', 'u2', '>i4', 'i8', 'u8', 'f2', 'f4', 'f8', 'c8', 'c16'])
def test_lazy_file_formats(tmp_path: Path, fmt: str, dtype: str) -> None:
    frames = COUNTS.astype(dtype)
    if np.iscomplexobj(frames):
        frames[COUNTS != 0] += 2j
    path = tmp_path / fmt
    if fmt == 'hdf5':
        source = hdf5_panel(path, frames)
    elif fmt == 'fch5':
        indices = np.tile(np.indices((3, 4)).reshape(2, -1).T, (3, 1))
        write_fch5(path, (3, 4), indices, frames, [0, 12, 12, 24, 24, 36])
        source = _AdapterImageSeries('p', str(path), 'frame-cache', {'style': fmt})
    else:
        archive = tmp_path / 'frames.npz'
        members = {}
        for index, frame in enumerate(frames):
            row, col = np.nonzero(frame)
            members.update({f'{index}_row': row, f'{index}_col': col,
                            f'{index}_data': frame[row, col]})
        np.savez_compressed(archive, shape=(3, 4), dtype=dtype, nframes=3, omega=OMEGA, **members)
        if fmt == 'npz':
            source = NpzImages('p', str(archive))
        elif fmt == 'yaml':
            path.write_text(yaml.safe_dump(dict(
                data=dict(file=archive.name, shape=[3, 4], dtype=dtype, nframes=3),
                meta={'omega': '++np.array', 'omega-array': OMEGA.tolist()})))
            source = imageseries.open(str(path), 'frame-cache', style='yaml')
        else:
            source = imageseries.open(str(archive), 'frame-cache')

    check_lazy_frames(source, frames)
    if frames.dtype.isnative and frames.dtype != np.float16:
        patch = source[2][1:3, :3]
        np.testing.assert_array_equal(patch.toarray() if issparse(patch) else patch, frames[2, 1:3, :3])


@pytest.mark.parametrize('dtype, sparse', [('f4', False), ('f4', True), ('f2', False), ('>u2', False)])
@pytest.mark.parametrize('capacity, expected',
                         [(0, [3, 3, 2, 3]), (0.5, [3, 3, 2, 3]), (1, [3, 2, 3]), (2, [3, 2])])
def test_custom_reader_cache_and_indexing(dtype: str, sparse: bool, capacity: float, expected: list[int]) -> None:
    calls = []
    omega = np.column_stack((np.arange(5), np.arange(1, 6)))
    buffer = np.ones((4, 4), dtype=dtype)
    buffer = csr_array(buffer) if sparse else buffer
    pixels = buffer.data if sparse else buffer
    frame_bytes = pixels.nbytes + (buffer.indices.nbytes + buffer.indptr.nbytes if sparse else 0)

    def read(index: int) -> np.ndarray | csr_array:
        calls.append(index)
        pixels.fill(index)  # Simulate a detector reusing its previous frame.
        return buffer

    raw = imageseries.open(None, 'function', func=read, num_frames=5, meta={'omega': omega})
    calls.clear()  # The function adapter probes the first frame on construction.
    lazy = lazy_images(OmegaImageSeries(raw), int(capacity * frame_bytes))
    for index in (3, 3, 2, 3):
        assert lazy[index, 1, 0] == index
    assert calls == expected
    view = _AdapterImageSeries.__new__(_AdapterImageSeries)
    view._initialize('panel', raw, 1)
    frames = list(view.iter_frames())
    assert [frame[0, 0] for frame in frames] == list(range(5))
    _, values, offsets, _ = next(view.pixel_chunks(np.arange(5)))
    np.testing.assert_array_equal(values, np.repeat(np.arange(5), np.diff(offsets)))
    crop = RoiImageSeries('panel', view, [1, 2], (2, 2))
    calls.clear()
    ids, values, _, _ = next(crop.pixel_chunks(np.arange(5), max_pixels=2))
    assert calls == [0, 1]  # One frame of lookahead to pack the next chunk.
    assert len(ids) == len(values) == (4 if sparse else 0) and not values.any()
    assert crop._images is None and view._images is None


@pytest.mark.parametrize('fmt', ['raw-image', 'image-files'])
def test_file_series_with_omega_in_yaml(tmp_path: Path, fmt: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from fabio.edfimage import EdfImage

    frames = COUNTS.astype('>u2' if fmt == 'raw-image' else 'u2')
    spec = {'meta': {'omega': '++np.array', 'omega-array': OMEGA.tolist()}}
    if fmt == 'image-files':
        for i, frame in enumerate(frames):
            EdfImage(data=frame).write(str(tmp_path / f'{i}.edf'))
        spec['image-files'] = {'directory': str(tmp_path), 'files': '*.edf'}
        spec['options'] = {}
    else:
        raw = tmp_path / 'scan.bin'
        raw.write_bytes(frames.tobytes())
        spec.update(filename=str(raw), shape='3 4', skip=0,
                    scalar={'type': 'i', 'bytes': 2, 'signed': False, 'endian': 'big'})
    path = tmp_path / 'scan.yml'
    path.write_text(yaml.safe_dump(spec))
    source = _AdapterImageSeries('p', str(path), fmt, {})
    if fmt == 'image-files':
        # A later acquisition must not shift the files assigned to omega in a worker.
        EdfImage(data=frames[0]).write(str(tmp_path / '-late.edf'))
        monkeypatch.setattr('hexrd.core.imageseries.load.imagefiles.FileInfo.__init__',
                            lambda *a, **kw: pytest.fail('rescanned detector files'))
    check_lazy_frames(source, frames)


@pytest.mark.parametrize('ndim', [2, 3])
@pytest.mark.parametrize('dtype', ['u2', '>u2'])
def test_hdf5_reads_detector_windows(tmp_path: Path, hdf5_reads: dict, ndim: int, dtype: str) -> None:
    frames = np.zeros((3, 8, 12), dtype=dtype)
    frames[:, 1:3, 2:5] = np.arange(18).reshape(3, 2, 3)
    panel = hdf5_panel(tmp_path / 'scan.h5', frames[-1] if ndim == 2 else frames)
    reads = hdf5_reads['/entry/images']
    window = (slice(1, 3), slice(2, 5))
    selection = window if ndim == 2 else (2, *window)

    region = ((1, 3), (2, 5))
    full_frame = () if ndim == 2 else (2,)
    crop = RoiImageSeries('crop', panel, [1, 2], (2, 3))
    for source, budget, bounds, expected_reads in (
        (panel, 0, region, [selection] * 2),
        (panel._series, 0, region, [selection] * 2),
        (panel, frames[-1].nbytes - 1, region, [full_frame] if frames.dtype.isnative else [selection] * 2),
        (crop, 1024, ((0, 2), (0, 3)), [selection]),
    ):
        reads.clear()
        assert_window(lazy_images(source, budget), -1, bounds, frames[-1][window])
        assert reads == expected_reads

    # Spot grids can repeat pixels and visit them in any order.
    rows = np.array([[2, 1], [1, 2]])
    cols = np.array([[4, 2], [4, 4]])
    reads.clear()
    actual = lazy_images(panel, 0)[-1, rows, cols]
    np.testing.assert_array_equal(actual, frames[-1][rows, cols], strict=True)
    assert reads == [selection]
