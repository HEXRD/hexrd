"""Lazy HEDM readers must preserve detector pixels and bound reads and caching."""
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest
import yaml
from scipy.sparse import csr_array, issparse

from hexrd.core import constants, experiment, imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm import fitgrains
from hexrd.hedm._images import _share_foreground, lazy_images, share_fit_frames
from hexrd.hedm.experiment import _AdapterImageSeries, FitGrains

T = TypeVar('T')
OMEGA = np.array([[0, 1], [1, 2], [2, 3]])
PIXELS = np.arange(36).reshape(3, 3, 4)


def worker_copy(series: T, protocol: int | None = None) -> T:
    return pickle.loads(pickle.dumps(series, protocol))


def write_fch5(path: Path, shape: tuple, indices: np.ndarray, values: np.ndarray, bounds) -> None:
    with h5py.File(path, 'w') as f:
        f.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        f['shape'], f['nframes'], f['dtype'] = shape, len(OMEGA), values.dtype.str.encode()
        f['metadata/omega'], f['frame_ids'] = OMEGA, np.asarray(bounds, dtype=np.uint64)
        f['indices'], f['data'] = indices, values.reshape(-1, 1)


@pytest.fixture
def cache_file(tmp_path: Path) -> Path:
    # Three frames: cancellation-sensitive duplicates, unsorted rows, then no pixels.
    pixels = [(0, 2)] + [(1, 2)] * 17 + [(2, 3), (2, 0), (3, 4), (3, 2), (0, 4), (1, 1)]
    values = np.array([complex(5, -0.), 1e16, -1e16] + [1.] * 15 + [np.nan, 3j, -0., 9, 7, 11])
    path = tmp_path / 'frames.fch5'
    write_fch5(path, (4, 5), np.asarray(pixels, dtype=np.uint16), values, [0, 21, 21, 24, 24, 24])
    return path


@pytest.mark.skipif(constants.mp_context.get_start_method() != 'fork', reason='shared fit uses fork')
@pytest.mark.parametrize('dtype, tail', [('uint64', [8, 2**63 + 1]), ('float64', [-np.inf, np.nan])])
def test_shared_foreground_respects_threshold_and_dtype(tmp_path: Path, dtype: str, tail: list) -> None:
    path = tmp_path / 'spots.fch5'
    # Unsorted duplicates exceed the threshold only after accumulation. The last frame is empty.
    coords = np.array([[17, 17], [0, 0], [17, 17], [0, 2], [0, 1], [1, 0]])
    values = np.array([3, 2, 3, 5, *tail], dtype=dtype)
    write_fch5(path, (np.uint8(18), np.uint8(18)), coords, values, [0, 4, 4, 6, 6, 6])
    panel = _AdapterImageSeries('p', str(path), 'frame-cache', {'style': 'fch5'})
    omega = lazy_images(OmegaImageSeries(panel), 32768, workers=2)
    angles = [np.radians([[0, 0, angle]]) for angle in (.5, 2.5)]
    instrument = Mock()
    instrument.simulate_rotation_series.return_value = {'p': (None, None, angles)}
    fit = dict(imgser_dict={'p': omega}, instrument=instrument, plane_data=None, eta_ranges=(), ome_period=())

    def share(grains: int, budget: int = 65536, threshold: int = 5, **options) -> None:
        share_fit_frames(dict(fit, threshold=threshold), np.zeros((grains, 15)), budget, **options)

    share(20, allow_foreground=False)
    share(7)
    instrument.simulate_rotation_series.assert_not_called()
    share(8)
    instrument.simulate_rotation_series.assert_called_once()
    with patch('concurrent.futures.ProcessPoolExecutor') as pool:
        share(20)  # Insufficient predicted reuse for two decoders.
        share(48, budget=800)  # Only one decoder fits.
        share(48, threshold=-1)
        pool.assert_not_called()
    with patch.object(ProcessPoolExecutor, 'map', autospec=True, side_effect=ProcessPoolExecutor.map) as batches:
        for budget in (1024, 2600):  # Actual bytes or projected scan size exceed the limit.
            share(48, budget)
            batches.assert_called_once()
            assert omega._adapter._foreground is None
            batches.reset_mock()
    share(48)
    index = omega._adapter._foreground
    pixels = tuple(np.indices(omega.shape))
    raw = np.stack([panel[k, *pixels] for k in (2, 0, 1)])
    expected = np.where((raw > 5) | ~np.isfinite(raw), raw, 0)
    sampled = index.sample([2, 0, 1], pixels)
    assert sampled.shape == expected.shape and sampled.dtype == expected.dtype
    assert sampled.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(omega[0, *pixels], raw[1], strict=True)


@pytest.mark.parametrize('view, budget', [
    ('registered', 0), ('roi', 0), ('panel', 0), ('panel', 4096),
])
def test_fch5_pixels_match_eager(cache_file: Path, view: str, budget: int) -> None:
    source = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    panel = _AdapterImageSeries('p', source)
    series = {'registered': source, 'panel': panel, 'roi': RoiImageSeries('crop', panel, [1, 1], (3, 4))}
    eager = OmegaImageSeries(series[view])
    lazy = lazy_images(eager, budget)
    rows, cols = np.array([[0, 1, -1]]), np.array([[2, 1, -1]])
    grid = tuple(np.indices(lazy.shape))
    for i in range(len(eager)):
        expected, actual = eager[i], lazy[i]
        if issparse(expected):
            np.testing.assert_array_equal(actual.indptr, expected.indptr)
            np.testing.assert_array_equal(actual.indices, expected.indices)
            expected, actual = expected.data, actual.data
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert actual.tobytes() == expected.tobytes()  # Includes the sign of zero.
        assert lazy[i, rows, cols].tobytes() == eager[i, rows, cols].tobytes()
        assert lazy[i, *grid].tobytes() == eager[i, *grid].tobytes()
        for row_range in ((0, 1), (1, 2), (0, 0)):
            bounds = (row_range, (0, lazy.shape[1]))
            assert lazy.get_region(i, bounds).tobytes() == eager.get_region(i, bounds).tobytes()
    if view == 'roi':
        mask = np.ones(lazy.shape, dtype=bool)
        np.testing.assert_array_equal(lazy[-3, mask], eager[0, mask])
    assert len(lazy[-1:]) == 1
    with pytest.raises(IndexError):
        lazy[len(eager)]
    assert lazy_images(eager) is eager  # The source now contains materialized frames.


@pytest.fixture
def hdf5_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    reads = defaultdict(list)
    original = h5py.Dataset.__getitem__

    def record(dataset: h5py.Dataset, key):
        reads[dataset.name].append(key)
        return original(dataset, key)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', record)
    return reads


@pytest.mark.parametrize('budget, reads', [(0, 3), (10, 2), (80, 1)])
def test_fch5_bounds_disk_reads_and_row_cache(cache_file: Path, hdf5_reads: dict, budget: int, reads: int) -> None:
    lazy = lazy_images(imageseries.open(str(cache_file), 'frame-cache', style='fch5'), budget)
    assert not hdf5_reads['/indices'] and not hdf5_reads['/data']
    for index in (0, 0, 1, 0):  # Five one-byte row offsets per frame.
        assert lazy.get_region(index, ((0, 1), (2, 3))).item() == (0 if index == 1 else 5)
    assert hdf5_reads['/indices'].count((slice(0, 21), 0)) == reads
    assert hdf5_reads['/data'] == [(slice(0, 1), 0)] * 2 + [(slice(21, 24), 0), (slice(0, 1), 0)]


def test_borrowed_fch5_survives_processing_and_worker_reopen(cache_file: Path) -> None:
    with h5py.File(cache_file) as group:
        source = imageseries.open(group, 'frame-cache', style='fch5')
        frames = imageseries.process.ProcessedImageSeries(
            source, [('rectangle', ((0, 3), (1, 5))), ('scale', 2)], frame_list=[1, 2])
        frames.addop('scale', np.multiply)
        panel = _AdapterImageSeries('p', frames)
        assert panel.shape == (3, 4) and panel.dtype == np.complex128
        lazy = lazy_images(OmegaImageSeries(frames))
        np.testing.assert_array_equal(lazy.omega, frames.metadata['omega'])
        actual = lazy[0]
        serialized = pickle.dumps(lazy)
        assert group.id.valid and not source._adapter._framelist_was_loaded
        expected = frames[0]
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pickle.loads(serialized)[0], expected)


def test_worker_can_open_an_older_reader_snapshot(cache_file: Path) -> None:
    reader = lazy_images(imageseries.open(str(cache_file), 'frame-cache', style='fch5'))
    state = reader.__getstate__()
    state['_indices'] = range(state.pop('_length'))
    state.pop('_cache_workers')
    restored = type(reader).__new__(type(reader))
    restored.__setstate__(state)
    assert len(restored) == 3 and restored[-2, 0, 4] == 7


class _CustomOmegaSeries(OmegaImageSeries):
    """A user-defined view keeps its own reader."""


def _sample_fit_pixel(grain: np.ndarray) -> tuple[complex, complex, int | None, int | None]:
    panels = fitgrains.paramMP['imgser_dict']
    reader = panels['left']._adapter
    pixel = (0, np.array([[0]]), np.array([[2]]))
    return (panels['left'][pixel].item(), panels['right'][pixel].item(),
            getattr(reader, '_budget', None), getattr(reader, '_cache_workers', None))


@pytest.mark.parametrize('workers, mode', [(1, 'lazy'), (2, 'lazy'), (2, 'auto'), (2, 'eager')])
def test_fit_passes_cache_to_workers(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch, workers: int, mode: str
) -> None:
    raw = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    fallback = worker_copy(raw)
    panels = {'left': OmegaImageSeries(raw), 'right': _CustomOmegaSeries(fallback)}
    config = FitGrains.from_dict({'image_cache': {'mode': mode, 'max_size_mb': 1}}, str)
    experiment = SimpleNamespace(image_series=panels, max_workers=workers, fit_grains=config,
                                 instrument=None, eta_ranges=[], analysis_dir=cache_file.parent)
    monkeypatch.setattr(fitgrains, 'fit_grain_FF_reduced', _sample_fit_pixel)
    material = SimpleNamespace(_material=SimpleNamespace(planeData=None))
    results = fitgrains.fit_grains(experiment, np.array([[0], [1]]), material)
    budget = 1024**2 // (2 * workers) if mode != 'eager' else None
    assert results == [(5., 5., budget, workers if mode != 'eager' else None)] * 2
    parent_reads = workers == 1 or constants.mp_context.get_start_method() == 'fork'
    assert fallback._adapter._framelist_was_loaded == parent_reads
    assert raw._adapter._framelist_was_loaded == (parent_reads and mode == 'eager')


def test_fit_cache_configuration() -> None:
    default = FitGrains.from_dict({}, str).image_cache
    assert (default.mode, default.max_size_mb) == ('auto', 8192)
    assert FitGrains.from_dict({'image_cache': {'mode': 'eager'}}, str).image_cache.max_size_mb == 8192
    assert FitGrains.from_dict({'image_cache': {'max_size_mb': 0}}, str).image_cache.max_size_mb == 0
    for options in ({'mode': 'unknown'}, {'max_size_mb': -1}, {'max_size_mb': np.inf}):
        with pytest.raises(ValueError):
            FitGrains.from_dict({'image_cache': options}, str)


def detector_series(directory: Path, fmt: str, frames: np.ndarray) -> NpzImages | imageseries.ImageSeries:
    """Write known pixels independently of HEXRD's decoders."""
    if fmt == 'array':
        return imageseries.open(None, 'array', data=frames, meta={'omega': OMEGA})
    path = directory / f'frames.{fmt}'
    if fmt == 'hdf5':
        with h5py.File(path, 'w') as f:
            f['entry/images'] = frames
            f['entry'].attrs['omega'] = OMEGA[:1] if frames.ndim == 2 else OMEGA
        return _AdapterImageSeries('p', str(path), fmt, {'path': 'entry'})
    shape = frames.shape[1:]
    row, col = np.indices(shape, dtype=np.uint64).reshape(2, -1)
    if fmt == 'fch5':
        pixels = np.tile(np.column_stack((row, col)), (len(frames), 1))
        edges = np.arange(len(frames) + 1) * len(row)
        write_fch5(path, shape, pixels, frames, np.column_stack((edges[:-1], edges[1:])).ravel())
        return _AdapterImageSeries('p', str(path), 'frame-cache', {'style': fmt})
    members = {}
    for i, frame in enumerate(frames):
        members.update({f'{i}_row': row, f'{i}_col': col, f'{i}_data': frame.ravel()})
    path = directory / 'frames.npz'
    np.savez(path, shape=shape, dtype=frames.dtype.str, nframes=len(frames), omega=OMEGA, **members)
    if fmt == 'npz':
        return NpzImages('p', str(path))
    if fmt == 'yaml':
        descriptor = directory / 'scan.yml'
        descriptor.write_text(yaml.safe_dump(dict(
            data=dict(file=path.name, shape=list(shape), dtype=frames.dtype.str, nframes=len(frames)),
            meta={'omega': '++np.array', 'omega-array': OMEGA.tolist()})))
        return imageseries.open(str(descriptor), 'frame-cache', style=fmt)
    return imageseries.open(str(path), 'frame-cache')


def test_fch5_reuses_only_contained_spots(tmp_path: Path, hdf5_reads: dict) -> None:
    frames = np.arange(3 * 64 * 64, dtype=np.int16).reshape(3, 64, 64)
    # One 32-by-40 spot fits alongside HDF5 chunks and row tables.
    reader = lazy_images(detector_series(tmp_path, 'fch5', frames), 10 * 1024)
    for frame, row, col, height, width, reads in [
        (0, 1, 1, 32, 40, 1),
        (0, 2, 2, 1, 2, 1),
        (0, 31, 23, 32, 40, 2),
        (1, 31, 23, 32, 40, 3),
        (0, 31, 23, 32, 40, 4),
    ]:
        rr, cc = np.mgrid[row:row + height, col:col + width]
        actual = reader[frame, rr, cc]
        np.testing.assert_array_equal(actual, frames[frame, rr, cc], strict=True)
        actual.fill(0)
        assert len(hdf5_reads['/data']) == reads
    restored = worker_copy(reader)
    np.testing.assert_array_equal(restored[frame, rr, cc], frames[frame, rr, cc])


def test_fch5_window_with_large_file_offsets_and_tight_budget(tmp_path: Path, hdf5_reads: dict) -> None:
    path = tmp_path / 'large.fch5'
    start = 2**32 + 1
    with h5py.File(path, 'w') as f:
        f.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        f['shape'], f['nframes'], f['dtype'] = (2048, 4), 3, b'uint16'
        f['metadata/omega'], f['frame_ids'] = OMEGA, [0, 0, start, start + 2, 0, 0]
        f.create_dataset('indices', (start + 2, 2), chunks=(16, 2), dtype='u2')[start:] = [[0, 0], [8, 2]]
        f.create_dataset('data', (start + 2, 1), chunks=(16, 1), dtype='u2')[start:] = [[7], [9]]
    panel = _AdapterImageSeries('p', str(path), 'frame-cache', {'style': 'fch5'})
    # Half the budget fits exactly two row tables. A spot must still fit.
    reader = lazy_images(panel, 4 * 2049)
    assert reader[1, 8, 2] == 9
    for _ in range(2):
        assert reader[1, np.array([[8]]), np.array([[2]])].item() == 9
    assert hdf5_reads['/data'] == [(slice(start + 1, start + 2), 0)] * 2
    assert hdf5_reads['/indices'].count((slice(start, start + 2), 0)) == 1


@pytest.mark.skipif(constants.mp_context.get_start_method() != 'fork', reason='shared fit uses fork')
def test_dense_foreground_stops_after_first_batch(tmp_path: Path) -> None:
    frames = np.arange(3 * 256, dtype='u2').reshape(3, 16, 16)
    reader = lazy_images(detector_series(tmp_path, 'fch5', frames), 32768, workers=2)
    with patch.object(ProcessPoolExecutor, 'map', autospec=True, side_effect=ProcessPoolExecutor.map) as batches:
        _share_foreground(reader, threshold=0, budget=65536, visits=48)
        batches.assert_called_once()
    assert reader._foreground is None
    np.testing.assert_array_equal(reader[2, *np.indices(reader.shape)], frames[2], strict=True)
    # Exactly one frame of hits in the first batch still qualifies for sharing.
    _share_foreground(reader, threshold=255, budget=65536, visits=48)
    assert reader._foreground is not None


def test_energy_file_preserves_lazy_npz_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = detector_series(tmp_path, 'npz', PIXELS)
    energies = np.array([60., 61., 62.])
    np.savetxt(tmp_path / 'energies.txt', energies)
    config = FitGrains.from_dict({'beam_energy_file': str(tmp_path / 'energies.txt')}, str)
    panel = SimpleNamespace(roi=None, group=None)
    scan = SimpleNamespace(image_series={'p': OmegaImageSeries(source)}, max_workers=1,
                           fit_grains=config, instrument=SimpleNamespace(detectors={'p': panel}),
                           eta_ranges=[], analysis_dir=tmp_path)

    def sample(_grain: np.ndarray) -> int:
        series = fitgrains.paramMP['imgser_dict']['p']
        np.testing.assert_array_equal(series.metadata['beam_energy'], energies)
        return series[1, 1, 2]

    monkeypatch.setattr(fitgrains, 'fit_grain_FF_reduced', sample)
    material = SimpleNamespace(_material=SimpleNamespace(planeData=None))
    with patch.object(experiment, '_npz_pixels', wraps=experiment._npz_pixels) as decode:
        assert fitgrains.fit_grains(scan, np.array([[0]]), material) == [PIXELS[1, 1, 2]]
        assert decode.call_count == 1
    assert 'beam_energy' not in source.metadata


@pytest.mark.parametrize('fmt', ['npz', 'registered-npz'])
@pytest.mark.parametrize('workers, reads', [(1, 3), (2, 5), (5, 5)])
def test_npz_worker_frame_limit(tmp_path: Path, fmt: str, workers: int, reads: int) -> None:
    frames = PIXELS.astype('u2')
    panel = detector_series(tmp_path, fmt, frames)
    reader = worker_copy(lazy_images(OmegaImageSeries(panel), 1024**2, workers=workers))
    with patch.object(experiment, '_npz_pixels', wraps=experiment._npz_pixels) as decode:
        for i in (0, 0, 1, 0, 2, 0):
            assert reader[i, 1, 2] == frames[i, 1, 2]
        assert decode.call_count == reads


@pytest.mark.parametrize('grain_count, last_angle, budget, broken, share', [
    (4, 2.5, 65536, False, True), (4, 0.5, 65536, False, False),
    (4, 2.5, 128, False, False), (4, 2.5, 65536, True, False),
    (2, [0.5, 2.5], 65536, False, True),  # One worker per grain. Both read frame zero.
])
def test_fork_shares_only_reused_npz_within_budget(
    tmp_path: Path, grain_count: int, last_angle: float | list[float], budget: int, broken: bool, share: bool,
) -> None:
    frames = PIXELS.astype('u2')
    source = detector_series(tmp_path, 'npz', frames)
    assert isinstance(source, NpzImages)
    scan = experiment.Experiment.__new__(experiment.Experiment)
    scan.image_series_list = [source]
    omega = lazy_images(scan.image_series['p'], budget // 2, workers=2)
    assert isinstance(omega, OmegaImageSeries)
    predictions = [np.column_stack((np.zeros((np.size(a), 2)), np.radians(a))) for a in (0.5, last_angle)]
    predict = Mock(return_value={'p': (None, None, predictions)})
    if broken:
        source._arrs._complete()
        del source._arrs._members['1_data.npy']
    fit = dict(imgser_dict={'p': omega}, instrument=SimpleNamespace(simulate_rotation_series=predict),
               plane_data=None, eta_ranges=(), ome_period=())
    share_fit_frames(fit, np.zeros((grain_count, 15)), budget)
    assert predict.called == (budget == 65536)
    assert source._images is None  # Sharing is local to this fit.
    with patch.object(source, '_read_npz_frame', wraps=source._read_npz_frame) as decode:
        assert omega[0, 1, 2] == frames[0, 1, 2]
        assert decode.call_count == (0 if share else 1)
        if share:
            snapshot = worker_copy(omega)
            for i, frame in enumerate(frames):
                np.testing.assert_array_equal(snapshot[i].toarray(), frame)
            decode.assert_not_called()
        if broken:
            with pytest.raises(KeyError):
                omega[1]


@pytest.mark.parametrize('mode', ['lazy', 'auto'])
def test_single_grain_reuses_npz_across_passes(tmp_path: Path, mode: str) -> None:
    source = detector_series(tmp_path, 'npz', PIXELS)
    config = FitGrains.from_dict(dict(image_cache=dict(mode=mode, max_size_mb=0),
                                     threshold=5, tolerance=dict(omega=[3, 3])), str)
    angles = np.radians([[0, 0, .5]])
    predict = Mock(return_value={'p': (None, None, [angles, angles])})
    scan = SimpleNamespace(image_series={'p': OmegaImageSeries(source)}, max_workers=1,
                           fit_grains=config, instrument=SimpleNamespace(simulate_rotation_series=predict),
                           eta_ranges=[], analysis_dir=tmp_path)
    material = SimpleNamespace(_material=SimpleNamespace(planeData=None))

    def sample(_grain: np.ndarray) -> np.ndarray:
        index = fitgrains.paramMP['imgser_dict']['p']._adapter._foreground
        return index.sample([0, 0], tuple(np.indices(source.shape)))

    with patch.object(fitgrains.instrument, 'HEDMInstrument', SimpleNamespace), \
            patch.object(fitgrains, 'fit_grain_FF_reduced', sample):
        result, = fitgrains.fit_grains(scan, np.zeros((1, 15)), material)
    np.testing.assert_array_equal(result, np.where(PIXELS[[0, 0]] > 5, PIXELS[[0, 0]], 0))


@pytest.mark.parametrize('fmt,budget', [
    ('npz', 65536), ('npz', 0), ('registered-npz', 1024), ('yaml', 0), ('roi', 0),
])
def test_npz_foreground_preserves_raw_pixels(
    tmp_path: Path, fmt: str, budget: int, caplog: pytest.LogCaptureFixture,
) -> None:
    if fmt == 'npz' and not budget:  # Odd-length uint16 weights precede the next frame's uint32 IDs.
        frames = np.zeros((3, 256, 256), dtype=np.uint16)
        frames[0, 1, 1:4] = [5, 6, 8]
    else:
        frames = np.zeros((3, 16, 16))
        frames[0, 1, 1:4] = [5, 6, np.nan]
    frames[2, -1, -1] = 7
    panel = detector_series(tmp_path, 'npz' if fmt == 'roi' else fmt, frames)
    panels, raw = {'p': panel}, {'p': frames}
    if fmt == 'roi':
        panels = {'p': RoiImageSeries('p', panel, [1, 1], (15, 15)),
                  'q': RoiImageSeries('q', panel, [1, 2], (1, 2))}
        raw = {'p': frames[:, 1:, 1:], 'q': frames[:, 1:2, 2:4]}
    images = {k: lazy_images(OmegaImageSeries(v), budget // 2, workers=2) for k, v in panels.items()}
    angles = [np.radians([[0, 0, angle]]) for angle in (.5, 2.5)]
    instrument = Mock()
    instrument.simulate_rotation_series.return_value = dict.fromkeys(images, (None, None, angles))
    fit = dict(imgser_dict=images, instrument=instrument, plane_data=None,
               eta_ranges=(), ome_period=(), threshold=5, ome_tol=[1])
    grains = np.zeros((2, 15))
    share_fit_frames(fit, grains, budget)  # Too few visits until the omega window widens.
    assert images['p']._adapter._foreground is None
    fit['ome_tol'] = [3]
    if fmt == 'yaml':
        with patch('shutil.disk_usage', return_value=SimpleNamespace(free=0)):
            share_fit_frames(fit, grains, budget)
        assert 'Insufficient temporary space' in caplog.text
        assert images['p']._adapter._foreground is None
        np.testing.assert_array_equal(images['p'][0], frames[0])
    with patch.object(experiment, '_npz_pixels', wraps=experiment._npz_pixels) as read:
        share_fit_frames(fit, grains, budget)
        for name, omega in images.items():
            if fmt != 'roi':
                stored = omega._adapter._foreground.frames
                for ids, weights in stored() if callable(stored) else stored:
                    assert ids.flags.aligned and weights.flags.aligned
            pixels = tuple(np.indices(omega.shape))
            values = raw[name]
            expected = np.where((values > 5) | ~np.isfinite(values), values, 0)
            for _ in range(2):
                sampled = worker_copy(omega._adapter._foreground).sample([0, 1, 2], pixels)
                np.testing.assert_array_equal(sampled, expected, strict=True)
        assert read.call_count == 3
    for name, omega in images.items():
        np.testing.assert_array_equal(omega[0, *np.indices(omega.shape)], raw[name][0], strict=True)


@pytest.mark.parametrize('fmt, dtype', [('npz', '?'), ('npz', 'f2'), ('npz', 'c8'),
                                       ('registered-npz', 'u8'), ('yaml', 'u2'), ('fch5', 'f2')])
def test_window_preserves_detector_dtype(tmp_path: Path, fmt: str, dtype: str) -> None:
    frames = (PIXELS - 1).astype(dtype)
    if np.iscomplexobj(frames):
        frames += 2j
    source = detector_series(tmp_path, fmt, frames)
    reader = worker_copy(lazy_images(OmegaImageSeries(source)))
    np.testing.assert_array_equal(reader.get_region(0, ((0, 2), (0, 3))), frames[0, :2, :3], strict=True)
    rows, cols = np.array([[2, 0], [-1, 1]]), np.array([[3, 1], [3, 0]])
    np.testing.assert_array_equal(reader[0, rows, cols], frames[0, rows, cols], strict=True)
    np.testing.assert_array_equal(reader.omega, OMEGA)
    if fmt == 'yaml':
        np.testing.assert_array_equal(source[0], frames[0], strict=True)


@pytest.mark.parametrize('dtype, sparse, capacity, reads', [
    ('f2', False, 0, 4), ('>u2', False, .5, 4), ('f4', True, 1, 3), ('f4', False, 2, 2)])
def test_reused_detector_buffer_and_cache_budget(dtype: str, sparse: bool, capacity: float, reads: int) -> None:
    calls = []
    frame = np.ones((4, 4), dtype=dtype)
    frame = csr_array(frame) if sparse else frame
    pixels = frame.data if sparse else frame
    frame_bytes = pixels.nbytes + (frame.indices.nbytes + frame.indptr.nbytes if sparse else 0)

    def read(index: int) -> np.ndarray | csr_array:
        calls.append(index)
        pixels.fill(index)
        return frame

    raw = imageseries.open(None, 'function', func=read, num_frames=3, meta={'omega': OMEGA})
    lazy = lazy_images(raw, int(capacity * frame_bytes))
    calls.clear()
    for index in (2, 2, 1, 2):
        assert lazy[index, 0, 0] == index
    assert len(calls) == reads
    panel = _AdapterImageSeries('p', raw)
    crop = RoiImageSeries('crop', panel, [1, 1], (2, 2))
    calls.clear()
    ids, weights, _, _ = next(crop.pixel_chunks(range(3), max_pixels=2))
    assert calls == [0, 1] and not weights.any()
    assert len(ids) == (4 if sparse else 0)
    for frames in (list(panel.iter_frames()), panel.images):
        assert [f[0, 0] for f in frames] == [0, 1, 2]


@pytest.mark.parametrize('fmt', ['raw-image', 'image-files'])
def test_worker_preserves_acquisition_after_descriptor_removed(tmp_path: Path, fmt: str) -> None:
    from fabio.edfimage import EdfImage

    frames = PIXELS.astype('>u2' if fmt == 'raw-image' else 'u2')
    spec = {'meta': {'omega': '++np.array', 'omega-array': OMEGA.tolist()}}
    if fmt == 'image-files':
        for i, frame in enumerate(frames):
            EdfImage(data=frame).write(str(tmp_path / f'{i}.edf'))
        spec['image-files'] = {'directory': str(tmp_path), 'files': '*.edf'}
    else:
        raw = tmp_path / 'scan.bin'
        np.save(tmp_path / 'omega.npy', OMEGA)
        spec['meta'] = {'omega': '! load-numpy-array omega.npy'}
        raw.write_bytes(bytes(64) + frames.tobytes())
        spec.update(filename=str(raw), shape='3 4', skip=64,
                    scalar={'type': 'i', 'bytes': 2, 'signed': False, 'endian': 'big'})
    descriptor = tmp_path / 'scan.yml'
    descriptor.write_text(yaml.safe_dump(spec))
    panel = _AdapterImageSeries('p', str(descriptor), fmt, {})
    descriptor.unlink()
    if fmt == 'image-files':
        EdfImage(data=frames[2]).write(str(tmp_path / '-late.edf'))
    reader = worker_copy(lazy_images(OmegaImageSeries(panel)))
    np.testing.assert_array_equal(reader[0, :, :], frames[0], strict=True)
    np.testing.assert_array_equal(reader.omega, OMEGA)


@pytest.mark.parametrize('tiled', [True, False])
def test_hdf5_cached_frame_precedes_spot_read(tmp_path: Path, hdf5_reads: dict, tiled: bool) -> None:
    path = tmp_path / 'detector.h5'
    with h5py.File(path, 'w') as f:
        f.create_dataset('entry/images', data=PIXELS, chunks=(1, 2, 2) if tiled else (1, 3, 4))
        f['entry'].attrs['omega'] = OMEGA
    reader = lazy_images(_AdapterImageSeries('p', str(path), 'hdf5', {'path': 'entry'}), 4096)
    rows, cols = np.indices((2, 2)) + 1
    np.testing.assert_array_equal(reader[0, rows, cols], PIXELS[0, rows, cols])
    reader[0][1, 1] = 100
    assert reader[0, rows, cols][0, 0] == 100
    # A dispersed request uses the whole-frame cache, including for subsequent small spots.
    corners = (np.array([[0, 2]]), np.array([[0, 3]]))
    np.testing.assert_array_equal(reader[1, *corners], PIXELS[1][corners])
    np.testing.assert_array_equal(reader[1, rows, cols], PIXELS[1, rows, cols])
    assert hdf5_reads['/entry/images'] == ([(0, slice(1, 3), slice(1, 3)), 0, 1] if tiled else [0, 1])


@pytest.mark.parametrize('ndim, dtype', [(2, '>u2'), (3, 'u2')])
def test_hdf5_spot_and_crop_disk_reads(tmp_path: Path, hdf5_reads: dict, ndim: int, dtype: str) -> None:
    frames = np.zeros((3, 8, 12), dtype=dtype)
    frames[-1, 1:3, 2:5] = np.arange(6).reshape(2, 3)
    panel = detector_series(tmp_path, 'hdf5', frames[-1] if ndim == 2 else frames)
    region = (slice(1, 3), slice(2, 5))
    selection = region if ndim == 2 else (2, *region)
    reads = hdf5_reads['/entry/images']
    rows, cols = np.array([[2, 1], [1, 2]]), np.array([[4, 2], [4, 4]])
    np.testing.assert_array_equal(lazy_images(panel)[-1, rows, cols], frames[-1][rows, cols], strict=True)
    assert reads == [selection]
    crop = RoiImageSeries('crop', panel, [1, 2], (2, 3))
    for source, bounds, budget, disk_read in (
        (crop, ((0, 2), (0, 3)), 1024, selection),
        (panel, ((1, 3), (2, 5)), frames[-1].nbytes - 1, 2 if ndim == 3 else selection),
    ):
        reads.clear()
        actual = lazy_images(source, budget).get_region(-1, bounds)
        np.testing.assert_array_equal(actual, frames[-1][region], strict=True)
        assert reads == [disk_read]


@pytest.mark.parametrize('fmt, dtype', [('npz', 'u2'), ('fch5', '>u2'), ('hdf5', 'u2'), ('hdf5', '>u2')])
def test_crops_and_maps_see_in_memory_edits(tmp_path: Path, fmt: str, dtype: str) -> None:
    frames = PIXELS.astype(dtype)
    panel = detector_series(tmp_path, fmt, frames)
    fresh = worker_copy(panel)
    crop = RoiImageSeries('crop', fresh, [1, 1], (2, 3))
    np.testing.assert_array_equal(crop.get_region(0, ((0, 9), (-2, 3))), frames[0, 1:, 2:])
    assert fresh._images is None and crop._images is None
    frames[0, 1, 2] = panel.images[0][1, 2] = 42
    worker = worker_copy(panel)
    crop = RoiImageSeries('crop', worker, [1, 2], (1, 1))
    assert lazy_images(crop)[0, 0, 0] == crop.get_region(0, ((0, 1), (0, 1))).item() == 42
    nested = RoiImageSeries('crop', _AdapterImageSeries('p', worker), [1, 2], (1, 1))
    assert next(nested.iter_frames())[0, 0] == lazy_images(nested)[0, 0, 0] == 42
    _, weights, _, _ = next(worker.pixel_chunks(range(3)))
    assert weights.sum() == frames.sum()
    np.testing.assert_array_equal(worker.metadata['omega'], OMEGA)


@pytest.mark.parametrize('offset, shape', [([1], (1, 2)), ([.5, 0], (1, 2)), ([-1, 0], (1, 1)),
                                           ([1, 0], (0, 2)), ([3, 2], (2, 1)), ([0, 4], (1, 2))])
def test_roi_must_fit_parent_image(offset: list, shape: tuple) -> None:
    panel = SimpleNamespace(shape=(4, 5), omega=OMEGA)
    with pytest.raises(ValueError, match='ROI'):
        RoiImageSeries('crop', panel, offset, shape)


@pytest.mark.parametrize('fmt, indices', [
    ('npz', ([.5], [0])), ('npz', ([0], [np.nan])), ('npz', ([0], [1, 2])),
    ('fch5', [0, 1, 1, 1]), ('fch5', [0, 2, 0, 0, 0, 0]), ('fch5', [1, 0, 0, 0, 0, 0]),
])
def test_malformed_cache_rejected_before_use(tmp_path: Path, fmt: str, indices) -> None:
    path = tmp_path / f'partial.{fmt}'
    if fmt == 'npz':
        row, col = indices
        np.savez(path, shape=(2, 2), dtype='uint16', nframes=1, omega=OMEGA[:1],
                 **{'0_data': [7], '0_row': row, '0_col': col})
        panel = NpzImages('p', str(path))
    else:
        write_fch5(path, (2, 2), np.array([[0, 1]]), np.array([5]), indices)
        panel = _AdapterImageSeries('p', str(path), 'frame-cache', {'style': fmt})
    for read in (lambda: lazy_images(panel)[0, 0, 1], lambda: next(panel.pixel_chunks(range(len(panel)))),
                 lambda: panel.images):
        with pytest.raises(ValueError, match='frame-cache' if fmt == 'npz' else 'frame_ids'):
            read()


@pytest.mark.parametrize('fmt, preview', [('array', False), ('hdf5', False), ('registered-npz', False),
                                         ('registered-npz', True), ('fch5', False)])
def test_frame_selection_reads_spot_regions(
    tmp_path: Path, fmt: str, preview: bool, hdf5_reads: dict
) -> None:
    frames = np.arange(144, dtype='>u2' if fmt == 'array' else 'u2').reshape(3, 6, 8)
    source = detector_series(tmp_path, fmt, frames)
    if isinstance(source, _AdapterImageSeries):
        source = source._series
    assert isinstance(source, imageseries.ImageSeries)
    if preview:
        source[0]  # A GUI preview materializes the sparse frame cache before fitting.
        (tmp_path / 'frames.npz').unlink()
    selected = imageseries.process.ProcessedImageSeries(
        OmegaImageSeries(source), [], frame_list=np.array([2, 0, 2]))
    live = lazy_images(OmegaImageSeries(selected), 8192 * 1024**2)
    assert isinstance(live, OmegaImageSeries)
    assert (live.shape, live.dtype) == (frames.shape[1:], frames.dtype)
    reader = worker_copy(live, protocol=4)
    # Protocol 4 converts in-memory arrays to native byte order.
    expected_frames = worker_copy(frames, protocol=4) if fmt == 'array' else frames
    rows, cols = np.array([[2, 1], [1, 2]]), np.array([[4, 2], [4, 4]])
    with patch.object(type(selected), '__getitem__', side_effect=AssertionError('full frame read')):
        assert reader.shape == frames.shape[1:] and reader.dtype == expected_frames.dtype
        for i, original in enumerate([2, 0, 2]):
            np.testing.assert_array_equal(reader[i, rows, cols], expected_frames[original, rows, cols], strict=True)
    if fmt == 'hdf5':
        assert hdf5_reads['/entry/images'] == [(i, slice(1, 3), slice(2, 5)) for i in (2, 0, 2)]
    np.testing.assert_array_equal(reader.omega, OMEGA[[2, 0, 2]])
    np.testing.assert_array_equal(reader[-1], expected_frames[2], strict=True)
    masked_rows = np.ma.array(rows, mask=rows == 1)
    for pixels in ((masked_rows, cols), (slice(None), cols), (rows, slice(None))):
        np.testing.assert_array_equal(reader[(0, *pixels)], expected_frames[2][pixels], strict=True)
    selected.oplist.extend([('flip', 'v'), ('flip', 'T'), ('add', 0.25)])
    expected = frames[2, :, ::-1].T.astype(np.float32) + 0.25
    assert (live.shape, live.dtype) == (expected.shape, expected.dtype)
    np.testing.assert_array_equal(live[0, rows, cols], expected[rows, cols], strict=True)
