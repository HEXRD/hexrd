"""The FCH5 fit path must return the same pixels as the eager frame cache."""
import pickle
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.sparse import issparse

from hexrd.core import imageseries
from hexrd.core.experiment import RoiImageSeries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm import fitgrains
from hexrd.hedm._lazy_fch5 import lazy_fit_images
from hexrd.hedm.experiment import _AdapterImageSeries, FitGrains


@pytest.fixture(params=['float64', 'complex128'])
def cache_file(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / 'frames.fch5'
    with h5py.File(path, 'w') as f:
        f.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        f['shape'], f['nframes'], f['dtype'] = [4, 5], 3, request.param.encode()
        f.create_group('metadata')['omega'] = [[0, 1], [1, 2], [2, 3]]
        # Sorted rows with cancellation-sensitive duplicates, then unsorted, then empty.
        f['frame_ids'] = [0, 21, 21, 24, 24, 24]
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
    lazy = lazy_fit_images(eager, 1024)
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
    assert lazy_fit_images(eager, 1024) is eager  # Respect materialized input.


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
    lazy = lazy_fit_images(OmegaImageSeries(source), budget)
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


def test_fit_fch5_preserves_borrowed_and_processed_inputs(cache_file: Path) -> None:
    with h5py.File(cache_file) as group:
        borrowed = OmegaImageSeries(imageseries.open(group, 'frame-cache', style='fch5'))
        assert lazy_fit_images(borrowed, 1024) is borrowed
        assert group.id.valid
    source = imageseries.open(str(cache_file), 'frame-cache', style='fch5')
    processed = OmegaImageSeries(imageseries.process.ProcessedImageSeries(source, [('add', 3)]))
    assert lazy_fit_images(processed, 1024) is processed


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

    assert cache().mode == 'lazy'
    assert cache(mode='eager').mode == 'eager'
    assert cache(max_size_mb=0).max_size_mb == 0
    for options in ({'mode': 'unknown'}, {'max_size_mb': -1}, {'max_size_mb': np.inf}):
        with pytest.raises(ValueError):
            cache(**options)
