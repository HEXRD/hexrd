"""Fit-only image access; shared adapters retain master's behavior."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import sys
import tempfile
from threading import Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix
from hexrd.hedm._fit_images import sample_pixels
from hexrd.core import imageseries
from hexrd.hedm.experiment import HedmExperiment
from hexrd.core.imageseries.load._fch5 import _column_reader
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
from hexrd.hedm import _fit_images as backend
from hexrd.hedm import fitgrains as fg


_parent_lock = Lock()


def _fit_with_lock(rows: np.ndarray) -> list[fg.GrainFitResult]:
    assert _parent_lock.acquire(timeout=2), 'fit worker inherited a locked parent mutex'
    _parent_lock.release()
    return [fg.GrainFitResult(int(row[0]), 1.0, 0.0, row[3:15]) for row in rows]


def _observe_predictions(rows: np.ndarray, first: int, *, marker: Path) -> tuple[int, int]:
    counts = fg._predict_batch(rows, first)
    marker.touch()
    return counts


def _stall_native_read(filename: str, shape: tuple[int, ...], cache_mb: float, threshold: float,
                       enabled: bool, channel: Connection, *, crash: bool = False) -> None:
    """Run the detector worker with a native read that holds its interpreter lock."""
    import ctypes

    marker = Path(filename).with_suffix('.reading')

    def blocked(*args: Any, **kwargs: Any) -> None:
        if crash:
            os._exit(23)
        marker.write_text(str(os.getpid()))
        ctypes.PyDLL(None).sleep(8)
        marker.with_suffix('.returned').touch()
        raise AssertionError('Cancellation waited for the native read to return')

    backend.foreground_reader = blocked
    backend._read_detector(filename, shape, cache_mb, threshold, enabled, channel)


def reader(
    filename: Any,
    *,
    cache_size_mb: float | None = None,
    style: str = 'fch5',
    **kwargs: Any
) -> backend._FitImageSeries:
    source = FrameCacheImageSeriesAdapter(filename, style=style, **kwargs)
    return backend._FitImageSeries(source, cache_size_mb)


def _ruby_detector_frames(config: Path, source: imageseries.ImageSeries, directory: Path) -> HedmExperiment:
    reference = HedmExperiment(str(config), load_images=False)
    instrument = reference.instrument
    instrument.detectors['GE'].rows, instrument.detectors['GE'].cols = map(int, source.shape)
    return HedmExperiment.from_objects(
        instrument, {'GE': source}, reference.get_active_material()._material.planeData,
        dict(reference.config, analysis_name=str(directory)))


@pytest.fixture
def cache_file(tmp_path: Path) -> Callable[..., Path]:
    def write(frames: np.ndarray, in_group: bool = False) -> Path:
        source = imageseries.open(None, 'array', data=frames)
        source.metadata['omega'] = np.column_stack(
            (np.arange(len(frames)), np.arange(1, len(frames) + 1))
        )
        path = tmp_path / 'frames.h5'
        if in_group:
            with h5py.File(path, 'w') as file:
                imageseries.write(
                    source, file, 'frame-cache', style='fch5', threshold=0, path='det'
                )
        else:
            imageseries.write(
                source, str(path), 'frame-cache', style='fch5', threshold=0
            )
        return path

    return write


def test_lazy_cache_budget_is_shared_by_panels_and_workers(cache_file) -> None:
    path = cache_file(np.ones((2, 4, 4)))
    source = imageseries.open(str(path), 'frame-cache', style='fch5')
    experiment = SimpleNamespace(
        image_series={'first': source, 'second': source},
        fit_grains=SimpleNamespace(image_cache=backend.ImageCache(max_size_mb=8192)),
    )
    views = backend.fit_image_series(experiment, workers=16)
    assert backend.file_backed_images(views, lazy_only=True)
    assert [v._adapter._budget for v in views.values()] == [256 * 1024**2] * 2


def test_shared_seed_cache_falls_back_without_overwriting_neighbors() -> None:
    from hexrd.hedm.spots import PanelPredictions

    cache = fg._SeedCache(mp.get_context('spawn'), 2, 64)
    assert cache.store(1, {})
    arrays = [np.arange(20.) for _ in range(5)]
    assert not cache.store(0, {'panel': PanelPredictions(*arrays)})
    assert cache.get(0) is None and cache.get(2) is None
    assert cache.get(1) == {}


@pytest.mark.skipif(os.name != 'posix', reason='Uses POSIX sleep with the GIL held')
@pytest.mark.parametrize('through_fit', [False, True])
def test_dashboard_can_cancel_a_stalled_detector_read(cache_file, tmp_path, monkeypatch, request, through_fit) -> None:
    import asyncio
    from textual.widgets import RichLog
    from hexrd.hedm._dashboard import WorkflowDashboard
    from hexrd.hedm._progress import Dashboard, stage

    path = cache_file(np.ones((2, 4, 4)))
    if through_fit:
        ruby = request.getfixturevalue('example_repo_path') / 'NIST_ruby/single_GE'
        source = imageseries.open(str(path), 'frame-cache', style='fch5')
        experiment = _ruby_detector_frames(ruby / 'include/ruby_config.yml', source, tmp_path)
        experiment.max_workers = 2
        seeds = np.repeat(np.loadtxt(ruby / 'results/ruby-b035e/scan-0/grains.out', ndmin=2)[:1], 16, axis=0)
        seeds[:, 0] = np.arange(len(seeds))
    marker = path.with_suffix('.reading')
    monkeypatch.setattr(backend, '_read_detector', _stall_native_read)
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    dashboard = Dashboard(fitting=True)

    def workflow() -> None:
        dashboard.start()
        try:
            if through_fit:
                fg.fit_grains(experiment, seeds, check_if_canceled_func=dashboard.cancelled.is_set)
            else:
                series = {'eiger': backend.OmegaImageSeries(reader(str(path), cache_size_mb=1))}
                with stage('Detector images'), backend.foreground_cache(series, 1., True, dashboard.cancelled.is_set) as views:
                    assert views is None
        finally:
            dashboard.close()

    app = WorkflowDashboard(dashboard, workflow, 'sven.yml')

    async def interact() -> None:
        async with app.run_test() as pilot, asyncio.timeout(20):
            while not marker.exists() and not app.finished.is_set():
                await asyncio.sleep(.02)
            assert marker.exists(), app.failure
            log = app.query_one(RichLog)
            initial = log.display
            await pilot.press('l', 'ctrl+c')
            assert log.display != initial
            while not app.finished.is_set():
                await asyncio.sleep(.02)
            assert isinstance(app.failure, KeyboardInterrupt)
            await pilot.press('q')

    children = {p.pid for p in mp.active_children()}
    asyncio.run(interact())
    if through_fit:
        assert dashboard.stages['Fit grains'].started == 0
    assert not marker.with_suffix('.returned').exists()
    assert {p.pid for p in mp.active_children()} == children
    assert not list(tmp_path.glob('hexrd-fit-*'))


def test_detector_reader_death_releases_scratch(cache_file, tmp_path, monkeypatch) -> None:
    path = cache_file(np.ones((2, 4, 4)))
    series = {'eiger': backend.OmegaImageSeries(reader(str(path), cache_size_mb=1))}
    monkeypatch.setattr(backend, '_read_detector', partial(_stall_native_read, crash=True))
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    children = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match='Detector reader exited with code 23'):
        with backend.foreground_cache(series, 1., True, lambda: False):
            pytest.fail('An incomplete detector index was returned')
    assert {p.pid for p in mp.active_children()} == children
    assert not list(tmp_path.glob('hexrd-fit-*'))


def test_detector_reader_rejects_replaced_geometry(cache_file) -> None:
    path = cache_file(np.ones((2, 4, 4)))
    raw = backend.OmegaImageSeries(reader(str(path), cache_size_mb=1))
    with h5py.File(path, 'r+') as file:
        file['shape'][...] = [4, 8]
    with pytest.raises(ValueError, match='shape or dtype changed'), backend.foreground_cache(
        {'eiger': raw}, 1., True, lambda: False,
    ):
        pytest.fail('Accepted an index with different detector geometry')


@pytest.mark.parametrize('style,with_shared_handle', [('fch5', False), ('fch5', True), ('npz', False)])
def test_file_fit_from_dashboard_thread_starts_fresh_workers(
    cache_file, example_repo_path: Path, tmp_path: Path, monkeypatch, style: str, with_shared_handle: bool,
) -> None:
    config = example_repo_path / 'NIST_ruby/single_GE/include/ruby_config.yml'
    if style == 'npz':
        path = tmp_path / 'frames.npz'
        frames = imageseries.open(None, 'array', data=np.ones((2, 4, 4), dtype=np.uint16))
        frames.metadata['omega'] = np.array([[0., 1.], [1., 2.]])
        imageseries.write(frames, str(path), 'frame-cache', style=style, threshold=0.)
    else:
        path = cache_file(np.ones((2, 4, 4)))
    source = imageseries.open(str(path), 'frame-cache', style=style)
    experiment = _ruby_detector_frames(config, source, tmp_path)
    experiment.max_workers = 2
    if with_shared_handle:
        # Such handles can only be serialized during multiprocessing's spawn.
        experiment.instrument.reader_lock = mp.get_context('spawn').Lock()
    table = np.c_[[7, 3], np.zeros((2, 14))]
    monkeypatch.setattr(fg, '_fit_batch', _fit_with_lock)
    with _parent_lock, ThreadPoolExecutor(1) as dashboard:
        fits = dashboard.submit(fg.fit_grains, experiment, table).result(30)
    assert [row[0] for row in fits] == [7, 3]


def test_seed_predictions_overlap_detector_read(
    cache_file: Callable[..., Path], example_repo_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hexrd.hedm._progress import Dashboard, activity

    ruby = example_repo_path / 'NIST_ruby/single_GE'
    frames = np.zeros((8, 64, 64))
    frames[:, 2::8] = 1.
    frames[:, 2::16, ::8] = 80.
    path = cache_file(frames)
    with h5py.File(path, 'r+') as f:
        edges = np.arange(9) * 45.
        f['metadata/omega'][...] = np.column_stack((edges[:-1], edges[1:]))
    source = imageseries.open(str(path), 'frame-cache', style='fch5')
    exp = _ruby_detector_frames(ruby / 'include/ruby_config.yml', source, tmp_path)
    panel = exp.instrument.detectors['GE']
    panel.pixel_size_row = panel.pixel_size_col = 6.4
    seeds = np.repeat(np.loadtxt(ruby / 'results/ruby-b035e/scan-0/grains.out', ndmin=2)[:1], 17, axis=0)
    seeds[:, 0] = np.arange(len(seeds))[::-1]
    seeds[::2, 3:6] = 0.
    exp.max_workers = 1
    with contextlib.closing(Dashboard(fitting=True)) as dashboard:
        dashboard.start()
        expected = fg.fit_grains(exp, seeds[:2])
        skipped = dashboard.stages['Predict reflections']
        assert skipped.status == 'skipped' and skipped.started == skipped.elapsed == 0

    def spot_file(grain_id: int) -> bytes:
        return (tmp_path / 'GE' / (fg.SPOTS_OUT_FILE % grain_id)).read_bytes()

    spot_files = [spot_file(row[0]) for row in expected]
    assert spot_files[0] != spot_files[1]

    marker = tmp_path / 'predicted'
    reading = Event()
    counts: list[int] = []

    def observe(message: str, *, progress: tuple[int, int, str] | None = None) -> None:
        activity(message, progress=progress)
        if progress and progress[2] == 'seeds':
            counts.append(progress[0])

    monkeypatch.setattr(fg, 'activity', observe)
    monkeypatch.setattr(fg, '_predict_batch', partial(_observe_predictions, marker=marker))

    def hold_index(*args: Any, on_build: Callable[[], None], **kwargs: Any) -> Any:
        def start() -> None:
            on_build()
            reading.set()
            deadline = monotonic() + 30.
            while monotonic() < deadline:
                with dashboard.lock:
                    prediction = dashboard.stages['Predict reflections']
                    if prediction.status == 'done':
                        break
                sleep(.02)
            assert marker.exists() and prediction.status == 'done'
            assert prediction.count == prediction.total == len(seeds)
            assert dashboard.stages['Detector images'].status == 'running'
            fit = dashboard.stages['Fit grains']
            assert fit.status == 'pending' and fit.started == fit.elapsed == 0
        return backend.foreground_cache(*args, on_build=start, **kwargs)

    monkeypatch.setattr(fg, 'foreground_cache', hold_index)
    exp.max_workers = 2
    children = {p.pid for p in mp.active_children()}
    def material() -> Any:
        assert reading.wait(30), 'Detector preparation waited for fit material'
        return exp.get_active_material()

    with contextlib.closing(Dashboard(fitting=True)) as dashboard:
        dashboard.start()
        fits = fg.fit_grains(exp, seeds, material)
        detector, prediction, fit = (dashboard.stages[s] for s in
                                     ('Detector images', 'Predict reflections', 'Fit grains'))
        detector_ready = detector.started + detector.elapsed
        assert prediction.elapsed > 0 and prediction.started >= detector.started
        assert prediction.started + prediction.elapsed <= detector_ready <= fit.started
        assert fit.count == fit.total == len(seeds)
    assert counts[0] == 0 and counts[-1] == len(seeds) and len(counts) > 2
    assert all(a < b for a, b in zip(counts, counts[1:]))
    assert [row[0] for row in fits] == seeds[:, 0].tolist()
    for i, result in enumerate(fits):
        assert spot_file(result[0]) == spot_files[i % 2]
        np.testing.assert_array_equal(np.r_[result[1:3], result[3]],
                                      np.r_[expected[i % 2][1:3], expected[i % 2][3]])
    assert {p.pid for p in mp.active_children()} == children


@pytest.mark.parametrize('borrowed', [False, True])
@pytest.mark.parametrize('budget', [0.0, 95000 / 1024**2, 1.0])
def test_cache_access_lifecycle(
    cache_file, monkeypatch, borrowed: bool, budget: float
) -> None:
    frames = np.zeros((4, 300, 400), dtype=np.uint16)
    frames[:, ::4, ::4] = np.arange(1, 5)[:, None, None]
    path = cache_file(frames, borrowed)
    with h5py.File(path) if borrowed else contextlib.nullcontext(str(path)) as source:
        view = reader(source, path='det' if borrowed else None, cache_size_mb=budget)
        assert backend.file_backed_images({'det': backend.OmegaImageSeries(view)}, lazy_only=True) is (not borrowed)
        rows = cols = np.array([[0, -1]], dtype=np.int8)
        np.testing.assert_array_equal(view[0, rows, cols], frames[0, rows, cols])
        for i in (0, 1, 0, 2, 3, -1):
            np.testing.assert_array_equal(view[i].toarray(), frames[i])
            np.testing.assert_array_equal(
                view.get_region(i, ((1, 8), (2, 9))), frames[i, 1:8, 2:9]
            )
            assert view._bytes <= int(budget * 1024**2)
        np.testing.assert_array_equal(
            [frame.toarray() for frame in view[::-1]], frames[::-1]
        )
        for i in (0, 1, 0, 2):
            view[i]
        if 0 < budget < 1:
            assert list(view._frames) == [0, 2]
        assert not view[0].data.flags.writeable
        for index in (0.5, '0', np.array([0])):
            with pytest.raises(TypeError):
                view[index]
            with pytest.raises(TypeError):
                view.get_region(index, ((0, 1), (0, 1)))
        with pytest.raises(IndexError):
            view[len(frames)]
        if not borrowed:
            restored = pickle.loads(pickle.dumps(view))
            assert restored._bytes == 0
            np.testing.assert_array_equal(restored[1].toarray(), frames[1])
        datasets = view._source[2]
        pid = backend.os.getpid()
        with monkeypatch.context() as patch:
            patch.setattr(backend.os, 'getpid', lambda: pid + 1)
            view._frames.clear()
            view._bytes = 0
            np.testing.assert_array_equal(view[0].toarray(), frames[0])
            assert bool(datasets['data'].id.valid) == borrowed
        datasets = view._source[2]
        view.close()
        assert not view._frames and view._bytes == 0
        assert bool(datasets['data'].id.valid) == borrowed
        np.testing.assert_array_equal(view[1].toarray(), frames[1])
        if borrowed:
            assert source.id.valid


def test_sparse_frame_respects_custom_frame_processing(cache_file) -> None:
    from hexrd.core.imageseries.baseclass import ImageSeries
    from hexrd.hedm.experiment import _AdapterImageSeries

    class Shifted(ImageSeries):
        def __getitem__(self, index: int) -> np.ndarray:
            return super().__getitem__(index) + 2

    data = np.array([[[3, 0], [0, 7]]], dtype=np.uint16)
    source = Shifted(reader(str(cache_file(data))).frame_cache)
    np.testing.assert_array_equal(backend._FitImageSeries(source, 1)[0].toarray(), data[0] + 2)
    mapped = _AdapterImageSeries.__new__(_AdapterImageSeries)
    mapped._initialize('panel', source, 1)
    ids, values, _, _ = next(mapped.pixel_chunks(np.array([0])))
    np.testing.assert_array_equal(ids, np.arange(4))
    np.testing.assert_array_equal(values, (data[0] + 2).ravel())


@pytest.mark.parametrize('budget', [0.0, 1.0])
def test_fch5_regions_match_eager_with_duplicates_and_unordered_indices(
    tmp_path, budget, monkeypatch
) -> None:

    import hdf5plugin

    path = tmp_path / 'regions.h5'
    # Canonical, duplicate/column-unordered, then row-unordered frames.
    indices = np.column_stack(
        ([0, 0, 2, 3, 0, 0, 0, 0, 2, 3, 0, 2], [0, 3, 1, 4, 3, 1, 1, 1, 2, 4, 0, 2])
    )
    values = np.array(
        [1.0, np.nan, 3.0, 4.0, 9.0, 1e16, -1e16, 1.0, 5.0, 6.0, 7.0, 8.0]
    )
    with h5py.File(path, 'w') as file:
        file.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
        file['shape'], file['nframes'], file['dtype'] = [4, 5], 3, b'float64'
        file.create_group('metadata')['omega'] = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
        file['frame_ids'] = [0, 4, 4, 9, 9, 12]
        file.create_dataset('indices', data=indices, chunks=(3, 1), **hdf5plugin.Blosc())
        file.create_dataset('data', data=values[:, None], chunks=(2, 1), **hdf5plugin.Blosc())
    lazy = reader(str(path), style='fch5', cache_size_mb=budget)
    eager = reader(str(path), style='fch5')
    monkeypatch.setattr(backend, '_FCH5_PARALLEL_MIN_PIXELS', 0)
    lazy._prefetch_spot_rows(np.array([[0, 1], [1, 2]]))
    assert set(lazy._frames) == ({(0, 'rows'), (1, 'rows')} if budget else set())
    assert pickle.loads(pickle.dumps(lazy))._region_columns is None
    for i in range(3):
        expected = eager[i].toarray()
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
        assert lazy._bytes <= int(budget * 1024**2)
    sparse = eager._frame(0)
    for shape in ((4,), (), (2, 2), (2, 1, 2), (0, 2)):
        rows = np.resize([0, 2, -1, 0], shape)
        cols = np.resize([3, 1, -1, 0], shape)
        raw = sparse[rows.ravel(), cols.ravel()]
        raw = raw.toarray() if hasattr(raw, 'toarray') else np.asarray(raw)
        expected = raw.reshape(shape) + np.zeros((), dtype=lazy.dtype)
        actual = lazy[0, rows, cols]
        assert actual.shape == shape and actual.tobytes() == expected.tobytes()
        assert eager[0, rows, cols].tobytes() == expected.tobytes()
    with pytest.raises(IndexError):
        lazy[len(lazy), np.empty((0, 1), dtype=int), np.empty((0, 1), dtype=int)]
    assert not lazy._adapter._framelist_was_loaded
    if budget:
        assert isinstance(lazy._frames[0], csr_array)  # NaN uses exact CSR sampling.
        assert isinstance(lazy._frames[1], csr_array)
        assert isinstance(lazy._frames[2], csr_array)


@pytest.mark.parametrize('matrix', [csr_array, csr_matrix])
@pytest.mark.parametrize('shape', [(), (4,), (2, 2), (0, 2)])
def test_paired_sampling_preserves_scipy(matrix: type, shape: tuple) -> None:
    # Include signed zero, an unsorted row and cancellation-sensitive duplicates.
    frame = matrix(
        (
            np.array([-0.0, 1e16, -1e16, 1.0, np.nan]),
            np.array([1, 0, 0, 0, 2]),
            np.array([0, 4, 5]),
        ),
        shape=(2, 3),
    )
    rows = np.resize([0, 0, 1, -1], np.prod(shape, dtype=int)).reshape(shape)
    cols = np.resize([1, 0, 2, -1], rows.size).reshape(shape)
    expected = frame[rows, cols]
    expected = (
        expected.toarray() if hasattr(expected, 'toarray') else np.asarray(expected)
    )
    actual = sample_pixels(frame, (rows, cols))
    assert actual.tobytes() == expected.tobytes()
    assert actual.shape == expected.shape


def test_sparse_slicing_and_broadcasting() -> None:
    frame = csr_array(np.arange(12).reshape(3, 4))
    for key in (
        (slice(None, 2), slice(None)),
        (np.array([[0], [1]]), np.array([1, 2, 3])),
        (np.array([], dtype=int), np.array([], dtype=int)),
    ):
        value = frame[key]
        expected = value.toarray() if hasattr(value, 'toarray') else np.asarray(value)
        np.testing.assert_array_equal(sample_pixels(frame, key), expected)


def indexed_pixels(view: backend.SpotImageSeries, frames: list[int], rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Read back the foreground index independently of the native peak finder."""
    values, columns, pointers, offsets = view.arrays
    result = []
    for frame in frames:
        section = slice(offsets[frame], offsets[frame + 1])
        image = csr_array((values[section], columns[section], pointers[frame]), shape=view.shape)
        result.append(image.toarray()[rows, cols])
    return np.stack(result)


def test_foreground_cache_and_fallback(cache_file, monkeypatch) -> None:
    frames = np.full((4, 300, 400), 999.5, dtype=np.float64)
    frames[:, ::20, ::20] = 1000.5
    frames[:, 1, 2] = 999.5
    raw = backend.OmegaImageSeries(reader(str(cache_file(frames)), cache_size_mb=1))
    rows, cols = np.meshgrid(np.arange(50), np.arange(50), indexing='ij')
    with backend.foreground_cache({'det': raw}, 1000, True) as series:
        compact = series['det']._adapter
        assert isinstance(compact, backend.SpotImageSeries)
        actual = indexed_pixels(compact, [0, 3], rows, cols)
        expected = np.where(
            frames[[0, 3], :50, :50] > 1000, frames[[0, 3], :50, :50], 0
        )
        assert actual.tobytes() == expected.tobytes()
        from hexrd.hedm.spots import _spot_statistics

        patches = [(None, None, None, None, None, (rows, cols))] * 3
        selected = np.array([[0, 3], [3, 0], [-1, 3]])
        valid = np.ones(frames.shape[1:], dtype=bool)
        valid[0, 0] = False
        peaks = compact.get_peaks(patches, selected, valid, 1000)
        volume = frames[[0, 3], :50, :50].copy()
        volume[:, ~valid[:50, :50]] = 0
        center, mass, maximum = _spot_statistics(
            volume, volume, valid[:50, :50], 1000
        )
        assert peaks[:, 0].tolist() == [1, 1, 0]
        assert peaks[0, 1:].tobytes() == np.r_[center, mass, maximum].tobytes()
        restored = pickle.loads(pickle.dumps(compact))
        assert (
            indexed_pixels(restored, [3, 0], rows, cols).tobytes()
            == expected[::-1].tobytes()
        )
        directory = Path(compact.path)
        assert directory.exists()
    assert not directory.exists()
    with backend.foreground_cache({'det': raw}, 1000, False) as series:
        assert series['det'] is raw
    for answers in ([True], [False, True]):
        with backend.foreground_cache(
            {'det': raw}, 1000, True, iter(answers).__next__
        ) as series:
            assert series is None

    def no_space(*args: Any, **kwargs: Any) -> None:
        raise OSError('scratch volume is full')

    monkeypatch.setattr(backend, 'TemporaryDirectory', no_space)
    with backend.foreground_cache({'det': raw}, 1000, True) as series:
        assert series['det'] is raw
        np.testing.assert_array_equal(raw[0, rows, cols], frames[0, rows, cols])


def test_spot_kernel_rejects_invalid_buffers() -> None:
    from hexrd.core.extensions.transforms import _measureSpots as batch_spots

    columns = np.array([0], np.int32)
    pointers = np.array([[0, 1]], np.int32)
    pixel = np.zeros((1, 1), dtype=np.intp)
    for offsets, cols in (([0, np.iinfo(np.intp).max], pixel), ([0, 1], np.zeros((2, 1)))):
        with pytest.raises(ValueError):
            batch_spots(np.ones(1), columns, pointers, np.array(offsets), np.array([[0]]),
                        [(pixel, cols)], np.ones((1, 1), bool), 1, 0.)


def test_sparse_peak_measurement_matches_dense_components() -> None:
    from scipy.sparse import csr_array
    from hexrd.core.extensions.transforms import _measureSpots
    from hexrd.hedm.spots import _spot_statistics

    rng = np.random.default_rng(571)
    images = rng.integers(0, 24, size=(4, 16, 17)) * .5
    images[rng.random(images.shape) < .75] = 0
    frames = [csr_array(image) for image in images]
    values = np.concatenate([frame.data for frame in frames])
    columns = np.concatenate([frame.indices for frame in frames])
    pointers = np.stack([frame.indptr for frame in frames])
    offsets = np.r_[0, np.cumsum([frame.nnz for frame in frames])]
    panel = rng.random(images.shape[1:]) > .1
    grids = [(rng.integers(0, 16, (8, 13)), rng.integers(0, 17, (8, 13))) for _ in range(12)]
    windows = rng.integers(0, len(images), (len(grids), 3))
    for threshold in (2., 20.):
        measured = _measureSpots(values, columns, pointers, offsets, windows, grids, panel, 17, threshold)
        for result, window, (rows, cols) in zip(measured, windows, grids, strict=True):
            patch = images[window[:, None, None], rows, cols]
            peak = _spot_statistics(patch, patch, panel[rows, cols], threshold)
            expected = np.zeros(6) if peak is None else np.r_[1., peak[0], peak[1], peak[2]]
            np.testing.assert_array_equal(result, expected)


def test_empty_foreground_stays_sparse(cache_file) -> None:
    from hexrd.hedm._progress import Dashboard, stage

    frames = np.ones((2, 40, 60), dtype=float)
    path = cache_file(frames)
    # Applications can supply rotation metadata independently of the pixel file.
    with h5py.File(path, 'r+') as file:
        del file['metadata/omega']
    source = reader(str(path), cache_size_mb=1)
    source.metadata['omega'] = np.array([[10., 11.], [11., 12.]])
    raw = backend.OmegaImageSeries(source)
    dashboard = Dashboard(fitting=True)
    with contextlib.ExitStack() as stack:
        dashboard.start()
        stack.callback(dashboard.close)
        stack.enter_context(stage('Detector images'))
        series = stack.enter_context(backend.foreground_cache({'det': raw}, 10., True, lambda: False))
        item = dashboard.stages['Detector images']
        assert (item.count, item.total, item.unit) == (2, 2, 'frames')
        np.testing.assert_array_equal(series['det'].omega, raw.omega)
        view = series['det']._adapter
        assert isinstance(view, backend.SpotImageSeries)
        values, columns, pointers, offsets = view.arrays
        assert not (values.size or columns.size or pointers.any() or offsets.any())
        rows = cols = np.array([[0, 2, 2], [1, 0, 1]])
        result = view.get_peaks([((rows, cols),)], np.array([[0, 1]]),
                                np.ones(view.shape, dtype=bool), 10.)
        np.testing.assert_array_equal(result, np.zeros((1, 6)))


def test_consecutive_studies_share_only_matching_file_pixels(tmp_path: Path) -> None:
    from hexrd.core.experiment import ImageSeries, RoiImageSeries

    path = tmp_path / 'scan.npz'

    def write(file: Path, value: int) -> None:
        np.savez(file, nframes=1, shape=[24, 24], dtype=b'uint16', omega=[[3., 4.]],
                 **{'0_row': [1, 5], '0_col': [1, 5], '0_data': np.array([value, 3], np.uint16)})

    def scan(corner: int) -> backend.OmegaImageSeries:
        source = RoiImageSeries('det', ImageSeries('det', str(path)), [corner, corner], (20, 20))
        return backend.OmegaImageSeries(backend._FitImageSeries(source))

    def read(studies: backend.StudyFrames, raw: backend.OmegaImageSeries, threshold: float = 5) -> tuple[Path, list[int]]:
        with backend.foreground_cache({'det': raw}, threshold, False, studies=studies) as images:
            assert images is not None
            index = images['det']._adapter
            np.testing.assert_array_equal(images['det'].omega, raw.omega)
            assert isinstance(index, backend.SpotImageSeries) and index.integer_dtype == raw.dtype
            return Path(index.path), index.arrays[0].tolist()

    write(path, 7)
    with backend.StudyFrames() as studies:
        original, counts = read(studies, scan(0))
        assert counts == [7, 3] and read(studies, scan(0), 10) == (original, counts)
        cropped, counts = read(studies, scan(2))
        assert counts == [3] and not original.exists()
        # POSIX allows replacing a file after study validation has mapped the original.
        preopened = scan(0) if os.name == 'posix' else None
        write(tmp_path / 'next.npz', 12)
        (tmp_path / 'next.npz').replace(path)
        replaced, counts = read(studies, scan(2))
        assert replaced != cropped and not cropped.exists()
        final, counts = read(studies, scan(0))
        assert counts == [12, 3] and not replaced.exists()
        if preopened is not None:
            expired, counts = read(studies, preopened)
            assert counts == [7, 3] and not expired.exists()
    assert not final.exists()


@pytest.mark.parametrize('source_kind', ['adapter', 'roi'])
@pytest.mark.parametrize('dtype', [np.uint16, np.int32])
@pytest.mark.parametrize('many_grains', [False, True])
def test_eager_integer_foreground(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  source_kind: str, dtype: type, many_grains: bool) -> None:
    from hexrd.core.experiment import ImageSeries, RoiImageSeries

    path = tmp_path / 'integer.npz'
    frames = np.zeros((2, 24, 24), dtype=dtype)
    records = {}
    for i, frame in enumerate(frames):
        row, col = np.array([1, 1, 2, 3]), np.array([1, 1, 2, 3])
        values = np.array([50000, 40000, 35, 1 if dtype == np.uint16 else -20], dtype=dtype)
        np.add.at(frame, (row, col), values)
        records.update({f'{i}_row': row, f'{i}_col': col, f'{i}_data': values})
    np.savez(path, nframes=2, shape=frames.shape[1:], dtype=np.dtype(dtype).name.encode(),
             omega=[[0., 1.], [1., 2.]], **records)
    if source_kind == 'roi':
        source = RoiImageSeries('panel', ImageSeries('parent', str(path)), [1, 1], (20, 20))
        view = backend._FitImageSeries(source)
        frames = frames[:, 1:21, 1:21]
    else:
        view = reader(str(path), style='npz')
    raw = backend.OmegaImageSeries(view)
    if not many_grains:
        with monkeypatch.context() as patch:
            patch.setattr(backend, '_SMALL_FIT_INDEX_BYTES', 1)
            with backend.foreground_cache({'panel': raw}, 40., False) as result:
                assert result['panel'] is raw
    with backend.foreground_cache({'panel': raw}, 40., many_grains) as result:
        compact = result['panel']._adapter
        assert isinstance(compact, backend.SpotImageSeries)
        worker = pickle.loads(pickle.dumps(compact))
        fallback = worker._adapter.frame_cache
        if source_kind == 'roi':
            assert fallback._images is None and fallback._parent._images is None
        else:
            assert not fallback._framelist_was_loaded
        rows, cols = np.indices((4, 4))
        actual = indexed_pixels(worker, [0, 1], rows, cols)
        np.testing.assert_array_equal(actual, frames[:, :4, :4].astype(np.float64))
        np.testing.assert_array_equal(worker[0, rows, cols], frames[0, :4, :4])
        worker.close()


@pytest.mark.parametrize('stale, enabled', [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize('interruptible', [False, True])
def test_indexing_handoff(cache_file, tmp_path, monkeypatch, stale: bool, enabled: bool, interruptible: bool) -> None:
    from types import SimpleNamespace
    from hexrd.hedm.experiment import _AdapterImageSeries
    from hexrd.hedm._fit_images import _exchange, indexed_frames

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    frames = np.ones((3, 40, 40))
    frames[:, 1, 2:5] = [10, 11, 12]
    path = cache_file(frames)
    series = _AdapterImageSeries('panel', str(path), 'frame-cache', {'style': 'fch5'})
    experiment = SimpleNamespace(fit_grains=SimpleNamespace(
        threshold=9., do_fit=True, image_cache=SimpleNamespace(mode='lazy', max_size_mb=1)))
    rows = np.arange(3)
    for i, (pixels, weights, offsets, frame) in enumerate(indexed_frames(experiment, series, rows, 11., 1)):
        np.testing.assert_array_equal(pixels, [43, 44])
        np.testing.assert_array_equal(weights, [11, 12])
        np.testing.assert_array_equal(offsets, [0, 2])
        np.testing.assert_array_equal(frame, [i])
    view = reader(str(path), cache_size_mb=1)
    slot, _ = _exchange(view.frame_cache, 9.)
    assert slot.is_dir()
    if stale:
        with h5py.File(path, 'r+') as file:
            file.attrs['revision'] = 2
    raw = backend.OmegaImageSeries(view)
    on_build = Mock()
    with backend.foreground_cache({'panel': raw}, 9., enabled=enabled, on_build=on_build,
                                  canceled=(lambda: False) if interruptible else None) as result:
        assert (result['panel'] is raw) == stale
        assert not slot.exists()
        if not stale:
            np.testing.assert_array_equal(result['panel']._adapter.arrays[0], np.tile([10, 11, 12], 3))
    on_build.assert_not_called()


@pytest.mark.parametrize('fallback', [False, True])
def test_map_dashboard_reports_frame_reads_before_binning(
    cache_file: Callable[[np.ndarray], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool,
) -> None:
    import asyncio
    from textual.widgets import ProgressBar, Static
    from hexrd.core.imageseries.load import _fch5
    from hexrd.hedm._dashboard import WorkflowDashboard
    from hexrd.hedm._progress import Dashboard, progress_bar, stage

    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    for module in (backend, _fch5):
        monkeypatch.setattr(module, '_can_map_chunks', lambda file: False)  # Stream as on a network mount.
    frames = np.zeros((3, 40, 40))
    frames[:, :2, :12] = 1
    frames[:, 1, 2:4] = 12
    series = backend._AdapterImageSeries('eiger', str(cache_file(frames)), 'frame-cache', {'style': 'fch5'})
    experiment = SimpleNamespace(fit_grains=SimpleNamespace(
        threshold=9., do_fit=True, image_cache=backend.ImageCache(max_size_mb=1)))
    sample, last_read, binning = Event(), Event(), Event()
    make_reader = backend.foreground_reader

    def slow_reader(
        group: dict[str, h5py.Dataset], count: int, shape: tuple[int, int], threshold: float,
    ) -> tuple[Callable[[int], backend.CSRFrame | None], np.ndarray]:
        prepared = make_reader(group, count, shape, threshold)
        assert prepared is not None
        read, lengths = prepared

        def read_frame(i: int) -> backend.CSRFrame | None:
            if i == 1:  # The index builder samples the middle frame first.
                assert sample.wait(15)
            elif i == 2:
                assert last_read.wait(15)
                if fallback:
                    return None
            return read(i)

        return read_frame, lengths

    monkeypatch.setattr(backend, 'foreground_reader', slow_reader)
    dashboard = Dashboard()

    def workflow() -> None:
        dashboard.start()
        try:
            with stage('Eta/omega maps'), progress_bar(total=5, unit='frames') as bar:
                bar.update(2)  # An earlier panel has already been binned.
                for chunk in backend.indexed_frames(experiment, series, np.arange(3), 11., 1):
                    np.testing.assert_array_equal(chunk[1], [12., 12.])
                    bar.update(len(chunk[3]))
                    assert binning.wait(15)
        finally:
            dashboard.close()

    app = WorkflowDashboard(dashboard, workflow, 'indexing.yml')

    async def interact() -> None:
        async with app.run_test() as pilot:
            bar = app.query_one('#progress', ProgressBar)
            detail = app.query_one('#detail', Static)

            async def wait_for(condition: Callable[[], bool]) -> None:
                async with asyncio.timeout(15):
                    while not condition():
                        assert not app.finished.is_set(), app.failure
                        await pilot.pause(.02)

            try:
                await wait_for(lambda: 'Sampling frame 2 of 3' in str(detail.render()))
                assert bar.total is None
                with monkeypatch.context() as clock:
                    clock.setattr('hexrd.hedm._dashboard.monotonic', lambda: monotonic() + 8)
                    app.refresh_progress()
                    assert 'Last update' in str(app.query_one('#counts', Static).render())
                sample.set()
                await wait_for(lambda: bar.total == 3 and 0 < bar.progress < 3)
                assert 'eiger · Streaming HDF5 frames and indexing detector pixels' in str(detail.render())
                assert dashboard.stages['Eta/omega maps'].count == 2
                last_read.set()
                await wait_for(lambda: (bar.progress, bar.total) == (3, 5))
                expected_detail = 'Reading FCH5 frame' if fallback else 'Binning indexed pixels'
                assert expected_detail in str(detail.render())
            finally:
                for gate in (sample, last_read, binning):
                    gate.set()
            async with asyncio.timeout(15):
                while not app.finished.is_set():
                    await pilot.pause(.02)

    asyncio.run(interact())
    assert app.failure is None
    item = dashboard.stages['Eta/omega maps']
    assert item.operation is None and (item.status, item.count, item.total) == ('done', 5, 5)


@pytest.mark.skipif(sys.platform != 'linux', reason='Exercises Linux non-block-backed storage')
def test_streaming_column_never_enumerates_all_chunks(tmp_path: Path, monkeypatch) -> None:
    import hdf5plugin
    from hexrd.core.imageseries.load._fch5 import _can_map_chunks, _column

    values = np.arange(3000, dtype=np.float64)
    path = tmp_path / 'chunks.h5'
    with h5py.File(path, 'w') as file:
        file.create_dataset('data', data=values[:, None], chunks=(500, 1), **hdf5plugin.Blosc())
    with h5py.File(path) as file:
        # An NFS mount has an st_dev, but no matching Linux block device.
        exists = Path.exists
        monkeypatch.setattr(Path, 'exists', lambda p: p.parent != Path('/sys/dev/block') and exists(p))
        assert not _can_map_chunks(file)
        data = file['data']
        ident = Mock(wraps=data.id)
        ident.get_num_chunks = Mock(side_effect=AssertionError('counted every chunk'))
        ident.chunk_iter = Mock(side_effect=AssertionError('walked the entire chunk directory'))
        column = SimpleNamespace(id=ident, file=file, chunks=data.chunks,
                                 shape=data.shape, ndim=data.ndim, dtype=data.dtype)
        read, mapped = _column(column)
        assert mapped is None
        np.testing.assert_array_equal(read(512, 1038, 0), values[512:1038])
        assert [c.args for c in ident.read_direct_chunk.call_args_list] == [((500, 0),), ((1000, 0),)]


@pytest.mark.parametrize('codec', ['lz4', 'zstd', 'zlib'])
@pytest.mark.parametrize('mode', ['r', 'r+'])
def test_direct_chunk_columns(tmp_path: Path, codec: str, mode: str) -> None:
    import hdf5plugin

    values = np.arange(1000, dtype='>i2').reshape(500, 2)
    with h5py.File(tmp_path / 'chunks.h5', 'w') as file:
        for options in ({}, {'compression': 'gzip'}, hdf5plugin.Blosc(cname=codec)):
            ds = file.create_dataset(str(len(file)), data=values, chunks=(123, 1), **options)
        # HDF5 must unpack this signed integer representation into native values.
        packed = h5py.h5t.STD_I16BE.copy()
        packed.set_precision(12)
        packed.set_offset(3)
        special = h5py.h5d.create(file.id, b'packed', packed, ds.id.get_space(), dcpl=ds.id.get_create_plist())
        h5py.Dataset(special)[:] = values
    with h5py.File(tmp_path / 'chunks.h5', mode) as file:
        for dataset in file.values():
            read = _column_reader(dataset)
            for first, last in ((0, 500), (3, 124), (122, 123), (500, 500)):
                for column in (0, 1):
                    actual = read(first, last, column)
                    assert actual.dtype == values.dtype
                    assert actual.tobytes() == values[first:last, column].tobytes()


def test_chunk_columns_with_fill_and_skipped_filter(tmp_path: Path) -> None:
    import hdf5plugin

    path = tmp_path / 'sparse_chunks.h5'
    with h5py.File(path, 'w') as file:
        ds = file.create_dataset('values', (24, 2), dtype='>i4', fillvalue=-3,
                                 chunks=(6, 1), **hdf5plugin.Blosc())
        ds[:18] = np.arange(36).reshape(18, 2)
        ds.id.write_direct_chunk((18, 0), np.arange(6, dtype='>i4').tobytes(), filter_mask=1)
    with h5py.File(path) as file:
        ds = file['values']
        read = _column_reader(ds)
        for column in range(2):
            assert read(13, 24, column).tobytes() == ds[13:24, column].tobytes()


def test_streamed_foreground_chunk_boundaries(tmp_path: Path) -> None:
    import hdf5plugin
    from hexrd.core.imageseries.load._fch5 import foreground_reader

    path = tmp_path / 'interleaved.h5'
    pixels = np.arange(91)
    coords = np.column_stack(divmod(pixels, 17)).astype(np.uint16)
    coords[81] = coords[80]  # Duplicate spans two chunks, including below-threshold counts.
    bounds = [(0, 0), (2, 76), (28, 81), (81, 91), (78, 84)]
    with h5py.File(path, 'w') as f:
        f['frame_ids'] = np.ravel(bounds)
        f.create_dataset('data', data=pixels[:, None].astype(float), chunks=(7, 1), **hdf5plugin.Blosc())
        f.create_dataset('indices', data=coords, chunks=(9, 1), **hdf5plugin.Blosc())
    with h5py.File(path) as f:
        read, _ = foreground_reader(f, len(bounds), (6, 17), 39.)
        for i, (lo, hi) in enumerate(bounds[:-1]):
            actual = read(i)
            keep = pixels[lo:hi] > 39
            expected = csr_array((pixels[lo:hi][keep], tuple(coords[lo:hi][keep].T)), shape=(6, 17))
            for a, b in zip(actual, (expected.data.astype(float), expected.indices, expected.indptr)):
                np.testing.assert_array_equal(a, b)
        read, _ = foreground_reader(f, len(bounds), (6, 17), 100.)
        assert read(4) is None


def test_patch_frame_lookup_respects_wedges_and_overrides(monkeypatch) -> None:
    from hexrd.hedm.spots import _spot_frames

    omega = np.array([[-2., -1.], [-1., 0.], [2., 4.], [4., 6.]])
    series = backend.OmegaImageSeries(imageseries.open(
        None, 'array', data=np.zeros((4, 1, 1)), meta={'omega': omega},
    ))
    angles = np.array([[-2., -1., 0., 360.], [2., 4., 6., 358.]])
    expected = np.array([[series.omega_to_frame(v)[0] for v in row] for row in angles])
    np.testing.assert_array_equal(_spot_frames(series, angles), expected)
    monkeypatch.setattr(series, 'omega_to_frame', lambda _: (3, 1))
    np.testing.assert_array_equal(_spot_frames(series, angles), np.full(angles.shape, 3))
