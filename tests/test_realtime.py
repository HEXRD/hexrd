"""Detector protocol, lossless foreground extraction and rolling-window ownership."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import socket

import cbor2
import h5py
import hdf5plugin
import numpy as np
import pytest
import zmq

from hexrd.hedm.cli.eiger_replay import prepare, replay
from hexrd.hedm.eiger_stream import Acquisition, decode, frames
from hexrd.hedm.realtime import WindowImages


def header(shape: tuple[int, int], count: int = 1, step: float = 0.1) -> dict:
    return dict(
        type='start',
        series_id=2,
        series_unique_id='scan',
        goniometer={'omega': {'start': 0.0, 'increment': step}},
        channels=['threshold_1'],
        number_of_images=count,
        image_size_y=shape[0],
        image_size_x=shape[1],
        user_data={'hexrd_count_scale': 2},
    )


@pytest.mark.parametrize(
    'dtype,tag', [('u1', 64), ('<u2', 69), ('<u4', 70), ('>u2', 65)]
)
@pytest.mark.parametrize('codec', ['raw', 'lz4', 'bslz4'])
def test_wire_pixels_match_dense(tmp_path, dtype, tag, codec):
    rng = np.random.default_rng(751)
    image = rng.integers(0, 200, size=(145, 119), dtype='u4').astype(dtype)
    image[3, 2] = np.iinfo(image.dtype).max
    acquisition = Acquisition.model_validate(header(image.shape))
    data = image.tobytes()
    if codec != 'raw':
        options = (
            hdf5plugin.LZ4() if codec == 'lz4' else hdf5plugin.Bitshuffle(cname='lz4')
        )
        with h5py.File(tmp_path / 'image.h5', 'w') as h:
            ds = h.create_dataset('image', data=image, chunks=image.shape, **options)
            h.flush()
            payload = ds.id.read_direct_chunk((0, 0))[1]
        data = cbor2.CBORTag(
            56500, [codec, 0 if codec == 'lz4' else image.itemsize, payload]
        )
    wire = cbor2.CBORTag(40, [image.shape, cbor2.CBORTag(tag, data)])
    for threshold in (0.0, 50.0, 99.5, 1e10):
        frame = decode(4, 1.0, wire, acquisition, threshold)
        assert frame.omega == (0.4, 0.5)
        expected = (image > threshold * 2) & (image != np.iinfo(image.dtype).max)
        row, col = np.nonzero(expected)
        np.testing.assert_array_equal(frame.columns, col)
        np.testing.assert_array_equal(frame.values, image[expected] / 2)
        np.testing.assert_array_equal(
            np.diff(frame.pointers), np.bincount(row, minlength=image.shape[0])
        )


@pytest.mark.parametrize('step', [0.1, -0.1])
def test_prepared_replay_and_rolling_snapshot(tmp_path, step):
    from hexrd.core.imageseries import open as open_series, write

    frames_in = np.zeros((9, 32, 28))
    frames_in[:, 1, 2] = np.arange(9) + 0.5
    omega = np.arange(10) * step
    angles = np.column_stack((omega[:-1], omega[1:]))
    series = open_series(None, 'array', data=frames_in, meta={'omega': angles})
    source, recording = tmp_path / 'source.fch5', tmp_path / 'wire.h5'
    write(series, str(source), 'frame-cache', threshold=0.0, style='fch5')
    prepare(source, recording, 2, None)
    with socket.socket() as available:
        available.bind(('127.0.0.1', 0))
        endpoint = f'tcp://127.0.0.1:{available.getsockname()[1]}'
    with ThreadPoolExecutor(1) as ex:
        emitter = ex.submit(replay, recording, endpoint, 100.0, None)
        headers = []
        received = list(frames(endpoint, (32, 28), 0.0, headers.append))
        emitter.result(timeout=5)
    assert [(h.series_id, h.number_of_images) for h in headers] == [(1, 9)]
    assert [r.number for r in received] == list(range(9))
    for first in (0, 2, 5):
        window = tuple(received[first : first + 4])
        path = tmp_path / str(first)
        path.mkdir()
        images = WindowImages.snapshot(path, window, (32, 28))
        try:
            order = list(range(first, first + 4))
            if step < 0:
                order.reverse()
            np.testing.assert_array_equal(
                images.metadata['omega'], np.sort(angles[order], axis=1)
            )
            for offset in range(4):
                np.testing.assert_array_equal(
                    images[offset].toarray(), frames_in[order[offset]]
                )
        finally:
            images.close()


@pytest.mark.parametrize('end', ['gap', 'truncated', 'wrong series'])
def test_receiver_rejects_discontinuous_windows(end):
    ready = Queue()

    def producer():
        with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as sock:
            sock.linger = 1000
            port = sock.bind_to_random_port('tcp://127.0.0.1')
            ready.put(f'tcp://127.0.0.1:{port}')
            sock.send(cbor2.dumps(header((4, 4), count=2)))
            message = dict(type='end', series_id=2, series_unique_id='scan')
            if end == 'gap':
                message.update(type='image', image_id=1)
            elif end == 'wrong series':
                message['series_unique_id'] = 'another scan'
            sock.send(cbor2.dumps(message))

    with ThreadPoolExecutor(1) as ex:
        writer = ex.submit(producer)
        with pytest.raises(
            ValueError, match='Expected image|Series ended|series changed'
        ):
            list(frames(ready.get(timeout=5), (4, 4), 0, lambda *args: None))
        writer.result(timeout=5)


def test_header_channel_and_omega():
    metadata = header((4, 4))
    acquisition = Acquisition.model_validate({**metadata, 'channels': ['low', 'high']})
    assert acquisition.channel('high') == 'high'
    with pytest.raises(ValueError, match='Select one'):
        acquisition.channel(None)
    del metadata['goniometer']
    with pytest.raises(ValueError, match='omega'):
        Acquisition.model_validate(metadata)


def test_large_cbor_buffers_and_thresholds():
    from hexrd.hedm.eiger_stream import _decode_message

    shape = (200, 400)
    pixels = np.zeros(shape, dtype='u1')
    pixels[0, :3] = [10, 20, 21]
    image = cbor2.CBORTag(40, [shape, cbor2.CBORTag(64, pixels.tobytes())])
    wire = cbor2.dumps(
        dict(type='image', data={'low': image, 'high': image}, image_id=0)
    )
    decoded = _decode_message(memoryview(wire))
    for channel in ('low', 'high'):
        assert decoded['data'][channel].value[1].value.obj is wire
    assert decoded['image_id'] == 0

    class Sum:
        threshold = 5.0

        def __call__(self, ids: np.ndarray, values: np.ndarray) -> np.ndarray:
            return np.array([np.sum(values[values >= self.threshold])])

    frame = decode(
        0,
        0.0,
        decoded['data']['high'],
        Acquisition.model_validate(header(shape)),
        10.0,
        Sum(),
    )
    np.testing.assert_array_equal(frame.values, [10.5])
    np.testing.assert_array_equal(frame.intensities, [25.5])


def test_failed_preparation_can_be_retried(tmp_path):
    from hexrd.core.imageseries import open as open_series, write

    path, recording = tmp_path / 'test.fch5', tmp_path / 'recording.h5'
    data = np.zeros((2, 8, 8))
    data[:, 0, 0] = 0.5
    source = open_series(
        None,
        'array',
        data=data,
        meta={'omega': np.array([[0.0, 1.0], [1.0, 2.0]])},
    )
    write(source, str(path), 'frame-cache', threshold=0.0, style='fch5')
    with pytest.raises(ValueError, match='representable'):
        prepare(path, recording, 1, None)
    prepare(path, recording, 2, None)
    with pytest.raises(FileExistsError):
        prepare(path, recording, 2, None)


def test_bitshuffle_high_counts_and_tail(tmp_path):
    from hexrd.hedm.eiger_stream import _decode_message

    rng = np.random.default_rng(17)
    pixels = rng.integers(0, 2**32, (151, 173), dtype=np.uint32)
    pixels[-1, -1] = np.iinfo(np.uint32).max
    with h5py.File(tmp_path / 'counts.h5', 'w') as f:
        ds = f.create_dataset(
            'data',
            data=pixels.astype('<u4'),
            chunks=pixels.shape,
            **hdf5plugin.Bitshuffle(cname='lz4'),
        )
        f.flush()
        compressed = ds.id.read_direct_chunk((0, 0))[1]
    image = cbor2.CBORTag(
        40,
        [
            pixels.shape,
            cbor2.CBORTag(70, cbor2.CBORTag(56500, ['bslz4', 4, compressed])),
        ],
    )
    wire = memoryview(cbor2.dumps({'data': image}))
    metadata = header(pixels.shape)
    acquisition = Acquisition.model_validate({**metadata, 'pixel_mask_enabled': False})
    threshold = 2**30
    frame = decode(0, 0.0, _decode_message(wire)['data'], acquisition, threshold)
    expected = pixels > 2 * threshold
    np.testing.assert_array_equal(frame.columns, np.nonzero(expected)[1])
    np.testing.assert_array_equal(frame.values, pixels[expected] / 2)


def test_grain_rows_are_visible_before_window_completes(tmp_path, monkeypatch):
    from threading import Event
    from hexrd.hedm import fitgrains, realtime

    ready, finish = Event(), Event()
    table = np.zeros((2, 21))
    table[:, 0] = [3, 8]
    table[:, 9:12] = 1.0

    def fit(grain_id, parameters, context):
        if grain_id == 8:
            ready.set()
            assert finish.wait(timeout=5)
        return fitgrains.GrainFitResult(grain_id, 0.8, 0.02, parameters)

    monkeypatch.setattr(fitgrains, 'fit_grain', fit)
    path = tmp_path / 'grains-0-9.out'
    with ThreadPoolExecutor(1) as ex:
        future = ex.submit(realtime._refine_window, object(), table, 1, Event(), path)
        try:
            assert ready.wait(timeout=5)
            assert not path.exists()
            row = np.loadtxt(path.with_suffix('.partial.out'))
            assert row.shape == (21,) and row[0] == 3
        finally:
            finish.set()
        result = future.result(timeout=5)
    np.testing.assert_array_equal(np.loadtxt(path)[:, 0], result.id)
    assert not path.with_suffix('.partial.out').exists()
